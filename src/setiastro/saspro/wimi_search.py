# src/setiastro/saspro/wimi_search.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
What's In My Image: running a catalog search.

CatalogSearch (a QThread) asks every chosen source of wimi_sources at once on
a worker pool, a few per provider at a time, and reports as it goes: each
source's state for the catalog panel, and merged results whenever new hits
come in -- the local catalogs answer in well under a second, so the image
fills while the archives are still working.

Archives fail in their own ways, so each provider is checked once up front:
SIMBAD and VizieR go through cds_health's mirror selection (one forced re-check
for VizieR, whose probe flaps on a slow mirror), and a provider that is down
marks its sources "unavailable" in one go instead of timing each of them out --
except the ones another archive also holds (Source.alt), which ask that one.
A source whose own query fails tries its other archive too.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

from PyQt6.QtCore import QThread, pyqtSignal

from setiastro.saspro import wimi_sources as ws

# Source states, for the panel
RUNNING, OK, EMPTY, FAILED, TIMEOUT, UNAVAILABLE, CANCELLED, SKIPPED = (
    "running", "ok", "empty", "failed", "timeout", "unavailable", "cancelled", "skipped")

# Threads still running after their dialog closed: a QThread destroyed while it
# runs takes the process down (0xC0000409, nothing in the log).
_LIVE: set = set()


class VisibilityCheck(QThread):
    """Which objects can be seen in the image (wimi_visible), off the GUI thread. The first check of an image also makes it
    ready; the others reuse that (vis)."""
    done = pyqtSignal(object, object, object, object)     # the image, its WCS, its Visibility, {key: True, False or None}

    def __init__(self, image, wcs, vis, keys, places):
        super().__init__(None)                            # parent=None: Qt lifetime rule
        self._image, self._wcs, self._vis, self._keys, self._places = image, wcs, vis, keys, places
        _LIVE.add(self)
        self.finished.connect(lambda: _LIVE.discard(self))

    def run(self):
        vis = self._vis
        try:
            from setiastro.saspro import wimi_visible
            if vis is None:
                vis = wimi_visible.Visibility(self._image)
            seen = dict(zip(self._keys, vis.check(*zip(*self._places))))
        except Exception as e:                            # nothing is hidden that was not looked at
            print(f"[WIMI] visible objects: {type(e).__name__}: {e}")
            vis, seen = None, dict.fromkeys(self._keys)
        self.done.emit(self._image, self._wcs, vis, seen)


class CatalogSearch(QThread):
    sourceState = pyqtSignal(str, str, int, float, str)   # key, state, hits, seconds, message
    partial = pyqtSignal(list)                            # merged rows so far
    finishedAll = pyqtSignal(list, dict)                  # merged rows, summary
    status = pyqtSignal(str)                              # one-line progress text (English, log-like)

    PARTIAL_EVERY = 1.2       # s between progressive merges

    def __init__(self, keys, query: ws.Query):
        super().__init__(None)                            # parent=None: Qt lifetime rule
        self._keys = [k for k in keys if ws.source(k) is not None]
        self._q = query
        self._cancel = query.cancel
        _LIVE.add(self)
        self.finished.connect(lambda: _LIVE.discard(self))

    def cancel(self):
        self._cancel.set()

    # ── provider checks ──────────────────────────────────────────────────
    def _provider_ok(self, provider: str) -> tuple:
        from setiastro.saspro import cds_health
        if provider == "simbad":
            ok = cds_health.simbad_available()
            return ok, ("" if ok else cds_health.status_text())
        if provider == "vizier":
            ok, _srv, _d = cds_health.vizier_probe()
            if not ok:
                ok, _srv, _d = cds_health.vizier_probe(force=True)
            if ok:
                cds_health.prepare_vizier()
            return ok, ("" if ok else cds_health.vizier_status_text())
        return True, ""

    def run(self):
        t_start = time.time()
        q = self._q
        sources = [ws.source(k) for k in self._keys]
        hits_by_key: dict = {}
        states: dict = {}
        summary = {"sources": {}, "seconds": 0.0, "cancelled": False}

        def report(key, state, n=0, secs=0.0, msg=""):
            states[key] = state
            summary["sources"][key] = {"state": state, "hits": n, "seconds": secs, "message": msg}
            self.sourceState.emit(key, state, int(n), float(secs), msg)

        runnable = []
        for s in sources:
            if not s.is_available():
                report(s.key, SKIPPED, msg="not installed")
            else:
                runnable.append(s)

        # one check per provider, before any of its sources start
        providers = {s.provider for s in runnable}
        down: dict = {}
        for p in ("simbad", "vizier"):
            if p in providers and not self._cancel.is_set():
                self.status.emit(f"Checking {ws.PROVIDERS.get(p, p)}...")
                try:
                    ok, why = self._provider_ok(p)
                except Exception as e:                   # noqa: BLE001
                    ok, why = False, f"{type(e).__name__}: {e}"
                if not ok:
                    down[p] = why or "unavailable"
        # A source whose provider is down still runs when another archive holds
        # its catalog (Source.alt: most VizieR catalogs are mirrored at HEASARC).
        todo = []
        for s in runnable:
            if s.provider not in down:
                todo.append((s, False))
            elif s.alt and s.alt_provider not in down:
                todo.append((s, True))
            else:
                report(s.key, UNAVAILABLE, msg=down[s.provider])

        sems = {p: threading.Semaphore(ws.PROVIDER_CONCURRENCY.get(p, 2))
                for p in set(ws.PROVIDERS) | providers}
        deadline: dict = {}

        def attempt(src, run_src):
            """One archive's try, holding only that archive's semaphore."""
            with sems[run_src.provider]:
                if self._cancel.is_set():
                    return None, "cancelled"
                deadline[src.key] = time.time() + run_src.timeout + 5.0
                try:
                    return run_src.query(q), ""
                except ws.NoRows as e:
                    return None, str(e)
                except Exception as e:                   # noqa: BLE001
                    return None, f"{type(e).__name__}: {e}"

        def work(src, use_alt):
            self.sourceState.emit(src.key, RUNNING, 0, 0.0, "")
            t0 = time.time()
            run_src = src.via_alt() if use_alt else src
            hits, err = attempt(src, run_src)
            note = f"via {run_src.provider_label}" if use_alt else ""
            if hits is None and err != "cancelled" and not use_alt and src.alt \
                    and not self._cancel.is_set():
                alt_src = src.via_alt()                 # e.g. VizieR failed: ask HEASARC
                hits, err2 = attempt(src, alt_src)
                note = f"via {alt_src.provider_label} ({src.provider_label}: {err})"
                if hits is None:
                    err = f"{err}; {alt_src.provider_label}: {err2}"
            if hits is None:
                return src, None, err, time.time() - t0
            if q.otypes:
                hits = [h for h in hits if h.get("short_type") in q.otypes]
            return src, hits, note, time.time() - t0

        pool = ThreadPoolExecutor(max_workers=max(1, min(14, len(todo))),
                                  thread_name_prefix="wimi-src")
        futs = {pool.submit(work, s, use_alt): s for s, use_alt in todo}
        pending = set(futs)
        last_partial = 0.0
        dirty = False
        try:
            while pending:
                done, pending = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
                for f in done:
                    src = futs[f]
                    try:
                        src, hits, err, secs = f.result()
                    except Exception as e:               # noqa: BLE001
                        hits, err, secs = None, f"{type(e).__name__}: {e}", 0.0
                    if states.get(src.key) in (TIMEOUT, CANCELLED):
                        continue                         # gave up on it already
                    if hits is None:
                        report(src.key, CANCELLED if err == "cancelled" else FAILED, 0, secs, err)
                        continue
                    hits_by_key[src.key] = hits
                    report(src.key, OK if hits else EMPTY, len(hits), secs, err)   # err: "via ..."
                    dirty = dirty or bool(hits)
                # sources past their deadline (reset when a fallback archive starts)
                now = time.time()
                for f in list(pending):
                    src = futs[f]
                    dl = deadline.get(src.key)
                    if dl is not None and now > dl:
                        pending.discard(f)
                        report(src.key, TIMEOUT, 0, 0.0, f"no answer within {src.timeout:.0f} s")
                if self._cancel.is_set():
                    for f in pending:
                        report(futs[f].key, CANCELLED)
                    pending = set()
                    summary["cancelled"] = True
                    break
                if dirty and (now - last_partial) >= self.PARTIAL_EVERY and pending:
                    rows = ws.merge_hits([h for v in hits_by_key.values() for h in v])
                    self.partial.emit(rows)
                    last_partial = time.time()
                    dirty = False
                n_done = sum(1 for k in states if states[k] not in (RUNNING,))
                self.status.emit(f"{n_done}/{len(sources)} catalogs answered")
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        rows = ws.merge_hits([h for v in hits_by_key.values() for h in v])
        summary["seconds"] = time.time() - t_start
        summary["hits"] = sum(len(v) for v in hits_by_key.values())
        self.finishedAll.emit(rows, summary)
