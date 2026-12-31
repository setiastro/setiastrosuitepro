# ============================================================================
#  SetiAstro Suite Pro
#  Copyright (c) 2026 Franklin Marek
#  Licensed under the GNU General Public License v3.0
#  galaxy_catalogue.py: HyperLEDA's galaxies, the whole sky, in one file
# ============================================================================
"""The galaxy list of Dark Star's "Protect catalogued galaxies": place, size, flattening and angle of the 983,261 galaxies of
HyperLEDA (VizieR VII/237, Paturel et al. 2003, A&A 412, 45), 7 MB, kept beside the AI models.

It comes with the model downloads; where it is missing, the first run that needs it fetches it. The catalogue is a fixed
release, so the file has no versions to compare: a new one would get a new name here.

No Qt here. ensure() and cone() are called from worker threads."""
from __future__ import annotations

import hashlib
import os
import threading
import time
from pathlib import Path

import numpy as np

FILE = "hyperleda_galaxies_1.npz"
BYTES = 7348871
SHA256 = "784c958f75d705280900c4d616586b0cad4089dcc2881756817f61e13b7e8c7c"
URLS = (
    "https://github.com/setiastro/setiastrosuitepro/releases/download/benchmarkFIT/" + FILE,
    "https://f005.backblazeb2.com/file/setiastro-cosmicclarity/data/" + FILE,
)
RETRY = 600.0               # s: after a failed download, do not hold up the next runs with another try
_lock = threading.Lock()
_failed = [-RETRY]


def path() -> Path:
    from setiastro.saspro.model_manager import models_root
    return Path(models_root()) / FILE


def installed() -> bool:
    try:
        return path().stat().st_size == BYTES
    except OSError:
        return False


def ensure(say=None, cancelled=None) -> bool:
    """True when the list is on this computer; fetches it if not. Never raises. A silent server never holds up Cancel."""
    if installed():
        return True
    t = threading.Thread(target=_get, args=(say, cancelled), daemon=True)
    t.start()
    while t.is_alive() and not (cancelled is not None and cancelled()):
        t.join(0.1)
    return installed()


def _get(say, cancelled):
    with _lock:
        if installed() or time.monotonic() - _failed[0] < RETRY or (cancelled is not None and cancelled()):
            return
        if say:
            say("Downloading the galaxy list (%d MB, once)…" % round(BYTES / 1e6))
        for url in URLS:
            try:
                _fetch(url, path(), cancelled)
                return                                  # here, or cancelled
            except Exception as e:
                print(f"[Galaxy list] {url}: {type(e).__name__}: {e}")
        _failed[0] = time.monotonic()


def _fetch(url, dst, cancelled):
    import requests
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".%d.part" % os.getpid())
    sha, n = hashlib.sha256(), 0
    try:
        with requests.get(url, stream=True, timeout=(10, 30), headers={"User-Agent": "SASpro"}) as r, open(part, "wb") as f:
            r.raise_for_status()
            for block in r.iter_content(1 << 16):
                if cancelled is not None and cancelled():
                    return
                n += len(block)
                if n > BYTES:
                    break
                sha.update(block)
                f.write(block)
        if n != BYTES or sha.hexdigest() != SHA256:
            raise OSError("the file arrived damaged")
        os.replace(part, dst)
    finally:
        try:
            part.unlink()
        except OSError:
            pass


def cone(ra, dec, radius):
    """The galaxies within radius (deg) of a place -> rows of ra, dec (deg, J2000), diameter (arcsec) and axis ratio (nan:
    not listed), position angle (deg, nan), PGC number. None: no usable list on this computer."""
    try:
        with np.load(path(), allow_pickle=False) as z:
            b = z["dec"]
            dd = (b[0].astype(np.int32) << 16 | b[1].astype(np.int32) << 8 | b[2]) / 3600.0 - 90.0
            k = np.nonzero(np.abs(dd - dec) <= radius)[0]
            whole = lambda v: v[0, k].astype(np.int32) << 16 | v[1, k].astype(np.int32) << 8 | v[2, k]
            dd, rr, pgc = dd[k], whole(z["ra"]) / 2400.0, whole(z["pgc"])
            size = (z["size"][0, k].astype(np.int32) << 8 | z["size"][1, k]).astype(np.float64)
            flat, angle = (z[n][k].astype(np.float64) for n in ("flat", "angle"))
    except FileNotFoundError:
        return None
    except Exception as e:
        print(f"[Galaxy list] {path()}: {type(e).__name__}: {e}")
        try:
            path().unlink()                             # damaged: the next run fetches it again
        except OSError:
            pass
        return None
    for v, none in ((size, 65535), (flat, 255), (angle, 255)):
        v[v == none] = np.nan
    # as listed: 100 log10 of the diameter in 0.1 arcmin (+ 100), 100 log10 of the axis ratio
    rows = np.column_stack([rr, dd, 6.0 * 10 ** (size / 100.0 - 1.0), 10 ** (-flat / 100.0), angle, pgc])
    h = np.radians(dd - dec) / 2, np.radians(rr - ra) / 2
    s = np.sin(h[0]) ** 2 + np.cos(np.radians(dec)) * np.cos(np.radians(dd)) * np.sin(h[1]) ** 2
    return rows[np.degrees(2 * np.arcsin(np.sqrt(np.clip(s, 0, 1)))) <= radius]
