#saspro/project_io.py
from __future__ import annotations
import errno
import gc
import io
import os
import json
import shutil
import time
import zipfile
import uuid
import pickle
import threading
from typing import Any, Dict, List, Tuple
import numpy as np
from PyQt6.QtWidgets import QMdiSubWindow
from PyQt6.QtCore import QPoint, QRect, QTimer
from setiastro.saspro.swap_manager import get_swap_manager

try:
    from PyQt6 import sip
except Exception:
    sip = None

# Full collections are expensive on a heap of large ndarrays. Do them in batches
# (and once at the end) instead of after every document.
_GC_EVERY_N_DOCS = 8


def _should_gc_after_doc(index_1based: int, total: int, every: int = _GC_EVERY_N_DOCS) -> bool:
    if every <= 0 or index_1based <= 0 or total <= 0:
        return False
    if index_1based % every == 0:
        return True
    return index_1based == total


# ---------- helpers ----------
def _coerce_image_array(arr):
    """Unwrap an image-like payload to a numeric float32 ndarray."""
    import numpy as _np
    a = arr
    try:
        import torch
    except Exception:
        torch = None

    if torch is not None and isinstance(a, torch.Tensor):  # type: ignore[name-defined]
        a = a.detach().cpu().numpy()

    if not isinstance(a, _np.ndarray):
        try:
            a = _np.asarray(a)
        except Exception as exc:
            raise TypeError(
                f"Unsupported image payload type {type(arr).__name__} (cannot convert to ndarray)"
            ) from exc

    if not isinstance(a, _np.ndarray):
        raise TypeError(
            f"Unsupported image payload type after coercion: {type(a).__name__}"
        )

    if not _np.issubdtype(a.dtype, _np.number):
        raise TypeError(
            f"Non-numeric image payload dtype {a.dtype!r} (expected numeric image data)"
        )

    return a.astype(_np.float32, copy=False)


def _np_save_to_bytes(arr, *, compress: bool = True) -> bytes:
    """
    Safely serialize an image-like payload to bytes.

    Prefer `_np_write_array_to_zip` for project saves so the compressed
    payload is not held twice in RAM.
    """
    import numpy as _np
    a = _coerce_image_array(arr)
    bio = io.BytesIO()
    try:
        if compress:
            _np.savez_compressed(bio, img=a)
        else:
            _np.save(bio, a)
        return bio.getvalue()
    finally:
        bio.close()


def _np_write_array_to_zip(z: zipfile.ZipFile, arcname: str, arr, *, compress: bool) -> None:
    """
    Serialize one image in RAM and write it into the zip, then drop the buffer.

    Peak extra memory is one payload (plus the already-open view), not N copies.
    History frames are loaded with cache=False and discarded by the caller.
    npz is already compressed, so the zip member is stored (ZIP_STORED).
    """
    import numpy as _np
    a = _coerce_image_array(arr)
    bio = io.BytesIO()
    try:
        if compress:
            _np.savez_compressed(bio, img=a)
        else:
            _np.save(bio, a)
        payload = bio.getvalue()
    finally:
        bio.close()
    try:
        z.writestr(arcname, payload, compress_type=zipfile.ZIP_STORED)
    finally:
        del payload


def _call_pumped(pump, fn):
    """fn() on a helper thread while pump() keeps the GUI painting; a plain
    call when pump is None. Opening a project decompresses every image and
    undo state, seconds each on a big frame, and on the GUI thread the window
    froze behind a blank progress box until the last one. zlib releases the
    GIL, so the GUI really does run meanwhile. Exceptions propagate."""
    if pump is None:
        return fn()
    box = {}

    def _run():
        try:
            box["v"] = fn()
        except BaseException as e:      # handed back to the caller below
            box["e"] = e

    t = threading.Thread(target=_run, name="sas-project-read", daemon=True)
    t.start()
    while t.is_alive():
        try:
            pump()
        except Exception:
            pass
        t.join(0.03)
    if "e" in box:
        raise box["e"]
    return box.get("v")


class ProjectHistoryError(RuntimeError):
    """An undo/redo image could not be read back, so the project was not saved.

    A step left out silently made the saved project undo to the wrong image
    under the wrong step name. ProjectWriter.write(allow_missing_history=True)
    saves anyway, with the steps that still lead to the current image.
    """

    def __init__(self, missing: list):
        self.missing = list(missing)        # (view, "undo 3/12", step name)
        super().__init__("These steps could not be read back:\n" + "\n".join(
            f'{view}: {step} ("{name}")' for view, step, name in self.missing))


def _check_history(docs: list) -> None:
    """Raise ProjectHistoryError before anything is written if an undo/redo
    image is gone. It opens each file without reading it, so this is quick."""
    missing = []
    for doc in docs:
        for which in ("undo", "redo"):
            entries = list(getattr(doc, f"_{which}", None) or [])
            for i, entry in enumerate(entries):
                sid = entry[0] if entry else None
                if not sid or get_swap_manager().load_state(sid, cache=False) is None:
                    missing.append((doc.display_name(), f"{which} {i + 1}/{len(entries)}",
                                    (entry[2] if len(entry or ()) > 2 else None) or "Edit"))
    if missing:
        raise ProjectHistoryError(missing)


def _write_history_entries(z, sm, entries, base: str, prefix: str, hist_ext: str, compress: bool,
                           tick=None, *, view: str = "", allow_missing: bool = False,
                           log=None) -> list:
    """tick(step) before each state is written, step like "undo 3/12".

    Every state has to be there: one that cannot be read raises
    ProjectHistoryError. With allow_missing, only the steps after it are
    written. Both stacks end at the current image, so those still belong
    together. (SASPRO_PROJECT_ALL_STEPS_OR_NONE_V1)
    """
    out = []
    entries = list(entries or [])
    for i, entry in enumerate(entries):
        step = f"{prefix} {i + 1}/{len(entries)}"
        if tick is not None:
            tick(step)
        try:
            sid, m, name = entry
        except Exception:
            sid, m, name = None, {}, "?"

        img = None
        if sid and sm is not None:
            try:
                img = sm.load_state(sid, cache=False)
            except Exception as e:
                print(f"[Project] {view}: {step}: {type(e).__name__}: {e}")
        if img is None:
            if not allow_missing:
                raise ProjectHistoryError([(view, step, name or "Edit")])
            if log is not None:
                behind = f", with the {i} before it" if i else ""
                log(f"   {step} ({name or 'Edit'}) could not be read back: left out{behind}")
            out = []
            continue

        fname = f"history/{prefix}_{i:04d}.{hist_ext}"
        try:
            _np_write_array_to_zip(z, f"{base}/{fname}", img, compress=compress)
        finally:
            del img

        out.append({
            "name": name or "Edit",
            "meta": _json_sanitize(_encode_meta_objects(m or {})),
            "file": fname,
        })
    return out


_DISK_FULL = (errno.ENOSPC, errno.EFBIG, getattr(errno, "EDQUOT", errno.ENOSPC))


def _sync_to_disk(f) -> None:
    f.flush()
    try:
        os.fsync(f.fileno())
    except OSError as e:
        # some network and virtual drives have no such call
        if e.errno not in (errno.EINVAL, errno.ENOSYS, getattr(errno, "ENOTSUP", errno.EINVAL)):
            raise


def _put_in_place(tmp: str, target: str) -> None:
    """Move the finished file over *target* in one step. A virus scanner or a
    sync program can hold the old file for a moment on Windows: try for a few
    seconds, then keep the new file under its own name and say where it is."""
    try:
        if os.path.exists(target):
            shutil.copymode(target, tmp)
    except OSError:
        pass
    for wait in (0.1, 0.2, 0.4, 0.8, 1.5, None):
        try:
            os.replace(tmp, target)
            return
        except OSError as e:
            if wait is not None:
                time.sleep(wait)
                continue
            stem, ext = os.path.splitext(target)
            kept = f"{stem} (new save {time.strftime('%Y-%m-%d %H%M%S')}){ext or '.sas'}"
            try:
                os.rename(tmp, kept)
            except OSError:
                kept = tmp
            raise RuntimeError(
                f"The earlier project file is in use and could not be replaced ({e}).\n\n"
                f"Nothing is lost: it has not been changed, and the new save is complete, in:\n{kept}"
            ) from e



def _is_dead(obj) -> bool:
    """True if a PyQt object has been deleted or is None."""
    try:
        if obj is None:
            return True
        if sip is not None:
            return sip.isdeleted(obj)
    except Exception:
        pass
    return False

def _deserialize_header_any(payload):
    """Inverse of _serialize_header_any -- rebuild an astropy Header."""
    if payload is None:
        return None
    try:
        from astropy.io.fits import Header
    except Exception:
        return payload
    if isinstance(payload, Header):
        return payload
    if not isinstance(payload, dict):
        return payload

    fmt = str(payload.get("format", "")).lower()

    if fmt in ("fits-cards", "dict"):
        src = payload.get("cards") if fmt == "fits-cards" else payload.get("items")
        rows = []
        if fmt == "fits-cards" and isinstance(src, (list, tuple)):
            rows = [(r[0], r[1] if len(r) > 1 else None,
                     r[2] if len(r) > 2 else "") for r in src
                    if isinstance(r, (list, tuple)) and r]
        elif isinstance(src, dict):
            rows = [(k, v, "") for k, v in src.items()]

        hdr = Header()
        for k, v, c in rows:
            try:
                key = str(k).strip().upper()
                if not key or key == "END":
                    continue
                if key in ("COMMENT", "HISTORY"):
                    # one card per row (the writer serialises per card), so
                    # these come back as the lines they were, not dropped
                    if v is None or isinstance(v, str):
                        if key == "HISTORY":
                            hdr.add_history(str(v or ""))
                        else:
                            hdr.add_comment(str(v or ""))
                    continue
                if not (v is None or isinstance(v, (str, bool, int, float))):
                    continue
                hdr[key] = (v, str(c or ""))
            except Exception:
                continue
        if not len(hdr) and fmt == "dict" and isinstance(src, dict) and src:
            # an XISF-style property dict (FITSKeywords etc.) is a header
            # form documents really carry; it has no flat cards to rebuild
            return dict(src)
        return hdr if len(hdr) else None

    if fmt in ("repr", "unknown"):
        txt = payload.get("text")
        if isinstance(txt, str):
            try:
                return Header.fromstring(txt, sep="\n")
            except Exception:
                return None
    return payload

# --- NEW: header + file helpers ---------------------------------------------
def _serialize_header_any(hdr) -> dict:
    """
    Try to serialize a FITS/ASTAP/whatever header into JSON-safe form.
    Prefers .cards (astropy) -> list of [key, value, comment].
    Falls back to plain dict or repr-string.
    """
    try:
        # astropy.io.fits.Header style
        cards = getattr(hdr, "cards", None)
        if cards is not None:
            out = []
            for c in cards:
                # c may be a Card or a tuple-like
                try:
                    k = str(getattr(c, "keyword", c[0]))
                    v = getattr(c, "value", c[1] if len(c) > 1 else "")
                    cm = getattr(c, "comment", c[2] if len(c) > 2 else "")
                except Exception:
                    # ultra defensive
                    k = str(getattr(c, "keyword", ""))
                    v = getattr(c, "value", "")
                    cm = getattr(c, "comment", "")
                out.append([k, _json_sanitize(v), str(cm)])
            return {"format": "fits-cards", "cards": out}
    except Exception:
        pass

    # dict-like fallback
    try:
        if isinstance(hdr, dict):
            return {"format": "dict", "items": {str(k): _json_sanitize(v) for k, v in hdr.items()}}
    except Exception:
        pass

    # last resort
    try:
        return {"format": "repr", "text": repr(hdr)}
    except Exception:
        return {"format": "unknown", "text": str(type(hdr))}


# --- headers and WCS objects inside metadata ---------------------------------
# meta.json is JSON, and _json_sanitize turns anything it does not know into
# repr(). For a fits.Header or an astropy WCS that meant a reloaded project
# handed every tool a STRING under wcs_header / fits_header / wcs. Most tools
# read meta.get("wcs_header") or meta.get("original_header"), so the non-empty
# string won and a solved image looked unsolved (reported 2026-12-04). They
# are tagged on save and rebuilt on load; projects saved before the tags are
# repaired on load (repr(Header) is tostring(sep="\n"), so it parses back).
_HDR_TAG = "__saspro_fits_header__"
_WCS_TAG = "__saspro_wcs__"
# keys that held a fits.Header and came back from older projects as strings
_LEGACY_HEADER_KEYS = ("original_header", "fits_header", "wcs_header",
                       "pre_solve_header", "roi_wcs_header", "header")


def _encode_meta_objects(meta: dict) -> dict:
    """Copy of meta with Header / WCS values as tagged JSON-safe payloads."""
    if not isinstance(meta, dict):
        return meta
    try:
        from astropy.io.fits import Header
    except Exception:
        return dict(meta)
    try:
        from astropy.wcs import WCS
    except Exception:
        WCS = None
    out = {}
    for k, v in meta.items():
        if isinstance(v, Header):
            out[k] = {_HDR_TAG: True, **_serialize_header_any(v)}
        elif WCS is not None and isinstance(v, WCS):
            payload = {_WCS_TAG: True}
            try:
                payload.update(_serialize_header_any(v.to_header(relax=True)))
                if v.pixel_shape is not None:
                    payload["pixel_shape"] = [int(n) for n in v.pixel_shape]
            except Exception:
                pass        # no cards: the loader rebuilds it from the headers
            out[k] = payload
        else:
            out[k] = v
    return out


def _header_from_repr(text: str):
    """A Header from an older project's repr() string, or None."""
    try:
        from astropy.io.fits import Header
        hdr = Header.fromstring(text, sep="\n")
        return hdr if len(hdr) else None
    except Exception:
        return None


def _wcs_from_header(hdr, image_shape=None):
    """A celestial astropy WCS from a header, or None."""
    try:
        import warnings
        from astropy.wcs import WCS
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            w = WCS(hdr, naxis=2)
        if not getattr(w, "has_celestial", False):
            return None
        if w.pixel_shape is None and image_shape is not None and len(image_shape) >= 2:
            w.pixel_shape = (int(image_shape[1]), int(image_shape[0]))
        return w
    except Exception:
        return None


def _decode_meta_objects(meta: dict, image_shape=None) -> dict:
    """Inverse of _encode_meta_objects, in place; also repairs older projects."""
    if not isinstance(meta, dict):
        return meta
    try:
        from astropy.io.fits import Header
    except Exception:
        return meta

    want_wcs = False
    for k, v in list(meta.items()):
        if isinstance(v, dict) and v.get(_HDR_TAG):
            h = _deserialize_header_any(v)
            if isinstance(h, Header):
                meta[k] = h
            else:
                meta.pop(k, None)
        elif isinstance(v, dict) and v.get(_WCS_TAG):
            meta.pop(k, None)
            w = None
            if v.get("cards"):
                w = _wcs_from_header(_deserialize_header_any(v))
                if w is not None and v.get("pixel_shape"):
                    try:
                        w.pixel_shape = tuple(int(n) for n in v["pixel_shape"])
                    except Exception:
                        pass
            if w is not None:
                meta[k] = w
            elif k == "wcs":
                want_wcs = True

    # Saved before the tags: these keys only ever held a Header, so a string
    # is a repr() to parse back. One that will not parse is dropped, because
    # left in place it still wins every `wcs_header or original_header`.
    for k in _LEGACY_HEADER_KEYS:
        v = meta.get(k)
        if isinstance(v, str):
            h = _header_from_repr(v)
            if h is not None:
                meta[k] = h
            else:
                meta.pop(k, None)
    if isinstance(meta.get("wcs"), str):
        meta.pop("wcs", None)
        want_wcs = True

    if want_wcs and "wcs" not in meta:
        for k in ("wcs_header", "original_header", "fits_header"):
            h = meta.get(k)
            if isinstance(h, Header) and "CTYPE1" in h:
                w = _wcs_from_header(h, image_shape)
                if w is not None:
                    meta["wcs"] = w
                    break
    return meta


def _np_load_from_bytes(data: bytes) -> np.ndarray:
    """
    Reads both npz-with-{'img'} and raw npy.
    Detect format by magic header.
    """
    # ZIP magic for .npz
    if data[:4] == b'PK\x03\x04':
        bio = io.BytesIO(data)
        with np.load(bio, allow_pickle=False) as z:
            return z["img"].astype(np.float32, copy=False)
    # .npy magic: \x93NUMPY
    bio = io.BytesIO(data)
    arr = np.load(bio, allow_pickle=False)
    return arr.astype(np.float32, copy=False)


def _now_iso() -> str:
    try:
        import datetime as _dt
        return _dt.datetime.utcnow().replace(microsecond=0).isoformat() + "Z"
    except Exception:
        return ""

def _json_sanitize(obj):
    """
    Make arbitrary metadata JSON-serializable.
    - numpy scalars/arrays -> lists or float/int
    - objects we can't encode -> string repr
    """
    import numpy as _np
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(x) for x in obj]
    if isinstance(obj, _np.ndarray):
        # avoid massive JSON; store shape/dtype only
        return {"__nd__": True, "shape": list(obj.shape), "dtype": str(obj.dtype)}
    # numpy scalar
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    # astropy header or others -> repr
    try:
        return repr(obj)
    except Exception:
        return str(type(obj))

# ---------- main IO ----------
#saspro/project_io.py
import zipfile


class ProjectWriter:
    VERSION = 1

    @staticmethod
    def collect_layout(docs: list, *, shortcuts=None, mdi=None, shelf=None) -> dict:
        """Window positions and shortcuts as plain values, plus the id each
        document gets in the file. It reads widgets, so it belongs on the GUI
        thread; write() can then run anywhere. (SASPRO_PROJECT_LAYOUT_ON_GUI_V1)"""
        id_map = {doc: uuid.uuid4().hex for doc in list(docs or [])}
        # --- UI / subwindow geometry ---
        ui = {"views": [], "active_doc_id": None}
        minimized_set = set()
        saved_state = {}
        if shelf is not None:
            try:
                # The shelf keys both of its maps by the subwindow's
                # _shelf_token -- there is no _item2sub. Reading that name
                # gave an empty set, so a shelved view was saved as an
                # ordinary one, at whatever geometry it had while hidden.
                tok2sub = getattr(shelf, "_tok2sub", {}) or {}
                by_tok = getattr(shelf, "_saved_state", {}) or {}
                for tok, sub in tok2sub.items():
                    if sub is None:
                        continue
                    minimized_set.add(sub)
                    st = by_tok.get(tok)
                    if st:
                        saved_state[sub] = st
            except Exception:
                pass

        if mdi is not None:
            try:
                active_sw = mdi.activeSubWindow()
            except Exception:
                active_sw = None

            # Views are stored in canvas coordinates. A subwindow's own
            # geometry is relative to the viewport, which moves as the
            # workspace is panned, so a project saved while panned would
            # otherwise come back shifted by the pan.
            try:
                canvas_off = QPoint(mdi.canvas.offset())
            except Exception:
                canvas_off = QPoint(0, 0)

            for sw in getattr(mdi, "subWindowList", lambda: [])():
                try:
                    view = sw.widget()
                    # base_document is the real ImageDocument; view.document
                    # is a _DocProxy that resolves to the ROI doc while a
                    # preview tab is active. Matching on the proxy never hit
                    # id_map, so every view was skipped here.
                    doc = getattr(view, "base_document", None)
                    if doc is None:
                        doc = getattr(view, "document", None)
                    doc = getattr(doc, "_base_doc", doc)
                    if doc not in id_map:
                        continue

                    is_min = sw in minimized_set
                    # choose the rectangle we want to persist
                    rect = None
                    was_max = False
                    if is_min:
                        st = saved_state.get(sw, {})
                        if isinstance(st.get("geom"), QRect):
                            rect = QRect(st["geom"])
                        was_max = bool(st.get("max", False))
                    if rect is None:
                        # normal/maximized windows
                        was_max = was_max or bool(sw.isMaximized())
                        rect = sw.normalGeometry() if was_max else sw.geometry()
                        if not rect.isValid() or rect.isEmpty():
                            # Qt stores no normal geometry for a window it
                            # maximized itself when the maximized slot moved
                            # across on activation.
                            rect = sw.geometry()
                        rect = rect.translated(canvas_off)   # -> canvas

                    ui["views"].append({
                        "doc_id": id_map[doc],
                        "x": rect.x(), "y": rect.y(),
                        "w": rect.width(), "h": rect.height(),
                        "minimized": bool(is_min),
                        "was_max": bool(was_max),
                    })
                    if sw is active_sw and not is_min:
                        ui["active_doc_id"] = id_map[doc]
                except Exception:
                    pass

        # --- Shortcuts dump ---
        sc_dump = []
        if shortcuts is not None:
            # Same rule as ShortcutManager.save_shortcuts: keep shortcuts that are
            # not shown yet, store the intended position (_desired_pos, not a
            # clamped pos()), and take out the canvas's home-corner growth.
            try:
                shift = shortcuts._home_offset()
            except Exception:
                shift = QPoint(0, 0)
            for sid, w in list(getattr(shortcuts, "widgets", {}).items()):
                try:
                    d = getattr(w, "_desired_pos", None) or w.pos()
                    p = QPoint(max(0, int(d.x()) - shift.x()), max(0, int(d.y()) - shift.y()))
                    try:
                        preset = w._load_preset()
                    except Exception:
                        preset = None
                    sc_dump.append({
                        "id": sid,
                        "command_id": w.command_id,
                        "label": w.text(),
                        "x": p.x(), "y": p.y(),
                        "preset": preset or None,
                    })
                except Exception:
                    continue
        return {"id_map": id_map, "ui": ui, "shortcuts": sc_dump}

    @staticmethod
    def write(path: str, *, docs: list, shortcuts=None, mdi=None, compress: bool = True, shelf=None,
              progress_cb=None, log_cb=None, layout: dict | None = None,
              allow_missing_history: bool = False):
        """
        Write a .sas project.

        The file is written next to *path* under another name and takes its
        place only when it is complete, so a save that fails leaves the earlier
        project as it was. (SASPRO_PROJECT_ATOMIC_SAVE_V1)

        layout: from collect_layout(), needed when this runs on a worker thread
          (without it, shortcuts, mdi and shelf are read here).
        allow_missing_history: see ProjectHistoryError.
        compress=False → much faster saves (bigger file).
        Embeds:
          • current image
          • undo/redo stacks
          • original header (if available) → views/<doc_id>/original_header.json
          • source file copy (if available) → views/<doc_id>/source/<basename>
            and records a pointer in meta so ProjectReader can extract + repoint.
        progress_cb(done, total, view, step): before each image is written
          (images = current images + undo/redo states; step like "undo 3/12").
        log_cb(line): one English line per view and a summary, for the
          process console. Both may be called from a worker thread.
        """
        docs = list(docs or [])
        if layout is None:
            layout = ProjectWriter.collect_layout(docs, shortcuts=shortcuts, mdi=mdi, shelf=shelf)

        if not allow_missing_history:
            _check_history(docs)

        # A link stays a link: the file it points to is the one replaced.
        target = os.path.abspath(os.path.realpath(path) if os.path.islink(path) else path)
        tmp = os.path.join(os.path.dirname(target), f"SASpro-saving-{uuid.uuid4().hex[:8]}.tmp")
        try:
            with open(tmp, "xb") as f:
                total, t0 = ProjectWriter._write_archive(
                    f, docs, layout, compress=compress, progress_cb=progress_cb,
                    log_cb=log_cb, allow_missing_history=allow_missing_history)
                _sync_to_disk(f)
        except BaseException:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise
        _put_in_place(tmp, target)

        if log_cb is not None:
            try:
                n_docs, size = len(docs), os.path.getsize(target)
                log_cb(f"Saved {n_docs} view{'s' if n_docs != 1 else ''}, {total} "
                       f"image{'s' if total != 1 else ''}, {size / 2**20:,.1f} MB in "
                       f"{time.monotonic() - t0:.1f} s -> {path}")
            except Exception:
                pass

    @staticmethod
    def _write_archive(fileobj, docs: list, layout: dict, *, compress: bool, progress_cb, log_cb,
                       allow_missing_history: bool) -> tuple[int, float]:
        """The project as a zip into *fileobj*. Returns (images written, start time)."""
        id_map, ui, sc_dump = layout["id_map"], layout["ui"], layout["shortcuts"]

        # --- Manifest + zip mode ---
        manifest = {
            "version": ProjectWriter.VERSION,
            "created": _now_iso(),
            "doc_count": len(docs),
        }
        zip_mode = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED

        with zipfile.ZipFile(fileobj, "w", compression=zip_mode, allowZip64=True) as z:
            z.writestr("manifest.json", json.dumps(manifest, indent=2))
            z.writestr("ui.json", json.dumps(ui, indent=2))
            z.writestr("shortcuts.json", json.dumps(sc_dump, indent=2))

            # per-document payloads
            cur_ext = "npz" if compress else "npy"
            hist_ext = cur_ext

            n_docs = len(docs)

            def _n_images(d):
                n = 1 if getattr(d, "image", None) is not None else 0
                return n + len(getattr(d, "_undo", []) or []) + len(getattr(d, "_redo", []) or [])

            total = sum(_n_images(d) for d in docs)
            done = 0
            t0 = time.monotonic()

            for i, doc in enumerate(docs, start=1):
                doc_id = id_map[doc]
                base = f"views/{doc_id}"

                # ---- gather + sanitize metadata (we'll augment it before writing) ----
                meta = dict(getattr(doc, "metadata", {}) or {})
                meta.setdefault("display_name", doc.display_name())
                view_name = str(meta.get("display_name") or "Untitled")

                def _tick(step, _v=view_name):
                    nonlocal done
                    done += 1
                    if progress_cb is not None:
                        try:
                            progress_cb(done, total, _v, step)
                        except Exception:
                            pass

                if log_cb is not None:
                    n_hist = _n_images(doc) - (1 if getattr(doc, "image", None) is not None else 0)
                    try:
                        log_cb(f"{i}/{n_docs}  {view_name}"
                               + (f"  (+{n_hist} undo/redo state{'s' if n_hist != 1 else ''})"
                                  if n_hist else ""))
                    except Exception:
                        pass

                # pull possible header + file path BEFORE we sanitize. The
                # metadata's original_header first: it is the CURRENT header
                # (what save_document writes); it goes to its own file, so it
                # is taken out of meta.json either way.
                try:
                    hdr_obj = meta.pop("original_header", None)
                except Exception:
                    hdr_obj = None
                if hdr_obj is None:
                    hdr_obj = getattr(doc, "original_header", None)

                src_path = (
                    getattr(doc, "file_path", None)
                    or meta.get("file_path")
                    or meta.get("source_path")
                )

                # --- embed header (if available) ------------------------------------
                if hdr_obj is not None:
                    try:
                        hdr_payload = _serialize_header_any(hdr_obj)
                        z.writestr(f"{base}/original_header.json", json.dumps(hdr_payload, indent=2))
                        meta["_embedded_header"] = "original_header.json"
                    except Exception:
                        pass  # non-fatal

                # --- embed source file copy (if present on disk) --------------------
                if isinstance(src_path, str) and os.path.isfile(src_path):
                    try:
                        arc = f"{base}/source/{os.path.basename(src_path)}"
                        z.write(src_path, arcname=arc)
                        meta["_embedded_source"] = arc
                        meta["_original_source_path"] = src_path  # for reference only
                    except Exception as e:
                        if isinstance(e, OSError) and e.errno in _DISK_FULL:
                            raise
                        # the image itself is in the project either way
                        print(f"[Project] {view_name}: copy of the source file left out: {e}")

                # only now create the JSON-safe version and write meta.json;
                # headers and the WCS object as tagged payloads, not repr()
                safe_meta = _json_sanitize(_encode_meta_objects(meta))
                z.writestr(f"{base}/meta.json", json.dumps(safe_meta, indent=2))
                
                # --- table payload (rows/headers for TableDocument) -----------------
                is_table_doc = (
                    str(meta.get("doc_type", "")).lower() == "table"
                    or (getattr(doc, "rows", None) is not None
                        and getattr(doc, "headers", None) is not None)
                )
                if is_table_doc:
                    try:
                        table_payload = {
                            "headers": list(getattr(doc, "headers", []) or []),
                            "rows": [list(r) for r in (getattr(doc, "rows", []) or [])],
                            "column_kinds": list(meta.get("column_kinds", []) or []),
                        }
                        z.writestr(
                            f"{base}/table.pkl",
                            pickle.dumps(table_payload, protocol=pickle.HIGHEST_PROTOCOL),
                        )
                    except Exception as e:
                        raise RuntimeError(f"{view_name}: the table could not be saved: {e}") from e

                # --- current image ---------------------------------------------------
                if getattr(doc, "image", None) is not None:
                    _tick("image")
                    _np_write_array_to_zip(
                        z, f"{base}/current.{cur_ext}", doc.image, compress=compress
                    )

                # --- history stacks --------------------------------------------------
                # _undo/_redo store (swap_id, meta, name). Load each swap state
                # without putting it back into the 5GB RAM cache, write it, drop it.
                sm = get_swap_manager()
                undo_list, redo_list = (
                    _write_history_entries(
                        z, sm, getattr(doc, f"_{which}", []) or [],
                        base, which, hist_ext, compress, tick=_tick,
                        view=view_name, allow_missing=allow_missing_history, log=log_cb or print,
                    ) for which in ("undo", "redo"))

                z.writestr(
                    f"{base}/history/stack.json",
                    json.dumps({"undo": undo_list, "redo": redo_list}, indent=2),
                )

                if _should_gc_after_doc(i, n_docs):
                    gc.collect()
        return total, t0





class ProjectReader:
    def __init__(self, main_window):
        self.mw = main_window
        # Prefer the new name, fall back to the old one if present
        self.dm = getattr(main_window, "doc_manager", None) or getattr(main_window, "dm", None)
        self.sc = getattr(main_window, "shortcuts", None)

    def read(self, path: str, *, progress_cb=None, log_cb=None, pump=None):
        """Open a .sas project.

        progress_cb(done, total, view, step): before each image is read
          (images = current images + undo/redo states; step like "undo 3/12").
        log_cb(line): one English line per view and a summary, for the
          process console.
        pump(): called while each image decompresses on a helper thread, so
          the GUI keeps painting. Without it everything runs on the calling
          thread, as before. The documents are always created on the calling
          thread.
        """
        if self.dm is None:
            raise RuntimeError("No DocManager available")

        if not zipfile.is_zipfile(path):
            LegacyProjectReader(self.mw).read(path)
            return

        t0 = time.monotonic()
        with zipfile.ZipFile(path, "r") as z:
            # Ensure we have a ShortcutManager and restore shortcuts ONCE
            if not getattr(self.mw, "shortcuts", None):
                from setiastro.saspro.doc_manager import ShortcutManager
                self.mw.shortcuts = ShortcutManager(self.mw.mdi, self.mw)
            self.sc = self.mw.shortcuts

            try:
                self._restore_shortcuts(z)     # ← do this ONCE, before docs
            except Exception:
                pass

            # The views and their history first: the image count is the
            # progress total. stack.json is small.
            names = z.namelist()
            name_set = set(names)
            bases = [os.path.dirname(n) for n in names
                     if n.startswith("views/") and n.endswith("/meta.json")]
            stacks = {}
            total = 0
            for b in bases:
                try:
                    st = json.loads(z.read(f"{b}/history/stack.json").decode("utf-8"))
                    if not isinstance(st, dict):
                        raise ValueError("stack.json is not an object")
                except Exception:
                    st = {"undo": [], "redo": []}
                stacks[b] = st
                if f"{b}/current.npz" in name_set or f"{b}/current.npy" in name_set:
                    total += 1
                total += sum(1 for e in list(st.get("undo") or []) + list(st.get("redo") or [])
                             if isinstance(e, dict) and e.get("file"))
            done = 0

            def _tick(view, step):
                nonlocal done
                done += 1
                if progress_cb is not None:
                    try:
                        progress_cb(done, total, view, step)
                    except Exception:
                        pass

            def _load(arc):
                return _call_pumped(pump, lambda: _np_load_from_bytes(z.read(arc)))

            doc_id_map = {}
            # now iterate docs only
            for vi, base in enumerate(bases, start=1):
                doc_id = base.split("/")[1]

                # meta
                try:
                    meta = json.loads(z.read(f"{base}/meta.json").decode("utf-8"))
                except Exception:
                    meta = {}

                disp = meta.get("display_name") or "Untitled"
                stack = stacks.get(base) or {"undo": [], "redo": []}
                if log_cb is not None:
                    n_hist = sum(1 for e in list(stack.get("undo") or []) + list(stack.get("redo") or [])
                                 if isinstance(e, dict) and e.get("file"))
                    try:
                        log_cb(f"{vi}/{len(bases)}  {disp}"
                               + (f"  (+{n_hist} undo/redo state{'s' if n_hist != 1 else ''})"
                                  if n_hist else ""))
                    except Exception:
                        pass

                # current (try npz then npy)
                img = None
                for ext in ("npz", "npy"):
                    arc = f"{base}/current.{ext}"
                    if arc not in name_set:
                        continue
                    _tick(disp, "image")
                    try:
                        img = _load(arc)
                    except Exception:
                        img = None
                    break

                # --- headers + WCS, rebuilt BEFORE the document exists ----------
                # so open_array's header snapshot comes from the real header and
                # no tool ever sees the JSON stand-ins
                hdr_obj = None
                try:
                    # Prefer explicit file; if not flagged, still try the default path
                    hdr_path = meta.get("_embedded_header", "original_header.json")
                    if f"{base}/{hdr_path}".replace("//", "/") in z.namelist():
                        hdr_json = json.loads(z.read(f"{base}/{hdr_path}").decode("utf-8"))
                        hdr_obj = _deserialize_header_any(hdr_json)
                except Exception:
                    hdr_obj = None
                try:
                    if hdr_obj is not None:
                        meta["original_header"] = hdr_obj
                    _decode_meta_objects(meta, getattr(img, "shape", None))
                    if any(isinstance(meta.get(k), dict) or hasattr(meta.get(k), "cards")
                           for k in ("original_header", "fits_header")):
                        # a cache of the header as it was when first taken (before
                        # a plate solve, say); rebuilt from the real one instead
                        meta.pop("__header_snapshot__", None)
                except Exception:
                    pass

                is_table_doc = str(meta.get("doc_type", "")).lower() == "table"
                if is_table_doc:
                    headers, rows = [], []
                    try:
                        payload = pickle.loads(z.read(f"{base}/table.pkl"))
                        headers = list(payload.get("headers", []) or [])
                        rows = [list(r) for r in (payload.get("rows", []) or [])]
                        ck = payload.get("column_kinds")
                        if ck and not meta.get("column_kinds"):
                            meta["column_kinds"] = list(ck)
                    except Exception:
                        headers, rows = [], []
                    doc = self.dm.create_table_document(
                        headers=headers,
                        rows=rows,
                        metadata=meta,
                        title=disp,
                    )
                else:
                    doc = self.dm.create_document(img, metadata=meta, name=disp)
                doc.saved_to_file = True   # the project file holds it
                doc_id_map[doc_id] = doc

                # --- embedded header on the document too (it is in metadata
                # already); the attribute is for older readers of doc.original_header
                if hdr_obj is not None:
                    try:
                        setattr(doc, "original_header", hdr_obj)
                    except Exception:
                        pass

                # --- extract embedded source + repoint file_path -------------------
                try:
                    # 1) From meta pointer
                    arc = meta.get("_embedded_source")
                    # 2) If not in meta (older saves), try to find any file under views/<id>/source/
                    if not arc:
                        prefix = f"{base}/source/"
                        for n in z.namelist():
                            if n.startswith(prefix) and not n.endswith("/"):
                                arc = n
                                break
                    if arc and arc in name_set:
                        cache_root = self._ensure_project_cache(os.path.abspath(path))
                        extract_path = _call_pumped(
                            pump, lambda: z.extract(arc, path=cache_root))
                        setattr(doc, "file_path", extract_path)
                        try:
                            doc.metadata["file_path"] = extract_path
                            doc.metadata["_extracted_from_project"] = True
                        except Exception:
                            pass
                    else:
                        # If meta points to a non-existent external file, clear it so we don't
                        # spam error dialogs elsewhere.
                        fp = meta.get("file_path")
                        if isinstance(fp, str) and not os.path.exists(fp):
                            setattr(doc, "file_path", None)
                            try:
                                doc.metadata["_missing_original_source"] = True
                            except Exception:
                                pass
                except Exception:
                    pass

                # --- history (stack read in the pre-scan above) --------------------
                try:
                    sm = get_swap_manager()
                except Exception:
                    sm = None

                doc._undo = []
                doc._redo = []
                undo_entries = [e for e in (stack.get("undo") or [])
                                if isinstance(e, dict) and e.get("file")]
                redo_entries = [e for e in (stack.get("redo") or [])
                                if isinstance(e, dict) and e.get("file")]

                def _load_state(arc):
                    # The archive reads faster than the swap folder writes, and
                    # what waits for the disk is held in RAM: let it catch up.
                    # (asked first: the wait itself costs some 40 ms, also when there is nothing to wait for)
                    if sm is not None and sm.writes_behind():
                        _call_pumped(pump, sm.wait_for_writes)
                    return _load(arc)

                # Recreate undo stack
                for k, entry in enumerate(undo_entries, start=1):
                    fname = entry.get("file")
                    _tick(disp, f"undo {k}/{len(undo_entries)}")
                    arr = None              # (the one before: not held while waiting)
                    try:
                        arr = _load_state(f"{base}/{fname}")
                    except Exception as e:
                        print(f"[Project] {disp}: {fname} could not be read: {e}")
                        continue

                    if sm is None:
                        # fallback: cannot rebuild swap; skip (or store array somewhere if you prefer)
                        continue

                    try:
                        sid = sm.save_state(arr, latest=False)
                        if sid:
                            doc._undo.append((sid, _decode_meta_objects(entry.get("meta") or {}),
                                              entry.get("name") or "Edit"))
                    except Exception:
                        continue

                # Recreate redo stack
                for k, entry in enumerate(redo_entries, start=1):
                    fname = entry.get("file")
                    _tick(disp, f"redo {k}/{len(redo_entries)}")
                    arr = None
                    try:
                        arr = _load_state(f"{base}/{fname}")
                    except Exception as e:
                        print(f"[Project] {disp}: {fname} could not be read: {e}")
                        continue

                    if sm is None:
                        continue

                    try:
                        sid = sm.save_state(arr, latest=False)
                        if sid:
                            # you currently don't pin redo states (fine). If you want, you can pin here too.
                            # sm.pin_state(sid)
                            doc._redo.append((sid, _decode_meta_objects(entry.get("meta") or {}),
                                              entry.get("name") or "Edit"))
                    except Exception:
                        continue

                # Pin policy: keep last N undo swap states pinned, unpin older
                try:
                    if hasattr(doc, "_pin_last_undos"):
                        doc._pin_last_undos(keep=5)
                except Exception:
                    pass

            if log_cb is not None:
                try:
                    n = len(doc_id_map)
                    log_cb(f"Loaded {n} view{'s' if n != 1 else ''}, {total} "
                           f"image{'s' if total != 1 else ''} in {time.monotonic() - t0:.1f} s "
                           f"<- {path}")
                except Exception:
                    pass

            # restore UI geometry/minimized
            try:
                ui = json.loads(z.read("ui.json").decode("utf-8"))
            except Exception:
                ui = None

            def _do_restore():
                # bail out if the main window got closed/destroyed in the meantime
                if _is_dead(self.mw) or _is_dead(getattr(self.mw, "mdi", None)):
                    return
                if ui is not None:
                    try:
                        self._restore_ui(ui, doc_id_map)
                    except Exception:
                        # fallback: at least open all docs
                        for doc in doc_id_map.values():
                            try:
                                self.mw._spawn_subwindow_for(doc)
                            except Exception:
                                pass
                else:
                    # no ui.json — still open all docs
                    for doc in doc_id_map.values():
                        try:
                            self.mw._spawn_subwindow_for(doc)
                        except Exception:
                            pass
                # shortcuts canvas finalization (also guarded)
                self._post_restore_shortcuts()

            # Defer to avoid racing with dock/MDI state changes during project open/close
            QTimer.singleShot(0, _do_restore)
        #print("UNDO LEN:", len(doc._undo), "REDO LEN:", len(doc._redo), "TOP:", doc._undo[-1] if doc._undo else None)    

    # --- NEW: cache folder for extracted sources ------------------------------
    def _ensure_project_cache(self, project_path: str) -> str:
        """
        Returns a stable cache directory next to the project for extracted assets.
        e.g. <project_dir>/.sas_cache/<project_filename>/
        """
        proj_dir = os.path.dirname(project_path)
        proj_name = os.path.splitext(os.path.basename(project_path))[0]
        cache = os.path.join(proj_dir, ".sas_cache", proj_name)
        try:
            os.makedirs(cache, exist_ok=True)
        except Exception:
            pass
        return cache

    def _post_restore_shortcuts(self):
        """Ensure the shortcuts canvas is interactive and on top after restore."""
        sc = getattr(self, "sc", None)
        if not sc:
            return


    # ---------- helpers ----------
    def _restore_shortcuts(self, z: zipfile.ZipFile):
        if not self.sc:
            return
        data = []
        try:
            data = json.loads(z.read("shortcuts.json").decode("utf-8"))
        except Exception:
            return

        # Clear existing canvas
        try:
            self.sc.clear()
        except Exception:
            pass

        # Recreate
        for entry in data:
            cid = entry.get("command_id")
            sid = entry.get("id") or uuid.uuid4().hex
            label = entry.get("label") or cid
            x = int(entry.get("x", 10)); y = int(entry.get("y", 10))
            # exact: the project's own layout. Nudged here, the chip kept the
            # nudged spot as its remembered placement and the move below did
            # not survive the next resize or save.
            w = self.sc.add_shortcut(
                    cid,
                    QPoint(x, y),
                    label=label,
                    shortcut_id=sid,
                    exact=True,
                )
            # move exact
            try:
                w = self.sc.widgets.get(sid)
                if w:
                    w.move(x, y)
            except Exception:
                pass
            # preset
            preset = entry.get("preset")
            if preset is not None:
                try:
                    w = self.sc.widgets.get(sid)
                    if w:
                        w._save_preset(preset)
                except Exception:
                    pass
        # persist
        try:
            self.sc.save_shortcuts()
        except Exception:
            pass

    def _restore_ui(self, ui: dict, id_map: dict):
        # Validate window & MDI — avoid calling into deleted C++ objects
        if _is_dead(self.mw) or _is_dead(getattr(self.mw, "mdi", None)):
            return

        views = ui.get("views", [])
        active_id = ui.get("active_doc_id")
        active_sw = None
        shelf = getattr(self.mw, "window_shelf", None)

        for v in views:
            if _is_dead(self.mw):  # recheck per-iteration
                return
            doc = id_map.get(v.get("doc_id"))
            if not doc:
                continue

            try:
                sw = self.mw._spawn_subwindow_for(doc)
            except Exception:
                continue

            # geometry from the project
            is_min = bool(v.get("minimized", False))
            rect = None
            try:
                w = int(v.get("w", 0))
                h = int(v.get("h", 0))
                if w > 0 and h > 0:
                    rect = QRect(int(v.get("x", 0)), int(v.get("y", 0)), w, h)
            except Exception:
                rect = None

            if rect is not None:
                self._place_subwindow(sw, rect, bool(v.get("was_max", False)))
            if is_min:
                self._shelve_subwindow(sw, shelf)

            if v.get("doc_id") == active_id and not is_min:
                active_sw = sw

        # Grow the workspace around anything restored past its edge, then
        # re-fit the zooms, which were computed for the default geometry
        # the views were spawned at rather than the one they now have.
        try:
            canvas = getattr(getattr(self.mw, "mdi", None), "canvas", None)
            if canvas is not None:
                canvas.refresh()
        except Exception:
            pass
        try:
            self.mw._auto_fit_all_subwindows()
        except Exception:
            pass

        if active_sw and not _is_dead(self.mw):
            try:
                self.mw.mdi.setActiveSubWindow(active_sw)
            except Exception:
                pass

    def _place_subwindow(self, sw, rect: QRect, was_max: bool):
        """Put a restored view back at the size and place it was saved.

        Saved coordinates are canvas coordinates, so they come back
        through the current pan offset; opening a project normally starts
        from an unpanned canvas, where the two are the same.
        """
        from PyQt6.QtCore import Qt
        try:
            off = QPoint(self.mw.mdi.canvas.offset())
        except Exception:
            off = QPoint(0, 0)
        target = QRect(rect.x() - off.x(), rect.y() - off.y(),
                       max(120, rect.width()), max(80, rect.height()))
        try:
            sw.setWindowState(Qt.WindowState.WindowNoState)
            sw.showNormal()
            sw.setGeometry(target)
            if was_max:
                # Set the geometry first: Qt keeps it as the restore-down
                # rectangle, so un-maximizing lands back where it was.
                sw.showMaximized()
        except Exception:
            pass

    def _shelve_subwindow(self, sw, shelf):
        """Send a restored view straight to the Minimized Views shelf.

        Same three steps MinimizeInterceptor takes for a live minimize --
        capture the geometry, hide, then list it -- so the shelf entry
        restores to the geometry the project saved rather than to
        wherever the view was spawned.
        """
        if shelf is None:
            return
        try:
            shelf.pre_capture_state(sw)
            sw.hide()
            shelf.add_entry(sw)
        except Exception:
            pass


class LegacyProjectReader:
    """
    Reads SASv2 pickle projects and coerces them into SASpro documents.
    This class is completely separate so SASpro loading behavior is unchanged.
    """
    def __init__(self, main_window):
        self.mw = main_window
        self.dm = getattr(main_window, "doc_manager", None) or getattr(main_window, "dm", None)
        self.sc = getattr(main_window, "shortcuts", None)

    def read(self, path: str):
        import pickle
        import numpy as np

        if self.dm is None:
            raise RuntimeError("No DocManager available")

        with open(path, "rb") as f:
            try:
                data = pickle.load(f)
            except Exception as e:
                raise RuntimeError(f"Not a SASpro project and failed to parse legacy SASv2 pickle: {e}")

        images: dict       = data.get("images") or {}
        meta_by_slot: dict = data.get("metadata") or {}
        slot_names: dict   = data.get("slot_names") or {}
        undo_by_slot: dict = data.get("undo_stacks") or {}
        redo_by_slot: dict = data.get("redo_stacks") or {}
        masks: dict        = data.get("masks") or {}
        current_slot       = data.get("current_slot", None)

        # Legacy projects had no shortcuts; ensure manager exists but don't restore anything
        if not getattr(self.mw, "shortcuts", None):
            try:
                from setiastro.saspro.doc_manager import ShortcutManager
                self.mw.shortcuts = ShortcutManager(self.mw.mdi, self.mw)
            except Exception:
                pass
        self.sc = getattr(self.mw, "shortcuts", None)

        _log = getattr(self.mw, "update_status", None)

        doc_for_slot = {}
        active_sw = None
        first_sw = None

        for slot, arr in sorted(images.items(), key=lambda kv: kv[0]):
            # Convert to array
            try:
                img = np.asarray(arr)
            except Exception:
                if _log: _log(f"Skipping slot {slot}: unreadable image payload.")
                continue

            # Skip empty/tiny (≤ 10×10)
            if self._is_tiny_or_empty(img):
                if _log: _log(f"Skipping slot {slot}: empty/tiny image (≤ 10×10).")
                continue

            # Normalize dtype
            if img.dtype != np.float32:
                img = img.astype(np.float32, copy=False)

            disp = slot_names.get(slot) or f"Slot {slot}"
            meta = dict(meta_by_slot.get(slot, {}) or {})
            meta.setdefault("source", "SASv2")
            if slot in masks and masks[slot] is not None:
                meta["legacy_mask_present"] = True

            doc = self.dm.create_document(img, metadata=meta, name=disp)
            doc.saved_to_file = True   # the project file holds it

            # Attach legacy mask (in-memory only)
            try:
                if slot in masks and masks[slot] is not None:
                    setattr(doc, "_legacy_mask", np.asarray(masks[slot]))
            except Exception:
                pass

            # Undo/Redo
            doc._undo = self._coerce_legacy_stack(undo_by_slot.get(slot) or [])
            doc._redo = self._coerce_legacy_stack(redo_by_slot.get(slot) or [])
            try:
                doc._pin_last_undos(keep=5)
            except Exception:
                pass

            doc_for_slot[slot] = doc

            if _is_dead(self.mw) or _is_dead(getattr(self.mw, "mdi", None)):
                return

            # Open subwindow
            try:
                sw = self.mw._spawn_subwindow_for(doc)
                if first_sw is None:
                    first_sw = sw
                if current_slot is not None and slot == current_slot:
                    active_sw = sw
            except Exception:
                pass

        if not doc_for_slot:
            if _log: _log("No non-empty slots found in legacy project.")
            return

        try:
            self.mw.mdi.setActiveSubWindow(active_sw or first_sw)
        except Exception:
            pass

    @staticmethod
    def _is_tiny_or_empty(img) -> bool:
        import numpy as _np
        if img is None:
            return True
        if not isinstance(img, _np.ndarray):
            return True
        if img.ndim < 2:
            return True
        h, w = img.shape[:2]
        return (h <= 10 or w <= 10)

    def _coerce_legacy_stack(self, stack_list):
        import numpy as np
        out = []
        for entry in stack_list:
            try:
                if isinstance(entry, tuple):
                    arr = entry[0]
                    meta = entry[1] if len(entry) >= 2 and isinstance(entry[1], dict) else {}
                    name = entry[2] if len(entry) >= 3 and isinstance(entry[2], str) else "Edit"
                else:
                    arr = entry
                    meta, name = {}, "Edit"
                arr = np.asarray(arr).astype(np.float32, copy=False)
                # Undo entries hold swap ids, as ProjectReader builds them; an
                # array here made the first undo raise.
                sid = get_swap_manager().save_state(arr, latest=False)
                if sid:
                    out.append((sid, meta, name))
            except Exception:
                continue
        return out            