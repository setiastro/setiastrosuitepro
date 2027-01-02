# setiastro/saspro/calibration_io.py
"""
Lean I/O + master-frame cache for the calibration hot loops.

Why this module exists
----------------------
`calibrate_lights` (GPU path) and `_calibrate_lights_cpu` currently route every
frame through the general-purpose `legacy.image_manager.load_image` /
`save_image`. Those are correct but heavy: format sniffing, WCS/SIP handling,
range normalization, mono/color heuristics — all paid once *per frame*, on top
of the actual pixels. On a 100-frame set that overhead is multiplied 100×, and
it is the same on the GPU and CPU paths, which is exactly why toggling hardware
acceleration barely moved the wall-clock.

Everything here is a thin, eager, FITS-first path modelled on primitives that
already live in stacking_suite.py and are already trusted in the register /
integrate code:
  * reads  ~ `_fits_read_any_hdu_noscale` (line 3723) / `load_image_fast_norm` (797)
  * writes ~ the bare `fits.PrimaryHDU(...).writeto(...)` used at 19900 / 22205 / 22270

Three wins, each independently benchmarkable:
  1. read_light_fast()  — eager float32 FITS read, no WCS, no rescale round-trip.
  2. write_calibrated_fast() — direct float32 writeto with the scaling keywords
     scrubbed so a 16-bit source header can't corrupt a 32-bit-float output.
  3. MasterCache — decode each master dark/flat ONCE, not once per light. This
     removes the 100× redundant master decode in the CPU path (17950 / 18001).

Non-FITS inputs (XISF/TIFF/RAW) still delegate to the app's generic loader —
this module deliberately does not re-implement those; it only fast-paths FITS,
which is the overwhelming majority of light frames.

Nothing here imports Qt, torch, or stacking_suite, so it is safe to import from
anywhere and cheap to unit-test in isolation.
"""
from __future__ import annotations

import os
import time
import threading
from contextlib import contextmanager
from typing import Callable, Optional, Tuple

import numpy as np
from astropy.io import fits


_FITS_EXTS = (".fits", ".fit", ".fts", ".fits.gz", ".fit.gz", ".fts.gz", ".fz")

# Keywords that describe an integer encoding. If they survive onto a float32
# PrimaryHDU, astropy may re-apply them on write and silently rescale the data.
# We strip them; astropy recomputes SIMPLE/BITPIX/NAXIS* from the array itself.
_SCALING_KEYS = ("BSCALE", "BZERO", "BLANK", "BITPIX")


# ─────────────────────────────────────────────────────────────────────────────
# small helpers
# ─────────────────────────────────────────────────────────────────────────────
def is_fits_path(path: str) -> bool:
    lp = path.lower()
    return any(lp.endswith(ext) for ext in _FITS_EXTS)


def _to_native_endian(a: np.ndarray) -> np.ndarray:
    """Return an array in the machine's native byte order without a needless copy."""
    if a.dtype.byteorder not in ("=", "|"):
        return a.astype(a.dtype.newbyteorder("="), copy=False)
    return a


def _apply_blank_bscale_bzero(raw: np.ndarray, hdr: fits.Header) -> np.ndarray:
    """
    Mirror of the manual scaling used by _fits_read_any_hdu_noscale: apply
    BLANK -> NaN (integer data only), then BZERO + BSCALE*x, as float32.
    Reading with do_not_scale_image_data=True hands us the raw stored ints, so
    we do the affine transform once, ourselves, and land straight in float32.
    """
    bscale = hdr.get("BSCALE", 1)
    bzero = hdr.get("BZERO", 0)
    blank = hdr.get("BLANK", None)

    out = raw
    if blank is not None and np.issubdtype(raw.dtype, np.integer):
        #saspromote to float first so NaN is representable
        out = raw.astype(np.float32, copy=True)
        out[raw == blank] = np.nan
    else:
        out = raw.astype(np.float32, copy=False)

    if bscale != 1:
        out = out * np.float32(bscale)
    if bzero != 0:
        out = out + np.float32(bzero)

    return np.ascontiguousarray(out, dtype=np.float32)


def classify_layout(img: np.ndarray) -> Tuple[bool, bool]:
    """
    Return (is_mono, is_color_hwc). Matches the shape heuristics used throughout
    stacking_suite: color == 3D with a size-3 axis; everything else is mono
    (including single-plane CFA, which stays mosaiced through calibration).
    """
    if img.ndim == 2:
        return True, False
    if img.ndim == 3 and img.shape[-1] == 3:
        return False, True          # HWC color
    if img.ndim == 3 and img.shape[0] == 3:
        return False, False         # CHW color (still color, not HWC)
    return True, False


def bayer_from_header(hdr: fits.Header) -> Optional[str]:
    pat = str(hdr.get("BAYERPAT") or "").strip().upper()
    return pat if pat in ("RGGB", "BGGR", "GRBG", "GBRG") else None


# ─────────────────────────────────────────────────────────────────────────────
# READ
# ─────────────────────────────────────────────────────────────────────────────
def read_fits_fast(path: str, memmap: bool = False) -> Tuple[Optional[np.ndarray],
                                                              Optional[fits.Header]]:
    """
    Eager FITS read → (float32 image, header). No WCS build, no normalization to
    [0,1], no format sniffing. Applies BLANK/BSCALE/BZERO manually. Returns the
    first HDU carrying 2D/3D numeric image data. (None, None) on miss/error.
    """
    try:
        with fits.open(path, memmap=memmap, do_not_scale_image_data=True,
                       ignore_missing_end=True, uint=False) as hdul:
            for h in hdul:
                try:
                    d = h.data
                except Exception:
                    continue
                if not isinstance(d, np.ndarray) or d.ndim not in (2, 3) or d.size == 0:
                    continue
                d = _to_native_endian(d)
                d = np.squeeze(d)
                d = _apply_blank_bscale_bzero(d, h.header)
                if d.ndim == 3 and d.shape[-1] == 1:
                    d = np.squeeze(d, axis=-1)
                d = np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
                return np.ascontiguousarray(d, dtype=np.float32), h.header
    except Exception:
        return None, None
    return None, None


# ⚠️ DELIBERATELY NO read_light_fast() HERE.
#
# It is tempting to swap the producer's `load_image(fi["light_file"])` for a bare
# read_fits_fast(). DO NOT. load_image does two things beyond decoding that the
# calibration math depends on:
#   1. range normalization — it returns img / 65535.0 for 16-bit sources
#      (BITPIX-conditional; see stacking_suite.py:5132 / 4542). Masters are also
#      brought to that same [0,1] scale (_maybe_normalize_16bit_float). A raw
#      read leaves the light in [0,65535], so `light - dark` mixes scales and the
#      output is garbage.
#   2. ROWORDER orientation — it flips bottom-up frames to SASpro's top-down
#      convention so lights and masters register (see the master-build note near
#      stacking_suite.py:15504). A raw read skips the flip → dark subtraction runs
#      one vertical flip out of register.
#
# So the light-read is NOT a safe naive fast-path. Correct order of operations:
#   (a) profile it with StageTimer below — confirm the read is actually a hot spot
#       before touching it (on this workload the WRITE + cosmetic are the likelier
#       costs);
#   (b) if load_image really dominates, optimize load_image itself, or build a
#       reader that reproduces BOTH the /65535 normalization AND the ROWORDER flip
#       exactly. read_fits_fast() above is a raw-ADU building block for that, not a
#       replacement on its own.
#
# The safe, semantics-preserving wins live below: write_calibrated_fast (the
# consumer never needs load_image's read behaviour) and MasterCache (decode each
# master once instead of once per light — pure memoization of the app's own loader).


# ─────────────────────────────────────────────────────────────────────────────
# WRITE
# ─────────────────────────────────────────────────────────────────────────────
def scrub_scaling_keywords(hdr: fits.Header) -> fits.Header:
    """
    Return a copy of `hdr` with integer-encoding keywords removed so a float32
    write is clean. astropy re-derives SIMPLE/BITPIX/NAXIS* from the data array.
    """
    h = fits.Header(hdr) if hdr is not None else fits.Header()
    for k in _SCALING_KEYS:
        try:
            if k in h:
                del h[k]
        except Exception:
            pass
    return h


def write_calibrated_fast(
    path: str,
    img: np.ndarray,
    header: Optional[fits.Header],
    is_mono: bool,
    history: Optional[str] = None,
) -> None:
    """
    Drop-in consumer write, replacing:
        save_image(img_array=..., filename=..., original_format="fit",
                   bit_depth="32-bit floating point",
                   original_header=hdr, is_mono=is_mono)

    Expects `img` already in the on-disk layout the consumer produces (2D mono,
    or HWC for 3-plane color — the consumer's transpose at ~19015 stays). Writes
    a single float32 PrimaryHDU with scaling keywords scrubbed. Only FITS is
    fast-pathed here; callers that need XISF/TIFF output should keep save_image.
    """
    # Preserve NaN as no-data (satellite trails) — write float32 straight
    # through; scrub only +/-inf. FITS float32 stores NaN natively.
    arr = np.ascontiguousarray(
        np.nan_to_num(np.asarray(img, dtype=np.float32),
                      nan=np.nan, posinf=0.0, neginf=0.0)
    )

    hdr = scrub_scaling_keywords(header)
    is_color_hwc = (arr.ndim == 3 and arr.shape[-1] == 3)
    try:
        hdr["DEBAYERED"] = (bool(is_color_hwc),
                            "Color debayered" if is_color_hwc else "Mono / CFA")
    except Exception:
        pass
    if history:
        try:
            hdr.add_history(history)
        except Exception:
            pass

    tmp = path + ".tmp"          # atomic-ish: write then replace, so a crash
    fits.PrimaryHDU(data=arr, header=hdr).writeto(   # never leaves a half file
        tmp, overwrite=True, output_verify="silentfix"
    )
    os.replace(tmp, path)


# ─────────────────────────────────────────────────────────────────────────────
# MASTER CACHE  — decode each master once, not once per light
# ─────────────────────────────────────────────────────────────────────────────
class MasterCache:
    """
    Memoize decoded + normalized master frames by path. Thread-safe so the
    producer / GPU / consumer threads can share one instance.

    The CPU path currently does, inside the per-light loop:
        dark, _, _, _ = load_image(master_dark_path)
        dark = _maybe_normalize_16bit_float(dark, ...)
    for EVERY light — i.e. the same master is decoded N times. Wrap the app's own
    loader + normalizer once and call `cache.get(path)` instead; behaviour is
    identical, the decode happens once.

        cache = MasterCache(loader_fn=load_image,
                            normalize_fn=_maybe_normalize_16bit_float)
        dark, dark_is_mono = cache.get(master_dark_path)   # (np.float32|None, bool)

    get() returns a (array, is_mono) pair: the array is None on failure, and
    is_mono carries load_image's authoritative mono/color flag so callers keep
    their existing layout decisions (the CPU path's HWC->CHW transpose depends
    on it — deriving it from shape alone would misclassify some frames).
    """

    def __init__(
        self,
        loader_fn: Callable[[str], tuple],
        normalize_fn: Optional[Callable[..., np.ndarray]] = None,
    ):
        self._loader = loader_fn
        self._normalize = normalize_fn
        self._store: dict[str, Tuple[Optional[np.ndarray], bool]] = {}
        self._lock = threading.Lock()

    def get(self, path: Optional[str]) -> Tuple[Optional[np.ndarray], bool]:
        """Return (normalized float32 array | None, is_mono)."""
        if not path:
            return None, True
        with self._lock:
            if path in self._store:
                return self._store[path]
        # decode outside the lock so slow disk reads don't serialize threads
        entry = self._decode(path)
        with self._lock:
            self._store[path] = entry
        return entry

    def _decode(self, path: str) -> Tuple[Optional[np.ndarray], bool]:
        # Always go through the app's real loader (+ normalizer). Masters need the
        # SAME /65535 normalization and ROWORDER flip that load_image applies to
        # lights, or dark/flat land at the wrong scale/orientation. The win here is
        # NOT a leaner decode — it's decoding ONCE instead of once per light, so
        # using the full, correct loader costs nothing on a handful of masters.
        try:
            res = self._loader(path)
            arr = res[0] if res else None
            is_mono = bool(res[3]) if (res is not None and len(res) > 3) \
                else (arr is None or arr.ndim < 3)
            if arr is None:
                return None, is_mono
            if self._normalize is not None:
                arr = self._normalize(arr, name=os.path.basename(path))
            if arr is None:
                return None, is_mono
            return np.ascontiguousarray(arr, dtype=np.float32), is_mono
        except Exception:
            return None, True

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


# ─────────────────────────────────────────────────────────────────────────────
# OPTIONAL: torch-free elementwise calibration
# ─────────────────────────────────────────────────────────────────────────────
# Dark subtraction and flat division are memory-bandwidth-bound elementwise ops.
# On unified-memory Apple silicon, shipping each light to MPS and back buys
# nothing and adds a full host<->device sync per frame. These vectorized numpy
# versions keep the data in RAM and are competitive with (often faster than) the
# MPS round-trip on an M-series Air. Reserve the GPU for genuinely heavy work
# (the cosmetic sort/median, the satellite CNN), not for a subtract.
def subtract_dark_np(light: np.ndarray, dark: Optional[np.ndarray],
                     pedestal: float = 0.0) -> np.ndarray:
    out = np.asarray(light, dtype=np.float32)
    if dark is not None:
        out = out - np.asarray(dark, dtype=np.float32)   # broadcast handles CHW vs HW
    if pedestal:
        out = out + np.float32(pedestal)
    np.clip(out, 0.0, None, out=out)
    return out


def normalise_flat(flat: np.ndarray, cfa: bool = False) -> np.ndarray:
    """A master flat scaled to a median of 1, as a new float32 array.

    flat: (H,W) or (C,H,W). Each channel gets its own median; a mosaic flat
    (cfa) gets one per 2x2 position, so dividing by it leaves the colour
    balance of the light alone. A pixel that is zero, negative or not finite
    says nothing about the light: it comes out as exactly 1, no correction.

    The CPU and the GPU calibration both divide by this. The GPU one used a
    single median for a mosaic flat, and its colours came out changed by the
    colour of the flat panel (red x1.48, blue x1.14, green x0.89 in Spec-Chum's
    stack, 2026-12-30).
    """
    f = np.array(flat, dtype=np.float32, order="C")
    if f.ndim == 2:
        planes = ([f[y::2, x::2] for y in (0, 1) for x in (0, 1)]
                  if cfa and min(f.shape) >= 2 else [f])
    else:
        planes = [f[c] for c in range(f.shape[0])]
        if cfa and len(planes) == 1:
            f[0] = normalise_flat(f[0], cfa=True)
            return f
    for p in planes:
        good = np.isfinite(p) & (p > 0)
        if good.all():
            p /= np.float32(np.median(p))
            continue
        v = p[good]
        p[~good] = 1.0
        if v.size:
            p[good] = v / np.float32(np.median(v))
    return f


def divide_flat_np(light: np.ndarray, flat: Optional[np.ndarray]) -> np.ndarray:
    if flat is None:
        return np.asarray(light, dtype=np.float32)
    f = np.asarray(flat, dtype=np.float32)
    f = np.where(np.isfinite(f) & (f > 0), f, np.float32(1.0))
    return (np.asarray(light, dtype=np.float32) / f).astype(np.float32, copy=False)


# ─────────────────────────────────────────────────────────────────────────────
# instrumentation — settle "where does the time go" in one run
# ─────────────────────────────────────────────────────────────────────────────
class StageTimer:
    """
    Cheap per-stage accumulator. Wrap the three shared hot points and print at
    the end; you'll see load vs compute vs save in wall-clock, per frame.

        T = StageTimer()
        with T("load"):  light_data, hdr, bit_depth, is_mono = load_image(path)
        with T("gpu"):   light_data = calibration_pipeline_gpu(...)
        with T("save"):  write_calibrated_fast(out, light_data, hdr, is_mono)
        ...
        print(T.report())
    """
    def __init__(self):
        self._t: dict[str, float] = {}
        self._n: dict[str, int] = {}
        self._lock = threading.Lock()

    @contextmanager
    def __call__(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter() - t0
            with self._lock:
                self._t[name] = self._t.get(name, 0.0) + dt
                self._n[name] = self._n.get(name, 0) + 1

    def report(self) -> str:
        with self._lock:
            rows = []
            for k in sorted(self._t, key=lambda x: -self._t[x]):
                tot, n = self._t[k], self._n[k]
                rows.append(f"  {k:<8} {tot:8.2f}s total  {tot/max(n,1)*1000:8.1f} ms/call  (n={n})")
        return "StageTimer:\n" + "\n".join(rows)


# ════════════════════════════════════════════════════════════════════════
#  Automatic pedestal
# ════════════════════════════════════════════════════════════════════════
# A pedestal exists for one reason: 0.0 is no-data everywhere in SASpro, so a
# sky pixel that dark subtraction pushes to zero or below is not merely black,
# it is dropped from the stack. A fixed value has to be guessed per data set.
# This measures what each frame needs instead.
#
# The rule: lift the DARKEST part of the frame's sky until it sits
# AUTO_PEDESTAL_SIGMA of its own noise above zero. Sky level and noise are a
# median and a MAD per block, so hot pixels, cold pixels and stars -- the long
# tails a "no more than N pixels at zero" rule would chase -- do not move it.
# Measured per CFA phase, because on a colour mosaic the four phases sit at
# different levels and a statistic across them reads those offsets as noise.
# Capped, because a master dark that does not match its lights can ask for
# anything.
AUTO_PEDESTAL_CAP_ADU = 1000.0    # the manual Pedestal field's own ceiling
AUTO_PEDESTAL_SIGMA = 4.0         # a Gaussian leaves ~3 px in 100 000 below it
AUTO_PEDESTAL_GRID = 8            # blocks per axis
_AUTO_PEDESTAL_SAMPLES = 250_000  # per CFA phase, per plane
_ADU16 = 65535.0


def auto_pedestal_slices(h: int, w: int):
    """Index tuples for the four CFA-phase subsamples of an (h, w) plane.

    The same tuples index a numpy array or a torch tensor, so the GPU path
    moves only these small samples to the host.
    """
    out = []
    for a in (0, 1):
        for b in (0, 1):
            n = max(1, ((int(h) - a + 1) // 2) * ((int(w) - b + 1) // 2))
            s = max(1, int((n / float(_AUTO_PEDESTAL_SAMPLES)) ** 0.5))
            out.append((slice(a, None, 2 * s), slice(b, None, 2 * s)))
    return out


def auto_pedestal_planes(a):
    """The 2-D planes of a mono (H,W), CHW or HWC array, as views."""
    if a.ndim == 2:
        return [a]
    if a.ndim == 3:
        if a.shape[0] in (1, 3) and a.shape[-1] not in (1, 3):
            return [a[c] for c in range(a.shape[0])]
        if a.shape[-1] in (1, 3):
            return [a[..., c] for c in range(a.shape[-1])]
        return [a[c] for c in range(a.shape[0])]
    raise ValueError(f"Unsupported shape: {a.shape}")


def auto_pedestal_from_samples(samples, nodata=None, *,
                               sigma: float = AUTO_PEDESTAL_SIGMA,
                               cap_adu: float = AUTO_PEDESTAL_CAP_ADU,
                               grid: int = AUTO_PEDESTAL_GRID):
    """Pedestal for one calibrated frame that has no pedestal yet.

    samples: 2-D arrays, the phase subsamples of every plane (dark subtracted,
    flat divided, NOT floored). nodata: matching bool arrays, True where the
    raw light held 0.0 -- a registration border or a masked trail, which dark
    subtraction turns into a block of negative values that is not sky.

    Returns (pedestal on the 0-1 scale, info). info["adu"] is what is added,
    in whole 16-bit ADU; info["wanted_adu"] what the frame asked for;
    info["capped"] whether the cap held it back.
    """
    need = None
    for i, s in enumerate(samples):
        s = np.asarray(s, dtype=np.float32)
        if s.ndim != 2 or s.size == 0:
            continue
        nd = None if nodata is None else nodata[i]
        if nd is not None and np.any(nd):
            s = np.where(nd, np.float32(np.nan), s)
        h, w = s.shape
        gh = max(1, min(int(grid), h // 16))
        gw = max(1, min(int(grid), w // 16))
        bh, bw = h // gh, w // gw
        blocks = (s[:gh * bh, :gw * bw].reshape(gh, bh, gw, bw)
                  .transpose(0, 2, 1, 3).reshape(gh * gw, bh * bw))
        if np.isfinite(blocks).all():
            m = np.median(blocks, axis=1)
            sg = 1.4826 * np.median(np.abs(blocks - m[:, None]), axis=1)
            worst = float(np.max(float(sigma) * sg - m))
        else:
            worst = None
            for row in blocks:
                r = row[np.isfinite(row)]
                if r.size < 64:
                    continue
                m = float(np.median(r))
                x = float(sigma) * 1.4826 * float(np.median(np.abs(r - m))) - m
                worst = x if worst is None else max(worst, x)
            if worst is None:
                continue
        need = worst if need is None else max(need, worst)

    info = {"auto": True, "adu": 0.0, "wanted_adu": 0.0, "capped": False}
    if need is None or not np.isfinite(need) or need <= 0.0:
        return 0.0, info
    wanted = float(np.ceil(need * _ADU16 - 1e-4))          # whole ADU, rounded up
    adu = min(wanted, float(cap_adu))
    info.update(adu=adu, wanted_adu=wanted, capped=bool(wanted > float(cap_adu)))
    return adu / _ADU16, info


def auto_pedestal(img, nodata2d=None, **kw):
    """auto_pedestal_from_samples for a numpy frame (mono, CHW or HWC).

    nodata2d: optional (H, W) bool, True where the raw light was 0.0.
    """
    nd2 = None if nodata2d is None else np.asarray(nodata2d, dtype=bool)
    samples = []
    nd = None if nd2 is None else []
    for plane in auto_pedestal_planes(np.asarray(img)):
        for sl in auto_pedestal_slices(*plane.shape):
            samples.append(plane[sl])
            if nd is not None:
                nd.append(nd2[sl] if nd2.shape == plane.shape else None)
    return auto_pedestal_from_samples(samples, nd, **kw)


# ── the pedestal setting a calibrated frame was made with ────────────────────
# Run Full Pipeline reuses calibrated frames by name and date, so a changed
# pedestal setting used to bring the old frames back. Calibration now writes
# the setting beside the amount (SASPED, 16-bit ADU, only when one was added).
PEDESTAL_MODE_CARD = "SASPEDM"
PEDESTAL_MODE_COMMENT = "Pedestal setting at calibration"
_SKY_CHUNKS = 8          # places down the frame, the top and bottom included
_SKY_CHUNK_ROWS = 16


def pedestal_mode(pedestal_auto, pedestal01, dark_subtracted) -> str:
    """What PEDESTAL_MODE_CARD says. Without a dark no pedestal is ever
    added, so the setting does not matter to that frame."""
    if not dark_subtracted:
        return "NODARK"
    if pedestal_auto:
        return "AUTO"
    return "FIXED" if float(pedestal01 or 0.0) > 0.0 else "OFF"


def _sky_reaches_zero(fh, hdr) -> bool:
    """True when the automatic pedestal would have lifted this calibrated
    frame. `fh` stands at the start of the pixels. Reads a few strips, not the
    frame: with hundreds of frames on a hard disk a full read takes minutes."""
    shape = tuple(int(hdr[f"NAXIS{i}"]) for i in range(int(hdr["NAXIS"]), 0, -1))
    if (int(hdr["BITPIX"]) != -32 or len(shape) not in (2, 3)
            or (len(shape) == 3 and shape[-1] != 3)):
        return False             # not a layout calibration writes
    h, row = shape[0], int(np.prod(shape[1:]))
    n = min(h, _SKY_CHUNK_ROWS)
    start = fh.tell()
    for y in sorted({int(v) // 2 * 2 for v in np.linspace(0, h - n, _SKY_CHUNKS)}):
        fh.seek(start + y * row * 4)
        a = np.frombuffer(fh.read(n * row * 4), dtype=">f4").astype(np.float32)
        if a.size != n * row:
            return False
        # Where over half the sky was floored, median and MAD are both 0 and
        # ask for nothing: the zeros themselves give that frame away.
        if np.count_nonzero(a == 0.0) >= 0.01 * a.size:
            return True
        if auto_pedestal(a.reshape((n,) + shape[1:]))[0] > 0.0:
            return True
    return False


def pedestal_setting_differs(path: str, mode: str, adu: float = 0.0) -> bool:
    """Would calibrating with this pedestal setting change this calibrated
    frame? mode is "OFF", "FIXED" (with `adu`, 16-bit ADU) or "AUTO".

    Auto adds nothing to a frame whose sky is clear of zero, so such a frame
    made with the pedestal off is already what Auto would give and is kept.
    Frames from before the card existed are judged the same way. A file that
    cannot be read is left to the caller's other checks.
    """
    try:
        with open(path, "rb") as fh:
            hdr = fits.Header.fromfile(fh)
            had = str(hdr.get(PEDESTAL_MODE_CARD, "") or "").strip().upper()
            was = float(hdr.get("SASPED", 0.0) or 0.0)
            if had == "NODARK":
                return False
            if mode == "OFF":
                return was > 0.0
            if mode == "FIXED":
                return abs(was - float(adu)) > 0.01
            if had in ("AUTO", "FIXED"):
                return had == "FIXED"
            return _sky_reaches_zero(fh, hdr)
    except Exception:
        return False
