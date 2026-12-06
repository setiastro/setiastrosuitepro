# saspro/hdr_composition.py
"""HDR composition of aligned linear frames with different exposure times.

The longest exposure is the base. Pixels clipped in any channel are replaced,
in every channel, with the matching pixels of each shorter exposure, scaled
by the long/short flux ratio of stars unclipped in both (bright pixels when
there are too few stars). Restored pixels stay above the saturation threshold
on purpose: later frames must not treat that recovered signal as clipped.
"""
from __future__ import annotations

import copy
import logging
import re

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter
from scipy.ndimage import label as ndi_label

from PyQt6.QtCore import Qt, QSettings, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel, QListWidget,
    QListWidgetItem, QPushButton, QDoubleSpinBox, QSpinBox, QCheckBox,
    QComboBox, QDialogButtonBox, QMessageBox,
)

from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.thread_keeper import start_owned_thread, thread_running
from setiastro.saspro.widgets.factory_reset import (
    make_reset_button, snapshot_controls, restore_controls)
from setiastro.saspro.widgets.guide_hint import point_at
from setiastro.saspro.widgets.action_prompt import Action, ask_action
from setiastro.saspro.view_drop import install_combo_view_drop, install_view_drop


class HDRCompositionError(ValueError):
    """The frames cannot be composed with the current settings.

    ``retry_threshold`` is a binarizing threshold that would let the scale be
    measured (see suggest_threshold), when one exists.
    """

    def __init__(self, message: str = "", *, retry_threshold: float | None = None):
        super().__init__(message)
        self.retry_threshold = retry_threshold


# Exposure keywords in preference order. The spread is not padding: N.I.N.A.
# and SGP write EXPTIME, ASCOM/MaxIm EXPOSURE, ESO and some PixInsight exports
# XPOSURE, older SBIG gear EXP-TIME, EXIF-derived loads ExposureTime, and XISF
# carries its property ids with the namespace still attached. Matching is on a
# normalised form, so EXP-TIME, EXP_TIME and "Exp Time" all land on EXPTIME.
_EXP_KEYS = (
    "EXPTIME", "EXPOSURE", "XPOSURE", "EXPOSURETIME", "EXP-TIME", "EXP_TIME",
    "EXPTIMES", "EXPOSURE_TIME", "ITIME", "INTTIME", "INTEGTIM", "EXP",
    "Instrument:ExposureTime", "Exposure:Time", "EXIF:ExposureTime",
)

# Where a header can be hiding on a document. A view loaded from FITS keeps
# fits_header; one restored from a project or duplicated may only have the
# JSON-safe __header_snapshot__; XISF and EXIF loads nest their keywords one
# level down. The old reader looked at four of these and missed the rest,
# which is how an open view ends up reading "exposure unknown".
_META_HEADER_KEYS = (
    "fits_header", "original_header", "header", "wcs_header", "roi_wcs_header",
    "image_meta", "file_meta", "exif", "exif_meta", "raw_meta",
)
_NESTED_KEYS = ("FITSKeywords", "fits_keywords", "XISFProperties",
                "xisf_properties", "properties", "exif", "EXIF")

# Values that mean "there is no exposure here". SASpro's own stacker writes
# the literal string when it cannot find one (see stacking_suite).
_EXP_NULLS = {"", "unknown", "none", "n/a", "na", "null", "-"}
# High-pass correlation of a real match (a clipped long exposure against its
# short one) sits near 0.9. A one-pixel miss on sharp stars is only a little
# lower, so the chosen shift has to beat "leave them where they are" as well.
_ALIGN_MIN_SCORE = 0.75
_ALIGN_MARGIN = 0.04
# Two frames whose measured exposures are within this factor of each other
# are treated as the same length and keep the order they were given.
_ORDER_TIE = 1.05
_LOG_TIE = float(np.log(_ORDER_TIE))

_ROLE_DOC = Qt.ItemDataRole.UserRole
_ROLE_EXP = Qt.ItemDataRole.UserRole + 1


def _norm_key(key) -> str:
    """EXP-TIME, exp_time and "Exp Time" all normalise to EXPTIME."""
    return re.sub(r"[^A-Z0-9]", "", str(key).upper())


# setdefault, not a comprehension: EXP-TIME and EXP_TIME normalise to the
# same EXPTIME, and the last one written would otherwise sink the canonical
# spelling below EXPOSURE. A frame carrying both then reported the wrong one.
_EXP_RANK: dict[str, int] = {}
for _i, _k in enumerate(_EXP_KEYS):
    _EXP_RANK.setdefault(_norm_key(_k), _i)


def _as_float(value) -> float | None:
    """Seconds from a header value, or None.

    Real headers do not hold tidy floats. A FITS card arrives as
    (value, comment), an XISF property as {"value": ...}, and capture
    software writes the unit into the string often enough that a bare
    float() throws away perfectly good exposures: "300 s" and the EXIF
    shutter fraction "1/125" both used to read as unknown.

    (blink_comparator_pro carries the same parser for its own grouping. It
    is not imported here because that module pulls in sep, cv2 and
    pyqtgraph, which this tool has no other reason to load.)
    """
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if isinstance(value, dict):
        value = value.get("value", value.get("Value"))
        if isinstance(value, (list, tuple)):
            value = value[0] if value else None
        if isinstance(value, dict):
            value = value.get("value", value.get("Value"))
    if value is None or isinstance(value, bool):
        return None

    scale = 1.0
    if isinstance(value, str):
        s = value.strip().replace("\u2212", "-")
        if s.lower() in _EXP_NULLS:
            return None
        low = s.lower()
        # Unit suffixes, longest first so "msec" is not read as "sec".
        for suffix, mult in (("milliseconds", 1e-3), ("millisecond", 1e-3),
                             ("microseconds", 1e-6), ("microsecond", 1e-6),
                             ("seconds", 1.0), ("second", 1.0),
                             ("msec", 1e-3), ("usec", 1e-6), ("secs", 1.0),
                             ("sec", 1.0), ("ms", 1e-3), ("us", 1e-6),
                             ("\u00b5s", 1e-6), ("s", 1.0)):
            if low.endswith(suffix):
                head = s[: -len(suffix)].rstrip()
                # Only strip the unit when a number really precedes it, so a
                # text value is never mangled into a number.
                if head and (head[-1].isdigit() or head[-1] == "."):
                    s, scale = head, mult
                    break
        s = s.strip()
        if "," in s and "." not in s:      # European decimal comma
            s = s.replace(",", ".")
        if not s:
            return None
        try:
            if "/" in s:                   # EXIF shutter fraction, "1/125"
                top, bot = s.split("/", 1)
                value = float(top) / float(bot)
            else:
                value = float(s)
        except (TypeError, ValueError, ZeroDivisionError):
            return None

    try:
        out = float(value) * scale
    except (TypeError, ValueError):
        return None
    if not np.isfinite(out) or out <= 0.0:
        return None
    return out


def _mapping_items(obj):
    """(key, value) pairs from a header, a dict, or a snapshot block."""
    if obj is None or isinstance(obj, (str, bytes, int, float, bool)):
        return ()
    # The JSON-safe snapshot a duplicated or project-restored view carries.
    if isinstance(obj, dict) and "format" in obj:
        fmt = obj.get("format")
        if fmt == "fits-cards":
            cards = obj.get("cards") or []
            return [(c[0], c[1]) for c in cards
                    if isinstance(c, (list, tuple)) and len(c) >= 2]
        if fmt == "dict":
            items = obj.get("items")
            if isinstance(items, dict):
                return list(items.items())
    if isinstance(obj, dict):
        return list(obj.items())
    try:                                   # astropy Header and friends
        return list(obj.items())
    except Exception:
        return ()


def _scan_for_exposure(obj, _depth: int = 0) -> float | None:
    """Best exposure in one mapping: the highest-ranked keyword that parses."""
    best_rank, best_val = None, None
    nested = []
    for key, value in _mapping_items(obj):
        rank = _EXP_RANK.get(_norm_key(key))
        if rank is not None and (best_rank is None or rank < best_rank):
            parsed = _as_float(value)
            if parsed is not None:
                best_rank, best_val = rank, parsed
        if (_depth < 2 and isinstance(key, str)
                and key in _NESTED_KEYS and value is not None):
            nested.append(value)
    if best_val is not None:
        return best_val
    for sub in nested:
        found = _scan_for_exposure(sub, _depth + 1)
        if found is not None:
            return found
    return None


def exposure_seconds(doc) -> float | None:
    """Exposure time in seconds, from wherever this document happens to keep it.

    The order is deliberate: metadata the app set itself, then each header the
    document may carry, then the serialised snapshot. The first container that
    yields a usable number wins, so a view that has been through a tool and no
    longer has a live header still reports the exposure its file came with.
    """
    meta = getattr(doc, "metadata", None)
    if not isinstance(meta, dict):
        meta = {}

    found = _scan_for_exposure(meta)
    if found is not None:
        return found

    for key in _META_HEADER_KEYS:
        found = _scan_for_exposure(meta.get(key))
        if found is not None:
            return found

    found = _scan_for_exposure(meta.get("__header_snapshot__"))
    if found is not None:
        return found

    # Last resort: a header hanging off the document itself rather than its
    # metadata, which is how some callers build a doc by hand.
    for attr in ("header", "fits_header", "original_header"):
        found = _scan_for_exposure(getattr(doc, attr, None))
        if found is not None:
            return found
    return None


def _as_hwc(image: np.ndarray) -> np.ndarray:
    """Mono or RGB as HxWxC. Accepts a bare plane, a trailing channel, or CHW."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim > 2:
        arr = np.squeeze(arr)
    if arr.ndim == 2:
        return arr[..., None]
    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[2] not in (1, 3):
        if arr.shape[1] > 4 and arr.shape[2] > 4:
            arr = np.moveaxis(arr, 0, -1)
    if arr.ndim == 3 and arr.shape[2] in (1, 3):
        return arr
    raise HDRCompositionError(
        f"Unsupported image shape {tuple(np.asarray(image).shape)}. Use a mono or RGB image."
    )


def _pixel_size(shape_hw: tuple[int, int]) -> str:
    height, width = int(shape_hw[0]), int(shape_hw[1])
    return f"{width}×{height}"


def _channel_name(channels: int) -> str:
    return "mono" if int(channels) == 1 else "RGB"


def _luma(plane: np.ndarray) -> np.ndarray:
    if plane.shape[2] == 1:
        return plane[..., 0]
    weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    return plane[..., 0] * weights[0] + plane[..., 1] * weights[1] + plane[..., 2] * weights[2]


def _phase_shift(base: np.ndarray, other: np.ndarray) -> tuple[float, float]:
    """Translation of ``other`` relative to ``base``.

    ``base[y, x]`` lines up with ``other[y + dy, x + dx]``.
    A Hann window is not applied: it pulls the peak off a bright object
    that does not fill the frame.
    """
    a = np.ascontiguousarray(base, dtype=np.float64)
    b = np.ascontiguousarray(other, dtype=np.float64)
    try:
        import cv2
        (dx, dy), _response = cv2.phaseCorrelate(a, b)
        return float(dx), float(dy)
    except Exception:
        fa = np.fft.rfft2(a)
        fb = np.fft.rfft2(b)
        cross = fa * np.conj(fb)
        cross /= np.maximum(np.abs(cross), 1e-12)
        corr = np.fft.irfft2(cross, s=a.shape)
        peak = np.unravel_index(int(np.argmax(corr)), corr.shape)
        dy = float(peak[0])
        dx = float(peak[1])
        if dy > a.shape[0] / 2:
            dy -= a.shape[0]
        if dx > a.shape[1] / 2:
            dx -= a.shape[1]
        return dx, dy


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    step = max(1, int(np.ceil(max(a.shape) / 512.0)))
    aa = np.asarray(a[::step, ::step], dtype=np.float64).ravel()
    bb = np.asarray(b[::step, ::step], dtype=np.float64).ravel()
    if aa.size < 16 or bb.size != aa.size:
        return 0.0
    aa -= aa.mean()
    bb -= bb.mean()
    denom = float(np.sqrt(np.dot(aa, aa) * np.dot(bb, bb)))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(aa, bb) / denom)


def _estimate_shift(base: np.ndarray, other: np.ndarray) -> tuple[int, int]:
    """Integer pixel shift. Coarse on a downsampled copy, then refined at full scale."""
    height = min(int(base.shape[0]), int(other.shape[0]))
    width = min(int(base.shape[1]), int(other.shape[1]))
    if height < 32 or width < 32:
        return 0, 0
    sample_b = np.asarray(base[:height, :width])
    sample_o = np.asarray(other[:height, :width])
    step = max(1, int(np.ceil(max(height, width) / 1024.0)))
    dx_f, dy_f = _phase_shift(sample_b[::step, ::step], sample_o[::step, ::step])
    dx = int(round(dx_f * step))
    dy = int(round(dy_f * step))
    if step == 1:
        return dx, dy

    y0 = max(0, -dy)
    x0 = max(0, -dx)
    y1 = min(height, int(sample_o.shape[0]) - dy)
    x1 = min(width, int(sample_o.shape[1]) - dx)
    if y1 - y0 < 64 or x1 - x0 < 64:
        return dx, dy
    side_y = min(768, y1 - y0)
    side_x = min(768, x1 - x0)
    patch_b = sample_b[y0:y0 + side_y, x0:x0 + side_x]
    patch_o = sample_o[y0 + dy:y0 + dy + side_y, x0 + dx:x0 + dx + side_x]
    rdx, rdy = _phase_shift(patch_b, patch_o)
    return dx + int(round(rdx)), dy + int(round(rdy))


def _overlap_box(base_hw: tuple[int, int], other_hw: tuple[int, int],
                 dx: int, dy: int) -> tuple[int, int, int, int] | None:
    """Base-image rectangle whose pixels exist in both frames.

    ``base[y, x]`` corresponds to ``other[y + dy, x + dx]``.
    """
    base_h, base_w = base_hw
    other_h, other_w = other_hw
    y0 = max(0, -int(dy))
    x0 = max(0, -int(dx))
    y1 = min(int(base_h), int(other_h) - int(dy))
    x1 = min(int(base_w), int(other_w) - int(dx))
    if y1 <= y0 or x1 <= x0:
        return None
    return x0, y0, x1, y1


def _highpass(image: np.ndarray) -> np.ndarray:
    """Remove the sky so a smooth background cannot pass as an alignment."""
    data = np.asarray(image, dtype=np.float32)
    return data - gaussian_filter(data, sigma=8.0)


def _align_score(base: np.ndarray, other: np.ndarray, dx: int, dy: int) -> float:
    box = _overlap_box(base.shape[:2], other.shape[:2], dx, dy)
    if box is None:
        return -1.0
    x0, y0, x1, y1 = box
    if y1 - y0 < 32 or x1 - x0 < 32:
        return -1.0
    sample_base = base[y0:y1, x0:x1]
    sample_other = other[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    return _pearson(_highpass(sample_base), _highpass(sample_other))


def _choose_shift(base: np.ndarray, other: np.ndarray) -> tuple[int, int] | None:
    """Integer shift of ``other`` relative to ``base``, or None when it is not safe.

    A registered pair that differs by a pixel of padding scores best at (0, 0).
    A real crop offset has to beat that, not merely clear a low correlation bar:
    a one-pixel miss on a nebula still correlates well and would rebuild each
    star core from its neighbour.
    """
    guess_x, guess_y = _estimate_shift(base, other)
    zero = _align_score(base, other, 0, 0)
    best = (0, 0)
    best_score = zero
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            cand = (int(guess_x) + ox, int(guess_y) + oy)
            if cand == (0, 0):
                continue
            score = _align_score(base, other, cand[0], cand[1])
            if score > best_score:
                best, best_score = cand, score
    if best != (0, 0) and best_score < zero + _ALIGN_MARGIN:
        best, best_score = (0, 0), zero
    if best_score < _ALIGN_MIN_SCORE:
        return None
    return best


def _match_planes(planes: list[np.ndarray], names: list[str]
                  ) -> tuple[list[np.ndarray], str | None, tuple[int, int]]:
    """One channel count, and one pixel grid.

    Different crop windows can change the size and slide the content. The shift
    is measured, and only the pixels that actually correspond are kept.
    The third value is the origin of that overlap in the base image, so the
    plate solution can move with the pixels.
    """
    channels = {int(plane.shape[2]) for plane in planes}
    if len(channels) != 1:
        detail = ", ".join(
            f"{name} is {_channel_name(plane.shape[2])} {_pixel_size(plane.shape[:2])}"
            for name, plane in zip(names, planes)
        )
        raise HDRCompositionError(
            "These views do not have the same channels. " + detail + "."
        )

    if len({plane.shape[:2] for plane in planes}) == 1:
        return planes, None, (0, 0)

    detail = ", ".join(
        f"{name} is {_pixel_size(plane.shape[:2])}" for name, plane in zip(names, planes)
    )
    base = planes[0]
    shifts: list[tuple[int, int]] = [(0, 0)]
    for plane, name in zip(planes[1:], names[1:]):
        chosen = _choose_shift(_luma(base), _luma(plane))
        if chosen is None:
            raise HDRCompositionError(
                "These views are not the same size and their pixels do not line up: "
                + detail + ". Register them, then crop both with the same pixel rectangle."
            )
        dx, dy = chosen
        shifts.append((int(dx), int(dy)))

    boxes = []
    for plane, (dx, dy) in zip(planes, shifts):
        box = _overlap_box(base.shape[:2], plane.shape[:2], dx, dy)
        if box is None:
            raise HDRCompositionError(
                "These views do not overlap after alignment: " + detail + "."
            )
        boxes.append(box)
    x0 = max(box[0] for box in boxes)
    y0 = max(box[1] for box in boxes)
    x1 = min(box[2] for box in boxes)
    y1 = min(box[3] for box in boxes)
    if x1 - x0 < 32 or y1 - y0 < 32:
        raise HDRCompositionError(
            "These views barely overlap: " + detail + "."
        )

    aligned = []
    for plane, (dx, dy) in zip(planes, shifts):
        aligned.append(plane[y0 + dy:y1 + dy, x0 + dx:x1 + dx])

    shift_bits = []
    for name, (dx, dy) in zip(names[1:], shifts[1:]):
        if dx or dy:
            shift_bits.append(f"{name} is offset by Δx={dx:+d}, Δy={dy:+d} px from {names[0]}")
    shift_text = ("; ".join(shift_bits) + ". ") if shift_bits else "No offset detected. "
    note = (
        f"Views were not the same size ({detail}). {shift_text}"
        f"Used the overlapping {_pixel_size((y1 - y0, x1 - x0))} area."
    )
    return aligned, note, (int(x0), int(y0))


def _disk(radius: int) -> np.ndarray:
    radius = int(radius)
    if radius <= 0:
        return np.ones((1, 1), dtype=bool)
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return (x * x + y * y) <= (radius * radius)


_CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


def _grow(mask: np.ndarray, structure: np.ndarray | None = None,
          iterations: int = 1) -> np.ndarray:
    """Binary dilation; scipy's default cross when no structure is given.

    cv2 when it loads: scipy took 1-2 s per call on a 47 Mpx frame. Same
    result, since OpenCV's default border never grows anything inward.
    """
    region = np.ascontiguousarray(mask, dtype=bool)
    kernel = _CROSS if structure is None else np.asarray(structure, dtype=bool)
    try:
        import cv2
        grown = cv2.dilate(region.view(np.uint8), kernel.astype(np.uint8),
                           iterations=int(iterations))
        return grown.astype(bool)
    except Exception:
        return binary_dilation(region, structure=kernel, iterations=int(iterations))


def _distance_to(region: np.ndarray) -> np.ndarray:
    """Exact Euclidean distance from every pixel to the nearest ``region`` pixel.

    OpenCV's precise transform is exact like scipy's and took 0.4 s where
    scipy's took 6 s on a 47 Mpx frame.
    """
    outside = np.ascontiguousarray(~np.asarray(region, dtype=bool))
    try:
        import cv2
        return cv2.distanceTransform(outside.view(np.uint8), cv2.DIST_L2,
                                     cv2.DIST_MASK_PRECISE)
    except Exception:
        return distance_transform_edt(outside)


def _feather(saturated: np.ndarray, growth: int, smoothness: float) -> np.ndarray:
    """Mask that is 1 on the saturated core and ramps to 0 outside it.

    The ramp is outward only. A core smaller than ``smoothness`` is still
    fully replaced; the seam sits in the pixels around it.
    """
    region = np.asarray(saturated, dtype=bool)
    if int(growth) > 0:
        region = _grow(region, structure=_disk(int(growth)))
    if not np.any(region):
        return np.zeros(region.shape, dtype=np.float32)
    if float(smoothness) <= 0.0:
        return region.astype(np.float32)
    # Distance to the nearest inside pixel. Inside the region this is 0.
    outside = _distance_to(region)
    t = np.clip(outside / float(smoothness), 0.0, 1.0).astype(np.float32, copy=False)
    ramp = 1.0 - t
    # Smoothstep on the way down, still exactly 1 on the whole grown core.
    return ramp * ramp * (3.0 - 2.0 * ramp)


def _sample_valid(valid: np.ndarray, x_plane: np.ndarray, y_plane: np.ndarray,
                  max_n: int = 400_000) -> tuple[np.ndarray, np.ndarray]:
    count = int(valid.sum())
    if count <= max_n:
        return x_plane[valid], y_plane[valid]
    step = int(np.ceil(np.sqrt(count / float(max_n))))
    sub = valid[::step, ::step]
    return x_plane[::step, ::step][sub], y_plane[::step, ::step][sub]


def _robust_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float] | None:
    """Sigma-clipped least squares for y = a x + b. Returns None when the fit is unusable."""
    if x.size < 64:
        return None
    xs = np.asarray(x, dtype=np.float64)
    ys = np.asarray(y, dtype=np.float64)
    if float(np.nanmax(xs) - np.nanmin(xs)) < 1e-5:
        return None
    sel = np.ones(xs.shape[0], dtype=bool)
    a = b = 0.0
    for _ in range(5):
        x_fit = xs[sel]
        y_fit = ys[sel]
        if x_fit.size < 64:
            return None
        x_mean = float(x_fit.mean())
        y_mean = float(y_fit.mean())
        xd = x_fit - x_mean
        denom = float(np.dot(xd, xd))
        if denom < 1e-20:
            return None
        a = float(np.dot(xd, y_fit - y_mean) / denom)
        b = y_mean - a * x_mean
        if not np.isfinite(a) or not np.isfinite(b) or a <= 0.0:
            return None
        resid = ys - (a * xs + b)
        chosen = resid[sel]
        med = float(np.median(chosen))
        mad = float(np.median(np.abs(chosen - med))) * 1.4826
        if mad < 1e-8:
            break
        updated = np.abs(resid - med) <= (3.0 * mad)
        if int(updated.sum()) < 64 or int(updated.sum()) == int(sel.sum()):
            break
        sel = updated
    return float(a), float(b)


def _clipped_median(values: np.ndarray) -> float:
    sel = np.ones(values.shape[0], dtype=bool)
    med = float(np.median(values))
    for _ in range(4):
        chosen = values[sel]
        if chosen.size < 16:
            break
        med = float(np.median(chosen))
        mad = float(np.median(np.abs(chosen - med))) * 1.4826
        if mad < 1e-8:
            break
        updated = np.abs(values - med) <= (3.0 * mad)
        if int(updated.sum()) < 16:
            break
        sel = updated
    return med


def _fit_scale(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float] | None:
    """Scale from the signal above sky, so a sky-dominated frame still yields a slope.

    Last resort only (see _measure_gain). It picks its "signal" pixels by the
    brightness of ``xs``, the short frame, and in a real short master that is
    mostly sky those picks are noise peaks the long frame does not share: on
    Frank's Cat's Eye and M57 pairs it returned 0.35-1.3 for true ratios of
    7-14. It stays for frames with neither stars nor high-S/N pixels, such as
    a noiseless synthetic, where it is exact.
    """
    if xs.size < 64:
        return None
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    faint = xs <= float(np.percentile(xs, 40))
    if int(faint.sum()) < 16:
        return _robust_line(xs, ys)
    x_sky = float(np.median(xs[faint]))
    y_sky = float(np.median(ys[faint]))
    span = float(np.percentile(xs, 99) - x_sky)
    if span > 1e-5:
        signal = xs > (x_sky + 0.15 * span)
        if int(signal.sum()) >= 64:
            denom = xs[signal] - x_sky
            ratios = (ys[signal] - y_sky) / np.maximum(denom, 1e-8)
            ratios = ratios[np.isfinite(ratios) & (ratios > 0.0)]
            if ratios.size >= 64:
                scale = _clipped_median(ratios)
                if np.isfinite(scale) and scale > 0.0:
                    return float(scale), float(y_sky - scale * x_sky)
    return _robust_line(xs, ys)


# ---------------------------------------------------------------------------
# How bright is the short frame on the long frame's scale?
#
# The short frame goes into the long one as ``scale * short + offset``, and the
# scale is the whole game: a wrong scale is a step at every mask edge and,
# channel by channel, a colour cast on every recovered core.
#
# Stars carry exactly that ratio. Aperture photometry with a local background
# annulus is blind to what differs between two nights and fools a pixel fit
# (sky level, gradients, a nebula under the star), and it measures total flux,
# so a change in seeing barely moves it. Measured on Frank's registered
# masters, each pair taken on different nights:
#
#   pair                      old pixel fit   stars (n)    >=20 sigma pixels
#   Cat's Eye Ha 600/30 s         0.504       7.14 (57)       -8.5 %
#   Cat's Eye OIII 600/30 s       0.350       6.81 (74)       -4.6 %
#   M57 Ha 900/60 s               1.294      13.86 (567)      -0.3 %
#   M57 OIII 900/60 s             1.148      13.91 (517)      -0.1 %
#
# so the old fit made every recovered core 90 % too dark. On M57 the star
# scale predicts the long frame's own pixels to within 1 % from 0.2 up to
# 0.85, where its stack starts to clip. (The Cat's Eye Ha nebula really does
# sit 5.5 % under its stars in this pair; blurring both frames does not move
# it, so it is the data, and no single scale can match both.) Rafael's
# SetiAstroPilot comparison (2026-12-01) found the same failure at milder
# ratios: -25 to +15 % per channel, 4-16 % seams, colour casts up to 37 %.
#
# Fallbacks, in order: pixels at least 20 sigma above the sky in the short
# frame (the Moon, the Sun, a crop with too few stars), then _fit_scale.
# ---------------------------------------------------------------------------
# Detection waterfall on the short frame, highest threshold first. A rung
# above _STAR_SIGMA_BASE ends it when it already holds _STAR_ENOUGH stars
# clear of clipped pixels, because SEP's cost grows with the square of the
# objects one call finds: on a 99 Mpx drizzled IC 1805 frame a single 10 sigma
# call found 43k objects and took 387 s, while 100 sigma found 8k in 9.7 s and
# gave the same scale. That call is what took Rafael's 2x drizzled IC 63 from
# 7.5 to 14 min. Counts grow about as 1/sigma (M57 Ha: 64, 156, 291, 693 at
# 100, 50, 25, 10), so a high rung predicted to fall short is skipped; from
# _STAR_SIGMA_BASE down, 3 * _STAR_MIN stars are enough, as they always were.
# On M57 the rungs read 13.89 / 13.90 / 13.88 / 13.85 from 100 down to 10.
_STAR_SIGMAS = (100.0, 50.0, 25.0, 10.0, 6.0)
_STAR_SIGMA_BASE = 10.0
_STAR_ENOUGH = 300           # usable stars that end the waterfall above the base
# Objects one SEP call may find. sep.extract holds the GIL for the whole
# call, so on the dialog's worker thread a long call still freezes the
# window: on IC 1805 (99 Mpx) 1754 objects took 1.7 s, 2970 took 2.8 s and
# 8592 took 10.3 s. A rung predicted to find more starts the waterfall
# higher (200, 400 ... sigma) or ends it. The prediction counts the groups of
# 5+ pixels over the threshold, in OpenCV, which releases the GIL; it was
# within 10 % of SEP's count on IC 1805 and M57.
_STAR_CALL_CAP = 3000
_STAR_MIN = 12               # fewer usable stars than this: use pixels
_STAR_SNR = 20.0             # flux S/N in BOTH frames: each star a 5 % measurement
_STAR_MAX = 3000             # brightest detections kept; more adds time, not accuracy
_STAR_APERTURE = 3.0         # aperture radius in FWHM of the softer frame
# A stacked long exposure bends before it flattens: M57's stack clips at
# 0.93 but already reads 1-5 % low from 0.85. Nothing within this fraction of
# the threshold is used to measure the scale.
_LINEAR_CEILING = 0.9
_PIXEL_SNR = 20.0            # fallback: short-frame pixels this far above sky

_SEP_SRAND: list = []        # [] untried, [None] unavailable, [fn] srand


def _seed_sep_rng() -> None:
    """srand(1) before a detection, so a frame always gives the same stars.

    SEP's deblender draws from the C runtime's rand(). Same pattern as
    sfcc._seed_sep_rng and star_alignment; not imported from either because
    they pull in far more than this tool needs.
    """
    if not _SEP_SRAND:
        fn = None
        try:
            import ctypes
            import os
            lib = ctypes.cdll.ucrtbase if os.name == "nt" else ctypes.CDLL(None)
            fn = lib.srand
        except Exception:
            fn = None
        _SEP_SRAND.append(fn)
    fn = _SEP_SRAND[0]
    if fn is not None:
        try:
            fn(1)
        except Exception:
            pass


def _finite32(plane: np.ndarray) -> np.ndarray:
    """C-contiguous float32 with no NaN or inf, the way SEP wants it."""
    arr = np.ascontiguousarray(plane, dtype=np.float32)
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def _noise_sigma(plane: np.ndarray) -> float:
    """Per-pixel noise from neighbour differences, blind to gradients and nebulae.

    Exactly equal neighbours are skipped: they are no-data borders or a
    clipped plateau, not noise.
    """
    step = max(1, int(np.ceil(plane.shape[0] / 1024.0)))
    rows = np.asarray(plane[::step], dtype=np.float32)
    diff = rows[:, 1:] - rows[:, :-1]
    diff = diff[np.isfinite(diff) & (diff != 0.0)]
    if diff.size < 64:
        return 0.0
    med = float(np.median(diff))
    return float(1.4826 * np.median(np.abs(diff - med)) / np.sqrt(2.0))


def _star_set(long_lum: np.ndarray, short_lum: np.ndarray,
              invalid: np.ndarray) -> dict | None:
    """Stars to measure the long/short ratio on, or None when there are too few.

    Detected in the short frame, from the highest threshold down until
    _STAR_ENOUGH stars are usable. Every star bright enough there to measure
    is one the long frame has a chance of holding unclipped, and the check
    that it really does is ``invalid``: no star whose aperture or background
    annulus touches a clipped, nearly clipped or empty pixel in either frame
    is kept. The aperture is sized from the softer of the two frames, so it
    holds the whole star in both.
    """
    try:
        import sep
    except Exception:
        return None
    long32 = _finite32(long_lum)
    short32 = _finite32(short_lum)
    mask = np.ascontiguousarray(invalid, dtype=bool)
    try:
        bkg_s = sep.Background(short32, mask=mask, bw=64, bh=64, fw=3, fh=3)
        bkg_l = sep.Background(long32, mask=mask, bw=64, bh=64, fw=3, fh=3)
        sub_s = short32 - bkg_s.back()
        sub_l = long32 - bkg_l.back()
        rms = float(bkg_s.globalrms)
    except Exception:
        return None
    if not (np.isfinite(rms) and rms > 0.0):
        return None
    try:
        if sep.get_extract_pixstack() < 5_000_000:
            sep.set_extract_pixstack(5_000_000)
    except Exception:
        pass

    mask32 = mask.astype(np.float32)

    def _clear_at(xs: np.ndarray, ys: np.ndarray, radius: float) -> np.ndarray:
        touched, _err, _flag = sep.sum_circle(mask32, xs, ys, float(radius), subpix=1)
        return np.asarray(touched) < 0.5

    def _fwhm0(cat) -> float:
        sigma_px = np.sqrt(np.maximum(cat["a"] * cat["b"], 1e-6))
        return 2.3548 * float(np.median(sigma_px))

    def _usable(cat):
        # The brightest _STAR_MAX, clear of the mask out to the background
        # annulus of an aperture sized from SEP's own shape estimate (refined
        # from the half-light radii below). Returns them and that estimate.
        cat = cat[cat["flag"] == 0]
        if len(cat) > _STAR_MAX:
            cat = cat[np.argsort(cat["flux"])[::-1][:_STAR_MAX]]
        if len(cat) == 0:
            return cat, 0.0
        fwhm0 = _fwhm0(cat)
        xs = np.ascontiguousarray(cat["x"], dtype=np.float64)
        ys = np.ascontiguousarray(cat["y"], dtype=np.float64)
        return cat[_clear_at(xs, ys, _STAR_APERTURE * fwhm0 + 2.0 + max(4.0, 2.0 * fwhm0))], fwhm0

    predicted: dict = {}

    def _would_find(sigma: float) -> int:
        if sigma not in predicted:
            try:
                import cv2
                above = ((sub_s > np.float32(sigma * rms)) & ~mask).view(np.uint8)
                _n, _lab, stats, _cen = cv2.connectedComponentsWithStats(above, connectivity=8)
                predicted[sigma] = int((stats[1:, cv2.CC_STAT_AREA] >= 5).sum())
            except Exception:
                predicted[sigma] = 0
        return predicted[sigma]

    ladder = list(_STAR_SIGMAS)
    while _would_find(ladder[0]) > _STAR_CALL_CAP and ladder[0] < 6400.0:
        ladder.insert(0, 2.0 * ladder[0])

    found = None
    fwhm0 = 0.0
    last = None                       # (sigma, usable stars) of the last rung run
    for sigma in ladder:
        high = sigma > _STAR_SIGMA_BASE
        if high and last is not None and last[1] * last[0] / sigma < _STAR_ENOUGH:
            continue
        if (found is not None and len(found) >= _STAR_MIN
                and _would_find(sigma) > _STAR_CALL_CAP):
            break
        _seed_sep_rng()
        try:
            cat, shape_fwhm = _usable(sep.extract(sub_s, float(sigma), err=rms, mask=mask, minarea=5))
        except Exception:
            continue
        last = (sigma, len(cat))
        if found is None or len(cat) > len(found):
            found, fwhm0 = cat, shape_fwhm
        if len(found) >= (_STAR_ENOUGH if high else 3 * _STAR_MIN):
            break
    if found is None or len(found) < _STAR_MIN:
        return None
    x = np.ascontiguousarray(found["x"], dtype=np.float64)
    y = np.ascontiguousarray(found["y"], dtype=np.float64)

    def _clear(radius: float) -> np.ndarray:
        return _clear_at(x, y, radius)

    try:
        rmax = np.full(x.shape, max(8.0, 3.0 * fwhm0))
        hfr_s, flag_s = sep.flux_radius(sub_s, x, y, rmax, 0.5, subpix=5)
        hfr_l, flag_l = sep.flux_radius(sub_l, x, y, rmax, 0.5, subpix=5)
        ok = ((flag_s == 0) & (flag_l == 0) & np.isfinite(hfr_s) & np.isfinite(hfr_l)
              & (hfr_s > 0) & (hfr_l > 0))
        if int(ok.sum()) < _STAR_MIN:
            return None
        # Half-light radius is half the FWHM for a Gaussian.
        fwhm = 2.0 * float(np.median(np.maximum(hfr_s[ok], hfr_l[ok])))
        radius = max(3.0, _STAR_APERTURE * fwhm)
        r_in = radius + 2.0
        r_out = r_in + max(4.0, 2.0 * fwhm)
        keep = _clear(r_out)
        x, y = x[keep], y[keep]
    except Exception:
        return None
    if x.size < _STAR_MIN:
        return None
    return {"x": x, "y": y, "r": float(radius), "annulus": (float(r_in), float(r_out)),
            "fwhm": float(fwhm)}


def _star_ratio(long_ch: np.ndarray, short_ch: np.ndarray,
                stars: dict) -> tuple[float, int, float] | None:
    """Clipped median of long/short star flux, the star count, and its spread."""
    try:
        import sep
    except Exception:
        return None
    long32 = _finite32(long_ch)
    short32 = _finite32(short_ch)
    err_l = _noise_sigma(long32)
    err_s = _noise_sigma(short32)
    if not (err_l > 0.0 and err_s > 0.0):
        return None
    x, y, radius, annulus = stars["x"], stars["y"], stars["r"], stars["annulus"]
    try:
        f_l, e_l, g_l = sep.sum_circle(long32, x, y, radius, err=err_l, bkgann=annulus, subpix=5)
        f_s, e_s, g_s = sep.sum_circle(short32, x, y, radius, err=err_s, bkgann=annulus, subpix=5)
    except Exception:
        return None
    ok = (g_l == 0) & (g_s == 0)
    ok &= np.isfinite(f_l) & np.isfinite(f_s) & (f_l > 0.0) & (f_s > 0.0)
    ok &= (f_l >= _STAR_SNR * e_l) & (f_s >= _STAR_SNR * e_s)
    count = int(ok.sum())
    if count < _STAR_MIN:
        return None
    ratios = (np.asarray(f_l[ok], dtype=np.float64) / np.asarray(f_s[ok], dtype=np.float64))
    gain = float(_clipped_median(ratios))
    if not (np.isfinite(gain) and gain > 0.0):
        return None
    spread = float(1.4826 * np.median(np.abs(ratios - gain)) / gain)
    return gain, count, spread


def _pixel_ratio(long_ch: np.ndarray, short_ch: np.ndarray,
                 usable: np.ndarray) -> tuple[float, int] | None:
    """Flux ratio over the pixels well above the sky in the short frame.

    For a frame without enough stars. Only pixels at least _PIXEL_SNR sigma
    over the short frame's sky are used, so its noise cannot choose them, and
    the scale is a ratio of sums rather than a median of noisy per-pixel
    ratios. The sky reference is the faint 40 % of the long frame, read at
    the same pixels in both.
    """
    xs, ys = _sample_valid(usable, short_ch, long_ch)
    if xs.size < 64:
        return None
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    faint = ys <= float(np.percentile(ys, 40))
    if int(faint.sum()) < 16:
        return None
    x_sky = float(np.median(xs[faint]))
    y_sky = float(np.median(ys[faint]))
    sigma = _noise_sigma(short_ch)
    if not sigma > 0.0:
        return None
    bright = usable & ((short_ch - np.float32(x_sky)) >= np.float32(_PIXEL_SNR * sigma))
    count = int(bright.sum())
    if count < 64:
        return None
    num = float(np.sum(long_ch[bright], dtype=np.float64)) - count * y_sky
    den = float(np.sum(short_ch[bright], dtype=np.float64)) - count * x_sky
    if not (den > 0.0 and num > 0.0):
        return None
    return num / den, count


def _measure_gain(long_ch: np.ndarray, short_ch: np.ndarray, usable: np.ndarray,
                  stars: dict | None) -> dict | None:
    """``long ≈ scale * short + offset`` for one channel, and how it was measured.

    The offset is the median of ``long - scale * short`` over the usable
    pixels: whatever pedestal and sky difference the two frames have. With
    the scale fixed first it cannot trade against it.
    """
    scale = None
    count = 0
    spread = None
    method = None
    if stars is not None:
        star = _star_ratio(long_ch, short_ch, stars)
        if star is not None:
            scale, count, spread = star
            method = "stars"
    if method is None:
        pix = _pixel_ratio(long_ch, short_ch, usable)
        if pix is not None:
            scale, count = pix
            method = "pixels"
    xs, ys = _sample_valid(usable, short_ch, long_ch)
    if xs.size < 64:
        return None
    if method is None:
        fit = _fit_scale(xs, ys)
        if fit is None:
            return None
        scale, count, method = float(fit[0]), int(xs.size), "fit"
    if not (np.isfinite(scale) and scale > 0.0):
        return None
    resid = np.asarray(ys, dtype=np.float64) - float(scale) * np.asarray(xs, dtype=np.float64)
    offset = float(np.median(resid))
    return {"scale": float(scale), "offset": offset, "method": method,
            "count": int(count), "spread": spread}


def _usable_pixels(long_hwc: np.ndarray, short_hwc: np.ndarray, threshold: float,
                   clipped: np.ndarray | None = None,
                   recovered: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``(invalid, usable)`` maps shared by every channel.

    ``invalid`` is what no measurement may touch: empty pixels (0.0 is
    no-data), anything within _LINEAR_CEILING of the threshold in either
    frame, and the still-clipped cores, grown by two pixels. In the long
    frame, pixels ``recovered`` by an earlier, shorter frame are real data
    above the threshold and stay usable.
    """
    ceiling = np.float32(_LINEAR_CEILING * float(threshold))
    near = _any_channel(long_hwc, lambda ch: ch >= ceiling)
    if recovered is not None:
        near &= ~recovered
    if clipped is not None:
        near |= clipped
    near |= _any_channel(short_hwc, lambda ch: ch >= ceiling)
    near = _grow(near, iterations=2)
    empty = _any_channel(long_hwc, lambda ch: ~np.isfinite(ch) | (ch == 0.0))
    empty |= _any_channel(short_hwc, lambda ch: ~np.isfinite(ch) | (ch == 0.0))
    invalid = near | empty
    usable = ~invalid
    for c in range(short_hwc.shape[2]):
        usable &= short_hwc[..., c] > -0.05
    return invalid, usable


_RETRY_SHARE = 0.10          # share of the shared pixels the lowest suggestion opens up
_RETRY_MIN = 4096            # ... and never fewer usable pixels than this
_RETRY_MAX = 1.20            # the dialog's threshold spin box maximum
_RETRY_STEPS = 4             # thresholds tried, evenly from that lowest one to the clip


def suggest_threshold(long_hwc: np.ndarray, short_hwc: np.ndarray, threshold: float, *,
                      peak: float | None = None,
                      recovered: np.ndarray | None = None) -> float | None:
    """The lowest higher binarizing threshold the scale can be measured at, or None.

    _usable_pixels drops every pixel at or above _LINEAR_CEILING times the
    threshold in either frame, and the cores at or above it, so LOWERING the
    threshold only shrinks what the scale is measured on: raising it is the
    one direction that helps. Opening the sky alone is not enough, though:
    on a bright sky the first threshold that frees it still leaves every
    star core above the ceiling, and the pixel fit on sky noise returns
    nonsense (0.45 for a true 8 on a synthetic pair with its sky at 0.76). So
    the candidates run evenly from the threshold that puts the ceiling at
    the _RETRY_SHARE quantile of the brighter frame (over the pixels both
    frames hold) up to ``peak``, the long frame's clip, so its clipped cores
    still reach the threshold and are still replaced. The first at which
    every channel measures from stars or bright pixels wins. None when none
    does: the frames share too little unclipped signal at any threshold.
    """
    thr = float(threshold)
    nch = int(long_hwc.shape[2])
    empty = _any_channel(long_hwc, lambda ch: ~np.isfinite(ch) | (ch == 0.0))
    empty |= _any_channel(short_hwc, lambda ch: ~np.isfinite(ch) | (ch == 0.0))
    shared = ~empty
    n = int(shared.sum())
    if n < _RETRY_MIN:
        return None
    long_top = _channel_max(long_hwc)
    if peak is None:
        peak = float(long_top[shared].max())
    brighter = np.maximum(long_top, _channel_max(short_hwc))[shared]
    level = float(np.quantile(brighter, min(1.0, max(_RETRY_SHARE, _RETRY_MIN / n))))
    lo = float(np.ceil(100.0 * level / _LINEAR_CEILING - 1e-6)) / 100.0
    lo = max(lo, float(np.floor(100.0 * thr + 1e-6)) / 100.0 + 0.01)
    hi = min(_RETRY_MAX, float(np.floor(100.0 * float(peak) + 1e-6)) / 100.0)
    if not (np.isfinite(hi) and hi >= lo):
        return None
    ladder = sorted({round(lo + (hi - lo) * k / (_RETRY_STEPS - 1), 2)
                     for k in range(_RETRY_STEPS)})
    lums: list = []

    def _measures(cand: float) -> bool:
        clipped = _any_channel(long_hwc, lambda ch: ch >= cand)
        invalid, usable = _usable_pixels(long_hwc, short_hwc, cand, clipped=clipped,
                                         recovered=recovered)
        if int(usable.sum()) < _RETRY_MIN:
            return False
        if not lums:
            lums.extend((_luminance_plane(long_hwc), _luminance_plane(short_hwc)))
        stars = _star_set(lums[0], lums[1], invalid)
        fits = [_measure_gain(long_hwc[..., c], short_hwc[..., c], usable, stars)
                for c in range(nch)]
        return all(fit is not None and fit["method"] != "fit" for fit in fits)

    failed = None
    for cand in ladder:
        if not _measures(cand):
            failed = cand
            continue
        # Halve the step it was found in twice, so the suggestion stays as
        # low as it can: every 0.01 higher can leave another core unreplaced.
        for _ in range(2):
            mid = round(0.5 * (failed + cand), 2) if failed is not None else cand
            if not (failed is not None and failed < mid < cand):
                break
            if _measures(mid):
                cand = mid
            else:
                failed = mid
        return float(cand)
    return None


def _any_channel(hwc: np.ndarray, test) -> np.ndarray:
    """``np.any(test(hwc), axis=2)``, one channel at a time.

    numpy reduces over a short last axis slowly: on a 47 Mpx colour frame
    np.any(..., axis=2) took 0.95 s where this takes 0.31 s, and the two
    _usable_pixels calls alone were 11 s of a 28 s composition.
    """
    out = np.asarray(test(hwc[..., 0]), dtype=bool)
    for c in range(1, hwc.shape[2]):
        out |= test(hwc[..., c])
    return out


def _luminance_plane(hwc: np.ndarray) -> np.ndarray:
    if hwc.shape[2] == 1:
        return hwc[..., 0]
    # Same sum and division as hwc.mean(axis=2, dtype=float32), so the same
    # bits, a channel at a time (3.5x faster; see _any_channel).
    total = hwc[..., 0].astype(np.float32)
    for c in range(1, hwc.shape[2]):
        total += hwc[..., c]
    total /= np.float32(hwc.shape[2])
    return total


def _channel_max(hwc: np.ndarray) -> np.ndarray:
    """``hwc.max(axis=2)``, a channel at a time (9x faster)."""
    top = hwc[..., 0].astype(np.float32)
    for c in range(1, hwc.shape[2]):
        np.maximum(top, hwc[..., c], out=top)
    return top


def _cores_clipped_below(long_max: np.ndarray, predicted: np.ndarray, soft: np.ndarray,
                         threshold: float) -> tuple[int, float] | None:
    """Clipped cores the threshold missed: ``(how many, lowest top)``, or None.

    A stack has no single clip level. Each sub is scaled before averaging, so
    a star saturated in some subs flattens wherever their scaled clips land:
    Frank's M57 OIII 900 s master has cores flat from 0.73 to 1.0, and the
    0.73 one is 12 % under what the 60 s frame says. A core counts when its
    top is flat (3+ pixels within 0.5 % of its peak) AND the short frame puts
    it at least 10 % higher. Flatness alone would take in a galaxy core; the
    ratio alone would take in every star of a long frame that is merely
    softer, since a softer star has a lower peak.
    """
    thr = float(threshold)
    cand = (long_max >= 0.5 * thr) & (long_max < thr) & (soft < 0.999)
    if not np.any(cand):
        return None
    labels, count = ndi_label(cand)
    if count == 0:
        return None
    ids = labels[cand]
    values = long_max[cand]
    # Per-core peak over the candidate pixels only. scipy's labelled maximum
    # sorts the whole label image: 4 s on a 16 Mpx frame.
    peaks = np.zeros(count + 1, dtype=np.float64)
    np.maximum.at(peaks, ids, values)
    on_top = values >= 0.995 * peaks[ids]
    top_ids = ids[on_top]
    ratio = values[on_top] / np.maximum(predicted[cand][on_top], 1e-9)
    n_top = np.bincount(top_ids, minlength=count + 1)
    mean_ratio = np.bincount(top_ids, weights=ratio, minlength=count + 1) / np.maximum(n_top, 1)
    hit = (n_top >= 3) & (mean_ratio < 0.9)
    hit[0] = False
    if not np.any(hit):
        return None
    return int(hit.sum()), float(peaks[hit].min())


def measure_relative_exposure(planes: list[np.ndarray],
                              threshold: float = 0.8, *,
                              star_sets: dict | None = None) -> list[float | None]:
    """Relative exposure of each frame, measured from its own pixels.

    Normalised so the first frame is 1.0; a frame that collected twice the
    signal comes back as 2.0. None where no usable fit was possible.

    This is the same quantity the composition itself needs -- it measures
    ``long = scale * short + offset`` and scales the short frame up by it --
    so measuring the order costs nothing conceptually new, and it is right
    even when the headers are missing, wrong, or disagree about units.
    Clipped pixels are excluded from both frames: a saturated core carries
    no ratio information, only the clip level.

    Stars first (see _measure_gain). The pixel fit used to decide this on its
    own, and on Frank's Cat's Eye OIII pair it read the 30 s master as 1.39x
    the 600 s one, so the short frame became the base whatever the headers
    said.
    """
    hwcs = [p if p.ndim == 3 else np.asarray(p)[..., None] for p in planes]
    if not hwcs:
        return []
    flats = [_luminance_plane(p) for p in hwcs]
    pivot = flats[0]
    out: list[float | None] = [1.0]
    for index, (hwc, other) in enumerate(zip(hwcs[1:], flats[1:]), start=1):
        invalid, usable = _usable_pixels(hwcs[0], hwc, threshold)
        usable &= pivot > -0.05
        if int(usable.sum()) < 64:
            out.append(None)
            continue
        stars = _star_set(pivot, other, invalid)
        if star_sets is not None:
            # compose_hdr reuses these for its first step when the base stays put.
            star_sets[index] = stars
        measured = _measure_gain(pivot, other, usable, stars)
        if measured is not None and measured["method"] != "fit":
            # pivot = scale * other: a frame with twice the signal reads 2.0.
            out.append(1.0 / measured["scale"])
            continue
        # Last resort: fit it both ways round and take the geometric mean.
        #
        # A single ordinary fit is biased by the noise in whatever sits on
        # its x axis: the slope is pulled toward zero, which makes the
        # NOISIER frame look longer than it is. That is the one direction
        # that matters, because it pushes the shortest frame toward the base
        # position. The two biases are reciprocal, so their geometric mean
        # (the reduced-major-axis slope) cancels them to first order.
        xs, ys = _sample_valid(usable, other, pivot)
        if xs.size < 64:
            out.append(None)
            continue
        forward = _fit_scale(xs, ys)        # pivot = a * other + b   -> 1/a
        backward = _fit_scale(ys, xs)       # other = c * pivot + d   ->  c
        ratios = []
        if forward is not None and np.isfinite(forward[0]) and forward[0] > 1e-6:
            ratios.append(1.0 / float(forward[0]))
        if backward is not None and np.isfinite(backward[0]) and backward[0] > 1e-6:
            ratios.append(float(backward[0]))
        if not ratios:
            out.append(None)
            continue
        out.append(float(np.exp(np.mean(np.log(ratios)))))
    return out


def hdr_order(planes: list[np.ndarray], *, threshold: float = 0.8,
              exposures: list | None = None,
              star_sets: dict | None = None) -> tuple[list[int], dict]:
    """Indices of ``planes`` from longest exposure to shortest.

    Measurement decides. Header exposure times only place frames the fit
    could not measure, and a frame with neither keeps its given position at
    the end of the list -- it cannot be trusted as the base, which is the one
    position where being wrong ruins the result.

    Frames within ``_ORDER_TIE`` of each other are treated as equal and keep
    the order they were given, so two takes of the same length (or a view and
    its duplicate) do not shuffle on measurement noise.
    """
    n = len(planes)
    if n < 2:
        return list(range(n)), {"measured": [1.0] * n, "source": "single"}

    measured = measure_relative_exposure(planes, threshold, star_sets=star_sets)

    header_rel: list[float | None] = [None] * n
    if exposures:
        vals = []
        for value in list(exposures)[:n]:
            try:
                f = float(value)
            except (TypeError, ValueError):
                f = None
            vals.append(f if (f is not None and np.isfinite(f) and f > 0) else None)
        vals += [None] * (n - len(vals))
        anchor = next((v for v in vals if v is not None), None)
        if anchor:
            header_rel = [None if v is None else v / anchor for v in vals]

    keys: list[float | None] = []
    sources: list[str] = []
    for i in range(n):
        if measured[i] is not None:
            keys.append(float(measured[i]))
            sources.append("measured")
        elif header_rel[i] is not None:
            keys.append(float(header_rel[i]))
            sources.append("header")
        else:
            keys.append(None)
            sources.append("unknown")

    known = [(i, k) for i, k in enumerate(keys) if k is not None]
    unknown = [i for i, k in enumerate(keys) if k is None]

    def _rank(item):
        i, k = item
        # A LOG grid, because "the same length" is a ratio, not a difference:
        # 0.22 and 0.12 are nearly a factor of two apart and must not land in
        # one bucket, while 1.00 and 1.02 must. Within a bucket the header
        # time breaks the tie if there is one, and failing that the sort is
        # stable, so frames keep the order they were given.
        bucket = -round(float(np.log(max(float(k), 1e-9))) / _LOG_TIE)
        hinted = header_rel[i]
        return (bucket, -(float(hinted) if hinted is not None else 0.0))

    order = [i for i, _ in sorted(known, key=_rank)] + unknown
    info = {
        "measured": measured,
        "header_relative": header_rel,
        "keys": keys,
        "sources": sources,
        "order": order,
    }
    return order, info


def compose_hdr(
    images: list[np.ndarray],
    *,
    threshold: float = 0.8,
    growth: int = 1,
    smoothness: float = 7.0,
    names: list[str] | None = None,
    exposures: list | None = None,
    auto_order: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Compose ``images``, longest exposure first.

    The caller does not have to supply them in that order. With
    ``auto_order`` the frames are ranked by their measured relative exposure
    (see :func:`hdr_order`), because getting this wrong is not a subtle
    error: compose the other way round and the short frame becomes the base,
    so there is nothing to recover and the long frame is scaled *down* into
    its own clipped cores. ``exposures`` is an optional list of header times,
    used only where measurement could not decide.

    Returns ``(image, mask, steps)``. ``image`` is linear and within 0-1:
    when the recovered cores push the peak above 1 the whole frame is divided
    by that peak, recorded as ``steps[0]["rescaled_by"]``. That division is
    linear, so it changes no ratio in the image; it only keeps the result
    inside the range the rest of SASpro assumes.
    ``mask`` is the maximum replacement weight, one mask shared by every
    channel. Each step records per-channel ``scales`` / ``offsets`` (``None``
    when that frame had nothing left to replace), and ``methods`` / ``counts``
    / ``spreads``: how each scale was measured ("stars", "pixels" or "fit"),
    on how many stars or pixels, and the stars' relative scatter.
    ``steps[0]`` also carries ``order`` -- the indices of ``images``
    in the order they were actually composed -- plus ``order_names`` and the
    measured ratios, so a caller can report what it did and pick the frame
    the result is based on.
    """
    if len(images) < 2:
        raise HDRCompositionError("HDR composition needs at least two images.")
    threshold = float(threshold)
    if not (0.0 < threshold < 1.5):
        raise HDRCompositionError("Binarizing threshold must be between 0 and 1.5.")

    planes = [_as_hwc(img) for img in images]
    labels = list(names) if names is not None else [f"Image {i + 1}" for i in range(len(planes))]
    if len(labels) != len(planes):
        labels = [f"Image {i + 1}" for i in range(len(planes))]
    planes, size_note, crop_origin = _match_planes(planes, labels)

    order = list(range(len(planes)))
    order_info: dict = {}
    star_sets: dict = {}
    if auto_order and len(planes) > 1:
        order, order_info = hdr_order(planes, threshold=threshold,
                                      exposures=exposures, star_sets=star_sets)
        if order != list(range(len(planes))):
            # Re-match from the new base: _match_planes measures every shift
            # against planes[0] and returns the overlap origin in ITS pixel
            # grid, and that origin is what crops the base document's WCS.
            # Reusing the old one would hand the result a header cropped
            # against a different frame.
            source = [_as_hwc(img) for img in images]
            source = [source[i] for i in order]
            labels = [labels[i] for i in order]
            planes, size_note, crop_origin = _match_planes(source, labels)

    current = planes[0].copy()
    nch = int(current.shape[2])
    # One mask for all channels. A pixel clipped in any channel is rebuilt in
    # every channel from the same frame with the same weight, so its colour
    # is the short frame's colour. Per-channel masks mixed long and short
    # channels inside one pixel, and channels whose cores differ in size
    # ramped at different radii: Rafael's B33 kept a neutral core inside a
    # violet ring that way.
    saturated = _any_channel(current, lambda ch: ch >= threshold)
    combined = np.zeros(current.shape[:2], dtype=np.float32)
    steps: list[dict] = []
    clipped_below = None

    for step_index, (plane, name) in enumerate(zip(planes[1:], labels[1:])):
        if not np.any(saturated):
            steps.append({
                "name": name,
                "scales": [None] * nch,
                "offsets": [None] * nch,
                "methods": [None] * nch,
                "counts": [0] * nch,
                "spreads": [None] * nch,
                "replaced": 0.0,
                "clipped_px": 0,
            })
            continue
        clipped_px = int(np.count_nonzero(saturated))   # for the process console
        invalid, usable = _usable_pixels(current, plane, threshold, clipped=saturated,
                                         recovered=combined >= 0.999)
        if step_index == 0 and order[0] == 0 and order[1] in star_sets:
            # Same pair, same pixels, same masks as the order measurement:
            # detecting again would only cost seconds on a large frame.
            stars = star_sets[order[1]]
        else:
            stars = _star_set(_luminance_plane(current), _luminance_plane(plane), invalid)
        fits = []
        for channel in range(nch):
            fit = _measure_gain(current[..., channel], plane[..., channel], usable, stars)
            if fit is None:
                ch_name = "L" if nch == 1 else "RGB"[channel]
                # Only pixels under _LINEAR_CEILING * threshold in both frames
                # are measured, so a LOWER threshold leaves fewer of them.
                base_top = float(np.nanmax(_channel_max(planes[0])))
                retry = suggest_threshold(current, plane, threshold, peak=base_top,
                                          recovered=combined >= 0.999)
                if retry is not None:
                    raise HDRCompositionError(
                        f"Could not measure a scale factor for {name} ({ch_name}). "
                        f"Only pixels below {_LINEAR_CEILING * threshold:.3f} (90 % of the "
                        "binarizing threshold) in both frames are measured, and too few are. "
                        f"Raise the threshold to {retry:.2f}; a lower one leaves even fewer.",
                        retry_threshold=retry,
                    )
                raise HDRCompositionError(
                    f"Could not measure a scale factor for {name} ({ch_name}). "
                    "The frames share too little unclipped signal, and a higher binarizing "
                    "threshold would not change that: check that they are linear and registered."
                )
            fits.append(fit)
        soft = _feather(saturated, int(growth), float(smoothness))
        predicted = None
        for channel, fit in enumerate(fits):
            long_ch = current[..., channel]
            short_ch = plane[..., channel]
            filled = fit["scale"] * short_ch + fit["offset"]
            # 0.0 is no-data: never paint a core from an empty short pixel.
            filled = np.where(np.isfinite(filled) & (short_ch != 0.0), filled, long_ch)
            if step_index == 0:
                predicted = filled if predicted is None else np.maximum(predicted, filled)
            current[..., channel] = long_ch * (1.0 - soft) + filled * soft
        if step_index == 0 and predicted is not None:
            missed = _cores_clipped_below(_channel_max(planes[0]), predicted, soft, threshold)
            if missed is not None:
                clipped_below = missed
        # A pixel stays saturated only when the shorter frame is clipped there too.
        # Restored signal above `threshold` is real and must be left alone.
        saturated = saturated & _any_channel(plane, lambda ch: ch >= threshold)
        combined = np.maximum(combined, soft)
        replaced = float(soft.mean()) if soft.size else 0.0
        aperture = None                                  # for the process console
        try:
            if stars is not None:
                aperture = (float(stars["r"]), tuple(stars["annulus"]), float(stars["fwhm"]))
        except Exception:
            pass
        steps.append({
            "name": name,
            "scales": [f["scale"] for f in fits],
            "offsets": [f["offset"] for f in fits],
            "methods": [f["method"] for f in fits],
            "counts": [f["count"] for f in fits],
            "spreads": [f["spread"] for f in fits],
            "replaced": replaced,
            "clipped_px": clipped_px,
            "aperture": aperture,
        })
    if steps:
        steps[0]["params"] = {"threshold": threshold, "growth": int(growth),
                              "smoothness": float(smoothness)}
        if clipped_below is not None:
            steps[0]["clipped_below"] = {"cores": clipped_below[0],
                                         "lowest": clipped_below[1]}
        steps[0]["order"] = list(order)
        steps[0]["order_names"] = list(labels)
        if order_info:
            steps[0]["order_measured"] = order_info.get("measured")
            steps[0]["order_sources"] = order_info.get("sources")
    if size_note and steps:
        steps[0]["size_note"] = size_note
        steps[0]["crop_origin"] = (int(crop_origin[0]), int(crop_origin[1]))
        steps[0]["crop_size"] = (int(planes[0].shape[1]), int(planes[0].shape[0]))

    # Bring the peak back to 1.0.
    #
    # The composition really does reconstruct signal above the clip level --
    # that is the entire point of it -- but the rest of SASpro treats 1.0 as
    # full scale, and a view running to 2.6 misbehaves downstream: a
    # statistical stretch of it comes back with negative pixels. One division
    # by the peak costs nothing real. It is linear, so every ratio in the
    # frame survives untouched, and the recovered cores are still there to be
    # pulled out by whatever stretch comes next -- they just no longer sit
    # outside the range every other tool assumes.
    peak = float(np.nanmax(current)) if current.size else 0.0
    if np.isfinite(peak) and peak > 1.0:
        current = current / peak
        if steps:
            steps[0]["rescaled_by"] = peak

    image = current[..., 0] if nch == 1 else current
    return image.astype(np.float32, copy=False), combined, steps


def _doc_name(doc) -> str:
    try:
        name = doc.display_name()
    except Exception:
        name = None
    return name or "Untitled"


def _format_steps(steps: list[dict], nch: int) -> str:
    labels = ["L"] if nch == 1 else ["R", "G", "B"]
    lines = []
    note = next((step.get("size_note") for step in steps if step.get("size_note")), None)
    if note:
        lines.append(str(note))
    for step in steps:
        parts = []
        methods = step.get("methods") or []
        counts = step.get("counts") or []
        for index, label in enumerate(labels):
            scale = step["scales"][index] if index < len(step["scales"]) else None
            offset = step["offsets"][index] if index < len(step["offsets"]) else None
            if scale is None or offset is None:
                parts.append(f"{label} unchanged")
            else:
                parts.append(f"{label} ×{scale:.3f} {offset:+.4f}")
        how = ""
        used = [m for m in methods if m]
        if used:
            if all(m == "stars" for m in used):
                how = f" (from {min(c for m, c in zip(methods, counts) if m)} stars)"
            elif "fit" in used:
                how = " (pixel fit: too few stars or bright pixels to measure)"
            else:
                how = " (from bright pixels: too few stars)"
        lines.append(
            f"{step['name']}: {', '.join(parts)}{how} — "
            f"{100.0 * float(step['replaced']):.2f}% replaced"
        )
    below = steps[0].get("clipped_below") if steps else None
    if below:
        cores = int(below["cores"])
        lowest = float(below["lowest"])
        hint = max(0.05, np.floor(0.97 * lowest * 100.0) / 100.0)
        lines.append(
            f"{cores} clipped core{'s' if cores != 1 else ''} flatten{'' if cores != 1 else 's'} "
            f"below the threshold (lowest at {lowest:.3f}) and "
            f"{'were' if cores != 1 else 'was'} left as {'they are' if cores != 1 else 'it is'}. "
            f"A binarizing threshold of {hint:.2f} rebuilds {'them' if cores != 1 else 'it'}."
        )
    rescaled = next((step.get("rescaled_by") for step in steps
                     if step.get("rescaled_by")), None)
    if rescaled:
        lines.append(
            f"Recovered peak was {float(rescaled):.3f}; the result was divided "
            f"by it to land in 0–1."
        )
    return "\n".join(lines)


def _describe_steps(steps: list[dict], nch: int) -> None:
    """Process-console lines for one committed composition (values from ``steps``)."""
    try:
        from setiastro.saspro.process_console import detail
        if not steps:
            return
        first = steps[0]
        params = first.get("params") or {}
        thr = params.get("threshold")
        labels = ["L"] if nch == 1 else ["R", "G", "B"]
        lines = [
            "out = long·(1 − w) + (k·short + b)·w,  w = smoothstep(1 − min(d/s, 1)),"
            " d = distance to the core (any channel ≥ t) grown by g px",
            "k: clipped median of long/short star aperture flux (S/N ≥ 20 in both);"
            " fallback Σ(long − sky)/Σ(short − sky) over short pixels ≥ 20σ;"
            " b = median(long − k·short) over pixels < 0.9·t in both",
        ]
        names = list(first.get("order_names") or [])
        order = list(first.get("order") or [])
        measured = first.get("order_measured")
        sources = first.get("order_sources")
        chain = names
        try:
            if measured and order and len(names) == len(order) and measured[order[0]]:
                base = float(measured[order[0]])
                chain = []
                for nm, i in zip(names, order):
                    m = measured[i]
                    src = (sources[i] if sources and i < len(sources) else "")
                    if m is None:
                        chain.append(f"{nm} ({src or 'unmeasured'})")
                    else:
                        chain.append(f"{nm} ({float(m) / base:.4g}×)")
        except Exception:
            chain = names
        head = []
        if thr is not None:
            head.append(f"t {float(thr):.3f}")
        if "growth" in params:
            head.append(f"g {int(params['growth'])} px")
        if "smoothness" in params:
            head.append(f"s {float(params['smoothness']):.1f} px")
        if head:
            lines.append(" · ".join(head))
        if chain:
            lines.append("order, longest first (relative exposure): " + " ← ".join(chain))
        if first.get("size_note"):
            lines.append(str(first["size_note"]))
        for step in steps:
            ap = step.get("aperture")
            npx = step.get("clipped_px")
            hdr = f"{step.get('name', '?')}:"
            if npx is not None:
                hdr += f" {int(npx):,} px still clipped"
            if ap and any(m == "stars" for m in (step.get("methods") or [])):
                r, ann, fw = ap
                hdr += (f" · aperture r {float(r):.1f} px (FWHM {float(fw):.2f}),"
                        f" sky annulus {float(ann[0]):.1f}–{float(ann[1]):.1f} px")
            hdr += f" · replaced {100.0 * float(step.get('replaced', 0.0)):.2f} % (mean w)"
            lines.append(hdr)
            scales = step.get("scales") or []
            offsets = step.get("offsets") or []
            methods = step.get("methods") or []
            counts = step.get("counts") or []
            spreads = step.get("spreads") or []
            for ci, lab in enumerate(labels):
                k = scales[ci] if ci < len(scales) else None
                b = offsets[ci] if ci < len(offsets) else None
                if k is None or b is None:
                    lines.append(f"  {lab}: unchanged (nothing left clipped)")
                    continue
                meth = methods[ci] if ci < len(methods) else None
                n = int(counts[ci]) if ci < len(counts) and counts[ci] is not None else 0
                if meth == "stars":
                    sp = spreads[ci] if ci < len(spreads) else None
                    how = f"{n:,} stars" + (f", spread {100.0 * float(sp):.1f} %" if sp is not None else "")
                elif meth == "pixels":
                    how = f"{n:,} pixels ≥ 20σ"
                else:
                    how = f"sky-referenced pixel fit, {n:,} px"
                lines.append(f"  {lab}: k = {float(k):.5g}   b = {float(b):+.5f}   ({how})")
        below = first.get("clipped_below")
        if below:
            lines.append(f"{int(below['cores']):,} clipped core(s) flatten below t"
                         f" (lowest {float(below['lowest']):.3f}) and were left as they are")
        peak = first.get("rescaled_by")
        if peak:
            lines.append(f"recovered peak {float(peak):.5g} → result ÷ {float(peak):.5g} to land in 0–1")
        detail(*lines)
    except Exception:
        pass


def _copied_header(header):
    if header is None:
        return None
    if isinstance(header, dict):
        return copy.deepcopy(header)
    if hasattr(header, "copy"):
        try:
            return header.copy()
        except Exception:
            return header
    return header


def _shift_keyword_map(header, x0: int, y0: int, width: int, height: int) -> None:
    for key, delta in (("CRPIX1", x0), ("CRPIX2", y0)):
        if key not in header:
            continue
        try:
            header[key] = float(header[key]) - float(delta)
        except (TypeError, ValueError):
            pass
    try:
        header["NAXIS1"] = int(width)
        header["NAXIS2"] = int(height)
    except Exception:
        pass


def _shift_xisf_keywords(keywords, x0: int, y0: int, width: int, height: int) -> None:
    def entry_for(key):
        entry = keywords.get(key)
        if isinstance(entry, list) and entry:
            entry = entry[0]
        if isinstance(entry, dict) and "value" in entry:
            return entry
        return None

    for key, delta in (("CRPIX1", x0), ("CRPIX2", y0)):
        entry = entry_for(key)
        if entry is None:
            continue
        try:
            entry["value"] = float(entry["value"]) - float(delta)
        except (TypeError, ValueError):
            pass
    for key, value in (("NAXIS1", int(width)), ("NAXIS2", int(height))):
        entry = entry_for(key)
        if entry is not None:
            entry["value"] = value


def crop_header(header, x0: int, y0: int, width: int, height: int):
    """Header for a crop whose origin in the parent image is ``(x0, y0)``.

    CRPIX moves with the origin. CRVAL and the CD matrix stay. The input is
    left unchanged.
    """
    copied = _copied_header(header)
    if isinstance(copied, dict):
        keywords = copied.get("FITSKeywords") or copied.get("fits_keywords")
        if isinstance(keywords, dict):
            _shift_xisf_keywords(keywords, x0, y0, width, height)
        else:
            _shift_keyword_map(copied, x0, y0, width, height)
        return copied
    if copied is not None and hasattr(copied, "keys"):
        _shift_keyword_map(copied, x0, y0, width, height)
    return copied


def publish_hdr_composition(
    main_window,
    dm,
    base,
    result: np.ndarray,
    mask: np.ndarray,
    steps: list[dict],
    *,
    open_mask: bool = False,
) -> str | None:
    """Create the HDR result document (and optional mask). Returns the summary log."""
    if dm is None or not hasattr(dm, "create_document"):
        return None
    meta = dict(getattr(base, "metadata", None) or {})
    meta.pop("file_path", None)
    meta.pop("file_name", None)
    crop = None
    if steps and "crop_origin" in steps[0] and "crop_size" in steps[0]:
        origin = steps[0]["crop_origin"]
        size = steps[0]["crop_size"]
        crop = (int(origin[0]), int(origin[1]), int(size[0]), int(size[1]))
    for key in ("original_header", "fits_header", "wcs_header", "header"):
        header = meta.get(key)
        if header is None:
            continue
        if crop is None:
            meta[key] = _copied_header(header)
        else:
            meta[key] = crop_header(header, crop[0], crop[1], crop[2], crop[3])
    header = meta.get("original_header")
    if hasattr(header, "add_history"):
        try:
            header.add_history("SASpro HDR Composition")
        except Exception:
            pass
    nch = 1 if result.ndim == 2 else int(result.shape[2])
    meta["display_name"] = "HDR Composition"
    meta["bit_depth"] = "32-bit floating point"
    meta["is_mono"] = result.ndim == 2
    meta["source"] = "HDR Composition"
    doc = dm.create_document(result, metadata=meta, name="HDR Composition")
    if hasattr(main_window, "_spawn_subwindow_for"):
        main_window._spawn_subwindow_for(doc)
    if open_mask:
        mask_meta = {
            "display_name": "HDR Composition Mask",
            "bit_depth": "32-bit floating point",
            "is_mono": True,
            "source": "HDR Composition mask",
        }
        mask_doc = dm.create_document(
            mask, metadata=mask_meta, name="HDR Composition Mask",
        )
        if hasattr(main_window, "_spawn_subwindow_for"):
            main_window._spawn_subwindow_for(mask_doc)
    summary = _format_steps(steps, nch)
    _describe_steps(steps, nch)
    if hasattr(main_window, "_log"):
        try:
            main_window._log("HDR Composition → new view 'HDR Composition'\n" + summary)
        except Exception:
            pass
    return summary


class _ComposeJob(QThread):
    """compose_hdr off the GUI thread: tens of seconds on a large colour frame.

    No parent: started with thread_keeper.start_owned_thread, so the dialog
    may close mid-run. ``ready`` carries ``(image, mask, steps)``, or
    ``{"error": text, "expected": bool}`` when it raised. Its SEP calls still
    hold the GIL, each for at most a few seconds (see _STAR_CALL_CAP).
    """
    ready = pyqtSignal(object)

    def __init__(self, images: list, kwargs: dict):
        super().__init__(None)
        self._images = images
        self._kwargs = kwargs

    def run(self):
        try:
            out = compose_hdr(self._images, **self._kwargs)
        except HDRCompositionError as exc:
            out = {"error": str(exc), "expected": True,
                   "retry_threshold": getattr(exc, "retry_threshold", None)}
        except Exception as exc:
            logging.getLogger(__name__).exception("HDR Composition failed")
            out = {"error": str(exc), "expected": False}
        self._images = self._kwargs = None
        self.ready.emit(out)


class HDRCompositionDialog(QDialog):
    """Pick two or more open linear views. The top of the list is the longest exposure."""

    def __init__(self, main_window):
        super().__init__(main_window)
        self.setWindowTitle(self.tr("HDR Composition"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        try:
            self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        except Exception:
            pass
        self.mw = main_window
        self.dm = getattr(main_window, "doc_manager", None) or getattr(main_window, "dm", None)
        self._settings = QSettings()

        root = QVBoxLayout(self)
        root.addWidget(QLabel(self.tr(
            "Add the views to combine, in any order \u2014 the longest exposure is "
            "worked out from the frames themselves. "
            "They must already be registered and still linear. "
            "A frame a pixel or two larger is kept where the pixels still line up."
        )))

        pick = QHBoxLayout()
        self.cb_available = QComboBox()
        self.cb_available.setMinimumWidth(220)
        self.btn_add = QPushButton(self.tr("Add"))
        self.btn_remove = QPushButton(self.tr("Remove"))
        self.btn_refresh = QPushButton(self.tr("Refresh"))
        pick.addWidget(self.cb_available, 1)
        pick.addWidget(self.btn_add)
        pick.addWidget(self.btn_remove)
        pick.addWidget(self.btn_refresh)
        root.addLayout(pick)
        self.cb_available.setToolTip(self.tr(
            "Open images not yet in the list below, with the exposure time read from each header. "
            "Pick one and click Add."))
        self.btn_add.setToolTip(self.tr("Add the image chosen at left to the list of images to combine."))
        self.btn_remove.setToolTip(self.tr("Take the selected row out of the list."))
        self.btn_refresh.setToolTip(self.tr("Update the image list after you open or close an image."))

        self.list = QListWidget()
        self.list.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.list.setMinimumHeight(180)
        self.list.setToolTip(self.tr(
            "Images to combine. Order does not matter: Apply measures which is the longest exposure "
            "and re-orders this list to show what it used."))
        root.addWidget(self.list, 1)
        # An image's ⧉ tab dropped on the picker selects it there; dropped on
        # the list or on Add, it is added as Add would add it.
        install_combo_view_drop(self.cb_available, repopulate=self._refresh_available)
        for widget in (self.list, self.btn_add):
            install_view_drop(widget, self._add_dropped_view,
                              accept=lambda dv: self._offered_doc(dv) is not None)

        row = QHBoxLayout()
        self.btn_sort = QPushButton(self.tr("Sort by exposure"))
        self.btn_up = QPushButton(self.tr("Up"))
        self.btn_down = QPushButton(self.tr("Down"))
        self.btn_sort.setToolTip(self.tr(
            "Sort the list by header exposure time, longest first. Apply measures the order itself; "
            "the list order only breaks ties."))
        self.btn_up.setToolTip(self.tr(
            "Move the selected row up. Apply measures the order itself; the list order only breaks ties."))
        self.btn_down.setToolTip(self.tr(
            "Move the selected row down. Apply measures the order itself; the list order only breaks ties."))
        for button in (self.btn_sort, self.btn_up, self.btn_down):
            row.addWidget(button)
        row.addStretch(1)
        root.addLayout(row)

        form = QFormLayout()
        self.sp_threshold = QDoubleSpinBox()
        self.sp_threshold.setRange(0.05, 1.20)
        self.sp_threshold.setDecimals(3)
        self.sp_threshold.setSingleStep(0.01)
        self.sp_threshold.setValue(0.800)
        self.sp_threshold.setToolTip(self.tr(
            "Pixels at or above this value in the long exposure are treated as saturated "
            "and replaced. Lower it when cores clip below 0.8."
        ))
        form.addRow(self.tr("Binarizing threshold:"), self.sp_threshold)

        self.sp_growth = QSpinBox()
        self.sp_growth.setRange(0, 64)
        self.sp_growth.setValue(1)
        self.sp_growth.setToolTip(self.tr(
            "Dilate the saturated mask by this many pixels so blooming just outside "
            "the clip is replaced too."
        ))
        form.addRow(self.tr("Mask growth (px):"), self.sp_growth)

        self.sp_smooth = QDoubleSpinBox()
        self.sp_smooth.setRange(0.0, 64.0)
        self.sp_smooth.setDecimals(1)
        self.sp_smooth.setSingleStep(0.5)
        self.sp_smooth.setValue(7.0)
        self.sp_smooth.setToolTip(self.tr(
            "Width, in pixels, of the blend between the long exposure and the "
            "scaled short exposure. The core of the mask stays fully replaced."
        ))
        form.addRow(self.tr("Mask smoothness (px):"), self.sp_smooth)

        self.chk_mask = QCheckBox(self.tr("Also open the replacement mask"))
        self.chk_mask.setToolTip(self.tr(
            "Also open a mono view that is white where the short exposures were used, to check that "
            "the threshold caught the cores you care about."))
        form.addRow(self.chk_mask)
        for widget in (self.sp_threshold, self.sp_growth, self.sp_smooth):
            lab = form.labelForField(widget)
            if lab is not None:
                lab.setToolTip(widget.toolTip())
        root.addLayout(form)

        self._status_hint = self.tr(
            "The result stays linear and in the 0\u20131 range. Autostretch shows the recovered cores."
        )
        self.lbl_status = QLabel(self._status_hint)
        self.lbl_status.setWordWrap(True)
        self._apply_thread = None        # the running _ComposeJob
        self._apply_job = None           # (docs, open_mask, preset) it was started with
        self._close_after_apply = None   # close requested while Apply ran
        root.addWidget(self.lbl_status)

        buttons = QDialogButtonBox()
        self.btn_apply = buttons.addButton(self.tr("Apply"), QDialogButtonBox.ButtonRole.AcceptRole)
        self.btn_apply.setToolTip(self.tr(
            "Combine the listed images into a new view named HDR Composition. The inputs are not changed."))
        self.btn_reset = make_reset_button(self)
        buttons.addButton(self.btn_reset, QDialogButtonBox.ButtonRole.ActionRole)
        self.btn_reset.clicked.connect(self._reset_to_factory)
        self.btn_close = buttons.addButton(self.tr("Close"), QDialogButtonBox.ButtonRole.RejectRole)
        self.btn_help = make_help_button("hdr_composition", self)
        self.btn_close.clicked.connect(self.reject)
        self.btn_apply.clicked.connect(self._apply)

        drag_row = QHBoxLayout()
        try:
            from setiastro.saspro.shortcuts import PresetDragHandle
            from setiastro.saspro.resources import hdrcomposition_path
            from PyQt6.QtGui import QIcon
            self.preset_drag_handle = PresetDragHandle(
                "hdr_composition", self.get_preset,
                icon=QIcon(hdrcomposition_path),
                tooltip=self.tr("Drag onto a view to run HDR Composition headlessly, "
                        "or onto the shortcut canvas to save these settings."),
                parent=self,
            )
            drag_row.addWidget(self.preset_drag_handle)
        except Exception:
            self.preset_drag_handle = None
        drag_row.addStretch(1)
        drag_row.addWidget(self.btn_help)
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        btn_row.addWidget(buttons)
        root.addLayout(btn_row)
        root.addLayout(drag_row)        # grip + help: their own row at the bottom

        self.btn_add.clicked.connect(self._add_selected)
        self.btn_remove.clicked.connect(self._remove_selected)
        self.btn_refresh.clicked.connect(self._refresh_available)
        self.btn_sort.clicked.connect(self._sort_by_exposure)
        self.btn_up.clicked.connect(lambda: self._move(-1))
        self.btn_down.clicked.connect(lambda: self._move(1))

        # Factory defaults for Reset, before the saved values load. The view
        # picker and the list of chosen views stay.
        self._factory = snapshot_controls(self, exclude=(self.cb_available,))
        self._restore()
        self._refresh_available()
        for widget in (self.sp_threshold, self.sp_growth, self.sp_smooth):
            widget.valueChanged.connect(lambda *_: self._save())
        self.chk_mask.toggled.connect(lambda *_: self._save())

    def _k(self, key: str) -> str:
        return f"hdr_composition/{key}"

    def _restore(self):
        s = self._settings
        try:
            self.sp_threshold.setValue(float(s.value(self._k("threshold"), 0.8)))
            self.sp_growth.setValue(int(s.value(self._k("growth"), 1)))
            self.sp_smooth.setValue(float(s.value(self._k("smoothness"), 7.0)))
            self.chk_mask.setChecked(s.value(self._k("open_mask"), False, type=bool))
        except Exception:
            pass

    def _reset_to_factory(self):
        restore_controls(self._factory)     # each control saves on change

    def _save(self):
        s = self._settings
        s.setValue(self._k("threshold"), float(self.sp_threshold.value()))
        s.setValue(self._k("growth"), int(self.sp_growth.value()))
        s.setValue(self._k("smoothness"), float(self.sp_smooth.value()))
        s.setValue(self._k("open_mask"), bool(self.chk_mask.isChecked()))

    def _open_docs(self) -> list:
        docs = []
        if self.dm is not None:
            docs = list(getattr(self.dm, "_docs", []) or [])
        if not docs and hasattr(self.mw, "_list_open_docs"):
            try:
                docs = list(self.mw._list_open_docs())
            except Exception:
                docs = []
        out = []
        for doc in docs:
            image = getattr(doc, "image", None)
            if image is None:
                continue
            try:
                _as_hwc(image)
            except HDRCompositionError:
                continue
            out.append(doc)
        return out

    def _chosen_ids(self) -> set[int]:
        ids = set()
        for row in range(self.list.count()):
            doc = self.list.item(row).data(_ROLE_DOC)
            if doc is not None:
                ids.add(id(doc))
        return ids

    def _refresh_available(self):
        """Refill the picker. Views already added stay out of it."""
        chosen = self._chosen_ids()
        current = self.cb_available.currentData()
        self.cb_available.blockSignals(True)
        self.cb_available.clear()
        for doc in self._open_docs():
            if id(doc) in chosen:
                continue
            exp = exposure_seconds(doc)
            suffix = f"{exp:.1f} s" if exp is not None else self.tr("exposure unknown")
            self.cb_available.addItem(f"{_doc_name(doc)}  —  {suffix}", userData=doc)
        if current is not None:
            for index in range(self.cb_available.count()):
                if self.cb_available.itemData(index) is current:
                    self.cb_available.setCurrentIndex(index)
                    break
        self.cb_available.blockSignals(False)
        self._drop_closed_views()

    def _open_images_via_main(self):
        """File > Open in the main window, then refresh the picker."""
        act = getattr(self.mw, "act_open", None)
        if act is None:
            return
        act.trigger()
        self._refresh_available()
        if self.cb_available.count():
            point_at(self.cb_available, self.tr(
                "Pick an image here and click Add. Add at least two images to the list."))

    def _drop_closed_views(self):
        open_ids = {id(doc) for doc in self._open_docs()}
        for row in range(self.list.count() - 1, -1, -1):
            doc = self.list.item(row).data(_ROLE_DOC)
            if doc is None or id(doc) not in open_ids or getattr(doc, "image", None) is None:
                self.list.takeItem(row)

    def showEvent(self, event):
        super().showEvent(event)
        self._refresh_available()

    def _add_doc(self, doc) -> None:
        if doc is None or getattr(doc, "image", None) is None:
            return
        if id(doc) in self._chosen_ids():
            return
        exp = exposure_seconds(doc)
        suffix = f"{exp:.1f} s" if exp is not None else self.tr("exposure unknown")
        item = QListWidgetItem(f"{_doc_name(doc)}  —  {suffix}")
        item.setData(_ROLE_DOC, doc)
        item.setData(_ROLE_EXP, exp)
        self.list.addItem(item)
        self.list.setCurrentItem(item)

    def _add_selected(self):
        doc = self.cb_available.currentData()
        if doc is None:
            return
        self._add_doc(doc)
        self._refresh_available()

    def _offered_doc(self, dv):
        """The document the picker offers for a dropped view: its full image
        (a Preview tab gives its image's), or None where the picker would not
        list it (already in the list, not open, or not an image it takes)."""
        base = dv.base
        if base is None or id(base) in self._chosen_ids():
            return None
        for doc in self._open_docs():
            if doc is base:
                return doc
        return None

    def _add_dropped_view(self, dv):
        """An image's ⧉ tab dropped on the list or on Add: add it as Add does."""
        doc = self._offered_doc(dv)
        if doc is None:
            return
        self._add_doc(doc)
        self._refresh_available()

    def _remove_selected(self):
        row = self.list.currentRow()
        if row < 0:
            return
        self.list.takeItem(row)
        if self.list.count():
            self.list.setCurrentRow(min(row, self.list.count() - 1))
        self._refresh_available()

    def _sort_by_exposure(self):
        items = [self.list.takeItem(0) for _ in range(self.list.count())]

        def sort_key(item: QListWidgetItem):
            exp = item.data(_ROLE_EXP)
            unknown = exp is None
            return (unknown, -(float(exp) if exp is not None else 0.0))

        for item in sorted(items, key=sort_key):
            self.list.addItem(item)
        unknown = [
            self.list.item(row).text().split("  —  ")[0]
            for row in range(self.list.count())
            if self.list.item(row).data(_ROLE_EXP) is None
        ]
        if unknown:
            listed = ", ".join(unknown)
            self.lbl_status.setText(self.tr(
                "No exposure time was found for {0}. "
                "Those views were left at the bottom. Move the longest exposure to the top."
            ).format(listed))

    def _show_detected_order(self, order: list[int]) -> None:
        """Put the list in the order the frames were actually composed.

        The engine decides the order, so leaving the list showing something
        else would be lying about what just happened.
        """
        try:
            if list(order) == list(range(self.list.count())):
                return
            items = [self.list.item(row) for row in range(self.list.count())]
            if len(order) != len(items):
                return
            taken = [self.list.takeItem(0) for _ in range(self.list.count())]
            for index in order:
                self.list.addItem(taken[index])
        except Exception:
            pass

    def _move(self, delta: int):
        row = self.list.currentRow()
        target = row + int(delta)
        if row < 0 or target < 0 or target >= self.list.count():
            return
        item = self.list.takeItem(row)
        self.list.insertItem(target, item)
        self.list.setCurrentRow(target)

    def _chosen_docs(self) -> list:
        docs = []
        for row in range(self.list.count()):
            doc = self.list.item(row).data(_ROLE_DOC)
            if doc is not None and getattr(doc, "image", None) is not None:
                docs.append(doc)
        return docs

    def _apply(self):
        if thread_running(self._apply_thread):
            return
        docs = self._chosen_docs()
        if len(docs) < 2:
            if len(docs) + self.cb_available.count() < 2:
                choice = ask_action(self, self.tr("HDR Composition"), self.tr(
                    "HDR Composition needs at least two registered, linear exposures of the same "
                    "target and filter, and fewer than two are open."), [
                    Action("open", self.tr("Open Images…"), "recommended", self.tr(
                        "Opens File > Open, then refreshes the image list here."))],
                    icon="info")
                if choice == "open":
                    self._open_images_via_main()
            else:
                point_at(self.cb_available, self.tr(
                    "Pick an image here and click Add. Add at least two images to the list."))
            return
        images = []
        for doc in docs:
            images.append(np.asarray(doc.image))
        names = [_doc_name(doc) for doc in docs]
        self._save()
        thr = _ComposeJob(images, dict(
            threshold=float(self.sp_threshold.value()),
            growth=int(self.sp_growth.value()),
            smoothness=float(self.sp_smooth.value()),
            names=names,
            exposures=[exposure_seconds(doc) for doc in docs],
        ))
        self._apply_job = (docs, bool(self.chk_mask.isChecked()), self.current_preset())
        thr.ready.connect(self._on_apply_ready)
        self._apply_thread = thr
        self.btn_apply.setEnabled(False)
        self.lbl_status.setText(self.tr("Composing… a large colour frame can take a minute."))
        self.setCursor(Qt.CursorShape.BusyCursor)
        start_owned_thread(thr)

    def _on_apply_ready(self, out):
        self._apply_thread = None
        job, self._apply_job = self._apply_job, None
        try:
            self.btn_apply.setEnabled(True)
            self.unsetCursor()
            if job is not None:
                self._publish(job, out)
        finally:
            code, self._close_after_apply = self._close_after_apply, None
            if code is not None:
                self.done(code)

    def _publish(self, job, out):
        docs, open_mask, preset = job
        if isinstance(out, dict):
            self.lbl_status.setText(self._status_hint)
            retry = out.get("retry_threshold")
            if (out.get("expected") and retry is not None and self.isVisible()
                    and self._close_after_apply is None):
                used = float(preset.get("threshold", self.sp_threshold.value()))
                value = f"{float(retry):.2f}"
                choice = ask_action(self, self.tr("HDR Composition"), self.tr(
                    "Could not measure how much brighter the long exposure is. The scale is "
                    "measured only on pixels below 90 % of the binarizing threshold ({0}) in "
                    "both frames, and too few are. A lower threshold leaves even fewer; "
                    "{1} leaves enough."
                ).format(f"{used:.3f}", value), [
                    Action("retry", self.tr("Raise the Threshold to {0} and Retry").format(value),
                           "recommended", self.tr(
                               "Pixels from {0} up are still replaced. A core that flattens "
                               "lower is left as it is, and the status line says so."
                           ).format(value))],
                    details=out.get("error", ""))
                if choice == "retry":
                    self.sp_threshold.setValue(float(retry))
                    self._apply()
                return
            if out.get("expected"):
                QMessageBox.warning(self, self.tr("HDR Composition"), out.get("error", ""))
            else:
                QMessageBox.critical(self, self.tr("HDR Composition"),
                                     self.tr("Failed:\n{0}").format(out.get("error", "")))
            return
        result, mask, steps = out

        # The result is built on the longest frame, so that is the document
        # whose header and WCS it should inherit.
        order = list((steps[0].get("order") if steps else None) or range(len(docs)))
        base_doc = docs[order[0]] if order else docs[0]
        if [id(doc) for doc in self._chosen_docs()] == [id(doc) for doc in docs]:
            self._show_detected_order(order)      # not if the list was edited meanwhile

        summary = publish_hdr_composition(
            self.mw, self.dm, base_doc, result, mask, steps,
            open_mask=open_mask,
        )
        if summary is None:
            self.lbl_status.setText(self._status_hint)
            QMessageBox.warning(self, self.tr("HDR Composition"), self.tr("No document manager."))
            return
        self.lbl_status.setText(summary or self.tr("Nothing to replace at this threshold."))
        try:
            if sorted(order) == list(range(len(preset.get("doc_titles", [])))):
                # Remembered in the order composed, as the list now shows.
                for key in ("doc_titles", "doc_ids"):
                    if len(preset.get(key, [])) == len(order):
                        preset[key] = [preset[key][i] for i in order]
            remember = getattr(self.mw, "remember_last_headless_command", None)
            if remember is None:
                remember = getattr(self.mw, "_remember_last_headless_command", None)
            if callable(remember):
                remember(
                    "hdr_composition",
                    preset,
                    description="HDR Composition",
                )
        except Exception:
            pass

    def done(self, r):
        # Close/Esc while Apply runs: hide now, close once its result is published.
        if thread_running(self._apply_thread):
            self._close_after_apply = r
            self.hide()
            return
        super().done(r)

    def closeEvent(self, ev):
        if thread_running(self._apply_thread):
            self._close_after_apply = QDialog.DialogCode.Rejected
            self.hide()
            ev.ignore()
            return
        super().closeEvent(ev)

    def current_preset(self) -> dict:
        docs = self._chosen_docs()
        return {
            "threshold": float(self.sp_threshold.value()),
            "growth": int(self.sp_growth.value()),
            "smoothness": float(self.sp_smooth.value()),
            "open_mask": bool(self.chk_mask.isChecked()),
            "doc_titles": [_doc_name(doc) for doc in docs],
            "doc_ids": [id(doc) for doc in docs],
        }

    def get_preset(self) -> dict:
        """Alias for PresetDragHandle / shortcut capture."""
        return self.current_preset()

    def apply_preset(self, preset: dict | None = None) -> None:
        """Seed controls (and optionally the view list) from a preset dict."""
        from setiastro.saspro.hdr_composition_preset import hdr_composition_params_from_preset

        params = hdr_composition_params_from_preset(preset)
        self.sp_threshold.setValue(params["threshold"])
        self.sp_growth.setValue(params["growth"])
        self.sp_smooth.setValue(params["smoothness"])
        self.chk_mask.setChecked(params["open_mask"])
        titles = list(params.get("doc_titles") or [])
        if not titles:
            return
        open_by_title = {_doc_name(doc): doc for doc in self._open_docs()}
        self.list.clear()
        for title in titles:
            doc = open_by_title.get(str(title).strip())
            if doc is not None:
                self._add_doc(doc)
        self._refresh_available()
        self._save()
