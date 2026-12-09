#src/setiastro/saspro/luminancerecombine.py
from __future__ import annotations
import numpy as np
import cv2
from typing import Optional

from setiastro.saspro.headless_utils import normalize_headless_main, unwrap_docproxy
from setiastro.saspro.ops.command_runner import CommandError
import numpy as np

# Shared utilities
from setiastro.saspro.widgets.image_utils import (
    blend_with_mask as _blend_with_mask,
    extract_mask_from_document as _active_mask_array_from_doc,
    extract_mask_resized as _extract_mask_resized,
    run_row_blocks as _run_row_blocks,
    to_float01_strict as _to_float01_strict,
)

_LUMA_REC709  = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
_LUMA_REC601  = np.array([0.2990, 0.5870, 0.1140], dtype=np.float32)
_LUMA_REC2020 = np.array([0.2627, 0.6780, 0.0593], dtype=np.float32)

# ---- Luma profiles (UI selectable) ----
# Key = what the UI stores in self.luma_method / preset["mode"]
# weights must be length-3 (RGB), assumed linear
LUMA_PROFILES: dict[str, dict] = {
    # --- Standard ---
    "rec709": {"method": "rec709", "weights": _LUMA_REC709, "category": "Standard", "description": "Broadband RGB (Rec.709)"},
    "rec601": {"method": "rec601", "weights": _LUMA_REC601, "category": "Standard", "description": "Rec.601"},
    "rec2020": {"method": "rec2020", "weights": _LUMA_REC2020, "category": "Standard", "description": "Rec.2020"},
    "equal": {"method": "equal", "weights": None, "category": "Standard", "description": "Equal RGB"},
    "max": {"method": "max", "weights": None, "category": "Standard", "description": "Max (Narrowband mappings)"},
    "median": {"method": "median", "weights": None, "category": "Standard", "description": "Median RGB"},
    "snr": {"method": "snr", "weights": None, "category": "Standard", "description": "Unequal Noise (SNR)"},

    # --- Sensors (examples — paste your whole list here) ---
    "sensor:Sony IMX571 (ASI2600/QHY268)": {
        "method": "custom",
        "weights": np.array([0.2944, 0.5021, 0.2035], dtype=np.float32),
        "category": "Sensors/Sony Modern BSI",
        "description": "Sony IMX571 26MP APS-C BSI (STARVIS)",
        "info": "Gold standard APS-C. Excellent balance for broadband.",
    },
    "sensor:Sony IMX533 (ASI533)": {
        "method": "custom",
        "weights": np.array([0.2910, 0.5072, 0.2018], dtype=np.float32),
        "category": "Sensors/Sony Modern BSI",
        "description": "Sony IMX533 9MP 1\" Square BSI (STARVIS)",
        "info": "Popular square format. Very low noise.",
    },
    "sensor:Sony IMX455 (ASI6200/QHY600)": {
        "weights": (0.2987, 0.5001, 0.2013),
        "description": "Sony IMX455 61MP Full Frame BSI (STARVIS)",
        "info": "Full frame reference sensor.",
        "category": "Sony / Modern BSI",
    },
    "sensor:Sony IMX294 (ASI294)": {
        "weights": (0.3068, 0.5008, 0.1925),
        "description": "Sony IMX294 11.7MP 4/3\" BSI",
        "info": "High sensitivity 4/3 format.",
        "category": "Sony / Modern BSI",
    },
    "sensor:Sony IMX183 (ASI183)": {
        "weights": (0.2967, 0.4983, 0.2050),
        "description": "Sony IMX183 20MP 1\" BSI",
        "info": "High resolution 1-inch sensor.",
        "category": "Sony / Modern BSI",
    },
    "sensor:Sony IMX178 (ASI178)": {
        "weights": (0.2346, 0.5206, 0.2448),
        "description": "Sony IMX178 6.4MP 1/1.8\" BSI",
        "info": "High resolution entry-level sensor.",
        "category": "Sony / Modern BSI",
    },
    "sensor:Sony IMX224 (ASI224)": {
        "weights": (0.3402, 0.4765, 0.1833),
        "description": "Sony IMX224 1.27MP 1/3\" BSI",
        "info": "Classic planetary sensor. High Red response.",
        "category": "Sony / Modern BSI",
    },

    # --- SONY STARVIS 2 (NIR Optimized) ---
    "sensor:Sony IMX585 (ASI585) - STARVIS 2": {
        "weights": (0.3431, 0.4822, 0.1747),
        "description": "Sony IMX585 8.3MP 1/1.2\" BSI (STARVIS 2)",
        "info": "NIR optimized. Excellent for H-Alpha/Narrowband.",
        "category": "Sony / STARVIS 2",
    },
    "sensor:Sony IMX662 (ASI662) - STARVIS 2": {
        "weights": (0.3430, 0.4821, 0.1749),
        "description": "Sony IMX662 2.1MP 1/2.8\" BSI (STARVIS 2)",
        "info": "Planetary/Guiding. High Red/NIR sensitivity.",
        "category": "Sony / STARVIS 2",
    },
    "sensor:Sony IMX678/715 - STARVIS 2": {
        "weights": (0.3426, 0.4825, 0.1750),
        "description": "Sony IMX678/715 BSI (STARVIS 2)",
        "info": "High resolution planetary/security sensors.",
        "category": "Sony / STARVIS 2",
    },

    # --- PANASONIC / OTHERS ---
    "sensor:Panasonic MN34230 (ASI1600/QHY163)": {
        "weights": (0.2650, 0.5250, 0.2100),
        "description": "Panasonic MN34230 4/3\" CMOS",
        "info": "Classic Mono/OSC sensor. Optimized weights.",
        "category": "Panasonic",
    },

    # --- CANON DSLR (Averaged Profiles) ---
    "sensor:Canon EOS (Modern - 60D/6D/R)": {
        "weights": (0.2550, 0.5250, 0.2200),
        "description": "Canon CMOS Profile (Modern)",
        "info": "Balanced profile for most Canon EOS cameras (60D, 6D, 5D, R-series).",
        "category": "Canon",
    },
    "sensor:Canon EOS (Legacy - 300D/40D)": {
        "weights": (0.2400, 0.5400, 0.2200),
        "description": "Canon CMOS Profile (Legacy)",
        "info": "For older Canon models (Digic 2/3 era).",
        "category": "Canon",
    },

    # --- NIKON DSLR (Averaged Profiles) ---
    "sensor:Nikon DSLR (Modern - D5300/D850)": {
        "weights": (0.2600, 0.5100, 0.2300),
        "description": "Nikon CMOS Profile (Modern)",
        "info": "Balanced profile for Nikon Expeed 4+ cameras.",
        "category": "Nikon",
    },

    # --- SMART TELESCOPES ---
    "sensor:ZWO Seestar S50": {
        "weights": (0.3333, 0.4866, 0.1801),
        "description": "ZWO Seestar S50 (IMX462)",
        "info": "Specific profile for Seestar S50 smart telescope.",
        "category": "Smart Telescopes",
    },
    "sensor:ZWO Seestar S30": {
        "weights": (0.2928, 0.5053, 0.2019),
        "description": "ZWO Seestar S30",
        "info": "Specific profile for Seestar S30 smart telescope.",
        "category": "Smart Telescopes",
    },
}


# ---------- helpers ----------
def resolve_luma_profile_weights(mode: str | None):
    """
    Returns (resolved_method, weights_or_None, profile_name_or_None)

    - Standard modes return (mode, None or standard weights, None)
    - Sensor profiles return ("custom", weights, <profile display name>)
    """
    if mode is None:
        mode = "rec709"
    key = str(mode).strip()

    # common aliases
    alias = {
        "rec.709": "rec709",
        "rec-709": "rec709",
        "rgb": "rec709",
        "k": "rec709",
        "rec.601": "rec601",
        "rec-601": "rec601",
        "rec.2020": "rec2020",
        "rec-2020": "rec2020",
        "nb_max": "max",
        "narrowband": "max",
        "snr_unequal": "snr",
        "unequal_noise": "snr",
    }
    key = alias.get(key.lower(), key)

    prof = LUMA_PROFILES.get(key)
    if not prof:
        # fallback
        return ("rec709", _LUMA_REC709, None)

    method = str(prof.get("method", "rec709")).strip().lower()
    w = prof.get("weights", None)
    if w is not None:
        w = np.asarray(w, dtype=np.float32)

    if key.startswith("sensor:"):
        # Use "custom" path in compute_luminance by passing weights
        # We'll return resolved_method="rec709" (ignored) and weights=w
        # BUT to keep your API simple: return ("rec709", w, profile_name)
        profile_name = key.split("sensor:", 1)[1].strip()
        return ("rec709", w, profile_name)

    # Standard modes
    return (key, w, None)


def canonicalize_luma_key(mode: str | None) -> str:
    """
    Return the canonical LUMA_PROFILES key for `mode`, resolving common
    aliases (e.g. 'rec.709' -> 'rec709'). Returns 'rec709' if mode is
    unknown.

    Preserves 'sensor:' keys as-is, so the result is suitable for storing
    in metadata as the durable profile identity — later re-resolution via
    resolve_luma_profile_weights() will recover the correct weights.
    """
    if mode is None:
        return "rec709"
    key = str(mode).strip()
    alias = {
        "rec.709": "rec709", "rec-709": "rec709", "rgb": "rec709", "k": "rec709",
        "rec.601": "rec601", "rec-601": "rec601",
        "rec.2020": "rec2020", "rec-2020": "rec2020",
        "nb_max": "max", "narrowband": "max",
        "snr_unequal": "snr", "unequal_noise": "snr",
    }
    key = alias.get(key.lower(), key)
    if key in LUMA_PROFILES:
        return key
    return "rec709"


def find_sensor_profile_key_by_display_name(name: str | None) -> str | None:
    """
    Reverse-lookup for legacy metadata: given a sensor profile display name
    (as stored in doc metadata under 'luma_profile'), return the matching
    LUMA_PROFILES key, or None if no match.

    Used to recover the correct sensor identity from older extracted-L docs
    that stored 'rec709' in luma_method alongside the real profile name in
    luma_profile — a bug from before luma_method held the canonical key.
    """
    if not name:
        return None
    target = str(name).strip().lower()
    for key, prof in LUMA_PROFILES.items():
        if not key.startswith("sensor:"):
            continue
        # The display name stored in metadata is the portion after "sensor:"
        disp = key.split("sensor:", 1)[1].strip().lower()
        if disp == target:
            return key
        # Fallback: description field
        desc = str(prof.get("description", "")).strip().lower()
        if desc and desc == target:
            return key
    return None


def iter_luma_profiles_by_category():
    """
    Yield (category_path, key, description, info) tuples for menu building.

    - category_path is a list of nested category names, parsed from the
      profile's 'category' field using '/' as separator.
    - Sensor profiles are forced under a top-level "Sensors" node so that
      menu structure is consistent even when profile data isn't.
    - Yields in dict insertion order (matches LUMA_PROFILES ordering),
      so menu order reflects the order profiles are declared.
    """
    for key, prof in LUMA_PROFILES.items():
        cat = str(prof.get("category", "Standard")).strip()
        category_path = [c.strip() for c in cat.split("/") if c.strip()]
        # Normalize: sensor profiles always live under "Sensors"
        if key.startswith("sensor:") and (not category_path or category_path[0].lower() != "sensors"):
            category_path = ["Sensors"] + category_path
        description = str(prof.get("description", key))
        info = str(prof.get("info", ""))
        yield category_path, key, description, info


# Substring → profile-key matchers for metadata auto-detection.
# Ordered: more specific matches first when needed.
_SENSOR_METADATA_MATCHERS = (
    ("asi2600",       "sensor:Sony IMX571 (ASI2600/QHY268)"),
    ("qhy268",        "sensor:Sony IMX571 (ASI2600/QHY268)"),
    ("imx571",        "sensor:Sony IMX571 (ASI2600/QHY268)"),
    ("asi533",        "sensor:Sony IMX533 (ASI533)"),
    ("imx533",        "sensor:Sony IMX533 (ASI533)"),
    ("asi6200",       "sensor:Sony IMX455 (ASI6200/QHY600)"),
    ("qhy600",        "sensor:Sony IMX455 (ASI6200/QHY600)"),
    ("imx455",        "sensor:Sony IMX455 (ASI6200/QHY600)"),
    ("asi294",        "sensor:Sony IMX294 (ASI294)"),
    ("imx294",        "sensor:Sony IMX294 (ASI294)"),
    ("asi183",        "sensor:Sony IMX183 (ASI183)"),
    ("imx183",        "sensor:Sony IMX183 (ASI183)"),
    ("asi178",        "sensor:Sony IMX178 (ASI178)"),
    ("imx178",        "sensor:Sony IMX178 (ASI178)"),
    ("asi224",        "sensor:Sony IMX224 (ASI224)"),
    ("imx224",        "sensor:Sony IMX224 (ASI224)"),
    ("asi585",        "sensor:Sony IMX585 (ASI585) - STARVIS 2"),
    ("imx585",        "sensor:Sony IMX585 (ASI585) - STARVIS 2"),
    ("asi662",        "sensor:Sony IMX662 (ASI662) - STARVIS 2"),
    ("imx662",        "sensor:Sony IMX662 (ASI662) - STARVIS 2"),
    ("imx678",        "sensor:Sony IMX678/715 - STARVIS 2"),
    ("imx715",        "sensor:Sony IMX678/715 - STARVIS 2"),
    ("asi1600",       "sensor:Panasonic MN34230 (ASI1600/QHY163)"),
    ("qhy163",        "sensor:Panasonic MN34230 (ASI1600/QHY163)"),
    ("mn34230",       "sensor:Panasonic MN34230 (ASI1600/QHY163)"),
    ("seestar s50",   "sensor:ZWO Seestar S50"),
    ("seestar s30",   "sensor:ZWO Seestar S30"),
)


def guess_profile_from_metadata(metadata: dict | None) -> str | None:
    """
    Try to match a LUMA_PROFILES key from image metadata.

    Checks common FITS/XISF keywords (INSTRUME, CAMERA, CAMNAME) for a
    substring match against known sensor identifiers. Returns None if
    no confident match — the caller should fall back to a manual pick
    or Rec.709.

    Canon/Nikon aren't auto-detected here because "modern vs legacy"
    depends on the specific model, not the make.
    """
    if not metadata:
        return None

    candidates = []
    for kw in ("INSTRUME", "CAMERA", "CAMNAME", "instrument", "camera"):
        v = metadata.get(kw)
        if v:
            candidates.append(str(v).lower().strip())
    if not candidates:
        return None

    for cand in candidates:
        for needle, profile_key in _SENSOR_METADATA_MATCHERS:
            if needle in cand:
                return profile_key
    return None


def _estimate_noise_sigma_per_channel(img01: np.ndarray) -> np.ndarray:
    # unchanged (but call with strict input)
    a = img01
    if a.ndim == 2:
        a = a[..., None]
    a = a[::4, ::4, :].astype(np.float32, copy=False)
    med = np.median(a, axis=(0,1))
    mad = np.median(np.abs(a - med), axis=(0,1))
    sigma = 1.4826 * mad
    sigma[sigma <= 1e-12] = 1e-12
    return sigma.astype(np.float32)

# ---------- luminance compute (linear) ----------

def compute_luminance(
    img: np.ndarray,
    method: str | None = "rec709",
    weights: Optional[np.ndarray] = None,
    noise_sigma: Optional[np.ndarray] = None,
    normalize_weights: bool = True
) -> np.ndarray:
    """
    Returns 2-D linear luminance Y in [0,1] (float32).
    No per-image normalization. If custom `weights` are supplied and
    `normalize_weights=False`, their absolute sum is respected.
    """
    f = _to_float01_strict(img)

    if f.ndim == 2:
        return np.ascontiguousarray(f.astype(np.float32, copy=False))
    if f.ndim != 3:
        raise ValueError("compute_luminance: expected 2-D or 3-D array.")

    H, W, C = f.shape
    if C == 1:
        return np.ascontiguousarray(f[..., 0].astype(np.float32, copy=False))

    if weights is not None:
        w = np.asarray(weights, dtype=np.float32)
        if w.ndim != 1 or w.size not in (C, 3):
            raise ValueError("weights must be 1-D with length equal to channel count or 3.")
        if normalize_weights:
            s = float(w.sum())
            if s != 0.0:
                w = w / s
        useC = w.size
        lum = np.tensordot(f[..., :useC], w, axes=([2], [0]))
    elif method == "equal":
        lum = f[..., :3].mean(axis=2)
    elif method == "snr":
        if noise_sigma is None:
            raise ValueError("snr method requires noise_sigma per channel.")
        ns = np.asarray(noise_sigma, dtype=np.float32)
        if ns.ndim != 1 or ns.size not in (C, 3):
            raise ValueError("noise_sigma must be 1-D with length equal to channel count or 3.")
        useC = ns.size
        w = 1.0 / (ns[:useC]**2 + 1e-12)
        w = w / w.sum()
        lum = np.tensordot(f[..., :useC], w, axes=([2],[0]))
    elif method == "max":
        lum = f.max(axis=2)
    elif method == "median":
        lum = np.median(f, axis=2)
    elif method == "rec601":
        lum = np.tensordot(f[..., :3], _LUMA_REC601, axes=([2],[0]))
    elif method == "rec2020":
        lum = np.tensordot(f[..., :3], _LUMA_REC2020, axes=([2],[0]))
    else:  # default rec709
        lum = np.tensordot(f[..., :3], _LUMA_REC709, axes=([2],[0]))

    return np.clip(lum.astype(np.float32, copy=False), 0.0, 1.0)

# ---------- luminance recombine (linear scaling) ----------
def recombine_luminance_linear_scale(
    target_rgb: np.ndarray,
    new_L: np.ndarray,
    weights: np.ndarray = _LUMA_REC709,
    eps: float = 1e-6,
    blend: float = 1.0,
    highlight_soft_knee: float = 0.0,
    pedestal: float = 0.05,
) -> np.ndarray:
    """
    Replace linear luminance Y (w·RGB) with `new_L` by per-pixel scaling:
      s = new_L / (Y + eps);  RGB' = RGB * s
    This preserves hue/chroma in linear space and round-trips when new_L==Y.
 
    Both images are lifted by `pedestal` and compressed by (1 + pedestal)
    before recombining to prevent near-zero hue skew, then the inverse is
    applied to the output.
 
    Parameters
    ----------
    pedestal : float
        Noise-floor compression amount (default 0.05 = 5%).
        Higher values protect more shadow detail from hue skew at the cost
        of slightly reducing contrast in very dark areas.
        0.0 disables the lift entirely (pure linear scaling).
 
    Optional: blend (mix with original) and highlight soft-knee protection.

    Every step is per pixel, so it runs in row blocks on threads (numpy
    releases the GIL): the same expression per block, the same values as one
    whole-image pass, several times faster on a large frame.
    """
    tgt = np.asarray(target_rgb)
    if tgt.ndim != 3 or tgt.shape[2] != 3:
        raise ValueError("Recombine Luminance requires an RGB target image.")

    H, W, _ = tgt.shape
    L_in = np.asarray(new_L)
    if L_in.shape[:2] != (H, W):
        L_in = cv2.resize(L_in.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)

    w = np.asarray(weights, dtype=np.float32)
    if w.shape != (3,):
        raise ValueError("weights must be length-3 for RGB recombine.")

    p = float(np.clip(pedestal, 0.0, 0.5))   # clamp to sane range
    denom = 1.0 + p
    k = np.clip(highlight_soft_knee, 0.0, 1.0) if highlight_soft_knee > 0.0 else None
    out = np.empty((H, W, 3), dtype=np.float32)

    def _block(r0, r1):
        rgb = _to_float01_strict(tgt[r0:r1])
        L = L_in[r0:r1].astype(np.float32)

        if p > 0.0:
            rgb_p = (rgb + p) / denom
            L_p   = (L   + p) / denom
        else:
            rgb_p = rgb
            L_p   = L

        Y = rgb_p[..., 0]*w[0] + rgb_p[..., 1]*w[1] + rgb_p[..., 2]*w[2]
        s = L_p / (Y + eps)

        if k is not None:
            s = s / (1.0 + k*(s - 1.0))

        o = rgb_p * s[..., None]

        if p > 0.0:
            o = o * denom - p

        o = np.clip(o, 0.0, 1.0)

        if 0.0 <= blend < 1.0:
            o = rgb*(1.0 - blend) + o*blend

        out[r0:r1] = o

    # ~256K pixels per block: long numpy chains stay in cache
    _run_row_blocks(H, _block, block=max(1, (1 << 18) // max(1, W)))
    return out


def _resolve_active_doc_from(main, target_doc=None):
    doc = target_doc
    if doc is None:
        d = getattr(main, "_active_doc", None)
        doc = d() if callable(d) else d
    doc = unwrap_docproxy(doc)
    return doc

# ---------- pre-recombine saturation boost (HSV space) ----------
def _boost_saturation(rgb: np.ndarray, amount: float) -> np.ndarray:
    """
    Boost saturation of a float32 HWC RGB image in [0,1].
    amount=0.0 → no change, amount=1.0 → double saturation, amount=-1.0 → grayscale.
    Uses OpenCV HSV conversion to avoid hue drift.
    """
    if abs(amount) < 1e-4:
        return rgb
    bgr = cv2.cvtColor(
        np.clip(rgb, 0.0, 1.0).astype(np.float32),
        cv2.COLOR_RGB2BGR
    )
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hsv[..., 1] = np.clip(hsv[..., 1] * (1.0 + float(amount)), 0.0, 1.0)
    bgr_out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return np.clip(cv2.cvtColor(bgr_out, cv2.COLOR_BGR2RGB), 0.0, 1.0)


# ---------- pre-recombine chrominance NR blur ----------
def _chrominance_nr(rgb: np.ndarray, sigma: float) -> np.ndarray:
    """
    Blur only the color channels (Cb/Cr in YCbCr) while preserving luma.
    sigma: Gaussian sigma in pixels. 0.0 → no-op.
    Equivalent to PI's Chrominance Noise Reduction slider.
    """
    if sigma < 0.1:
        return rgb

    # The colour conversions are per pixel and run in row blocks on threads
    # (same values as one whole-image pass); only the blur is global.
    src = np.asarray(rgb)
    H, W = src.shape[:2]
    blk = max(1, (1 << 18) // max(1, W))
    Y  = np.empty((H, W), dtype=np.float32)
    Cb = np.empty((H, W), dtype=np.float32)
    Cr = np.empty((H, W), dtype=np.float32)

    def _forward(r0, r1):
        f = np.clip(src[r0:r1], 0.0, 1.0).astype(np.float32)
        # YCbCr in float [0,1]: standard matrix (BT.601, good enough for pre-processing)
        Y[r0:r1]  =  0.299*f[...,0] + 0.587*f[...,1] + 0.114*f[...,2]
        Cb[r0:r1] = -0.16875*f[...,0] - 0.33126*f[...,1] + 0.5*f[...,2] + 0.5
        Cr[r0:r1] =  0.5*f[...,0] - 0.41869*f[...,1] - 0.08131*f[...,2] + 0.5

    _run_row_blocks(H, _forward, block=blk)

    ksize = int(sigma * 6) | 1   # nearest odd integer ≥ 6σ
    ksize = max(ksize, 3)
    Cb_b = cv2.GaussianBlur(Cb, (ksize, ksize), sigma)
    Cr_b = cv2.GaussianBlur(Cr, (ksize, ksize), sigma)

    out = np.empty((H, W, 3), dtype=np.float32)

    def _inverse(r0, r1):
        # Back to RGB (inverse of the forward matrix above)
        y = Y[r0:r1]
        Cb_s = Cb_b[r0:r1] - 0.5
        Cr_s = Cr_b[r0:r1] - 0.5
        R = y                   + 1.402   * Cr_s
        G = y - 0.34414 * Cb_s - 0.71414 * Cr_s
        B = y + 1.772   * Cb_s
        out[r0:r1] = np.clip(np.stack([R, G, B], axis=-1), 0.0, 1.0)

    _run_row_blocks(H, _inverse, block=blk)
    return out

def recombine_weights(method: str | None, weights=None):
    """What a profile key means for the recombine.

    Returns (resolved_method, w, profile_name, recombine_w): w is the profile's
    (or the caller's) RGB weight vector or None, recombine_w the vector the
    per-pixel scale uses (w, else the standard matrix the method names).
    """
    # Resolve profile (sensor profiles return weights w)
    resolved_method, w, profile_name = resolve_luma_profile_weights(method)

    # Caller override for weights wins
    if weights is not None:
        w = np.asarray(weights, dtype=np.float32).reshape(-1)
        if w.size != 3:
            raise ValueError("weights must be a 3-element RGB vector")
    elif w is not None:
        w = np.asarray(w, dtype=np.float32).reshape(-1)
        if w.size != 3:
            w = None

    # Recombine weight vector
    if w is not None and w.size == 3:
        recombine_w = w
    else:
        if resolved_method == "rec601":
            recombine_w = _LUMA_REC601
        elif resolved_method == "rec2020":
            recombine_w = _LUMA_REC2020
        else:
            recombine_w = _LUMA_REC709
    return resolved_method, w, profile_name, recombine_w


def source_luminance(luminance_source_img, resolved_method: str, w=None, noise_sigma=None) -> np.ndarray:
    """The L plane a source gives: a mono image as is, a colour one through
    compute_luminance with the resolved method (and per-channel noise for
    "snr", measured on the whole source when not given)."""
    src = _to_float01_strict(luminance_source_img)
    if src.ndim == 2 or (src.ndim == 3 and src.shape[2] == 1):
        return src if src.ndim == 2 else src[..., 0]
    ns = None
    if resolved_method == "snr":
        if noise_sigma is not None:
            ns = np.asarray(noise_sigma, dtype=np.float32).reshape(-1)
        else:
            ns = _estimate_noise_sigma_per_channel(src)
    return compute_luminance(src, method=resolved_method, weights=w, noise_sigma=ns)


def recombine_luminance_compute(
    base_img: np.ndarray,
    luminance_source_img: np.ndarray,
    method: str = "rec709",
    weights: Optional[np.ndarray] = None,
    noise_sigma: Optional[np.ndarray] = None,
    blend: float = 1.0,
    soft_knee: float = 0.0,
    pedestal: float = 0.05,
    saturation_boost: float = 0.0,
    chrominance_nr_sigma: float = 0.0,
):
    """
    Recombine an RGB image with the luminance of a source (RGB or mono).
    Returns (float32 RGB result, metadata dict); touches no document.

    Pre-recombine pipeline (applied to the target RGB before luma extraction):
      1. Saturation boost  (saturation_boost > 0 → richer color)
      2. Chrominance NR   (chrominance_nr_sigma > 0 → blur Cb/Cr only)
    Both operate on the RGB target before luminance is measured, so they
    cannot skew the new luma that gets placed.
    """
    resolved_method, w, profile_name, recombine_w = recombine_weights(method, weights)

    # ── Pre-recombine colour processing ─────────────────────────────────────
    # Saturation boost first (changes colour richness, not luminance structure),
    # then chrominance NR (blurs Cb/Cr, leaving Y untouched). With both off
    # the target goes straight to the recombine, which reads it per block.
    rgb_pre = base_img
    if abs(saturation_boost) >= 1e-4 or chrominance_nr_sigma >= 0.1:
        rgb_pre = _to_float01_strict(np.asarray(base_img))
        rgb_pre = _boost_saturation(rgb_pre, saturation_boost)
        rgb_pre = _chrominance_nr(rgb_pre, chrominance_nr_sigma)
    # ────────────────────────────────────────────────────────────────────────

    L = source_luminance(luminance_source_img, resolved_method, w, noise_sigma)

    # Recombine against the pre-processed RGB (not the raw base)
    replaced = recombine_luminance_linear_scale(
        rgb_pre,
        L,
        weights=recombine_w,
        blend=float(blend),
        highlight_soft_knee=float(soft_knee),
        pedestal=float(pedestal),
    )

    # Metadata
    md = {"step_name": "Recombine Luminance", "luma_method": resolved_method}
    if profile_name:
        md["luma_profile"] = profile_name
    if w is not None:
        md["luma_weights"] = np.asarray(w, dtype=np.float32).tolist()
    if saturation_boost != 0.0:
        md["saturation_boost"] = float(saturation_boost)
    if chrominance_nr_sigma > 0.0:
        md["chrominance_nr_sigma"] = float(chrominance_nr_sigma)
    return replaced, md


def target_mask(doc, H: int, W: int):
    """The destination's active mask on an (H, W) grid, float32 in [0, 1]
    (white = recombine, black = leave as is), or None when it has none."""
    try:
        # the document as given: view proxies forward the mask attributes,
        # and unwrapping would take a preview tab's parent mask
        return _extract_mask_resized(doc, int(H), int(W))
    except Exception:
        return None


def blend_through_mask(base_img, out: np.ndarray, mask) -> np.ndarray:
    """base*(1-M) + out*M, the masked blend every SASpro tool uses, in row
    blocks on threads (same values as one whole-image blend_with_mask).
    base_img is the untouched target; mask None returns out."""
    if mask is None:
        return out
    base = np.asarray(base_img)
    out = np.asarray(out, dtype=np.float32)
    m = np.asarray(mask, dtype=np.float32)
    H, W = out.shape[:2]
    if m.shape[:2] != (H, W) or base.shape[:2] != (H, W):
        raise ValueError("mask, image and result must be the same size")
    res = np.empty(out.shape, dtype=np.float32)

    def _block(r0, r1):
        res[r0:r1] = _blend_with_mask(_to_float01_strict(base[r0:r1]), out[r0:r1], m[r0:r1])

    _run_row_blocks(H, _block, block=max(1, (1 << 18) // max(1, W)))
    return res


def source_for_target(target_doc, src_img):
    """The source on the target's pixel grid. When the target is a preview
    (ROI) tab of a larger image and the source matches that image's size,
    the same crop; otherwise the source as is (the recombine resizes it)."""
    src = np.asarray(src_img)
    try:
        # not unwrapped: unwrap_docproxy goes past a preview to its parent.
        # A view's _DocProxy forwards the attribute to the preview document.
        info = getattr(target_doc, "_roi_info", None) or {}
        parent = info.get("parent_doc")
        x, y, w, h = (int(v) for v in info.get("roi"))
        pimg = getattr(parent, "image", None)
        if pimg is not None and tuple(pimg.shape[:2]) == tuple(src.shape[:2]):
            return src[y:y + h, x:x + w]
    except Exception:
        pass
    return src


def apply_recombine_to_doc(
    target_doc,
    luminance_source_img: np.ndarray,
    method: str = "rec709",
    weights: Optional[np.ndarray] = None,
    noise_sigma: Optional[np.ndarray] = None,
    blend: float = 1.0,
    soft_knee: float = 0.0,
    pedestal: float = 0.05,
    saturation_boost: float = 0.0,
    chrominance_nr_sigma: float = 0.0,
    replay_preset: dict | None = None,
):
    """
    Overwrite target_doc.image by recombining with luminance from source (RGB or mono),
    as one undo step. Uses linear scaling recombine (recombine_luminance_compute).
    An active mask on the target limits the change to its white areas.
    replay_preset (the headless command's keys) goes into the edit's
    metadata, so history and preview-tab replay can run it again.
    Returns the metadata written with the edit.
    """
    base = np.asarray(target_doc.image)
    replaced, md = recombine_luminance_compute(
        base,
        source_for_target(target_doc, luminance_source_img),
        method=method,
        weights=weights,
        noise_sigma=noise_sigma,
        blend=blend,
        soft_knee=soft_knee,
        pedestal=pedestal,
        saturation_boost=saturation_boost,
        chrominance_nr_sigma=chrominance_nr_sigma,
    )
    mask = target_mask(target_doc, base.shape[0], base.shape[1])
    if mask is not None:
        replaced = blend_through_mask(base, replaced, mask)
        md["masked"] = True
    if replay_preset is not None:
        md["command_id"] = "recombine_luminance"
        md["preset"] = dict(replay_preset)
    target_doc.apply_edit(replaced.astype(np.float32, copy=False), metadata=md, step_name="Recombine Luminance")
    return md

def run_recombine_luminance_via_preset(main_or_ctx, preset=None, target_doc=None):
    """
    Headless entrypoint for recombine_luminance (shortcuts, the dialog's
    grip, scripts, replay). Takes every setting the dialog has.

    preset supports:
      - source_doc_ptr: int (id(doc))  [highest priority]
      - source_title:  str            [next priority]
      - method (profile key), weights, blend, soft_knee,
        pedestal, saturation_boost, chrominance_nr_sigma
    A source that is named but not open is an error; with neither source_*
    key, the first mono open image (else the first other one) is used.
    An active mask on the target limits the change to its white areas.
    Returns (source document, metadata).
    """
    p = dict(preset or {})
    main, doc, dm = normalize_headless_main(main_or_ctx, target_doc)

    # ---- Validate target ----
    if doc is None or getattr(doc, "image", None) is None:
        raise CommandError("recombine_luminance: no active RGB ImageDocument. Load an image first.")
    _ti = np.asarray(doc.image)
    if _ti.ndim != 3 or _ti.shape[2] != 3:
        raise CommandError(
            "recombine_luminance: the target image is mono. Recombine Luminance puts "
            "a luminance image into a color (RGB) image; drop it on a color image.")

    # ---- Collect open docs (unwrapped) ----
    open_docs = []
    if dm is not None:
        try:
            if hasattr(dm, "all_documents") and callable(dm.all_documents):
                open_docs = [unwrap_docproxy(d) for d in dm.all_documents()]
            elif hasattr(dm, "_docs"):
                open_docs = [unwrap_docproxy(d) for d in dm._docs]
        except Exception:
            open_docs = []

    # Filter to docs that can serve as L: mono or 1/3-channel images
    def _has_image(d):
        img = getattr(d, "image", None) if d is not None else None
        if img is None:
            return False
        return img.ndim == 2 or (img.ndim == 3 and img.shape[2] in (1, 3))

    open_docs = [d for d in open_docs if _has_image(d)]

    # ---- Resolve luminance source ----
    src_doc = None

    # 1) source_doc_ptr
    src_ptr = p.get("source_doc_ptr", None)
    if src_ptr is not None:
        try:
            src_ptr = int(src_ptr)
            for d in open_docs:
                if id(d) == src_ptr:
                    src_doc = d
                    break
        except Exception:
            src_doc = None

    # 2) source_title
    st = p.get("source_title", None)
    st = str(st).strip() if st is not None else ""
    if src_doc is None and st:
        st_low = st.lower()
        for d in open_docs:
            if d is doc:
                continue
            if st_low in _source_titles_of(d):
                src_doc = d
                break

    # A source that was asked for and is not open is an error: another
    # image's luminance would be a confident wrong answer
    if src_doc is None and (st or src_ptr is not None):
        what = f"'{st}'" if st else f"source_doc_ptr={p.get('source_doc_ptr')}"
        raise CommandError(
            f"recombine_luminance: the luminance source {what} is not open. "
            "Open it, or run Recombine Luminance from the menu to pick another.")

    # 3) auto-pick: the first mono image, else the first other one
    if src_doc is None:
        others = [d for d in open_docs if d is not doc]
        mono = [d for d in others if np.asarray(d.image).ndim == 2
                or np.asarray(d.image).shape[2] == 1]
        src_doc = (mono or others or [None])[0]

    if src_doc is None:
        raise CommandError(
            "recombine_luminance: no luminance source found. "
            "Open another image, or pass preset {'source_title': ...} "
            "or {'source_doc_ptr': id(doc)}."
        )

    # ---- Execute recombine ----
    src_img = np.asarray(src_doc.image)

    def _f(key, default):
        v = p.get(key, default)
        return float(default if v is None else v)

    # what a replay needs: the source by name (a pointer dies with the session)
    replay = {k: v for k, v in p.items() if k != "source_doc_ptr"}
    try:
        replay["source_title"] = str(src_doc.display_name())
    except Exception:
        pass

    md = apply_recombine_to_doc(
        doc,
        src_img,
        method=p.get("method") or "rec709",
        weights=p.get("weights", None),
        blend=_f("blend", 1.0),
        soft_knee=_f("soft_knee", 0.0),
        pedestal=_f("pedestal", 0.05),
        saturation_boost=_f("saturation_boost", 0.0),
        chrominance_nr_sigma=_f("chrominance_nr_sigma", 0.0),
        replay_preset=replay,
    )
    return src_doc, md


def _source_titles_of(d) -> set:
    """Lower-case names a preset's source_title may give for a document:
    its display name, metadata display_name and the file's base name."""
    import os
    names = set()
    try:
        if hasattr(d, "display_name") and callable(d.display_name):
            names.add(str(d.display_name()).strip().lower())
    except Exception:
        pass
    try:
        md = getattr(d, "metadata", {}) or {}
        if md.get("display_name"):
            names.add(str(md["display_name"]).strip().lower())
        fp = md.get("file_path")
        if fp:
            names.add(os.path.basename(str(fp)).strip().lower())
    except Exception:
        pass
    names.discard("")
    return names

