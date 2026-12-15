# src/setiastro/saspro/surface_mosaic.py
#
# SetiAstro Suite Pro — Surface Mosaic
# Copyright (C) SetiAstro / Franklin Marek — www.setiastro.com
# Licensed under GPLv3.
#
# Texture-based mosaic builder for lunar / solar / planetary SURFACE panels.
# Unlike Mosaic Master (WCS + stars), there is nothing to plate-solve here, so
# tiles are registered by their surface texture. The registration primitives are
# reused wholesale from the planetary stacker/tracker — this module only adds the
# things a mosaic needs that a stack doesn't: overlap discovery, a global
# (drift-free) placement solve, photometric equalisation, and compositing.
#
# Input tiles are finished per-panel stacks: OPEN VIEWS in SASpro (the view I/O
# mirrors Perfect Palette Picker) and/or FILES added straight to the dialog, which
# are read in the worker so a 30-panel mosaic never has to be opened as 30 views.
from __future__ import annotations

import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import combinations
from typing import Optional, List, Tuple, Dict, Any, Callable
from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.file_utils import is_appledouble
import numpy as np
from PyQt6.QtCore import QCoreApplication

try:
    # No setNumThreads here: it is process-wide, so pinning it at import
    # left every tool single-threaded. The parallel phases below pin it
    # themselves and put it back.
    import cv2
except Exception:  # pragma: no cover - cv2 is a hard dep in practice
    cv2 = None

# ---- soft dependency: scipy only used for the optional similarity solve ----
try:
    from scipy.optimize import least_squares as _scipy_least_squares  # noqa: N813
except Exception:
    _scipy_least_squares = None

# ---------------------------------------------------------------------------
# Reuse everything we can from the planetary stacker/tracker. These are the
# exact same texture-registration kernels the SER stacker trusts; re-deriving
# them here would just be a second thing to keep in sync.
# ---------------------------------------------------------------------------
from setiastro.saspro.ser_tracking import _to_mono01
from setiastro.saspro.ser_stacker import (
    _bandpass,                    # illumination-robust, Hann-windowed match image
    _phase_corr_shift,            # subpixel translation between two same-size patches
    _estimate_rotation_fm,        # Fourier-Mellin rotation estimate
    _refine_shift_ssd,            # gradient-SSD subpixel polish
    _autoplace_aps,               # grid alignment points over signal
    _ap_phase_shifts_per_ap,      # per-AP local shifts (no search)
    _reject_ap_outliers,          # z-score rejection of AP shifts
    _dense_field_from_ap_shifts,  # sparse AP shifts -> dense displacement field
    _warp_by_dense_field,         # apply the dense field (cv2.remap)
    _quality_score,               # per-tile sharpness/feature richness
    _downsample_mono01,           # mono + downsample helper
)


def _tr(text: str) -> str:
    return QCoreApplication.translate("SurfaceMosaic", text)


# ===========================================================================
# Config
# ===========================================================================
@dataclass
class SurfaceMosaicConfig:
    # --- overlap discovery (ORB feature matching) ---
    orb_features: int = 4000
    feature_max_dim: int = 1600      # detect features on a downscale this big, scale kps back
    lowe_ratio: float = 0.75
    ransac_thresh: float = 3.0       # px, in feature-detection scale
    min_inliers: int = 12            # below this, the pair is considered non-overlapping
    min_overlap_px: int = 48         # minimum overlap side length for phase-corr refine
    # a candidate pair is only accepted if the actual overlap correlates this well
    # (rejects "ghost" matches — a confident-but-wrong placement on textureless data)
    min_overlap_ncc: float = 0.15
    sift_fallback: bool = True       # if ORB finds nothing, retry with SIFT (blobs, soft texture)
    phasecorr_fallback: bool = True  # exhaustive correlation search (phase-corr + patch NCC)
    limb_fallback: bool = True       # disk geometry (translation only): align solar/lunar limbs
    # matching-only enhancement so soft/unsharpened stacks still register (never
    # touches output pixels — the mosaic is always composited from originals).
    # Reuses SASpro multiscale decomposition: boost a mid-scale detail band that
    # sits above the per-pixel noise (layer 1 is often pure noise on soft data).
    enhance_matching: bool = True
    match_msd_layers: int = 4        # decomposition depth for the match proxy
    # per-layer boost gains (layer 1 = finest .. layer N). Layers 2 & 3 (~2px/4px
    # structure) default to 6; layer 1 (noise) and 4 (coarse) left at 1.
    match_msd_gains: Tuple[float, ...] = (1.0, 6.0, 6.0, 1.0)

    # --- pairwise refine ---
    refine_rotation: bool = True     # estimate per-pair rotation via Fourier-Mellin
    ssd_radius: int = 8

    # --- global solve ---
    solve_rotation: bool = False     # translation-only (v1) unless scipy is present + enabled
    anchor_index: int = 0            # tile pinned as the gauge origin

    # --- local (non-rigid) warp across seams ---
    local_warp: bool = True
    ap_size: int = 64
    ap_spacing: int = 48
    ap_min_mean: float = 0.02
    ap_field_grid: int = 32
    local_warp_min_shift: float = 0.5   # skip the field if median AP shift is below this (px)
    ap_min_struct: float = 0.5          # drop APs with < this fraction of median local structure
    ap_min_response: float = 0.30       # drop APs whose phase-corr response is below this
    seam_confine: bool = True           # confine each seam's warp to a band near it (edges
                                        # don't fight; unmeasurable edges stay soft, never doubled)
    seam_band_mult: float = 2.0         # band width = this * ap_size (medium)

    # --- photometric equalisation (Brown-Lowe gain compensation) ---
    photometric: bool = True
    photo_sigma_n: float = 10.0      # intensity error std (in 0..255-ish units)
    photo_sigma_g: float = 0.10      # gain prior std around 1.0
    radial_model: bool = True        # solar/lunar: equalise gains against a global
                                     # radial limb-darkening profile when a disk was
                                     # found (couples rows with zero overlap).
                                     # GAIN-ONLY: the sky can never be lifted.
    gradient_fit: bool = True        # per-tile quadratic gain SURFACE so overlaps
                                     # match across smooth per-panel gradients
                                     # (etalon/vignette). Multiplicative -> sky stays
                                     # black; limb-masked so no sky pixel is sampled.

    # --- compositing ---
    blend: str = "feather"           # "feather" | "multiband" | "none"
    quality_weighted_seam: bool = True   # let the sharper tile win in overlaps
    multiband_bands: int = 5
    border_value: float = 0.0

    # --- sphere reprojection (v2, hook only for now) ---
    # The Moon has it: lunar_solve below. Solar/planetary still stitch in the image plane.
    sphere_reproject: bool = False   # TODO: reuse _build_lonlat_grids / derotate_stack_lonshift

    # --- Lunar Solver placement (Moon only) ---
    # Each tile is placed on the Moon by the Lunar Solver and reprojected into the
    # anchor tile's view, so rotated, mirrored, rescaled, other-night and
    # non-overlapping tiles all land where they belong. Overlaps still set the
    # seams to sub-pixel; tiles the solver can't place are tied to placed ones by
    # their overlap.
    lunar_solve: bool = False
    lunar_site: Optional[Tuple[float, float, float]] = None   # (lat, lon E, m): dated solves only
    lunar_data_dir: Optional[str] = None                      # reference maps (None = the app's)
    # set by the lunar pipeline for the stages it shares with the overlap one
    _lunar_mode: bool = False
    _lunar_disk: Optional[Tuple[float, float, float]] = None  # (cx, cy, R) in mosaic px, limb in view


# ===========================================================================
# Data structures
# ===========================================================================
@dataclass
class Tile:
    idx: int
    name: str
    image: np.ndarray                       # (H,W) or (H,W,3) float32 [0..1]
    quality: float = 0.0
    # global pose: translation of the tile's (0,0) into mosaic space, plus rotation (deg)
    tx: float = 0.0
    ty: float = 0.0
    theta: float = 0.0
    gain: float = 1.0
    bias: float = 0.0
    # log-domain quadratic gain surface coeffs [1,u,v,u^2,uv,v^2] in normalised
    # tile coords u,v in [-1,1]; None = flat (no gradient correction)
    grad: Optional[tuple] = None
    # cached per-detector features {kind: (kps, des)} (filled lazily)
    _feat: Optional[dict] = field(default=None, repr=False)
    # cached small bandpassed proxy for the correlation search: (img, scale)
    _corr: Optional[tuple] = field(default=None, repr=False)
    # cached limb-arc extraction + free circle fit: ("ok", xs, ys, fit) or ("none",)
    _limb: Optional[tuple] = field(default=None, repr=False)
    # cached sharpened mono used for ALL alignment measurement (matching, subpixel
    # refine, local seam warp) — output is always composited from `image`
    _match: Optional[np.ndarray] = field(default=None, repr=False)
    # --- lunar placement ---
    meta: Optional[dict] = field(default=None, repr=False)   # headers + file path (capture time, stored solve)
    crop_xy: Tuple[int, int] = (0, 0)              # pixels trimmed from the left and the top
    src_shape: Optional[Tuple[int, int]] = None    # (h, w) before the trim
    lunar: Any = field(default=None, repr=False)   # LunarSolution of `image` (after the trim)
    lunar_how: str = ""                            # "stored", "solved" or "overlap"
    # a reprojected stand-in carries its source tile: (_LunarSource)
    _src: Any = field(default=None, repr=False)

    @property
    def h(self) -> int:
        return int(self.image.shape[0])

    @property
    def w(self) -> int:
        return int(self.image.shape[1])

    @property
    def is_color(self) -> bool:
        return self.image.ndim == 3 and self.image.shape[2] >= 3


@dataclass
class PairMatch:
    i: int
    j: int
    dx: float          # translation of tile j relative to tile i (mosaic px)
    dy: float
    dtheta: float      # rotation of j relative to i (deg)
    conf: float        # 0..1
    weight: float      # effective weight for the global solve (inliers / overlap area)


@dataclass
class MosaicResult:
    image: np.ndarray                 # (CH,CW) or (CH,CW,3) float32 [0..1]
    coverage: np.ndarray              # (CH,CW) float32 — how many tiles cover each pixel
    tiles: List[Tile]                 # tiles with solved poses/gains
    pairs: List[PairMatch]
    origin: Tuple[float, float]       # canvas (x0, y0) in mosaic coords
    anchor: int = 0                   # tile index pinned as the placement gauge
    unplaced: List[str] = field(default_factory=list)  # tiles that couldn't be matched
    rotated: List[str] = field(default_factory=list)  # unplaced only for being turned (shift-only build)
    unreadable: List[str] = field(default_factory=list)  # added files that couldn't be loaded
    # lunar placement: whether it ran, how each placed tile got there, the
    # mosaic's own placement on the Moon, and plain-language notes for the user
    lunar_mode: bool = False
    lunar_how: Dict[str, str] = field(default_factory=dict)
    lunar_solution: Any = None
    notes: List[str] = field(default_factory=list)
    # for the Tile layout panel: each tile's real outline on the canvas (tile idx ->
    # polygons, canvas px), and a small picture of the mosaic (uint8 RGB, (cw, ch))
    footprints: Dict[int, list] = field(default_factory=dict)
    preview: Any = None


# ===========================================================================
# Tile I/O — OPEN VIEWS (Perfect Palette Picker pattern) and/or FILES
# ===========================================================================
def _find_main_window():
    from PyQt6.QtWidgets import QMainWindow, QApplication
    app = QApplication.instance()
    if app is None:
        return None
    aw = app.activeWindow()
    if isinstance(aw, QMainWindow):
        return aw
    for tlw in app.topLevelWidgets():
        if isinstance(tlw, QMainWindow) and hasattr(tlw, "mdi"):
            return tlw
    for tlw in app.topLevelWidgets():
        if isinstance(tlw, QMainWindow):
            return tlw
    return None


def get_doc_manager(explicit=None):
    if explicit is not None:
        return explicit
    mw = _find_main_window()
    if mw is None:
        return None
    return getattr(mw, "docman", None) or getattr(mw, "doc_manager", None)


def list_open_views() -> List[Tuple[str, Any]]:
    """
    Return [(title, subwindow), ...] for every open image view.
    Same discovery strategy as Perfect Palette Picker: MDI subWindowList first,
    ImageSubWindow._registry as the reliable fallback.
    """
    mw = _find_main_window()
    if mw is None:
        return []

    try:
        from setiastro.saspro.subwindow import ImageSubWindow
    except Exception:
        ImageSubWindow = None

    out: List[Tuple[str, Any]] = []

    def _title(sub, view, doc) -> str:
        for getter in (
            lambda: (sub.windowTitle() or "").strip(),
            lambda: (view._effective_title() or "").strip(),
            lambda: (doc.display_name() or "").strip(),
        ):
            try:
                t = getter()
                if t:
                    return t
            except Exception:
                continue
        return "Untitled"

    mdi = getattr(mw, "mdi", None)
    if mdi is not None:
        try:
            for sub in mdi.subWindowList():
                try:
                    view = sub.widget()
                    if ImageSubWindow is not None and not isinstance(view, ImageSubWindow):
                        continue
                    doc = getattr(view, "document", None)
                    if doc is None or getattr(doc, "image", None) is None:
                        continue
                    out.append((_title(sub, view, doc), sub))
                except Exception:
                    continue
        except Exception:
            pass

    if not out and ImageSubWindow is not None:
        try:
            for view in list(ImageSubWindow._registry.values()):
                try:
                    doc = getattr(view, "document", None)
                    if doc is None or getattr(doc, "image", None) is None:
                        continue
                    sub = view._mdi_subwindow()
                    if sub is None:
                        continue
                    out.append((_title(sub, view, doc), sub))
                except Exception:
                    continue
        except Exception:
            pass

    # de-dupe titles, keep order
    seen, uniq = set(), []
    for t, sub in out:
        tt = str(t)
        if tt in seen:
            k = 2
            while f"{tt} ({k})" in seen:
                k += 1
            tt = f"{tt} ({k})"
        seen.add(tt)
        uniq.append((tt, sub))
    return uniq


def _as_float01(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype == np.uint8:
        return (a.astype(np.float32) / 255.0)
    if a.dtype == np.uint16:
        return (a.astype(np.float32) / 65535.0)
    return np.clip(a.astype(np.float32), 0.0, 1.0)


# panel files the dialog takes (file picker filter, dropped files, dropped folders)
TILE_FILE_EXTS = (".fit", ".fits", ".fts", ".fz", ".xisf", ".tif", ".tiff",
                  ".png", ".jpg", ".jpeg")

MAX_CROP_PCT = 25.0     # per edge; at the cap half of each axis is left


def _crop_offsets(shape, pct: float) -> Tuple[int, int]:
    """(cx, cy): pixels crop_edges trims from each side at `pct`."""
    pct = float(np.clip(pct, 0.0, MAX_CROP_PCT))
    if pct <= 0.0:
        return 0, 0
    h, w = shape[:2]
    return int(round(w * pct / 100.0)), int(round(h * pct / 100.0))


def crop_edges(img: np.ndarray, pct: float) -> np.ndarray:
    """Trim `pct` percent of the width from the left and right edges and of the
    height from the top and bottom (stacking edge artefacts: alignment borders,
    darkened rows). Returns a contiguous copy, or `img` itself at 0 %."""
    cx, cy = _crop_offsets(img.shape, pct)
    if cy == 0 and cx == 0:
        return img
    h, w = img.shape[:2]
    return np.ascontiguousarray(img[cy:h - cy, cx:w - cx])


# metadata a tile keeps for the Lunar Solver (capture time, a stored placement);
# the rest of a document's metadata is not needed and not held
_TILE_META_KEYS = ("original_header", "fits_header", "header", "file_path", "path", "lunar_solution")


def _make_tile(idx: int, name: str, img: np.ndarray, crop_pct: float = 0.0,
               meta: Optional[dict] = None) -> Tile:
    img = _as_float01(img)
    # collapse a singleton channel to mono; keep genuine RGB
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[..., 0]
    src_shape = tuple(int(v) for v in img.shape[:2])
    crop_xy = _crop_offsets(img.shape, crop_pct)
    img = crop_edges(img, crop_pct)        # before the quality score: edges would skew it

    t = Tile(idx=idx, name=name, image=img)
    t.src_shape, t.crop_xy = src_shape, crop_xy
    if isinstance(meta, dict):
        t.meta = {k: meta[k] for k in _TILE_META_KEYS if meta.get(k) is not None}
    try:
        t.quality = float(_quality_score(_downsample_mono01(img, max_dim=512)))
    except Exception:
        t.quality = 0.0
    return t


def tile_from_subwindow(idx: int, title: str, sub, crop_pct: float = 0.0) -> Optional[Tile]:
    """Pull the document image out of an MDI subwindow and wrap it as a Tile."""
    try:
        view = sub.widget()
        doc = getattr(view, "document", None)
        img = getattr(doc, "image", None) if doc is not None else None
        if img is None:
            return None
        meta = getattr(doc, "metadata", None)
    except Exception:
        return None
    return _make_tile(idx, title, img, crop_pct, meta if isinstance(meta, dict) else None)


def tile_from_file(idx: int, path: str, crop_pct: float = 0.0) -> Optional[Tile]:
    """Load a panel file as a Tile (same loader as File > Open); None if unreadable."""
    from setiastro.saspro.legacy.image_manager import load_image
    try:
        got = load_image(path)
    except Exception as e:
        print(f"[SurfaceMosaic] could not load {path}: {e}")
        return None
    img = got[0] if got else None
    if img is None:
        return None
    header = got[1] if len(got) > 1 else None
    return _make_tile(idx, os.path.basename(path), img, crop_pct,
                      {"original_header": header, "file_path": path})


def tiles_from_selection(selection: List[Tuple[str, Any]], crop_pct: float = 0.0) -> List[Tile]:
    tiles: List[Tile] = []
    for i, (title, sub) in enumerate(selection):
        t = tile_from_subwindow(i, title, sub, crop_pct)
        if t is not None:
            t.idx = len(tiles)
            tiles.append(t)
    return tiles


def push_mosaic_to_view(mosaic: np.ndarray, title: str = "Surface Mosaic", doc_manager=None,
                        lunar_solution=None):
    """Open the finished mosaic as a brand-new SASpro view (PPP push pattern).
    A lunar mosaic carries its placement on the Moon (LUN* cards), so the Lunar
    Solver, its rulers and the 3D relief work on it without solving again."""
    dm = get_doc_manager(doc_manager)
    if dm is None:
        raise RuntimeError("DocManager not found; cannot open mosaic view.")
    is_mono = (mosaic.ndim == 2)
    meta = {"is_mono": bool(is_mono)}
    if lunar_solution is not None:
        try:
            from setiastro.saspro.lunar_solver import store_solution_in_metadata
            store_solution_in_metadata(meta, lunar_solution)
        except Exception as e:
            print(f"[SurfaceMosaic] could not attach the Moon placement: {e}")
    if hasattr(dm, "open_array"):
        return dm.open_array(mosaic, metadata=meta, title=title)
    if hasattr(dm, "create_document"):
        return dm.create_document(image=mosaic, metadata=meta, name=title)
    raise RuntimeError("DocManager lacks open_array/create_document")


# ===========================================================================
# Stage 2 — Overlap graph (ORB + RANSAC).  NEW work.
# ===========================================================================
def _feature_mono_u8(mono01: np.ndarray, max_dim: int) -> Tuple[np.ndarray, float]:
    """
    Contrast-normalised uint8 for ORB from an already-mono (already-sharpened)
    image, downscaled to <= max_dim. Returns (u8, scale); full_res = kp / scale.
    """
    m = np.asarray(mono01, dtype=np.float32)
    H, W = m.shape[:2]
    scale = 1.0
    if max(H, W) > max_dim and cv2 is not None:
        scale = max_dim / float(max(H, W))
        m = cv2.resize(m, (max(2, int(W * scale)), max(2, int(H * scale))),
                       interpolation=cv2.INTER_AREA)
    lo, hi = np.percentile(m, (1.0, 99.5))
    if hi <= lo:
        hi = lo + 1e-3
    u8 = np.clip((m - lo) / (hi - lo), 0.0, 1.0)
    return (u8 * 255.0).astype(np.uint8), scale


_MSD_FUNCS = None


def _get_msd_funcs():
    """Lazy import of SASpro's multiscale decomposition (pulls Qt/resources, so
    only load it when matching enhancement is actually used)."""
    global _MSD_FUNCS
    if _MSD_FUNCS is None:
        try:
            from setiastro.saspro.multiscale_decomp import (
                multiscale_decompose, multiscale_reconstruct)
            _MSD_FUNCS = (multiscale_decompose, multiscale_reconstruct)
        except Exception:
            _MSD_FUNCS = (None, None)
    return _MSD_FUNCS


def _enhance_mono_for_features(m01: np.ndarray, cfg: SurfaceMosaicConfig) -> np.ndarray:
    """
    Boost a mid-scale detail band of the MATCHING proxy so soft / unsharpened
    stacks yield ORB features. Reuses SASpro's multiscale decomposition to isolate
    structure at a chosen scale (layer 3 ~ 4px radius, above the per-pixel noise
    that dominates layer 1 on soft data) and amplify it, then reconstruct. Unlike
    a local-contrast stretch, this pulls out structure that isn't already visible
    as contrast. Matching-only — the mosaic is always composited from the
    original pixels — so it can be aggressive without affecting output fidelity.
    """
    if not getattr(cfg, "enhance_matching", True):
        return m01
    decompose, reconstruct = _get_msd_funcs()
    if decompose is None:
        return m01
    layers = max(2, int(cfg.match_msd_layers))
    gains = list(cfg.match_msd_gains)
    try:
        details, residual = decompose(m01.astype(np.float32, copy=False), layers, 1.0)
        for i in range(len(details)):
            g = float(gains[i]) if i < len(gains) else 1.0
            if abs(g - 1.0) > 1e-6:
                details[i] = details[i] * g
        out = reconstruct(details, residual)
        return np.clip(out, 0.0, 1.0).astype(np.float32)
    except Exception:
        return m01


def _match_mono(tile: Tile, cfg: SurfaceMosaicConfig) -> np.ndarray:
    """
    Full-res sharpened mono used for EVERY alignment measurement — coarse ORB,
    subpixel refine, and the local seam-warp dense field. Computed once and
    cached. The mosaic is never built from this; output always comes from the
    original tile.image. With enhance_matching off this is just the plain mono,
    so behaviour reduces to measuring on the originals.
    """
    if tile._match is None:
        m = _to_mono01(tile.image).astype(np.float32, copy=False)
        tile._match = _enhance_mono_for_features(m, cfg)
    return tile._match


def _ensure_features(tile: Tile, cfg: SurfaceMosaicConfig, kind: str = "orb"):
    """
    Lazily detect+cache features of the given kind on the sharpened proxy.
    "orb": fast corner features — great on crisp texture (craters, granulation).
    "sift": DoG blob features — far better on soft, low-contrast mottling where
    ORB's corner detector finds nothing (this is what makes Photoshop-style
    auto-align work on mushy data). Returns (kps, des); des is None on failure.
    """
    if cv2 is None:
        return [], None
    if tile._feat is None:
        tile._feat = {}
    if kind in tile._feat:
        return tile._feat[kind]
    u8, scale = _feature_mono_u8(_match_mono(tile, cfg), cfg.feature_max_dim)
    det = None
    if kind == "orb":
        det = cv2.ORB_create(nfeatures=int(cfg.orb_features))
    elif kind == "sift" and hasattr(cv2, "SIFT_create"):
        det = cv2.SIFT_create(nfeatures=int(cfg.orb_features))
    if det is None:
        tile._feat[kind] = ([], None)
        return tile._feat[kind]
    try:
        kps, des = det.detectAndCompute(u8, None)
    except Exception:
        kps, des = None, None
    # scale keypoints back to full-res tile coordinates
    if kps and scale != 1.0:
        inv = 1.0 / scale
        for kp in kps:
            kp.pt = (kp.pt[0] * inv, kp.pt[1] * inv)
    tile._feat[kind] = (list(kps) if kps else [], des)
    return tile._feat[kind]


def _feature_transform(ti: Tile, tj: Tile, cfg: SurfaceMosaicConfig,
                       kind: str = "orb") -> Optional[Tuple[np.ndarray, int, int]]:
    """
    Feature matches between two tiles -> (M, inliers, good matches), where the
    2x3 similarity M (rotation + scale + translation) maps a pixel of j to its
    place in i; None if the pair doesn't overlap.
    """
    if cv2 is None:
        return None
    kpi, di = _ensure_features(ti, cfg, kind)
    kpj, dj = _ensure_features(tj, cfg, kind)
    if di is None or dj is None or len(kpi) < 4 or len(kpj) < 4:
        return None

    norm = cv2.NORM_HAMMING if kind == "orb" else cv2.NORM_L2
    bf = cv2.BFMatcher(norm, crossCheck=False)
    try:
        knn = bf.knnMatch(dj, di, k=2)   # query=j, train=i  -> maps j into i
    except Exception:
        return None

    good = []
    for m_n in knn:
        if len(m_n) < 2:
            continue
        m, n = m_n
        if m.distance < cfg.lowe_ratio * n.distance:
            good.append(m)
    if len(good) < cfg.min_inliers:
        return None

    src = np.float32([kpj[m.queryIdx].pt for m in good])  # in j
    dst = np.float32([kpi[m.trainIdx].pt for m in good])  # in i

    M, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC,
        ransacReprojThreshold=float(cfg.ransac_thresh),
    )
    if M is None or inliers is None:
        return None
    n_in = int(inliers.sum())
    if n_in < cfg.min_inliers:
        return None
    return M, n_in, len(good)


def _match_pair_features(ti: Tile, tj: Tile, cfg: SurfaceMosaicConfig,
                         kind: str = "orb") -> Optional[PairMatch]:
    """
    Coarse pairwise similarity (rotation+scale+translation) from feature matches.
    Returns j-relative-to-i translation/rotation, or None if the pair doesn't overlap.
    """
    got = _feature_transform(ti, tj, cfg, kind)
    if got is None:
        return None
    M, n_in, n_good = got
    # M maps a point in j -> its location in i. Translation part places j's origin in i.
    dx = float(M[0, 2])
    dy = float(M[1, 2])
    dtheta = math.degrees(math.atan2(float(M[1, 0]), float(M[0, 0])))
    conf = float(np.clip(n_in / max(1, n_good), 0.0, 1.0))
    return PairMatch(i=ti.idx, j=tj.idx, dx=dx, dy=dy, dtheta=dtheta,
                     conf=conf, weight=float(n_in))


# ===========================================================================
# Stage 3 — Pairwise refine on the overlap.  Reuses stacker primitives.
# ===========================================================================
def _integer_overlap(wi: int, hi: int, wj: int, hj: int, rdx: int, rdy: int):
    """
    Tile j sits at (rdx,rdy) relative to i (i.e. i-coord = j-coord + (rdx,rdy)).
    Return crop boxes (xi0,yi0, xj0,yj0, ow,oh) for the mutual overlap, or None.
    """
    xi0 = max(0, rdx)
    yi0 = max(0, rdy)
    xi1 = min(wi, wj + rdx)
    yi1 = min(hi, hj + rdy)
    ow, oh = xi1 - xi0, yi1 - yi0
    if ow <= 0 or oh <= 0:
        return None
    xj0 = xi0 - rdx
    yj0 = yi0 - rdy
    return xi0, yi0, xj0, yj0, ow, oh


def _refine_pair(ti: Tile, tj: Tile, coarse: PairMatch, cfg: SurfaceMosaicConfig) -> PairMatch:
    """
    Sub-pixel refine the coarse pair using phase correlation + FM rotation + SSD
    on the mutual overlap. Falls back to the coarse estimate if the overlap is too
    small to be reliable.

    The overlap here is extracted by translation only, so it is only valid when
    the pair has little relative rotation. For a genuinely rotated pair the crop
    would compare rotated-vs-unrotated content and phase correlation would return
    noise — so above a few degrees we trust the ORB similarity fit (which used the
    whole overlap, rotation-invariantly) and let the local seam warp clean up any
    residual at compose time.
    """
    if abs(coarse.dtheta) > 3.0:
        return coarse

    mi = _match_mono(ti, cfg)
    mj = _match_mono(tj, cfg)

    rdx, rdy = int(round(coarse.dx)), int(round(coarse.dy))
    box = _integer_overlap(ti.w, ti.h, tj.w, tj.h, rdx, rdy)
    if box is None:
        return coarse
    xi0, yi0, xj0, yj0, ow, oh = box
    if min(ow, oh) < cfg.min_overlap_px:
        return coarse

    ci = mi[yi0:yi0 + oh, xi0:xi0 + ow]
    cj = mj[yj0:yj0 + oh, xj0:xj0 + ow]

    # illumination-robust, windowed match images (handles the terminator gradient)
    bi = _bandpass(ci)
    bj = _bandpass(cj)

    # subpixel translation residual: shift cj by (sdx,sdy) to match ci.
    # phaseCorrelate gives how far cj's content MOVED relative to ci, so the
    # aligning shift is its negation (until 2026-12-06 the raw value was used:
    # the SSD polish below had to undo a doubled error, and without it the
    # refine made the offset worse).
    pdx, pdy, resp = _phase_corr_shift(bi, bj)
    sdx, sdy = -float(pdx), -float(pdy)

    # polish with gradient-SSD
    try:
        rdx2, rdy2, sconf = _refine_shift_ssd(bi, bj, sdx, sdy, radius=int(cfg.ssd_radius))
        sdx += float(rdx2)
        sdy += float(rdy2)
    except Exception:
        sconf = resp

    dtheta = coarse.dtheta
    if cfg.refine_rotation:
        try:
            ang, aconf = _estimate_rotation_fm(bi, bj)
            if aconf > 0.15 and abs(ang) < 15.0:
                dtheta = float(ang)
        except Exception:
            pass

    # The residual is measured on the overlap cut at the WHOLE-pixel offset
    # (rdx, rdy), so it adds to that, not to the unrounded coarse estimate
    # (which cost up to 0.5 px per axis until 2026-12-06).
    dx = float(rdx + sdx)
    dy = float(rdy + sdy)
    conf = float(np.clip(0.5 * resp + 0.5 * sconf, 0.0, 1.0))
    # weight blends inlier count with overlap area and correlation confidence
    weight = float(coarse.weight * (0.5 + 0.5 * conf) * (1.0 + math.log1p(ow * oh) / 20.0))
    return PairMatch(i=coarse.i, j=coarse.j, dx=dx, dy=dy, dtheta=dtheta,
                     conf=conf, weight=weight)


def _pair_overlap_ncc(ti: Tile, tj: Tile, pair: PairMatch, cfg: SurfaceMosaicConfig) -> float:
    """
    Normalised cross-correlation of the actual overlap after applying `pair`,
    measured on the sharpened match images. A genuine overlap correlates high; a
    ghost / wrong placement sits near zero. Returns NCC in [-1, 1], or -1 if the
    implied overlap is too small to judge.
    """
    th = math.radians(pair.dtheta)
    c, s = math.cos(th), math.sin(th)
    M = np.array([[c, -s, pair.dx], [s, c, pair.dy]], dtype=np.float32)  # j -> i frame
    return _overlap_ncc_affine(ti, tj, M, cfg)


def _overlap_ncc_affine(ti: Tile, tj: Tile, M: np.ndarray, cfg: SurfaceMosaicConfig) -> float:
    """_pair_overlap_ncc for any 2x3 M mapping tile j's pixels into tile i
    (scale too). Only pixels where both tiles have data count: a lunar
    stand-in's empty corners are left out."""
    if cv2 is None:
        return -1.0
    mi = _match_mono(ti, cfg).astype(np.float32, copy=False)
    mj = _match_mono(tj, cfg).astype(np.float32, copy=False)
    # High-pass both first. Without this, a smooth bright disk (solar/lunar limb)
    # correlates at almost any offset and would validate a ghost — the true
    # overlap only stands out in the high-frequency structure. Bandpass the source
    # content (no Hann window) so the warp's zero border doesn't taint the blur.
    hi_i = cv2.GaussianBlur(mi, (0, 0), 1.2) - cv2.GaussianBlur(mi, (0, 0), 6.0)
    hi_j = cv2.GaussianBlur(mj, (0, 0), 1.2) - cv2.GaussianBlur(mj, (0, 0), 6.0)
    M = np.asarray(M, dtype=np.float32)
    jw = cv2.warpAffine(hi_j, M, (ti.w, ti.h), flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    vj = cv2.warpAffine(np.ones((tj.h, tj.w), np.float32), M, (ti.w, ti.h),
                        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    mask = vj > 0.5
    if ti._src is not None:
        # eroded so the high-pass ring at the empty corners stays out
        mask &= cv2.erode(ti._src.valid.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    if int(mask.sum()) < cfg.min_overlap_px * cfg.min_overlap_px:
        return -1.0
    a = hi_i[mask].astype(np.float64)
    b = jw[mask].astype(np.float64)
    a -= a.mean(); b -= b.mean()
    denom = float(np.sqrt((a * a).sum()) * np.sqrt((b * b).sum())) + 1e-9
    return float((a * b).sum() / denom)


def _corr_small(tile: Tile, cfg: SurfaceMosaicConfig):
    """Cached small (<=512px) proxy for the correlation search: light denoise +
    WIDE high-pass. A narrow bandpass can sit below soft data's structure scale
    and keep only noise; subtracting a 16-sigma blur removes just the smooth
    illumination (disk falloff) and keeps structure at every other scale.
    Returns (img, scale) where full_res = small_coord / scale."""
    if tile._corr is None:
        m = _match_mono(tile, cfg)
        H, W = m.shape[:2]
        sc = min(1.0, 512.0 / float(max(H, W)))
        if sc < 1.0:
            sm = cv2.resize(m, (max(8, int(W * sc)), max(8, int(H * sc))),
                            interpolation=cv2.INTER_AREA)
        else:
            sm = m.astype(np.float32, copy=True)
        sm = cv2.GaussianBlur(sm, (0, 0), 1.0)              # denoise
        hp = sm - cv2.GaussianBlur(sm, (0, 0), 16.0)        # remove illumination only
        hp -= float(hp.mean())
        hp /= (float(hp.std()) + 1e-6)
        tile._corr = (hp.astype(np.float32), sc)
    return tile._corr


def _coarse_ncc(bi: np.ndarray, bj: np.ndarray, dx: float, dy: float) -> float:
    """Quick overlap NCC at the small scale for a candidate translation."""
    h, w = bi.shape
    M = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
    jw = cv2.warpAffine(bj, M, (w, h), flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    vj = cv2.warpAffine(np.ones_like(bj), M, (w, h), flags=cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    m = vj > 0.5
    if int(m.sum()) < 24 * 24:
        return -1.0
    a = bi[m].astype(np.float64); b = jw[m].astype(np.float64)
    a -= a.mean(); b -= b.mean()
    den = float(np.sqrt((a * a).sum()) * np.sqrt((b * b).sum())) + 1e-9
    return float((a * b).sum() / den)


def _match_pair_corrsearch(ti: Tile, tj: Tile, cfg: SurfaceMosaicConfig) -> Optional[PairMatch]:
    """
    Exhaustive translation search for when no feature detector bites. Full-frame
    phase correlation alone is weak on mosaic panels (it assumes the two frames
    are mostly the same image, but panels share only a partial overlap), so this
    slides a 3x3 grid of patches from tile j over tile i with normalised
    cross-correlation (cv2.matchTemplate) — partial overlap is handled by
    construction, whichever edge or corner it lives on. Candidates from the
    patch search plus a phase-corr attempt are scored by coarse overlap NCC and
    the best is returned (full validation happens upstream). Translation only.
    """
    if cv2 is None:
        return None
    bi, si = _corr_small(ti, cfg)
    bj, sj = _corr_small(tj, cfg)
    if bi.shape != bj.shape or abs(si - sj) > 1e-9:
        return None   # mosaic panels from one camera share a size; keep it simple

    cands: List[Tuple[float, float]] = []
    try:
        # content move of j relative to i; j sits at minus that (i = j + d)
        dx, dy, _resp = _phase_corr_shift(bi, bj)
        cands.append((-float(dx), -float(dy)))
    except Exception:
        pass

    H, W = bj.shape
    gstd = float(bj.std()) + 1e-6
    # two patch sizes: coarse for wide overlaps, fine so a patch still fits
    # entirely inside a thin (~25%) overlap strip; grid reaches every edge
    for frac in (0.4, 0.22):
        ph, pw = int(H * frac), int(W * frac)
        if ph < 12 or pw < 12 or bi.shape[0] <= ph or bi.shape[1] <= pw:
            continue
        for fy in (0.0, 0.39, 0.78):
            for fx in (0.0, 0.39, 0.78):
                y0 = min(int(fy * H), H - ph)
                x0 = min(int(fx * W), W - pw)
                patch = bj[y0:y0 + ph, x0:x0 + pw]
                if float(patch.std()) < 0.25 * gstd:
                    continue   # flat patch (sky / featureless) can't localise
                try:
                    res = cv2.matchTemplate(bi, patch, cv2.TM_CCOEFF_NORMED)
                except Exception:
                    continue
                _mn, mx, _ml, loc = cv2.minMaxLoc(res)
                if mx < 0.2:
                    continue
                cands.append((float(loc[0] - x0), float(loc[1] - y0)))

    if not cands:
        return None

    # dedup (3px bins at small scale), then score every candidate by coarse NCC
    seen, uniq = set(), []
    for dx, dy in cands:
        key = (round(dx / 3.0), round(dy / 3.0))
        if key in seen:
            continue
        seen.add(key)
        uniq.append((dx, dy))
    best = None
    for dx, dy in uniq:
        ncc = _coarse_ncc(bi, bj, dx, dy)
        if best is None or ncc > best[2]:
            best = (dx, dy, ncc)
    if best is None or best[2] < max(0.08, 0.5 * float(cfg.min_overlap_ncc)):
        return None
    dx, dy, ncc = best
    return PairMatch(i=ti.idx, j=tj.idx, dx=float(dx / si), dy=float(dy / si),
                     dtheta=0.0, conf=float(np.clip(ncc, 0.0, 1.0)),
                     weight=float(8.0 + 20.0 * max(0.0, ncc)))


def _fit_circle(xs: np.ndarray, ys: np.ndarray):
    """Algebraic (Kasa) least-squares circle fit. Returns (cx, cy, r, rms) or None."""
    x = xs.astype(np.float64); y = ys.astype(np.float64)
    if len(x) < 12:
        return None
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    b = x * x + y * y
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy, c = sol
    val = c + cx * cx + cy * cy
    if val <= 0:
        return None
    r = float(np.sqrt(val))
    d = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    rms = float(np.sqrt(np.mean((d - r) ** 2)))
    return float(cx), float(cy), r, rms


def _limb_points(mono: np.ndarray, cfg: SurfaceMosaicConfig):
    """
    Extract the limb-arc pixels of a partial disk: the disk/sky boundary that is
    adjacent to sky, with the frame-cut border excluded. Returns
    (xs, ys, (disk_cx, disk_cy)) — the disk-mask centroid tells the caller which
    side of the arc the disk centre physically lies on — or None.

    Thresholding is percentile-based, not Otsu: on a tile that is ~98% disk with
    a sliver of sky in one corner the histogram is unimodal, and Otsu splits
    WITHIN the disk instead of disk-vs-sky. The 0.2th percentile still samples
    the sky whenever it covers >=0.2% of the frame, so even a corner sliver
    yields a clean split.
    """
    if cv2 is None:
        return None
    u8 = (np.clip(mono, 0.0, 1.0) * 255.0).astype(np.uint8)
    lo = float(np.percentile(u8, 0.2))
    hi = float(np.percentile(u8, 99.5))
    if hi - lo < 20.0:
        return None                       # no dark/bright split -> all disk (or all sky)
    thr = lo + 0.35 * (hi - lo)
    disk = (u8 > thr).astype(np.uint8)
    frac = float(disk.mean())
    if frac < 0.005 or frac > 0.998:      # keep even a ~0.2% sky sliver
        return None
    k = np.ones((5, 5), np.uint8)
    disk = cv2.morphologyEx(disk, cv2.MORPH_OPEN, k)
    disk = cv2.morphologyEx(disk, cv2.MORPH_CLOSE, k)
    grad = cv2.morphologyEx(disk, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    sky_dil = cv2.dilate((disk == 0).astype(np.uint8), k) > 0
    limb = grad & sky_dil
    b = 3
    limb[:b, :] = False; limb[-b:, :] = False; limb[:, :b] = False; limb[:, -b:] = False
    ys, xs = np.where(limb)
    if len(xs) < 40:
        return None
    dys, dxs = np.where(disk > 0)
    dc = (float(dxs.mean()), float(dys.mean()))
    return xs.astype(np.float64), ys.astype(np.float64), dc


def _fit_center_fixed_r(xs, ys, R, cx0, cy0):
    """
    Gauss-Newton fit of a circle CENTRE with the radius held fixed at R (seeded
    from cx0,cy0). Fixing the radius pins the centre even from a short, shallow
    arc that an unconstrained fit would leave unstable. Returns (cx, cy, rms) or
    None.
    """
    cx, cy = float(cx0), float(cy0)
    for _ in range(30):
        dx = xs - cx; dy = ys - cy
        ri = np.sqrt(dx * dx + dy * dy) + 1e-9
        res = ri - R
        Jx = -dx / ri; Jy = -dy / ri
        a11 = float(np.dot(Jx, Jx)); a12 = float(np.dot(Jx, Jy)); a22 = float(np.dot(Jy, Jy))
        b0 = -float(np.dot(Jx, res)); b1 = -float(np.dot(Jy, res))
        det = a11 * a22 - a12 * a12
        if abs(det) < 1e-9:
            return None
        ddx = (b0 * a22 - b1 * a12) / det
        ddy = (a11 * b1 - a12 * b0) / det
        cx += ddx; cy += ddy
        if abs(ddx) + abs(ddy) < 1e-3:
            break
    ri = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
    rms = float(np.sqrt(np.mean((ri - R) ** 2)))
    return cx, cy, rms


def _tile_limb(tile: Tile, cfg: SurfaceMosaicConfig):
    """Cached limb-arc extraction for a tile:
    ("ok", xs, ys, freefit_or_None, (disk_cx, disk_cy)) or ("none",).
    freefit may be None for a sliver arc where the unconstrained Kasa fit is
    degenerate — the tile is still usable via the fixed-radius disk-side seed."""
    if tile._limb is None:
        pts = _limb_points(_to_mono01(tile.image), cfg)
        if pts is None:
            tile._limb = ("none",)
        else:
            xs, ys, dc = pts
            fit = _fit_circle(xs, ys)
            tile._limb = ("ok", xs, ys, fit, dc)
    return tile._limb


def _limb_solution(tiles: List[Tile], cfg: SurfaceMosaicConfig):
    """
    Fit the shared disk across all limb-bearing tiles: hub (best-conditioned free
    arc fit) sets the radius R; every limb tile's centre is refit at that fixed
    radius from a GEOMETRIC seed — a sliver arc is nearly straight, so an
    unconstrained fit can put the centre on the WRONG side, but the disk-mask
    centroid tells us which side the disk physically lies on, so we seed at
    arc_midpoint + R * (towards disk) and Gauss-Newton lands in the right basin.
    Returns (R, hub_pos, {pos: (cx, cy, rms)}) in TILE coordinates, or None.
    """
    info = {}   # pos -> [xs, ys, freefit, dc]
    for pos, t in enumerate(tiles):
        lb = _tile_limb(t, cfg)
        if lb[0] != "ok":
            continue
        info[pos] = [lb[1], lb[2], lb[3], lb[4]]
    if not info:
        return None

    def _quality(pos):
        ff = info[pos][2]
        if ff is None:
            return -1.0
        return len(info[pos][0]) / (1.0 + ff[3])
    hub = max(info, key=_quality)
    if info[hub][2] is None:
        return None
    R = float(info[hub][2][2])
    span = max(max(t.h, t.w) for t in tiles)
    if R < 0.2 * min(tiles[hub].h, tiles[hub].w) or R > 200.0 * span:
        return None

    centres = {}
    for pos, (xs, ys, freefit, dc) in info.items():
        pmx, pmy = float(xs.mean()), float(ys.mean())
        vx, vy = dc[0] - pmx, dc[1] - pmy
        nrm = math.hypot(vx, vy)
        if nrm < 1e-6:
            if freefit is None:
                continue
            seed = (freefit[0], freefit[1])
        else:
            seed = (pmx + R * vx / nrm, pmy + R * vy / nrm)
        ref = _fit_center_fixed_r(xs, ys, R, seed[0], seed[1])
        if ref is None:
            continue
        cxf, cyf, rmsf = ref
        if rmsf > max(3.0, 0.05 * R):
            continue    # points don't actually lie on a circle of radius R
        centres[pos] = (cxf, cyf, rmsf)
    if hub not in centres or not centres:
        return None
    return R, hub, centres


def _limb_edges(tiles: List[Tile], cfg: SurfaceMosaicConfig,
                have: set) -> List[PairMatch]:
    """
    GLOBAL limb stage. Every tile that shows a limb arc lies on the SAME disk, so
    the disk centre is a shared reference that links limb tiles even when they
    don't overlap each other at all. Emits hub->tile edges from the shared-disk
    solution. Translation only — callers gate on solve_rotation.
    """
    sol = _limb_solution(tiles, cfg)
    if sol is None:
        return []
    R, hub, centres = sol
    if len(centres) < 2:
        return []

    tight = max(2.5, 0.03 * R)
    out: List[PairMatch] = []
    for pos, (cx, cy, rms) in centres.items():
        if pos == hub:
            continue
        key = (hub, pos) if hub < pos else (pos, hub)
        if key in have:
            continue    # already connected by a validated texture match
        hi, hj = tiles[hub], tiles[pos]
        cand = PairMatch(i=hi.idx, j=hj.idx,
                         dx=float(centres[hub][0] - cx),
                         dy=float(centres[hub][1] - cy),
                         dtheta=0.0, conf=0.45, weight=12.0)
        refined = _refine_pair(hi, hj, cand, cfg)
        ncc = _pair_overlap_ncc(hi, hj, refined, cfg)
        if ncc >= max(0.05, 0.5 * float(cfg.min_overlap_ncc)):
            # tiles overlap and the overlap agrees — full-strength edge
            refined.conf = float(np.clip(0.5 * refined.conf + 0.5 * max(0.0, ncc), 0.0, 1.0))
            refined.weight = float(refined.weight * (0.5 + max(0.0, ncc)))
            out.append(refined)
        elif ncc < -0.5 and rms <= tight and centres[hub][2] <= tight:
            # no mutual overlap to check (NCC sentinel) — accept on geometry
            # alone, but only when both fixed-R fits are tight
            out.append(refined)
    return out


def _validated(ti: Tile, tj: Tile, cand: PairMatch,
               cfg: SurfaceMosaicConfig) -> Optional[PairMatch]:
    """Refine a candidate and gate it on the ghost-proof overlap NCC."""
    refined = _refine_pair(ti, tj, cand, cfg)
    ncc = _pair_overlap_ncc(ti, tj, refined, cfg)
    if ncc < cfg.min_overlap_ncc:
        return None
    refined.conf = float(np.clip(0.5 * refined.conf + 0.5 * max(0.0, ncc), 0.0, 1.0))
    refined.weight = float(refined.weight * (0.5 + max(0.0, ncc)))
    return refined


def _precompute_tile_caches(tiles: List[Tile], cfg: SurfaceMosaicConfig,
                            workers: int) -> None:
    """
    Populate every tile's lazy caches (sharpened match mono, ORB/SIFT features,
    correlation proxy) up front, ONE job per tile so each cache has a single
    writer. After this the pairwise matching is read-only on tiles and safe to
    run across threads. Also faster: features are computed once per tile instead
    of on first-touch during matching.
    """
    _get_msd_funcs()   # pre-warm the global lazy import so threads don't race it

    def job(t: Tile):
        _match_mono(t, cfg)
        if cv2 is not None:
            _ensure_features(t, cfg, "orb")
            if cfg.sift_fallback:
                _ensure_features(t, cfg, "sift")
            if cfg.phasecorr_fallback:
                _corr_small(t, cfg)

    if workers > 1 and len(tiles) > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(job, tiles))
    else:
        for t in tiles:
            job(t)


# Largest pair rotation (deg) a translation-only build accepts. Measured on real
# same-session panels: Sun (37 pairs) max 0.31 deg, Moon (56 pairs) max 0.12 deg.
# 1 deg is already ~18 px at the far edge of a 2000 px tile, more than the seam
# blend can hide; a tile turned by more is left out unless Solve rotation is on.
_MAX_SHIFT_ONLY_ROTATION = 1.0


def _rotated_tiles(n: int, pairs: List[PairMatch], anchor: int) -> Dict[int, float]:
    """
    Tiles a translation-only build can't place: {tile index: its turn against the
    anchor, deg}. A tile joined to the anchor through near-level pairs is level;
    one reached only through a turned pair is not, even when the turns cancel
    (its overlap offsets are measured in the turned tile's frame). Tiles with no
    pair path to the anchor are not listed (they are unplaced for another reason).
    """
    from collections import deque
    adj: Dict[int, list] = {k: [] for k in range(n)}
    for p in pairs:
        adj[p.i].append((p.j, float(p.dtheta)))
        adj[p.j].append((p.i, -float(p.dtheta)))
    th: Dict[int, float] = {anchor: 0.0}
    dq = deque([anchor])
    while dq:                               # level tiles: near-zero turns only
        u = dq.popleft()
        for v, d in adj[u]:
            if v not in th and abs(d) <= _MAX_SHIFT_ONLY_ROTATION:
                th[v] = th[u] + d
                dq.append(v)
    level = set(th)
    dq = deque(sorted(level))
    while dq:                               # the rest of the anchor's component
        u = dq.popleft()
        for v, d in adj[u]:
            if v not in th:
                th[v] = th[u] + d
                dq.append(v)
    return {k: (a + 180.0) % 360.0 - 180.0 for k, a in th.items() if k not in level}


def build_overlap_graph(tiles: List[Tile], cfg: SurfaceMosaicConfig,
                        progress_cb: Optional[Callable] = None,
                        rotated_out: Optional[Dict[int, float]] = None) -> List[PairMatch]:
    """
    Alignment ladder, strongest evidence first. Per pair:
      1a. ORB corners (fast; crisp texture)
      1b. SIFT blobs (soft, low-contrast texture where ORB finds nothing)
      2.  exhaustive correlation search (no features needed; translation only)
    then one GLOBAL stage:
      3.  limb geometry — links every limb-bearing tile through the shared disk
          centre, including tiles that don't overlap each other (rotation off).
    Every candidate from every tier must clear the overlap-NCC ghost gate (limb
    edges between non-overlapping tiles clear a geometric-tightness gate instead).

    Pairwise matching is O(n^2) but every pair is independent, so it runs across
    threads (cv2 calls release the GIL). Caches are pre-computed per tile first to
    avoid a write race, and results are assembled in combo order so the output is
    identical to the serial path.
    """
    combos = list(combinations(range(len(tiles)), 2))
    ncpu = os.cpu_count() or 1

    def match_job(item):
        idx, (i, j) = item
        got = None
        cand = _match_pair_features(tiles[i], tiles[j], cfg, kind="orb")
        if cand is not None:
            got = _validated(tiles[i], tiles[j], cand, cfg)
        if got is None and cfg.sift_fallback:
            cand = _match_pair_features(tiles[i], tiles[j], cfg, kind="sift")
            if cand is not None:
                got = _validated(tiles[i], tiles[j], cand, cfg)
        if got is None and cfg.phasecorr_fallback:
            cand = _match_pair_corrsearch(tiles[i], tiles[j], cfg)
            if cand is not None:
                got = _validated(tiles[i], tiles[j], cand, cfg)
        return idx, got

    results: List[Optional[PairMatch]] = [None] * len(combos)
    old_threads = None
    try:
        old_threads = cv2.getNumThreads(); cv2.setNumThreads(1)
    except Exception:
        old_threads = None
    try:
        _precompute_tile_caches(tiles, cfg, max(1, min(len(tiles), ncpu)))
        workers = max(1, min(len(combos), ncpu))
        if workers > 1 and len(combos) > 1:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                done = 0
                for idx, got in ex.map(match_job, list(enumerate(combos))):
                    results[idx] = got
                    done += 1
                    if progress_cb:
                        progress_cb(done, len(combos), _tr("Matching tiles"))
        else:
            for item in enumerate(combos):
                idx, got = match_job(item)
                results[idx] = got
                if progress_cb:
                    progress_cb(idx + 1, len(combos), _tr("Matching tiles"))
    finally:
        try:
            if old_threads is not None:
                cv2.setNumThreads(old_threads)
        except Exception:
            pass

    # assemble in deterministic combo order (identical to the serial path)
    found = [results[idx] for idx in range(len(combos)) if results[idx] is not None]
    # translation-only: a tile turned against the anchor can't be placed by a shift.
    # Pasted unrotated it would be wrong and drag its neighbours, so it is left out
    # (the dialog offers Solve rotation) along with every pair and limb edge it has.
    shift_only = not cfg.solve_rotation
    rotated: Dict[int, float] = {}
    if shift_only and found:
        anchor = int(np.clip(cfg.anchor_index, 0, len(tiles) - 1))
        rotated = _rotated_tiles(len(tiles), found, anchor)
        for k, ang in sorted(rotated.items()):
            if abs(ang) > _MAX_SHIFT_ONLY_ROTATION:
                print(f"[SurfaceMosaic] {tiles[k].name}: turned {ang:+.1f} deg against the "
                      f"anchor; left out while Solve rotation is off")
            else:
                print(f"[SurfaceMosaic] {tiles[k].name}: overlaps only turned tiles; "
                      f"left out while Solve rotation is off")
    if rotated_out is not None:
        rotated_out.update(rotated)
    pairs: List[PairMatch] = []
    have: set = set()
    for idx, (i, j) in enumerate(combos):
        got = results[idx]
        if got is None:
            continue
        if shift_only and (got.i in rotated or got.j in rotated
                           or abs(got.dtheta) > _MAX_SHIFT_ONLY_ROTATION):
            continue
        pairs.append(got)
        have.add((i, j))

    if cfg.limb_fallback and not cfg.solve_rotation:
        pairs.extend(e for e in _limb_edges(tiles, cfg, have)
                     if e.i not in rotated and e.j not in rotated)

    if progress_cb:
        progress_cb(len(combos), len(combos), _tr("Matching tiles"))
    return pairs


# ===========================================================================
# Stage 4 — Global bundle adjustment.  NEW work.
# ===========================================================================
def _connected_component(n: int, pairs: List[PairMatch], anchor: int) -> set:
    adj: Dict[int, set] = {k: set() for k in range(n)}
    for p in pairs:
        adj[p.i].add(p.j)
        adj[p.j].add(p.i)
    seen, stack = set(), [anchor]
    while stack:
        u = stack.pop()
        if u in seen:
            continue
        seen.add(u)
        stack.extend(adj[u] - seen)
    return seen


def _solve_translation(tiles: List[Tile], pairs: List[PairMatch], cfg: SurfaceMosaicConfig) -> None:
    """
    Weighted least-squares over per-tile translations. Each pair contributes
    (tx_j - tx_i) = dx_ij and (ty_j - ty_i) = dy_ij with weight w_ij.
    Anchor tile pinned at (0,0). x and y solve independently (linear).
    """
    n = len(tiles)
    anchor = int(np.clip(cfg.anchor_index, 0, n - 1))

    def _solve_axis(get: Callable[[PairMatch], float]) -> np.ndarray:
        A = np.zeros((n, n), dtype=np.float64)
        b = np.zeros(n, dtype=np.float64)
        for p in pairs:
            w = float(max(1e-6, p.weight))
            i, j, d = p.i, p.j, get(p)
            A[i, i] += w; A[j, j] += w
            A[i, j] -= w; A[j, i] -= w
            b[i] -= w * d          # residual (tx_j - tx_i) = d  -> derivative wrt tx_i
            b[j] += w * d
        # gauge: pin the anchor at 0
        A[anchor, :] = 0.0
        A[anchor, anchor] = 1.0
        b[anchor] = 0.0
        try:
            return np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(A, b, rcond=None)[0]

    tx = _solve_axis(lambda p: p.dx)
    ty = _solve_axis(lambda p: p.dy)
    for k, t in enumerate(tiles):
        t.tx = float(tx[k])
        t.ty = float(ty[k])
        t.theta = 0.0


def _seed_similarity(tiles: List[Tile], pairs: List[PairMatch], cfg: SurfaceMosaicConfig) -> None:
    """
    Seed each tile's (theta, tx, ty) by propagating the pairwise (dtheta, d) out
    from the anchor along a spanning tree of the overlap graph. Composing the
    transforms as we go — theta_j = theta_i + dtheta, t_j = t_i + R(theta_i)d —
    gives the nonlinear solver a starting point already near the answer, which is
    what lets it place a rotated tile instead of getting stuck at all-zeros.
    """
    from collections import deque
    n = len(tiles)
    anchor = int(np.clip(cfg.anchor_index, 0, n - 1))

    adj: Dict[int, list] = {k: [] for k in range(n)}
    for p in pairs:
        adj[p.i].append((p.j, +1, p))   # forward: j relative to i
        adj[p.j].append((p.i, -1, p))   # reverse: i relative to j

    th = [None] * n; tx = [None] * n; ty = [None] * n
    th[anchor], tx[anchor], ty[anchor] = 0.0, 0.0, 0.0
    dq = deque([anchor])
    while dq:
        u = dq.popleft()
        for (v, sign, p) in adj[u]:
            if th[v] is not None:
                continue
            dth = math.radians(p.dtheta)
            dx, dy = float(p.dx), float(p.dy)
            if sign > 0:                         # u=i, v=j
                thv = th[u] + dth
                cu, su = math.cos(th[u]), math.sin(th[u])
                tx[v] = tx[u] + (cu * dx - su * dy)
                ty[v] = ty[u] + (su * dx + cu * dy)
            else:                                # u=j, v=i  (invert the relation)
                thv = th[u] - dth
                cv_, sv_ = math.cos(thv), math.sin(thv)
                tx[v] = tx[u] - (cv_ * dx - sv_ * dy)
                ty[v] = ty[u] - (sv_ * dx + cv_ * dy)
            th[v] = thv
            dq.append(v)

    for k in range(n):
        if th[k] is None:                        # tile not connected to anchor
            th[k], tx[k], ty[k] = 0.0, 0.0, 0.0
        tiles[k].theta = math.degrees(th[k])
        tiles[k].tx = float(tx[k])
        tiles[k].ty = float(ty[k])


def _solve_similarity_scipy(tiles: List[Tile], pairs: List[PairMatch], cfg: SurfaceMosaicConfig) -> None:
    """
    Joint (tx, ty, theta) solve. Composes the poses as real 2-D similarity
    transforms — the pairwise translation is rotated into each tile's own frame
    via R(theta_i) — seeds from a spanning-tree propagation, and uses a robust
    loss so a single bad pair can't drag the whole solution. Falls back to the
    translation-only solve if scipy is unavailable.
    """
    if _scipy_least_squares is None:
        # No scipy: the spanning-tree seed already places rotated tiles (it just
        # can't do the robust loop-closure refine). Still far better than a
        # translation-only solve, which ignores rotation entirely.
        _seed_similarity(tiles, pairs, cfg)
        return

    _seed_similarity(tiles, pairs, cfg)

    n = len(tiles)
    anchor = int(np.clip(cfg.anchor_index, 0, n - 1))
    free = [k for k in range(n) if k != anchor]
    index = {k: p for p, k in enumerate(free)}
    # scale rotation residuals into pixel-equivalent units (a 1-rad error is ~R px
    # of edge misalignment) so angles and translations are commensurate in the solve
    rad_to_px = 0.5 * float(np.mean([math.hypot(t.w, t.h) for t in tiles])) or 1.0

    def pack() -> np.ndarray:
        v = np.zeros(3 * len(free))
        for k in free:
            b = 3 * index[k]
            v[b:b + 3] = (tiles[k].tx, tiles[k].ty, math.radians(tiles[k].theta))
        return v

    def pose(k: int, v: np.ndarray) -> Tuple[float, float, float]:
        if k == anchor:
            return 0.0, 0.0, 0.0
        b = 3 * index[k]
        return float(v[b]), float(v[b + 1]), float(v[b + 2])

    def _wrap(a: float) -> float:
        return math.atan2(math.sin(a), math.cos(a))

    def residuals(v: np.ndarray) -> np.ndarray:
        res = []
        for p in pairs:
            txi, tyi, thi = pose(p.i, v)
            txj, tyj, thj = pose(p.j, v)
            w = math.sqrt(max(1e-6, p.weight))
            ci, si = math.cos(thi), math.sin(thi)
            # pairwise offset expressed in tile i's rotated frame: t_j - t_i = R(thi) d
            drx = ci * p.dx - si * p.dy
            dry = si * p.dx + ci * p.dy
            res.append(w * ((txj - txi) - drx))
            res.append(w * ((tyj - tyi) - dry))
            res.append(w * rad_to_px * _wrap(thj - thi - math.radians(p.dtheta)))
        return np.asarray(res, dtype=np.float64)

    try:
        sol = _scipy_least_squares(residuals, pack(), method="trf",
                                   loss="soft_l1", max_nfev=400)
        xopt = sol.x
    except Exception:
        xopt = pack()   # keep the seed if the optimiser fails

    for k in free:
        txk, tyk, thk = pose(k, xopt)
        tiles[k].tx, tiles[k].ty, tiles[k].theta = txk, tyk, math.degrees(thk)
    tiles[anchor].tx = tiles[anchor].ty = tiles[anchor].theta = 0.0


def global_bundle_adjust(tiles: List[Tile], pairs: List[PairMatch],
                         cfg: SurfaceMosaicConfig) -> List[int]:
    """
    Solve tile poses and return the indices of any tiles that could NOT be placed
    (not connected to the anchor through a validated overlap). These are excluded
    from the mosaic entirely — a tile that didn't match is not composited at all
    (no side-by-side filler), and the caller fails outright if fewer than two
    tiles actually merged.
    """
    n = len(tiles)
    anchor = int(np.clip(cfg.anchor_index, 0, n - 1))

    if pairs:
        if cfg.solve_rotation:
            _solve_similarity_scipy(tiles, pairs, cfg)
        else:
            _solve_translation(tiles, pairs, cfg)
        comp = _connected_component(n, pairs, anchor)
    else:
        comp = {anchor}

    return [k for k in range(n) if k not in comp]


# ===========================================================================
# Stage 7 — Photometric equalisation.  NEW work.
# gain+bias overlap solve, plus a radial limb-darkening model for disk targets
# ===========================================================================
def _equalize_overlap(tiles: List[Tile], pairs: List[PairMatch],
                      cfg: SurfaceMosaicConfig) -> None:
    """
    Robust GAIN-ONLY equalisation from the BRIGHT overlap content. For every
    overlapping pair, take the aligned overlap pixels where BOTH tiles are bright
    (sky excluded entirely, so glint/background can't drag the statistic) and
    constrain the gain ratio by the median bright level: g_i*med_a = g_j*med_b.
    Solved jointly in log-gains with a prior toward 1. No bias term anywhere:
    gains cannot lift the sky (g * 0 = 0), so the background stays black by
    construction.
    """
    if not pairs:
        return
    n = len(tiles)
    slog2 = float(cfg.photo_sigma_g) ** 2
    mono = [(_to_mono01(t.image).astype(np.float32, copy=False)) for t in tiles]
    thr = [0.3 * float(np.percentile(m, 95.0)) for m in mono]   # bright = surface

    A = np.zeros((n, n), dtype=np.float64)
    c = np.zeros(n, dtype=np.float64)
    for p in pairs:
        rdx, rdy = int(round(p.dx)), int(round(p.dy))
        box = _integer_overlap(tiles[p.i].w, tiles[p.i].h,
                               tiles[p.j].w, tiles[p.j].h, rdx, rdy)
        if box is None:
            continue
        xi0, yi0, xj0, yj0, ow, oh = box
        a = mono[p.i][yi0:yi0 + oh, xi0:xi0 + ow]
        b = mono[p.j][yj0:yj0 + oh, xj0:xj0 + ow]
        bright = (a > thr[p.i]) & (b > thr[p.j])
        nb = int(bright.sum())
        if nb < 256:
            continue
        med_a = float(np.median(a[bright]))
        med_b = float(np.median(b[bright]))
        if med_a <= 1e-6 or med_b <= 1e-6:
            continue
        d = math.log(med_b) - math.log(med_a)    # x_i - x_j = d  (x = log gain)
        w = float(min(nb, 20000))
        A[p.i, p.i] += w; A[p.j, p.j] += w
        A[p.i, p.j] -= w; A[p.j, p.i] -= w
        c[p.i] += w * d;  c[p.j] -= w * d

    lam = 1.0 / max(1e-6, slog2)
    for i in range(n):
        A[i, i] += lam                            # prior: log-gain -> 0
    try:
        x = np.linalg.solve(A, c)
    except np.linalg.LinAlgError:
        x = np.linalg.lstsq(A, c, rcond=None)[0]
    x = x - float(np.median(x[np.isfinite(x)])) if np.any(np.isfinite(x)) else x
    for k, t in enumerate(tiles):
        xv = x[k] if np.isfinite(x[k]) else 0.0
        t.gain = float(np.clip(math.exp(xv), 0.2, 5.0))
        t.bias = 0.0


def _disk_in_mosaic(tiles: List[Tile], cfg: SurfaceMosaicConfig, exclude: set):
    """Shared disk in MOSAIC coordinates: (cx, cy, R) from the limb solution with
    each tile's centre composed through its pose, or None if no disk was found.
    A lunar mosaic knows its disk from the solve (None when no tile shows the
    limb), and its stand-ins' empty corners must not be taken for a limb."""
    if getattr(cfg, "_lunar_mode", False):
        return cfg._lunar_disk
    sol = _limb_solution(tiles, cfg)
    if sol is None:
        return None
    R, _hub, centres = sol
    wsum = 0.0; cxm = 0.0; cym = 0.0
    for pos, (cx, cy, rms) in centres.items():
        if pos in exclude:
            continue
        t = tiles[pos]
        th = math.radians(t.theta)
        co, si = math.cos(th), math.sin(th)
        mx = co * cx - si * cy + t.tx
        my = si * cx + co * cy + t.ty
        w = 1.0 / (1.0 + rms)
        cxm += w * mx; cym += w * my; wsum += w
    if wsum <= 0:
        return None
    return cxm / wsum, cym / wsum, R


# Largest rms brightness disagreement (log units) between tiles at the same r/R,
# after their gains, for which the disk still counts as radial. Measured on real
# panels: Sun (15 etalon tiles) 0.040 (p90 0.052); quarter Moon (25 tiles) 0.142
# (p90 0.171). Within-tile robust scatter, used when tiles share too few radii to
# compare: Sun 0.041, Moon 0.125. 0.075 sits midway (log scale) between them.
_RADIAL_MAX_SPREAD = 0.075


def _radial_spread(tile_bins: dict, gains: dict) -> Optional[float]:
    """How far the gain-corrected tiles depart from one radial profile: the median
    over radius bins (shared by >= 2 tiles) of the count-weighted rms spread of
    log brightness across tiles; with fewer than 5 shared bins, the median of
    each tile's robust scatter about the shared profile (a tile spanning a range
    of r legitimately brightens or darkens along it). None if neither is measurable."""
    nb = 1 + max((int(np.max(bi)) for bi, _md, _ct in tile_bins.values() if len(bi)), default=0)
    acc, wac = np.zeros(nb), np.zeros(nb)
    for pos, (bi, md, ct) in tile_bins.items():
        np.add.at(acc, bi, ct * gains[pos] * md)
        np.add.at(wac, bi, ct)
    prof = np.where(wac > 0, acc / np.maximum(wac, 1e-9), 0.0)
    per_bin: Dict[int, list] = {}
    tile_mad = []
    for pos, (bi, md, ct) in tile_bins.items():
        ok = (md > 0.05) & (prof[bi] > 1e-6)
        if not np.any(ok):
            continue
        lv = np.log(gains[pos] * md[ok])
        for b, v, c in zip(bi[ok], lv, ct[ok]):
            per_bin.setdefault(int(b), []).append((float(v), float(c)))
        res = lv - np.log(prof[bi[ok]])
        if res.size >= 3:
            tile_mad.append(1.4826 * float(np.median(np.abs(res - np.median(res)))))
    spreads = []
    for lst in per_bin.values():
        if len(lst) >= 2:
            v = np.array([x for x, _ in lst])
            w = np.array([c for _, c in lst])
            mu = float(np.average(v, weights=w))
            spreads.append(math.sqrt(float(np.average((v - mu) ** 2, weights=w))))
    if len(spreads) >= 5:
        return float(np.median(spreads))
    return float(np.median(tile_mad)) if tile_mad else None


def _equalize_radial(tiles: List[Tile], cfg: SurfaceMosaicConfig,
                     exclude: set) -> bool:
    """
    Disk-aware equalisation: solar/lunar brightness is dominated by LIMB
    DARKENING, a radial profile shared by every tile. The limb solution gives the
    disk centre + radius, so build a global median brightness-vs-r/R profile from
    all placed tiles and solve each tile's gain against that shared MODEL instead
    of against its neighbours. This decouples equalisation from overlap topology
    entirely — rows with zero overlap are still constrained because they answer
    to the same profile. Returns True if applied.
    """
    disk = _disk_in_mosaic(tiles, cfg, exclude)
    if disk is None:
        return False
    cxm, cym, R = disk

    use = [pos for pos in range(len(tiles)) if pos not in exclude]
    if len(use) < 2:
        return False

    NBINS = 96
    SMALL = 384

    # per-tile binned medians of brightness vs r/R (computed once, on a downscale)
    tile_bins = {}   # pos -> (bin_idx array, median array, count array)
    for pos in use:
        t = tiles[pos]
        m = _to_mono01(t.image).astype(np.float32, copy=False)
        sc = min(1.0, SMALL / float(max(t.h, t.w)))
        sm = cv2.resize(m, (max(4, int(t.w * sc)), max(4, int(t.h * sc))),
                        interpolation=cv2.INTER_AREA) if sc < 1.0 else m
        hh, ww = sm.shape[:2]
        ys, xs = np.mgrid[0:hh, 0:ww]
        fx = xs.astype(np.float64) / sc
        fy = ys.astype(np.float64) / sc
        th = math.radians(t.theta)
        co, si = math.cos(th), math.sin(th)
        mx = co * fx - si * fy + t.tx
        my = si * fx + co * fy + t.ty
        rn = np.sqrt((mx - cxm) ** 2 + (my - cym) ** 2) / R
        vals = sm.astype(np.float64)
        good = (rn <= 1.0) & (vals > 0.02)     # inside the disk, not sky
        if int(good.sum()) < 500:
            continue
        bidx = np.clip((rn[good] * NBINS).astype(np.int32), 0, NBINS - 1)
        v = vals[good]
        bins_i, meds, cnts = [], [], []
        for bi in np.unique(bidx):
            sel = v[bidx == bi]
            if sel.size < 50:
                continue
            bins_i.append(int(bi)); meds.append(float(np.median(sel))); cnts.append(int(sel.size))
        if len(bins_i) < 1:
            continue
        tile_bins[pos] = (np.asarray(bins_i), np.asarray(meds), np.asarray(cnts, dtype=np.float64))
    if len(tile_bins) < 2:
        return False

    def _wmedian(vals: np.ndarray, wts: np.ndarray) -> float:
        o = np.argsort(vals)
        v = vals[o]; w = np.cumsum(wts[o])
        idx = int(np.searchsorted(w, 0.5 * w[-1]))
        return float(v[min(idx, len(v) - 1)])

    gains = {pos: 1.0 for pos in tile_bins}
    for _it in range(2):
        # global profile: count-weighted mean of gain-corrected tile medians per bin
        acc = np.zeros(NBINS); wac = np.zeros(NBINS)
        for pos, (bi, md, ct) in tile_bins.items():
            np.add.at(acc, bi, ct * gains[pos] * md)
            np.add.at(wac, bi, ct)
        prof = np.where(wac > 0, acc / np.maximum(wac, 1e-9), 0.0)
        # per-tile GAIN-ONLY robust fit: weighted median of per-bin ratios
        #sasprofile/tile. A median of ratios shrugs off glint-corrupted bins where
        # a least-squares would chase them; no bias term, so the sky (which never
        # enters the bins anyway) cannot be lifted.
        for pos, (bi, md, ct) in tile_bins.items():
            P = prof[bi]
            ok = (wac[bi] > 0) & (md > 0.05) & (P > 1e-6)
            if int(ok.sum()) < 1:
                continue
            rho = P[ok] / md[ok]
            gains[pos] = float(np.clip(_wmedian(rho, ct[ok]), 0.2, 5.0))

    # Only for a disk that IS radial: the model assumes every tile shows the same
    # brightness at the same r/R (the Sun's limb darkening). The Moon's brightness
    # follows albedo and phase, and forcing a radial profile on it set gains
    # 0.7..2.3 where the overlaps say ~1. Then the overlaps decide instead.
    spread = _radial_spread(tile_bins, gains)
    if spread is not None and spread > _RADIAL_MAX_SPREAD:
        print(f"[SurfaceMosaic] Disk brightness is not radial (tiles at one radius differ by "
              f"{100.0 * spread:.0f} % rms): matching brightness from the overlaps instead")
        return False

    garr = np.array(list(gains.values()))
    gmed = float(np.median(garr)) if garr.size else 1.0
    for pos, t in enumerate(tiles):
        if pos in gains:
            t.gain = gains[pos] / gmed
        else:
            t.gain = 1.0
        t.bias = 0.0
    return True


def equalize_photometry(tiles: List[Tile], pairs: List[PairMatch],
                        cfg: SurfaceMosaicConfig, exclude: Optional[set] = None) -> None:
    """
    Solve one robust GAIN per tile (no bias — the sky can never be lifted).
    When a disk was found and cfg.radial_model is on, equalise against the global
    radial limb-darkening profile (couples tiles regardless of overlap topology);
    otherwise match the bright overlap content. Writes tile.gain in place.
    """
    if not cfg.photometric:
        return
    exclude = exclude or set()
    if cfg.radial_model and not cfg.solve_rotation:
        try:
            if _equalize_radial(tiles, cfg, exclude):
                return
        except Exception:
            pass
    _equalize_overlap(tiles, pairs, cfg)


def _grad_basis(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Quadratic basis columns [1, u, v, u^2, u*v, v^2] for coords in [-1,1]."""
    return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], axis=1)


def equalize_gradients(tiles: List[Tile], pairs: List[PairMatch],
                       cfg: SurfaceMosaicConfig, exclude: Optional[set] = None) -> None:
    """
    Per-tile smooth gain SURFACE so overlaps match across the gradients each panel
    carries (etalon sweet-spot, vignetting). Each tile gets a log-domain quadratic
    poly(u,v) over normalised tile coords; a quadratic (not a plane) because an
    interior tile must agree with neighbours on all four sides, which a single
    linear tilt can't do — and it reduces to a plane on linear data (the u^2/v^2
    terms just solve to ~0).

    At every shared overlap pixel we want s_i*a == s_j*b with s = exp(poly), which
    in logs is LINEAR:  poly_i(u_i,v_i) - poly_j(u_j,v_j) = log(b/a). Solved jointly
    for all tiles (6 coeffs each) via 6x6 block normal equations, with a ridge
    prior toward flat. Multiplicative, so the sky can't be lifted; and samples are
    limb-masked (r < 0.98R) + bright-in-both so no sky/limb pixel ever enters the
    fit. Writes tile.grad. Translation overlaps only (gated on rotation off).
    Part of brightness equalisation: off with cfg.photometric (with the gains left
    at 1 its constant term would otherwise do the gain matching anyway).
    """
    if not cfg.photometric or not cfg.gradient_fit or cfg.solve_rotation or not pairs:
        return
    exclude = set(exclude or set())
    n = len(tiles)
    disk = _disk_in_mosaic(tiles, cfg, exclude)   # (cx, cy, R) or None
    mono = [(_to_mono01(t.image).astype(np.float32, copy=False)) for t in tiles]
    thr = [0.3 * float(np.percentile(mono[k], 95.0)) for k in range(n)]

    def norm_uv(x, y, t):
        return (x - 0.5 * t.w) / (0.5 * t.w), (y - 0.5 * t.h) / (0.5 * t.h)

    NB = 6
    M = np.zeros((NB * n, NB * n), dtype=np.float64)
    rhs = np.zeros(NB * n, dtype=np.float64)
    used = set()

    for p in pairs:
        if p.i in exclude or p.j in exclude:
            continue
        rdx, rdy = int(round(p.dx)), int(round(p.dy))
        box = _integer_overlap(tiles[p.i].w, tiles[p.i].h,
                               tiles[p.j].w, tiles[p.j].h, rdx, rdy)
        if box is None:
            continue
        xi0, yi0, xj0, yj0, ow, oh = box
        # subsample the overlap on a grid (~step so <= ~4k samples)
        step = max(1, int(math.sqrt(ow * oh / 4000.0)))
        ys = np.arange(0, oh, step)
        xs = np.arange(0, ow, step)
        gx, gy = np.meshgrid(xs, ys)
        gx = gx.ravel(); gy = gy.ravel()
        ai = mono[p.i][yi0 + gy, xi0 + gx]
        bj = mono[p.j][yj0 + gy, xj0 + gx]
        gi = float(tiles[p.i].gain); gj = float(tiles[p.j].gain)
        a = ai * gi; b = bj * gj
        keep = (ai > thr[p.i]) & (bj > thr[p.j]) & (a > 1e-4) & (b > 1e-4)
        if disk is not None:
            cxm, cym, R = disk
            # sample position in mosaic coords (tile i pixel -> canvas)
            ti = tiles[p.i]
            th = math.radians(ti.theta); co, si = math.cos(th), math.sin(th)
            px = xi0 + gx; py = yi0 + gy
            mx = co * px - si * py + ti.tx
            my = si * px + co * py + ti.ty
            rr = np.sqrt((mx - cxm) ** 2 + (my - cym) ** 2)
            keep &= (rr < 0.98 * R)
        if int(keep.sum()) < 24:
            continue

        ui, vi = norm_uv(xi0 + gx[keep], yi0 + gy[keep], tiles[p.i])
        uj, vj = norm_uv(xj0 + gx[keep], yj0 + gy[keep], tiles[p.j])
        Bi = _grad_basis(ui, vi)                      # (Ns, 6)
        Bj = _grad_basis(uj, vj)
        t = np.log(b[keep]) - np.log(a[keep])         # target = log(b/a)

        bi0, bj0 = NB * p.i, NB * p.j
        BiTBi = Bi.T @ Bi; BjTBj = Bj.T @ Bj; BiTBj = Bi.T @ Bj
        M[bi0:bi0 + NB, bi0:bi0 + NB] += BiTBi
        M[bj0:bj0 + NB, bj0:bj0 + NB] += BjTBj
        M[bi0:bi0 + NB, bj0:bj0 + NB] -= BiTBj
        M[bj0:bj0 + NB, bi0:bi0 + NB] -= BiTBj.T
        rhs[bi0:bi0 + NB] += Bi.T @ t
        rhs[bj0:bj0 + NB] -= Bj.T @ t
        used.add(p.i); used.add(p.j)

    if not used:
        return

    # ridge prior toward flat (0 = correction 1); gentle on the constant, firmer on
    # curvature so surfaces stay smooth and the gauge (global constant) is pinned
    ridge = np.array([0.5, 1.0, 1.0, 3.0, 3.0, 3.0], dtype=np.float64)
    for k in range(n):
        for c in range(NB):
            M[NB * k + c, NB * k + c] += ridge[c]

    try:
        x = np.linalg.solve(M, rhs)
    except np.linalg.LinAlgError:
        x = np.linalg.lstsq(M, rhs, rcond=None)[0]

    for k, t in enumerate(tiles):
        if k in used and np.all(np.isfinite(x[NB * k:NB * k + NB])):
            t.grad = tuple(float(v) for v in x[NB * k:NB * k + NB])
        else:
            t.grad = None


# ===========================================================================
# Stages 5/6/8 — Compose (warp into canvas, local warp, seam + blend)
# ===========================================================================
def _grad_surface(t: Tile) -> Optional[np.ndarray]:
    """Evaluate a tile's log-domain quadratic gain surface -> (H,W) multiplier,
    clamped to a sane range so a runaway fit can't blow out a tile."""
    if t.grad is None:
        return None
    c0, c1, c2, c3, c4, c5 = t.grad
    ys, xs = np.mgrid[0:t.h, 0:t.w]
    u = (xs.astype(np.float32) - 0.5 * t.w) / (0.5 * t.w)
    v = (ys.astype(np.float32) - 0.5 * t.h) / (0.5 * t.h)
    poly = c0 + c1 * u + c2 * v + c3 * u * u + c4 * u * v + c5 * v * v
    return np.exp(np.clip(poly, -0.8, 0.8)).astype(np.float32)


def _tile_affine(t: Tile, ox: float, oy: float) -> np.ndarray:
    """
    2x3 affine mapping tile-local coords -> canvas coords (origin ox,oy).
    Pose is R(theta) about the tile's own (0,0), then translate by (tx,ty) — the
    same origin-rotation composition the global solve uses, so solved poses place
    correctly. For theta==0 this reduces to a plain translation.
    """
    th = math.radians(t.theta)
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s, t.tx - ox],
                     [s,  c, t.ty - oy]], dtype=np.float32)


def _canvas_bounds(tiles: List[Tile]) -> Tuple[float, float, int, int]:
    xs, ys = [], []
    for t in tiles:
        th = math.radians(t.theta)
        c, s = math.cos(th), math.sin(th)
        for (px, py) in ((0, 0), (t.w, 0), (0, t.h), (t.w, t.h)):
            xs.append(c * px - s * py + t.tx)   # R(theta)*p + (tx,ty)
            ys.append(s * px + c * py + t.ty)
    x0, y0 = math.floor(min(xs)), math.floor(min(ys))
    x1, y1 = math.ceil(max(xs)), math.ceil(max(ys))
    return float(x0), float(y0), int(x1 - x0), int(y1 - y0)


def _feather_weights(mask: np.ndarray) -> np.ndarray:
    """Distance-transform feather: 0 at the tile edge, growing inward."""
    if cv2 is None:
        return mask.astype(np.float32)
    m = (mask > 0).astype(np.uint8)
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    mx = float(dt.max())
    if mx > 0:
        dt = dt / mx
    return dt.astype(np.float32)


def _ap_local_structure(cur_m: np.ndarray, centers: np.ndarray, ap_size: int) -> np.ndarray:
    """Per-AP high-frequency content on the sharpened proxy — the local std of a
    high-passed copy inside each AP window. An AP on flat mottling scores near
    zero, so its (noisy) phase shift can be dropped before it poisons the field."""
    hp = cur_m - cv2.GaussianBlur(cur_m, (0, 0), max(1.0, ap_size / 8.0))
    H, W = cur_m.shape[:2]
    half = int(ap_size // 2)
    out = np.zeros(len(centers), dtype=np.float64)
    for i, (cx, cy) in enumerate(centers):
        x0 = max(0, int(cx) - half); x1 = min(W, int(cx) + half)
        y0 = max(0, int(cy) - half); y1 = min(H, int(cy) + half)
        if x1 > x0 and y1 > y0:
            out[i] = float(hp[y0:y1, x0:x1].std())
    return out


def _confined_field_from_aps(H: int, W: int, centers: np.ndarray,
                             adx: np.ndarray, ady: np.ndarray, resp: np.ndarray,
                             band: float, grid: int = 24):
    """
    Build a displacement field that is LOCAL: each point's shift is a
    response-weighted average of only the APs within ~band of it, and a point
    with no nearby AP support gets exactly ZERO (never an extrapolation from a
    distant edge's APs). This confines every seam's correction to a band around
    that seam, so a big pull on one edge cannot reach — and disturb — the other
    edges of an interior tile, and an edge with no trustworthy APs simply keeps
    the global placement instead of being warped by its neighbours' shifts.
    """
    gy = np.arange(0, H, grid, dtype=np.float64)
    gx = np.arange(0, W, grid, dtype=np.float64)
    GY, GX = np.meshgrid(gy, gx, indexing="ij")
    P = np.stack([GX.ravel(), GY.ravel()], axis=1)          # (nn, 2)
    C = centers.astype(np.float64)                          # (na, 2)
    d2 = ((P[:, None, 0] - C[None, :, 0]) ** 2 +
          (P[:, None, 1] - C[None, :, 1]) ** 2)             # (nn, na)
    w = resp[None, :] * np.exp(-d2 / (2.0 * band * band))   # (nn, na)
    wsum = w.sum(axis=1)
    fx = (w * adx[None, :]).sum(axis=1)
    fy = (w * ady[None, :]).sum(axis=1)
    supp = wsum > 0.20 * float(resp.max() if resp.size else 1.0)   # need real nearby support
    fxn = np.where(supp, fx / np.maximum(wsum, 1e-9), 0.0)
    fyn = np.where(supp, fy / np.maximum(wsum, 1e-9), 0.0)
    ny, nx = GY.shape
    dxf = cv2.resize(fxn.reshape(ny, nx).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    dyf = cv2.resize(fyn.reshape(ny, nx).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    s = max(1.0, band * 0.5)
    dxf = cv2.GaussianBlur(dxf, (0, 0), s)
    dyf = cv2.GaussianBlur(dyf, (0, 0), s)
    return dxf, dyf


def _measure_local_field(ref_canvas_mono: np.ndarray, cur_mono: np.ndarray,
                         valid: np.ndarray, cfg: SurfaceMosaicConfig):
    """
    Measure the non-rigid seam-correction dense field for a tile against the
    already-composited neighbours. Runs on the SHARPENED match images (ref and
    cur are both sharpened monos) so the AP phase correlation can lock onto
    structure even on soft data; the caller applies the returned field to the
    ORIGINAL pixels. Returns (dxf, dyf), or (None, None) if no correction is
    warranted.

    APs are gated the same way the aligner gates its correlation search: an AP is
    only trusted if its window holds real high-frequency structure AND its phase
    correlation returns a strong response. A low-signal seam (thin strip, flat
    mottling) therefore keeps the global placement instead of getting a confident-
    but-wrong local warp — the doubling/tripling failure mode.
    """
    if not cfg.local_warp or cv2 is None:
        return None, None
    cur_m = np.asarray(cur_mono, dtype=np.float32)
    # only correct where THIS tile and the existing mosaic both have data
    both = (valid > 0) & (ref_canvas_mono > 1e-6)
    if both.mean() < 0.02:
        return None, None

    ap_centers = _autoplace_aps(np.where(both, cur_m, 0.0),
                                cfg.ap_size, cfg.ap_spacing, cfg.ap_min_mean)
    if ap_centers is None or len(ap_centers) < 4:
        return None, None
    ap_centers = np.asarray(ap_centers)

    # Gate 1 — structure: drop APs on flat patches (no signal to localise on)
    struct = _ap_local_structure(cur_m, ap_centers, cfg.ap_size)
    gmed = float(np.median(struct[struct > 0])) if np.any(struct > 0) else 0.0
    if gmed > 0:
        ap_centers = ap_centers[struct > float(cfg.ap_min_struct) * gmed]
    if len(ap_centers) < 4:
        return None, None

    ap_dx, ap_dy, ap_resp = _ap_phase_shifts_per_ap(
        ref_canvas_mono, cur_m, ap_centers=ap_centers,
        ap_size=cfg.ap_size, max_dim=cfg.ap_size,
    )
    resp = np.clip(ap_resp, 0.0, 1.0)
    # Gate 2 — response: keep only APs whose correlation actually locked on
    keep = _reject_ap_outliers(ap_dx, ap_dy, resp, z=3.5) & (resp >= float(cfg.ap_min_response))
    if int(np.count_nonzero(keep)) < 4:
        return None, None

    # Guard — already well placed: on flat overlap the per-AP shifts are just a
    # broad correlation peak wobbling sub-pixel. If the tile is essentially where
    # it belongs, skip the field entirely instead of baking in that noise.
    mag = np.hypot(ap_dx[keep], ap_dy[keep])
    if float(np.median(mag)) < float(cfg.local_warp_min_shift):
        return None, None

    if cfg.seam_confine:
        dxf, dyf = _confined_field_from_aps(
            cur_m.shape[0], cur_m.shape[1],
            ap_centers[keep], ap_dx[keep], ap_dy[keep], resp[keep],
            band=float(cfg.ap_size) * float(cfg.seam_band_mult),
            grid=max(8, int(cfg.ap_field_grid)),
        )
    else:
        dxf, dyf = _dense_field_from_ap_shifts(
            cur_m.shape[0], cur_m.shape[1],
            ap_centers[keep], ap_dx[keep], ap_dy[keep], resp[keep],
            grid=cfg.ap_field_grid, power=2.0, conf_floor=0.15,
            radius=float(cfg.ap_size) * 3.0,
        )

    # Guard — confine to the overlap: feather the field to zero at the overlap
    # boundary so a tile's non-overlap pixels are never displaced by the dense
    # field extrapolating outward.
    falloff = max(1.0, float(cfg.ap_size))
    dt = cv2.distanceTransform(both.astype(np.uint8), cv2.DIST_L2, 3)
    feather = np.clip(dt / falloff, 0.0, 1.0).astype(np.float32)
    return dxf * feather, dyf * feather


def _fill_nodata(img: np.ndarray, valid: np.ndarray, iters: int = 5, sigma: float = 8.0) -> np.ndarray:
    """
    Replace a tile's no-data pixels with a smooth extension of its own content,
    so the multiband Laplacian pyramid never sees a hard 0->content cliff at the
    rectangular tile boundary (which otherwise bleeds a dark low-frequency ring
    along the seam). Grows valid content a little way into the border and leaves
    far no-data alone (it's masked out of the blend anyway).
    """
    if cv2 is None:
        return img
    m = (valid > 0)
    m3 = m[:, :, None] if img.ndim == 3 else m
    filled = img.copy()
    for _ in range(int(max(1, iters))):
        blur = cv2.GaussianBlur(filled, (0, 0), float(sigma))
        filled = np.where(m3, img, blur)
    return filled


def _tile_bbox(t: Tile, ox: float, oy: float, cw: int, ch: int, pad: int = 2):
    """Canvas-space bounding box (bx, by, bw, bh) of a tile's warped footprint,
    clipped to the canvas. Warping into the bbox instead of the full canvas keeps
    per-tile buffers small (memory-safe for big mosaics) and the warp cheap.

    A few pixels of PAD are added on every side: INTER_LINEAR samples against the
    zero border and darkens the outermost row/column, so without the pad that
    darkened edge lands exactly on the bbox boundary and prints a thin seam line.
    The pad pushes the interpolation seam outside the valid mask, where the blend
    masks it away — same as the old full-canvas warp, which had neighbours
    covering those edge pixels."""
    thr = math.radians(t.theta)
    c, s = math.cos(thr), math.sin(thr)
    xs = []; ys = []
    for px, py in ((0, 0), (t.w, 0), (0, t.h), (t.w, t.h)):
        xs.append(c * px - s * py + t.tx - ox)
        ys.append(s * px + c * py + t.ty - oy)
    x0 = max(0, int(math.floor(min(xs))) - pad); y0 = max(0, int(math.floor(min(ys))) - pad)
    x1 = min(cw, int(math.ceil(max(xs))) + pad); y1 = min(ch, int(math.ceil(max(ys))) + pad)
    return x0, y0, max(0, x1 - x0), max(0, y1 - y0)


def _prewarp_tile(t: Tile, cfg: SurfaceMosaicConfig, ox: float, oy: float,
                  cw: int, ch: int, want_color: bool):
    """
    Independent per-tile work (no shared state): apply gain + gradient surface,
    then warp the original, the valid mask, and the sharpened match copy into the
    tile's canvas bounding box. This is the embarrassingly-parallel bulk of
    compose; the sequential seam/blend phase consumes these buffers. Returns
    (bx, by, warped, valid, match_warped) or None for an empty footprint.
    """
    if t._src is not None:
        return _prewarp_lunar(t, cfg, ox, oy, cw, ch, want_color)
    bx, by, bw, bh = _tile_bbox(t, ox, oy, cw, ch)
    if bw < 2 or bh < 2:
        return None

    img = t.image
    if img.ndim == 2 and want_color:
        img = np.repeat(img[:, :, None], 3, axis=2)
    img = np.maximum(img.astype(np.float32, copy=False) * float(t.gain)
                     + float(t.bias), 0.0)
    surf = _grad_surface(t) if t.grad is not None else None
    if surf is not None:
        img = img * (surf[:, :, None] if img.ndim == 3 else surf)

    M = _tile_affine(t, ox, oy)
    M = M.copy(); M[0, 2] -= bx; M[1, 2] -= by      # warp into bbox-local coords
    warped = cv2.warpAffine(img, M, (bw, bh), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=cfg.border_value)
    ones = np.ones((t.h, t.w), dtype=np.float32)
    valid = cv2.warpAffine(ones, M, (bw, bh), flags=cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    mm = _match_mono(t, cfg) * float(t.gain)
    if surf is not None:
        mm = mm * surf
    match_warped = cv2.warpAffine(mm, M, (bw, bh), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    if warped.ndim == 2:
        warped = warped[:, :, None]
    return bx, by, warped, valid, match_warped


_LIVE_SIDE = 1200      # long side of the watched-build picture and the layout picture, px


def _preview_step(cw: int, ch: int) -> int:
    """Whole-number reduction that brings the canvas to about _LIVE_SIDE."""
    return max(1, int(math.ceil(max(cw, ch) / float(_LIVE_SIDE))))


def _footprint_polys(valid: np.ndarray, bx: int, by: int, f: int) -> List[np.ndarray]:
    """A tile's real outline on the canvas: the edge of the pixels it covers,
    traced every f px, as polygons (N, 2) in canvas px. What the Tile layout
    panel draws around each tile."""
    try:
        v = np.ascontiguousarray(np.asarray(valid)[::f, ::f] > 0, dtype=np.uint8)
        cs, _h = cv2.findContours(v, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [c.reshape(-1, 2).astype(np.float32) * f + (bx + 0.5, by + 0.5)
                for c in cs if len(c) >= 3]    # +0.5: the centre of each traced pixel
    except Exception:
        return []


def _touching_pairs(outlines: Dict[int, list], pairs, extent, side: int = 320) -> set:
    """Which matched pairs really overlap on the canvas (their outlines touch),
    as (i, j) both ways. The rest are limb links: tiles joined through the
    shared disk centre without overlapping (build_overlap_graph stage 3)."""
    ew, eh = float(extent[0]), float(extent[1])
    g = max(1.0, max(ew, eh) / float(side))
    shape = (int(math.ceil(eh / g)) + 2, int(math.ceil(ew / g)) + 2)
    masks: Dict[int, np.ndarray] = {}

    def mask(idx):
        if idx not in masks:
            m = np.zeros(shape, np.uint8)
            polys = [np.round(p / g).astype(np.int32) for p in (outlines.get(idx) or [])]
            if polys:
                cv2.fillPoly(m, polys, 1)
            masks[idx] = m
        return masks[idx]

    out = set()
    for pr in pairs or []:
        if (mask(pr.i) & mask(pr.j)).any():
            out.add((pr.i, pr.j)); out.add((pr.j, pr.i))
    return out


def mosaic_preview(image: np.ndarray, coverage: np.ndarray):
    """The finished mosaic, small, for the Tile layout panel: (uint8 RGB
    (h, w, 3), the canvas px it covers (cw, ch)). White is the 99.9th
    percentile of the covered pixels, as in the watched build, so the two
    pictures match."""
    img = np.asarray(image, np.float32)
    ch, cw = img.shape[:2]
    f = _preview_step(cw, ch)
    size = (max(1, -(-cw // f)), max(1, -(-ch // f)))
    small = cv2.resize(img, size, interpolation=cv2.INTER_AREA) if f > 1 else img.copy()
    cov = cv2.resize(np.asarray(coverage, np.float32), size, interpolation=cv2.INTER_AREA) \
        if f > 1 else np.asarray(coverage, np.float32)
    if small.ndim == 2:
        small = small[:, :, None]
    small = np.nan_to_num(small, nan=0.0, posinf=0.0, neginf=0.0)
    ok = cov > 0
    v = small[ok]
    white = max(float(np.percentile(v, 99.9)) if v.size else 1.0, 1e-4)
    disp = np.clip(small / white, 0.0, 1.0)
    if disp.shape[2] == 1:
        disp = np.repeat(disp, 3, axis=2)
    disp[~ok] = 0.0
    return np.ascontiguousarray((disp * 255.0 + 0.5).astype(np.uint8)), (int(cw), int(ch))


class _LivePreview:
    """The mosaic as it is composited, small, for watching it build. Kept as
    block means of the canvas at a whole-number reduction f and fed the same
    feather weights as the full-size blend (a multiband build is shown
    feathered). Display only: it never touches the mosaic, and a failure
    here only ends the show.

    live_cb receives {"image": uint8 (h, w, 3), "extent": the canvas px it
    covers (w*f, h*f), "outlines": [(tile position, polygons in canvas px)]
    for the tiles so far, newest last, "step", "n", "name"}."""

    def __init__(self, cw: int, ch: int, chans: int, live_cb: Callable):
        self.f = f = _preview_step(cw, ch)
        self.num = np.zeros((-(-ch // f), -(-cw // f), chans), np.float32)
        self.den = np.zeros(self.num.shape[:2], np.float32)
        self.white = None
        self.outlines: List[Tuple[int, List[np.ndarray]]] = []
        self.cb = live_cb
        self.dead = False

    def set_white(self, prewarped) -> None:
        """White point from every tile at once (they are all warped before
        the first goes in), so the picture never brightens or darkens as
        tiles arrive and the brightest part of the disk does not clip."""
        try:
            vals = []
            for pw in prewarped:
                if pw is None:
                    continue
                w, v = pw[2], pw[3]
                st = max(1, int(math.sqrt(v.size / 200_000.0)))
                vals.append(np.asarray(w[::st, ::st][v[::st, ::st] > 0], np.float32).ravel())
            v = np.concatenate(vals) if vals else np.zeros(0, np.float32)
            if v.size:
                self.white = max(float(np.percentile(v, 99.9)), 1e-4)
        except Exception as e:
            print(f"[SurfaceMosaic] watch-it-build white point: {e}")

    def _blocks(self, a: np.ndarray, bx: int, by: int):
        """a (h, w[, c]) at canvas (bx, by) -> its block means on the
        preview grid, and the grid row and column they start at."""
        f = self.f
        bh, bw = a.shape[:2]
        x0, y0 = (bx // f) * f, (by // f) * f
        x1, y1 = -(-(bx + bw) // f) * f, -(-(by + bh) // f) * f
        buf = np.zeros((y1 - y0, x1 - x0) + a.shape[2:], np.float32)
        buf[by - y0:by - y0 + bh, bx - x0:bx - x0 + bw] = a
        if f > 1:   # whole-number INTER_AREA = exact block means
            buf = cv2.resize(buf, ((x1 - x0) // f, (y1 - y0) // f),
                             interpolation=cv2.INTER_AREA)
        return buf, y0 // f, x0 // f

    def add(self, bx: int, by: int, warped: np.ndarray, wt: np.ndarray, pos: int,
            polys: List[np.ndarray], name: str, step: int, n: int) -> None:
        if self.dead:
            return
        try:
            if warped.ndim == 2:
                warped = warped[:, :, None]
            nc = self.num.shape[2]
            if warped.shape[2] != nc:   # mono tiles go through multiband as 3 equal channels
                warped = (warped[:, :, :1] if nc == 1
                          else np.repeat(warped[:, :, :1], nc, axis=2))
            nb, sy, sx = self._blocks(warped * wt[:, :, None], bx, by)
            db, _, _ = self._blocks(wt, bx, by)
            hh, ww = db.shape
            self.num[sy:sy + hh, sx:sx + ww] += nb.reshape(hh, ww, -1)
            self.den[sy:sy + hh, sx:sx + ww] += db
            ok = self.den > 0
            val = self.num / np.maximum(self.den, 1e-12)[:, :, None]
            if self.white is None:      # set_white found nothing: use the first tile
                v = val[ok]
                self.white = max(float(np.percentile(v, 99.5)) if v.size else 1.0, 1e-4)
            disp = np.clip(val / self.white, 0.0, 1.0)
            if disp.shape[2] == 1:
                disp = np.repeat(disp, 3, axis=2)
            disp[~ok] = 0.0
            u8 = np.ascontiguousarray((disp * 255.0 + 0.5).astype(np.uint8))
            self.outlines.append((int(pos), list(polys)))
            self.cb({"image": u8, "extent": (u8.shape[1] * self.f, u8.shape[0] * self.f),
                     "outlines": list(self.outlines),
                     "step": int(step), "n": int(n), "name": str(name)})
        except Exception as e:
            self.dead = True
            print(f"[SurfaceMosaic] watch-it-build view stopped: {e}")


def compose_mosaic(tiles: List[Tile], cfg: SurfaceMosaicConfig,
                   progress_cb: Optional[Callable] = None,
                   live_cb: Optional[Callable] = None) -> MosaicResult:
    """live_cb: watch the tiles go in (see _LivePreview); None = not watched."""
    ox, oy, cw, ch = _canvas_bounds(tiles)
    is_color = any(t.is_color for t in tiles)
    chans = 3 if is_color else 1
    live = _LivePreview(cw, ch, chans, live_cb) if live_cb is not None else None

    # MultiBandBlender lives in the (optional) opencv stitching-detail module.
    use_mb = (cfg.blend == "multiband" and hasattr(cv2, "detail_MultiBandBlender"))
    if cfg.blend == "multiband" and not use_mb:
        print("[SurfaceMosaic] cv2.detail_MultiBandBlender not available in this "
              "OpenCV build — falling back to feather blend.")
    MB_SCALE = 8000.0   # float[0..1] -> int16 range for the blender (keeps headroom)

    coverage = np.zeros((ch, cw), dtype=np.float32)
    # local-warp reference is the SHARPENED match canvas — so seam correction
    # measures against structure the AP phase-corr can lock onto, then the same
    # field is applied to the original pixels below.
    running_match = np.zeros((ch, cw), dtype=np.float32)

    if use_mb:
        # multiband needs global ownership, so collect tiles and blend after the loop
        mb_store: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        accum = wsum = None
    else:
        mb_store = None
        accum = np.zeros((ch, cw, chans), dtype=np.float32)
        wsum = np.zeros((ch, cw, 1), dtype=np.float32)

    # composite brightest/sharpest-first so the local warp always has a good ref
    order = sorted(range(len(tiles)), key=lambda k: -tiles[k].quality)

    # ---- Phase A: pre-warp every tile in parallel (independent per tile) ----
    # cv2 ops release the GIL, so threads give real speedup. Keep OpenCV's own
    # per-op threads modest here so the tile-level pool owns the cores (avoids
    # oversubscription); the sequential phase below gets the full cv2 thread pool.
    want_color = bool(is_color or use_mb)
    ncpu = os.cpu_count() or 1
    workers = max(1, min(len(order), ncpu))
    old_threads = None
    try:
        old_threads = cv2.getNumThreads()
        cv2.setNumThreads(1)
    except Exception:
        old_threads = None

    prewarped: Dict[int, Any] = {}
    try:
        if workers > 1 and len(order) > 1:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(_prewarp_tile, tiles[k], cfg, ox, oy, cw, ch, want_color): k
                        for k in order}
                done = 0
                for fut, k in futs.items():
                    prewarped[k] = fut.result()
                    done += 1
                    if progress_cb:
                        progress_cb(done, len(order), _tr("Warping tiles"))
        else:
            for i, k in enumerate(order):
                prewarped[k] = _prewarp_tile(tiles[k], cfg, ox, oy, cw, ch, want_color)
                if progress_cb:
                    progress_cb(i + 1, len(order), _tr("Warping tiles"))
    finally:
        try:
            if old_threads is not None:
                cv2.setNumThreads(max(1, ncpu))   # sequential phase: full cv2 threading
        except Exception:
            pass

    if live is not None:
        live.set_white(prewarped.values())

    # ---- Phase B: sequential seam measure + blend (reads running_match) ----
    placed_any = False
    fp_step = _preview_step(cw, ch)
    footprints: Dict[int, list] = {}
    try:
        for step, k in enumerate(order):
            if progress_cb:
                progress_cb(step, len(order), _tr("Compositing"))
            pw = prewarped.get(k)
            prewarped[k] = None
            if pw is None:
                continue
            bx, by, warped, valid, match_warped = pw
            bh, bw = valid.shape[:2]
            ref_sub = running_match[by:by + bh, bx:bx + bw]

            # local (non-rigid) seam correction: MEASURE on the sharpened match,
            # APPLY the identical field to the original pixels.
            if placed_any:
                dxf, dyf = _measure_local_field(ref_sub, match_warped, valid, cfg)
                if dxf is not None:
                    warped = _warp_by_dense_field(warped, dxf, dyf)
                    if warped.ndim == 2:
                        warped = warped[:, :, None]
                    match_warped = _warp_by_dense_field(match_warped, dxf, dyf)

            if cfg.blend == "none":
                wt = (valid > 0).astype(np.float32)
            else:
                wt = _feather_weights(valid)
                if cfg.quality_weighted_seam:
                    wt = wt * (0.25 + 0.75 * float(np.clip(tiles[k].quality, 0.0, 1.0)))

            if use_mb:
                wimg = warped if warped.shape[2] == 3 else np.repeat(warped, 3, axis=2)
                mb_store.append((bx, by, wimg, (valid > 0), wt.astype(np.float32, copy=False)))
            else:
                wtc = wt[:, :, None]
                accum[by:by + bh, bx:bx + bw] += warped * wtc
                wsum[by:by + bh, bx:bx + bw] += wtc

            coverage[by:by + bh, bx:bx + bw] += (valid > 0).astype(np.float32)
            running_match[by:by + bh, bx:bx + bw] = np.where(
                valid > 0,
                np.maximum(ref_sub, match_warped),
                ref_sub)
            placed_any = True
            fp = _footprint_polys(valid, bx, by, fp_step)
            footprints[tiles[k].idx] = fp
            if live is not None:
                live.add(bx, by, warped, wt, k, fp, tiles[k].name, step + 1, len(order))
    finally:
        try:
            if old_threads is not None:
                cv2.setNumThreads(old_threads)
        except Exception:
            pass

    if use_mb:
        # Hard ownership: each pixel goes to the single valid tile with the
        # highest feather x quality weight (a winner-take-all seam). The blender
        # then does the actual cross-band feathering, so no overlapping soft
        # masks confuse its weight normalisation.
        best = np.full((ch, cw), -1.0, dtype=np.float32)
        owner = np.full((ch, cw), -1, dtype=np.int32)
        for idx, (bx, by, _wi, vmask, wt) in enumerate(mb_store):
            bh, bw = vmask.shape
            sub_best = best[by:by + bh, bx:bx + bw]
            better = (wt > sub_best) & vmask
            owner[by:by + bh, bx:bx + bw] = np.where(
                better, idx, owner[by:by + bh, bx:bx + bw])
            best[by:by + bh, bx:bx + bw] = np.where(better, wt, sub_best)

        blender = cv2.detail_MultiBandBlender(try_gpu=0, num_bands=int(cfg.multiband_bands))
        blender.prepare((0, 0, cw, ch))
        for idx, (bx, by, wi, vmask, _wt) in enumerate(mb_store):
            bh, bw = vmask.shape
            # fill no-data so the Laplacian pyramid doesn't bleed the black cliff
            filled = _fill_nodata(wi, vmask)
            img16 = np.clip(filled * MB_SCALE, -32768.0, 32767.0).astype(np.int16)
            mask8 = np.where(owner[by:by + bh, bx:bx + bw] == idx,
                             np.uint8(255), np.uint8(0))
            blender.feed(np.ascontiguousarray(img16),
                         np.ascontiguousarray(mask8), (bx, by))
        res16, _res_mask = blender.blend(None, None)
        mosaic = np.clip(res16.astype(np.float32) / MB_SCALE, 0.0, 1.0)
        if chans == 1:
            mosaic = mosaic[:, :, 0]   # channels were replicated equal -> collapse
    else:
        mosaic = np.clip(accum / np.maximum(wsum, 1e-6), 0.0, 1.0)
        if chans == 1:
            mosaic = mosaic[:, :, 0]

    if progress_cb:
        progress_cb(len(order), len(order), _tr("Compositing"))

    return MosaicResult(image=mosaic, coverage=coverage, tiles=tiles,
                        pairs=[], origin=(ox, oy), footprints=footprints)


# ===========================================================================
# Lunar Solver placement (Moon only)
#
# Every tile is placed on the Moon by lunar_solver.solve_moon (or by a placement
# stored with it), and the anchor tile's camera becomes the mosaic's frame "R":
# the anchor's own pixel grid, extended. Each placed tile gets a stand-in
# resampled into R through 3-D body points (the sphere, plus LOLA heights when
# the tile saw the Moon from another direction), so rotation, mirror, scale and
# libration all come out of the geometry. The stand-ins then go through the
# overlap pipeline's translation-only stages: seams are measured where
# stand-ins overlap (they start at their solved places, so this measures a
# residual of a pixel or so; nothing is searched), one weighted solve ties the
# overlaps to the solved places (a tile with no overlap keeps its solved
# place), brightness is equalised, and compositing resamples each ORIGINAL tile
# once, through the same mapping shifted by its residual.
# ===========================================================================
_LUNAR_GRID = 8                 # px between exact mapping samples (bilinear between)
_LUNAR_MAX_PX = 250_000_000     # largest stand-in (a tile far coarser than the anchor)
_LUNAR_RELIEF_DEG = 0.1         # tiles seen this far from the anchor's direction get LOLA heights


@dataclass
class _LunarSource:
    """What a stand-in needs of the tile it stands for."""
    image: np.ndarray      # the tile's own pixels
    match: np.ndarray      # its sharpened match mono
    fn: Any                # _LunarMap: R-frame px -> tile px, visible
    bx: int                # R-frame position of the stand-in's pixel (0, 0)
    by: int
    valid: np.ndarray      # stand-in pixels the tile covers (bool)
    rms: float             # the placement's fit residual, px
    how: str               # "stored", "solved" or "overlap"


def _lun_model(sol):
    return (float(sol.cx), float(sol.cy), float(sol.radius_px), float(sol.theta),
            float(sol.parity), np.asarray(sol.B, np.float64), float(sol.d_lunar))


def _lun_project(sol, P: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Body points (N,3) in lunar radii -> (N,2) pixels, and each point's depth
    toward the observer. The Lunar Solver's own model (_project, libration
    folded into B), written out for points off the unit sphere too."""
    cx, cy, Ri, th, par, B, d = _lun_model(sol)
    q = np.asarray(P, np.float64) @ B.T
    f = math.sqrt(d * d - 1.0) / (d - q[:, 2])
    X = par * q[:, 0] * f
    Y = -q[:, 1] * f
    c, s = math.cos(th), math.sin(th)
    return np.stack([cx + Ri * (c * X - s * Y), cy + Ri * (s * X + c * Y)], 1), q[:, 2]


def _lun_unproject(sol, uv: np.ndarray, radius=1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Pixels (N,2) -> body points where their rays first meet a sphere of
    `radius` lunar radii (scalar or (N,)), and whether they meet it. A ray that
    misses gives its closest point to the Moon's centre: at the limb the two
    coincide, so the sky just past the limb maps on continuously."""
    cx, cy, Ri, th, par, B, d = _lun_model(sol)
    uv = np.asarray(uv, np.float64)
    a = (uv[:, 0] - cx) / Ri
    b = (uv[:, 1] - cy) / Ri
    c, s = math.cos(th), math.sin(th)
    X = c * a + s * b
    Y = -s * a + c * b
    s2 = d * d - 1.0
    A = 1.0 + (X * X + Y * Y) / s2
    disc = d * d - A * (d * d - np.square(radius))
    hit = disc >= 0.0
    t = np.where(hit, (d - np.sqrt(np.maximum(disc, 0.0))) / A, d / A)
    k = t / math.sqrt(s2)
    q = np.stack([par * X * k, -Y * k, d - t], 1)
    return q @ B, hit


def _lunar_views_differ(sol_a, sol_b) -> bool:
    """Did the two see the Moon from directions far enough apart for relief to shift?"""
    ca = float(np.clip(np.dot(np.asarray(sol_a.B)[2], np.asarray(sol_b.B)[2]), -1.0, 1.0))
    return math.degrees(math.acos(ca)) > _LUNAR_RELIEF_DEG


def _lunar_heights(data_dir) -> Optional[Callable]:
    """LOLA heights (km) at body lat/lon from the Lunar Solver's 16 ppd map, or None."""
    try:
        from setiastro.saspro import lunar_solver as LS
        maps = LS._maps(None, None, data_dir)

        def heights(lat, lon):
            return np.asarray(LS._sample_h(maps, lat, lon), np.float64)
        return heights
    except Exception as e:
        print(f"[SurfaceMosaic] no LOLA heights, tiles map on the sphere: {e}")
        return None


class _LunarMap:
    """R-frame pixels -> a tile's pixels, and whether the tile sees that point:
    the anchor's ray meets the Moon (at its LOLA height when `heights` is given)
    and that point is projected into the tile."""

    def __init__(self, sol_ref, sol, heights=None):
        from setiastro.saspro.lunar_relief import R_MOON
        self.ref, self.sol, self.heights = sol_ref, sol, heights
        self.d = float(sol.d_lunar)
        self._r_moon = float(R_MOON)

    def __call__(self, uv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        P, hit = _lun_unproject(self.ref, uv)
        if self.heights is not None and np.any(hit):
            r = np.ones(len(P))
            for _ in range(3):             # height of the point -> where the ray meets it
                Ph = P[hit]
                lat = np.degrees(np.arcsin(np.clip(Ph[:, 2] / np.linalg.norm(Ph, axis=1), -1.0, 1.0)))
                lon = np.degrees(np.arctan2(Ph[:, 1], Ph[:, 0]))
                r[hit] = 1.0 + self.heights(lat, lon) / self._r_moon
                P, _ = _lun_unproject(self.ref, uv, r)
        uvt, depth = _lun_project(self.sol, P)
        rr = np.einsum("ij,ij->i", P, P)
        return uvt, ~hit | (depth > rr / self.d)     # sky is always "seen"


def _lunar_map_block(fn, x0: float, y0: float, w: int, h: int,
                     step: int = _LUNAR_GRID) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`fn` over the w x h block whose top-left pixel is R-frame (x0, y0), exact
    every `step` px and bilinear between: -> mapx, mapy (float32), visible (bool).
    The samples sit where cv2.resize puts source pixels, with one extra ring, so
    the upscale interpolates them exactly and never extrapolates at the edges."""
    nx = -(-int(w) // step) + 2
    ny = -(-int(h) // step) + 2
    gx = x0 - step + np.arange(nx) * step + 0.5 * (step - 1)
    gy = y0 - step + np.arange(ny) * step + 0.5 * (step - 1)
    GX, GY = np.meshgrid(gx, gy)
    uv, vis = fn(np.stack([GX.ravel(), GY.ravel()], 1))

    def up(a):
        a = np.ascontiguousarray(a.reshape(ny, nx), dtype=np.float32)
        big = cv2.resize(a, (nx * step, ny * step), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(big[step:step + h, step:step + w])
    return up(uv[:, 0]), up(uv[:, 1]), up(vis.astype(np.float32)) > 0.5


def _lunar_resample(img: np.ndarray, mapx: np.ndarray, mapy: np.ndarray,
                    vis: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Sample `img` at (mapx, mapy): -> (pixels, covered). Only points inside
    the image (and seen) count; replicate border so the outermost covered
    pixels aren't darkened by a zero border, and 0.0 (no data) elsewhere."""
    h, w = img.shape[:2]
    tol = 1e-3
    inside = (vis & (mapx >= -tol) & (mapx <= w - 1 + tol)
              & (mapy >= -tol) & (mapy <= h - 1 + tol))
    out = cv2.remap(np.ascontiguousarray(img, dtype=np.float32), mapx, mapy,
                    interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out[~inside] = 0.0
    return out, inside


def _lunar_footprint(t: Tile, sol_ref, n: int = 24) -> Tuple[int, int, int, int]:
    """R-frame box (x0, y0, w, h) holding the tile's pixels."""
    xs = np.linspace(0.0, t.w - 1.0, n)
    ys = np.linspace(0.0, t.h - 1.0, n)
    GX, GY = np.meshgrid(xs, ys)
    P, _hit = _lun_unproject(t.lunar, np.stack([GX.ravel(), GY.ravel()], 1))
    uv, _ = _lun_project(sol_ref, P)
    x0 = int(math.floor(float(uv[:, 0].min()) + 1e-6))
    y0 = int(math.floor(float(uv[:, 1].min()) + 1e-6))
    x1 = int(math.ceil(float(uv[:, 0].max()) - 1e-6))
    y1 = int(math.ceil(float(uv[:, 1].max()) - 1e-6))
    return x0, y0, x1 - x0 + 1, y1 - y0 + 1


class _CorrectedMap:
    """A tile's mapping after the seam solve: its content moves by the small
    similarity delta(p) = (dx + a*u - b*v, dy + b*u + a*v), (u, v) = (p - c)/L,
    so the final frame's p shows what the solve-only mapping put at p - delta(p)."""

    def __init__(self, fn, corr):
        self.fn = fn
        self.cx, self.cy, self.L, self.dx, self.dy, self.a, self.b = (float(v) for v in corr)

    def delta(self, uv: np.ndarray) -> np.ndarray:
        u = (uv[:, 0] - self.cx) / self.L
        v = (uv[:, 1] - self.cy) / self.L
        return np.stack([self.dx + self.a * u - self.b * v, self.dy + self.b * u + self.a * v], 1)

    def __call__(self, uv: np.ndarray):
        uv = np.asarray(uv, np.float64)
        return self.fn(uv - self.delta(uv))


def _lunar_stand_in(t: Tile, pos: int, sol_ref, cfg: SurfaceMosaicConfig,
                    heights, corr=None) -> Optional[Tile]:
    """The tile resampled into the R frame, at its solved place (moved by the
    seam solve's correction `corr` when given): for measuring seams, brightness
    and quality. The mosaic itself is resampled from the original (see
    _prewarp_lunar). None if its footprint is unusable."""
    rel = heights if (heights is not None and _lunar_views_differ(sol_ref, t.lunar)) else None
    fn = _LunarMap(sol_ref, t.lunar, rel)
    x0, y0, w, h = _lunar_footprint(t, sol_ref)
    if corr is not None:
        fn = _CorrectedMap(fn, corr)
        # the corrected box: the solve-only box's corners moved by delta
        cnr = np.array([[x0, y0], [x0 + w - 1, y0], [x0, y0 + h - 1], [x0 + w - 1, y0 + h - 1]], np.float64)
        cnr = cnr + fn.delta(cnr)
        x0, y0 = int(math.floor(cnr[:, 0].min())), int(math.floor(cnr[:, 1].min()))
        w = int(math.ceil(cnr[:, 0].max())) - x0 + 1
        h = int(math.ceil(cnr[:, 1].max())) - y0 + 1
    if w < 8 or h < 8 or w * h > _LUNAR_MAX_PX:
        return None
    mapx, mapy, vis = _lunar_map_block(fn, x0, y0, w, h)
    img, inside = _lunar_resample(t.image, mapx, mapy, vis)
    if int(inside.sum()) < 64:
        return None
    match_src = _match_mono(t, cfg)
    match, _ = _lunar_resample(match_src, mapx, mapy, vis)
    p = Tile(idx=pos, name=t.name, image=img, quality=t.quality)
    p.tx, p.ty = float(x0), float(y0)
    p._match = match
    p.lunar, p.lunar_how = t.lunar, t.lunar_how
    p._src = _LunarSource(image=t.image, match=match_src, fn=fn, bx=int(x0), by=int(y0),
                          valid=inside, rms=float(getattr(t.lunar, "rms_px", 1.0) or 1.0),
                          how=t.lunar_how)
    return p


_LUNAR_AP_SIGMA = 0.25      # px: one alignment point's shift error at full response


def _lunar_seam(pi: Tile, pj: Tile, cfg: SurfaceMosaicConfig):
    """Where stand-ins i and j overlap, at their solved places: per-AP phase
    shifts inside the area both cover (every patch wholly inside it), structure-
    and response-gated as the seam warp is, outliers dropped. -> (i, j, points
    (N,2) in the R frame, shifts (N,2) that line j up with i there, weights
    (N,)), or None when the overlap is too small or shows nothing to lock onto."""
    si, sj = pi._src, pj._src
    x0, y0 = max(si.bx, sj.bx), max(si.by, sj.by)
    x1, y1 = min(si.bx + pi.w, sj.bx + pj.w), min(si.by + pi.h, sj.by + pj.h)
    ap = int(cfg.ap_size)
    if x1 - x0 < 2 * ap or y1 - y0 < ap:
        if x1 - x0 < ap or y1 - y0 < 2 * ap:
            return None
    sli = (slice(y0 - si.by, y1 - si.by), slice(x0 - si.bx, x1 - si.bx))
    slj = (slice(y0 - sj.by, y1 - sj.by), slice(x0 - sj.bx, x1 - sj.bx))
    joint = si.valid[sli] & sj.valid[slj]
    if int(joint.sum()) < 2 * ap * ap:
        return None
    # AP centres whose whole patch lies where both tiles have data
    core = cv2.erode(joint.astype(np.uint8), np.ones((ap + 3, ap + 3), np.uint8)) > 0
    half = ap // 2
    H, W = joint.shape
    step = max(8, int(cfg.ap_spacing))
    gy, gx = np.mgrid[half:max(half + 1, H - half):step, half:max(half + 1, W - half):step]
    sel = core[gy, gx]
    centers = np.stack([gx[sel], gy[sel]], 1).astype(np.int32)
    if len(centers) < 4:
        return None
    ref = np.ascontiguousarray(pi._match[sli], dtype=np.float32)
    cur = np.ascontiguousarray(pj._match[slj], dtype=np.float32)
    struct = _ap_local_structure(cur, centers, ap)
    smed = float(np.median(struct[struct > 0])) if np.any(struct > 0) else 0.0
    if smed > 0:
        centers = centers[struct > float(cfg.ap_min_struct) * smed]
    if len(centers) < 4:
        return None
    adx, ady, resp = _ap_phase_shifts_per_ap(ref, cur, ap_centers=centers, ap_size=ap, max_dim=ap)
    resp = np.clip(resp, 0.0, 1.0)
    keep = _reject_ap_outliers(adx, ady, resp, z=3.5) & (resp >= float(cfg.ap_min_response))
    if int(np.count_nonzero(keep)) < 3:
        return None
    pts = centers[keep].astype(np.float64) + np.array([x0, y0], np.float64)
    shifts = np.stack([adx[keep], ady[keep]], 1).astype(np.float64)
    w = resp[keep].astype(np.float64) / (_LUNAR_AP_SIGMA ** 2)
    return pi.idx, pj.idx, pts, shifts, w


def _lunar_solve_corrections(stands: List[Tile], seams: list, ref_pos: int):
    """One small similarity per stand-in, delta(p) = (dx + a*u - b*v,
    dy + b*u + a*v) with (u, v) = (p - centre)/L, so the seams agree: at every
    alignment point delta_j(p) - delta_i(p) = the measured shift. Linear least
    squares with priors from each tile's solve (its fit residual for the shift;
    0.3 % for scale and rotation, which is several times the spread of
    independent solves of one night), the anchor pinned. A tile with no overlap
    keeps its solved place. Two robust passes drop alignment points the solve
    can't honour. -> ((n, 7) corrections (cx, cy, L, dx, dy, a, b), seams kept)."""
    n = len(stands)
    cen = np.array([[p._src.bx + 0.5 * (p.w - 1), p._src.by + 0.5 * (p.h - 1)] for p in stands])
    L = np.array([max(1.0, 0.5 * math.hypot(p.w, p.h)) for p in stands])
    prior = np.zeros((n, 4))
    for k, p in enumerate(stands):
        if p._src.how == "overlap":            # tied in through one feature match
            st, ss = 5.0, max(2.0, 0.01 * L[k])
        else:
            st, ss = max(1.0, 1.5 * p._src.rms), max(1.0, 0.003 * L[k])
        prior[k] = 1.0 / np.array([st, st, ss, ss]) ** 2

    def jac(k, pts):
        u = (pts[:, 0] - cen[k, 0]) / L[k]
        v = (pts[:, 1] - cen[k, 1]) / L[k]
        one, zero = np.ones_like(u), np.zeros_like(u)
        return np.stack([one, zero, u, -v], 1), np.stack([zero, one, v, u], 1)

    active = [(i, j, pts, m, w) for (i, j, pts, m, w) in seams]
    c = np.zeros((n, 4))
    for _round in range(3):
        N = np.zeros((4 * n, 4 * n))
        r = np.zeros(4 * n)
        for k in range(n):
            N[4 * k:4 * k + 4, 4 * k:4 * k + 4] += np.diag(prior[k])
        for (i, j, pts, m, w) in active:
            Jxi, Jyi = jac(i, pts)
            Jxj, Jyj = jac(j, pts)
            si, sj = slice(4 * i, 4 * i + 4), slice(4 * j, 4 * j + 4)
            for Ji, Jj, mm in ((Jxi, Jxj, m[:, 0]), (Jyi, Jyj, m[:, 1])):
                WJi, WJj = Ji * w[:, None], Jj * w[:, None]
                N[si, si] += Ji.T @ WJi
                N[sj, sj] += Jj.T @ WJj
                N[si, sj] -= Ji.T @ WJj
                N[sj, si] -= Jj.T @ WJi
                r[si] -= WJi.T @ mm
                r[sj] += WJj.T @ mm
        sr = slice(4 * ref_pos, 4 * ref_pos + 4)
        N[sr, :] = 0.0
        N[:, sr] = 0.0
        N[sr, sr] = np.eye(4)
        r[sr] = 0.0
        try:
            c = np.linalg.solve(N, r).reshape(n, 4)
        except np.linalg.LinAlgError:
            c = np.linalg.lstsq(N, r, rcond=None)[0].reshape(n, 4)
        kept, dropped_any = [], False
        for (i, j, pts, m, w) in active:
            Jxi, Jyi = jac(i, pts)
            Jxj, Jyj = jac(j, pts)
            res = np.hypot(Jxj @ c[j] - Jxi @ c[i] - m[:, 0], Jyj @ c[j] - Jyi @ c[i] - m[:, 1])
            ok = res <= np.maximum(0.75, 4.0 / np.sqrt(w))
            if not ok.all():
                dropped_any = True
            if int(ok.sum()) >= 3:
                kept.append((i, j, pts[ok], m[ok], w[ok]))
            else:
                dropped_any = True
        active = kept
        if not dropped_any:
            break
    corr = np.column_stack([cen, L, c])
    return corr, active


def _stored_lunar_solution(t: Tile):
    """A placement saved with the tile (Lunar Solver), moved through the trim."""
    if not t.meta:
        return None
    try:
        from setiastro.saspro.lunar_solver import solution_from_metadata
        sol = solution_from_metadata(t.meta, shape=t.src_shape)
        if sol is None:
            return None
        cx, cy = t.crop_xy
        if cx or cy:
            sol = sol.transformed(np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy]]), t.image.shape[:2])
        return sol
    except Exception:
        return None


def _lunar_scale_hint(sol) -> Optional[float]:
    """arcsec/px for the solver's small-field search. Undated solves know no
    distance: the Moon's mean one is within ~6 %."""
    try:
        a = sol.arcsec_per_px
        if a:
            return float(a)
        from setiastro.saspro.lunar_relief import R_MOON
        return math.degrees(math.asin(R_MOON / 384400.0)) * 3600.0 / float(sol.radius_px)
    except Exception:
        return None


def _lunar_solve_tiles(tiles: List[Tile], cfg: SurfaceMosaicConfig,
                       progress_cb: Optional[Callable], failures: Dict[str, str]) -> None:
    """Give every tile a LunarSolution: the stored one, else solve_moon (dated
    when the file carries its capture time). Once one tile is placed, its scale
    goes to the others as the small-field hint, and tiles that failed before
    there was one are tried once more with it."""
    import time
    from setiastro.saspro import lunar_solver as LS
    hint = None
    need = []
    for t in tiles:
        sol = _stored_lunar_solution(t)
        if sol is not None:
            t.lunar, t.lunar_how = sol, "stored"
            hint = hint or _lunar_scale_hint(sol)
            print(f"[SurfaceMosaic] {t.name}: Lunar Solver solution stored with the image, reused")
        else:
            need.append(t)

    def solve(t, hint):
        meta = t.meta or {}
        when, _src = LS.capture_time(meta, meta.get("file_path") or meta.get("path"))
        t0 = time.perf_counter()
        try:
            sol = LS.solve_moon(t.image, when, cfg.lunar_site if when is not None else None,
                                data_dir=cfg.lunar_data_dir, scale_arcsec=hint)
        except Exception as e:
            failures[t.name] = str(e)
            print(f"[SurfaceMosaic] {t.name}: Lunar Solver could not solve it "
                  f"({time.perf_counter() - t0:.1f} s): {e}")
            return False
        t.lunar, t.lunar_how = sol, "solved"
        failures.pop(t.name, None)
        print(f"[SurfaceMosaic] {t.name}: solved by the Lunar Solver ({sol.mode}, "
              f"{'dated' if when is not None else 'date unknown'}, {time.perf_counter() - t0:.1f} s, "
              f"fit {sol.rms_px:.2f} px, R {sol.radius_px:.1f} px)")
        return True

    no_hint = []
    for k, t in enumerate(need):
        if progress_cb:
            progress_cb(k, len(need), _tr("Solving tiles with the Lunar Solver"))
        ok = solve(t, hint)
        if ok:
            hint = hint or _lunar_scale_hint(t.lunar)
        elif hint is None:
            no_hint.append(t)
    if hint is not None and no_hint:
        for k, t in enumerate(no_hint):
            if progress_cb:
                progress_cb(k, len(no_hint), _tr("Solving tiles with the Lunar Solver (second try)"))
            solve(t, hint)
    if progress_cb and need:
        progress_cb(len(need), len(need), _tr("Solving tiles with the Lunar Solver"))


def _lunar_place_by_overlap(t: Tile, stands: List[Tile], sol_ref,
                            cfg: SurfaceMosaicConfig) -> Optional[Tuple[Any, str]]:
    """A tile the solver couldn't place, tied to a placed one: feature match
    against each stand-in (a similarity, scale included), gated by the overlap
    NCC; the best match gives the tile the anchor's placement moved by that
    similarity. -> (solution, the stand-in's name) or None."""
    best = None
    kinds = ("orb", "sift") if cfg.sift_fallback else ("orb",)
    for p in stands:
        for kind in kinds:
            got = _feature_transform(p, t, cfg, kind)
            if got is None:
                continue
            M, n_in, _n_good = got
            s = math.hypot(float(M[0, 0]), float(M[1, 0]))
            if not (0.2 < s < 5.0):
                continue
            ncc = _overlap_ncc_affine(p, t, M, cfg)
            if ncc < cfg.min_overlap_ncc:
                continue
            if best is None or ncc > best[0]:
                best = (ncc, p, M)
            break
    if best is None:
        return None
    _ncc, p, M = best
    A = np.vstack([np.asarray(M, np.float64), [0.0, 0.0, 1.0]])
    A = np.array([[1.0, 0.0, p._src.bx], [0.0, 1.0, p._src.by], [0.0, 0.0, 1.0]]) @ A  # tile px -> R px
    sol = sol_ref.transformed(np.linalg.inv(A), t.image.shape[:2])
    if sol is None:
        return None
    return sol, p.name


def _grad_surface_xy(t: Tile, xs: np.ndarray, ys: np.ndarray) -> Optional[np.ndarray]:
    """_grad_surface at stand-in coordinates xs (W,) by ys (H,), any position."""
    if t.grad is None:
        return None
    c0, c1, c2, c3, c4, c5 = t.grad
    u = ((np.asarray(xs, np.float32) - 0.5 * t.w) / (0.5 * t.w))[None, :]
    v = ((np.asarray(ys, np.float32) - 0.5 * t.h) / (0.5 * t.h))[:, None]
    poly = c0 + c1 * u + c2 * v + c3 * u * u + c4 * u * v + c5 * v * v
    return np.exp(np.clip(poly, -0.8, 0.8)).astype(np.float32)


def _prewarp_lunar(t: Tile, cfg: SurfaceMosaicConfig, ox: float, oy: float,
                   cw: int, ch: int, want_color: bool):
    """_prewarp_tile for a lunar stand-in: the ORIGINAL tile is resampled once,
    straight into the canvas, through its mapping shifted by the residual the
    seams asked for (pose minus solved place); gain and gradient surface as
    the stand-in was measured with."""
    src = t._src
    bx, by, bw, bh = _tile_bbox(t, ox, oy, cw, ch)
    if bw < 2 or bh < 2:
        return None
    # canvas px c = stand-in px + pose - origin; R-frame px = stand-in px + solved place
    sx0, sy0 = bx + ox - t.tx, by + oy - t.ty            # stand-in coords of the block
    mapx, mapy, vis = _lunar_map_block(src.fn, sx0 + src.bx, sy0 + src.by, bw, bh)
    img = src.image
    if img.ndim == 2 and want_color:
        img = np.repeat(img[:, :, None], 3, axis=2)
    img = np.maximum(img.astype(np.float32, copy=False) * float(t.gain) + float(t.bias), 0.0)
    warped, inside = _lunar_resample(img, mapx, mapy, vis)
    match_warped, _ = _lunar_resample(src.match * float(t.gain), mapx, mapy, vis)
    surf = _grad_surface_xy(t, sx0 + np.arange(bw), sy0 + np.arange(bh))
    if surf is not None:
        warped = warped * (surf[:, :, None] if warped.ndim == 3 else surf)
        match_warped = match_warped * surf
    if warped.ndim == 2:
        warped = warped[:, :, None]
    return bx, by, warped, inside.astype(np.float32), match_warped


def _run_lunar_mosaic(tiles: List[Tile], cfg: SurfaceMosaicConfig,
                      progress_cb: Optional[Callable],
                      live_cb: Optional[Callable] = None) -> Tuple[Optional[MosaicResult], List[str]]:
    """The lunar pipeline. -> (result, notes), or (None, notes) when fewer than
    two tiles could be placed on the Moon (the caller then builds from overlaps
    alone, as without the option)."""
    import dataclasses

    def _phase(a, b, label):
        if progress_cb:
            progress_cb(a, b, label)

    from setiastro.saspro import lunar_solver as LS
    _phase(0, 100, _tr("Loading the Moon reference maps"))
    try:
        # progress(fraction, message): the solver's own (translated) download line
        LS.ensure_data(progress=lambda f, msg="", *a: _phase(
                           int(100 * float(f)), 100, str(msg or _tr("Downloading the Moon reference maps"))),
                       data_dir=cfg.lunar_data_dir)
    except Exception as e:
        return None, [_tr("The Moon reference maps could not be loaded ({0}), so the tiles were "
                          "matched by their overlaps alone.").format(e)]

    failures: Dict[str, str] = {}
    _lunar_solve_tiles(tiles, cfg, progress_cb, failures)
    placed = [t for t in tiles if t.lunar is not None]
    if not placed:
        return None, [_tr("The Lunar Solver could not solve any tile, so the tiles were matched by "
                          "their overlaps alone.")]
    anchor = int(np.clip(cfg.anchor_index, 0, len(tiles) - 1))
    ref = tiles[anchor] if tiles[anchor].lunar is not None else placed[0]
    sol_ref = ref.lunar
    heights = (_lunar_heights(cfg.lunar_data_dir)
               if any(_lunar_views_differ(sol_ref, t.lunar) for t in placed) else None)

    # ---- stand-ins for the placed tiles (independent per tile -> threads) ----
    stand_by_tile: Dict[int, Tile] = {}        # tile idx -> stand-in
    tile_by_idx = {t.idx: t for t in tiles}
    dropped: Dict[int, str] = {}
    ncpu = os.cpu_count() or 1
    old_threads = None
    try:
        old_threads = cv2.getNumThreads(); cv2.setNumThreads(1)
    except Exception:
        old_threads = None
    try:
        _phase(0, len(placed), _tr("Reprojecting tiles"))
        with ThreadPoolExecutor(max_workers=max(1, min(len(placed), ncpu))) as ex:
            futs = [(t, ex.submit(_lunar_stand_in, t, 0, sol_ref, cfg, heights)) for t in placed]
            for k, (t, fut) in enumerate(futs):
                p = fut.result()
                if p is None:
                    dropped[t.idx] = _tr("at the anchor's scale it would be too large, or it shows nothing")
                    t.lunar = None
                else:
                    stand_by_tile[t.idx] = p
                _phase(k + 1, len(placed), _tr("Reprojecting tiles"))

        # ---- tiles the solver couldn't place: tie them to placed ones ----
        pending = [t for t in tiles if t.lunar is None and t.idx not in dropped]
        progress = True
        while pending and progress and stand_by_tile:
            progress = False
            for k, t in enumerate(list(pending)):
                _phase(k, len(pending), _tr("Fitting unsolved tiles by their overlap"))
                got = _lunar_place_by_overlap(t, list(stand_by_tile.values()), sol_ref, cfg)
                if got is None:
                    continue
                t.lunar, t.lunar_how = got[0], "overlap"
                p = _lunar_stand_in(t, 0, sol_ref, cfg, heights)
                if p is None:
                    t.lunar = None
                    continue
                stand_by_tile[t.idx] = p
                pending.remove(t)
                progress = True
                print(f"[SurfaceMosaic] {t.name}: placed through its overlap with {got[1]}")
    finally:
        try:
            if old_threads is not None:
                cv2.setNumThreads(old_threads)
        except Exception:
            pass

    keys = sorted(stand_by_tile)
    stands = [stand_by_tile[k] for k in keys]
    if len(stands) < 2 or ref.idx not in stand_by_tile:
        return None, [_tr("Fewer than two tiles could be lunar-solved and fitted, so the tiles were "
                          "matched by their overlaps alone.")]
    origs = [tile_by_idx[k] for k in keys]     # stand-in position -> its tile
    for pos, p in enumerate(stands):
        p.idx = pos
    ref_pos = keys.index(ref.idx)

    # ---- seams: per-AP residual shifts where stand-ins overlap ----
    combos = [(i, j) for i, j in combinations(range(len(stands)), 2)
              if stands[i]._src.bx < stands[j]._src.bx + stands[j].w
              and stands[j]._src.bx < stands[i]._src.bx + stands[i].w
              and stands[i]._src.by < stands[j]._src.by + stands[j].h
              and stands[j]._src.by < stands[i]._src.by + stands[i].h]
    seams = []
    try:
        old_threads = cv2.getNumThreads(); cv2.setNumThreads(1)
    except Exception:
        old_threads = None
    try:
        if combos:
            with ThreadPoolExecutor(max_workers=max(1, min(len(combos), ncpu))) as ex:
                for k, got in enumerate(ex.map(lambda ij: _lunar_seam(stands[ij[0]], stands[ij[1]], cfg),
                                               combos)):
                    if got is not None:
                        seams.append(got)
                    _phase(k + 1, len(combos), _tr("Measuring seams"))

        # ---- one similarity correction per tile, then the stand-ins again ----
        _phase(0, 1, _tr("Solving global placement"))
        corr, seams = _lunar_solve_corrections(stands, seams, ref_pos)
        shift_at = [float(np.max(np.abs(_CorrectedMap(None, corr[k]).delta(
            np.array([[p._src.bx, p._src.by], [p._src.bx + p.w - 1, p._src.by + p.h - 1]], np.float64)))))
            for k, p in enumerate(stands)]
        print(f"[SurfaceMosaic] Moon placement: {len(stands)} tiles, {len(seams)} seams measured; the seams "
              f"moved tile corners by median {float(np.median(shift_at)):.2f} px, max {max(shift_at):.2f} px")
        with ThreadPoolExecutor(max_workers=max(1, min(len(stands), ncpu))) as ex:
            futs = [ex.submit(_lunar_stand_in, origs[pos], pos, sol_ref, cfg, heights,
                              corr[pos] if pos != ref_pos else None)
                    for pos in range(len(stands))]
            fresh = []
            for k, (p, fut) in enumerate(zip(stands, futs)):
                q = fut.result()
                fresh.append(q if q is not None else p)
                _phase(k + 1, len(stands), _tr("Reprojecting tiles"))
        stands = fresh
    finally:
        try:
            if old_threads is not None:
                cv2.setNumThreads(old_threads)
        except Exception:
            pass
    # overlaps for the brightness stages: the corrected stand-ins' own offsets
    pairs = [PairMatch(i=i, j=j, dx=float(stands[j].tx - stands[i].tx), dy=float(stands[j].ty - stands[i].ty),
                       dtheta=0.0, conf=1.0, weight=float(np.sum(w)))
             for (i, j, _pts, _m, w) in seams]

    # ---- brightness: the overlap stages, translation-only in the R frame ----
    cxr, cyr, Rr = float(sol_ref.cx), float(sol_ref.cy), float(sol_ref.radius_px)
    limb_seen = False
    for p in stands:
        ys, xs = np.nonzero(p._src.valid[::8, ::8])
        if len(xs):
            r = np.hypot(xs * 8.0 + p.tx - cxr, ys * 8.0 + p.ty - cyr)
            if float(r.min()) < 0.98 * Rr and float(r.max()) > 1.02 * Rr:
                limb_seen = True
                break
    # gains from the bright overlap content only: the radial model assumes brightness
    # falls with r/R (the Sun's limb darkening), but the Moon's follows albedo and phase
    # (on the 25-tile test set it gave gains 0.7..2.3 where the overlaps say ~1).
    # The disk still keeps the gradient fit off the limb.
    cfg2 = dataclasses.replace(cfg, solve_rotation=False, anchor_index=ref_pos, radial_model=False,
                               _lunar_mode=True, _lunar_disk=(cxr, cyr, Rr) if limb_seen else None)
    _phase(0, 1, _tr("Equalising brightness"))
    equalize_photometry(stands, pairs, cfg2)
    equalize_gradients(stands, pairs, cfg2)

    result = compose_mosaic(stands, cfg2, progress_cb=progress_cb, live_cb=live_cb)
    result.pairs = pairs
    result.anchor = ref_pos
    result.lunar_mode = True
    result.lunar_how = {p.name: p.lunar_how for p in stands}
    ox, oy = result.origin
    result.lunar_solution = sol_ref.transformed(np.array([[1.0, 0.0, -ox], [0.0, 1.0, -oy]]),
                                                result.image.shape[:2])
    notes: List[str] = []
    left_out = [t for t in tiles if t.idx not in stand_by_tile]
    result.unplaced = [t.name for t in left_out]
    for t in left_out:
        why = dropped.get(t.idx) or failures.get(t.name) or _tr("no reliable overlap with a fitted tile")
        notes.append(f"{t.name}: {why}")
    result.notes = notes
    return result, []


# ===========================================================================
# Orchestrator
# ===========================================================================
class NoOverlapError(RuntimeError):
    """No two tiles share a reliable overlap: nothing could be placed. The
    dialog offers the matching options that can change that. `rotated` names
    tiles left out only because they are turned (Solve rotation would place
    them); `notes` carries why a requested Moon placement fell back."""

    def __init__(self, msg: str, rotated: Optional[List[str]] = None,
                 notes: Optional[List[str]] = None):
        super().__init__(msg)
        self.rotated = list(rotated or [])
        self.notes = list(notes or [])


def run_surface_mosaic(tiles: List[Tile], cfg: Optional[SurfaceMosaicConfig] = None,
                       progress_cb: Optional[Callable] = None,
                       live_cb: Optional[Callable] = None) -> MosaicResult:
    """live_cb: called as each tile is composited, to watch the mosaic build
    (compose_mosaic); None = not watched."""
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) is required for surface mosaics.")
    if len(tiles) < 2:
        raise ValueError("Need at least two tiles to build a mosaic.")
    cfg = cfg or SurfaceMosaicConfig()

    def _phase(a, b, label):
        if progress_cb:
            progress_cb(a, b, label)

    notes: List[str] = []
    if cfg.lunar_solve:
        lres, notes = _run_lunar_mosaic(tiles, cfg, progress_cb, live_cb)
        if lres is not None:
            return lres
        # fewer than two tiles on the Moon: build from overlaps, as without the option

    _phase(0, 1, _tr("Detecting overlaps"))
    rotated: Dict[int, float] = {}
    pairs = build_overlap_graph(tiles, cfg, progress_cb=progress_cb, rotated_out=rotated)

    _phase(0, 1, _tr("Solving global placement"))
    unplaced = global_bundle_adjust(tiles, pairs, cfg)
    unplaced_set = set(unplaced)
    placed = [t for i, t in enumerate(tiles) if i not in unplaced_set]
    turned = [tiles[k].name for k in sorted(rotated) if k in unplaced_set]

    if len(placed) < 2:
        # nothing merged — a non-solution is not an output
        raise NoOverlapError(
            "Could not find a reliable overlap between the selected tiles, so no "
            "mosaic was produced. This usually means too little overlap or too "
            "little structure (poor seeing). Try more overlap or sharper panels.",
            rotated=turned, notes=notes)

    _phase(0, 1, _tr("Equalising brightness"))
    # pairs index into the full tile list; unplaced tiles appear in no pair, so
    # running on `tiles` is correct — but they're excluded from the radial model
    # since they have no valid pose
    equalize_photometry(tiles, pairs, cfg, exclude=unplaced_set)
    equalize_gradients(tiles, pairs, cfg, exclude=unplaced_set)

    # TODO(sphere_reproject): if cfg.sphere_reproject, reproject each tile onto a
    # common lunar/solar sphere here using _build_lonlat_grids / derotate_stack_lonshift
    # (from setiastro.saspro.derotate) before compositing — needed for full-disk
    # and limb-spanning mosaics. v1 stitches in the image plane.

    result = compose_mosaic(placed, cfg, progress_cb=progress_cb, live_cb=live_cb)
    result.pairs = pairs
    anchor_tile = tiles[int(np.clip(cfg.anchor_index, 0, len(tiles) - 1))]
    result.anchor = anchor_tile.idx if anchor_tile in placed else placed[0].idx
    result.unplaced = [tiles[k].name for k in unplaced]
    result.rotated = turned
    result.notes = list(notes)
    return result


# ===========================================================================
# Qt worker + minimal dialog
# ===========================================================================
try:
    from PyQt6.QtCore import (QThread, pyqtSignal, Qt, QPointF, QRectF, QSettings, QTimer,
                              QElapsedTimer)
    from PyQt6.QtGui import QPainter, QColor, QPen, QBrush, QPolygonF, QFont, QImage
    from PyQt6.QtWidgets import (
        QWidget, QVBoxLayout, QHBoxLayout, QListWidget, QListWidgetItem,
        QPushButton, QLabel, QProgressBar, QCheckBox, QComboBox, QMessageBox,
        QDialog, QFormLayout, QSpinBox, QDoubleSpinBox, QDialogButtonBox, QGroupBox,
        QFileDialog,
    )
    from setiastro.saspro.widgets.factory_reset import (
        make_reset_button, snapshot_controls, restore_controls)
    from setiastro.saspro.widgets.guide_hint import point_at
    from setiastro.saspro.widgets.action_prompt import Action, ask_action
    _HAVE_QT = True
except Exception:  # pragma: no cover
    _HAVE_QT = False


if _HAVE_QT:

    class TileLayoutView(QWidget):
        """
        Where each tile landed: a small picture of the finished mosaic with each
        tile's real outline in its own colour, the overlaps that joined them drawn
        between tile centres (thickness by confidence; limb links between tiles
        that don't overlap dashed), centre dots + names, and
        the anchor tile marked. While a watched build runs it shows the tiles
        going in (set_live). Without a picture (none made) it falls back to a
        schematic of the solved poses: translucent rectangles, the same edges,
        and a dashed outline for the whole mosaic canvas.
        """
        _PALETTE = [
            (55, 138, 221), (239, 159, 39), (29, 158, 117), (216, 90, 48),
            (127, 119, 221), (212, 83, 126), (99, 153, 34), (136, 135, 128),
        ]

        _FADE_MS = 300             # a watched tile fades in over this long

        def __init__(self, parent=None):
            super().__init__(parent)
            self._result = None
            self._live = None      # a build being watched (set_live)
            self._fade = QElapsedTimer()
            self._fade_timer = QTimer(self)
            self._fade_timer.setInterval(16)
            self._fade_timer.timeout.connect(self._fade_tick)
            self.setMinimumHeight(240)

        def clear(self):
            self._result = None
            self._live = None
            self._fade_timer.stop()
            self.update()

        def set_result(self, result):
            self._result = result
            self._live = None      # the finished layout replaces a watched build
            self._fade_timer.stop()
            self.update()

        def set_live(self, payload):
            """One tile of a watched build (_LivePreview's payload): the
            mosaic so far, the newest tile fading in, outlined in white."""
            u8 = np.ascontiguousarray(payload["image"])
            h, w = u8.shape[:2]
            img = QImage(u8.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
            self._live = {"image": img,
                          "prev": self._live["image"] if self._live else None,
                          "extent": tuple(payload.get("extent") or (w, h)),
                          "outlines": list(payload.get("outlines") or []),
                          "step": int(payload.get("step", 0)), "n": int(payload.get("n", 0)),
                          "name": str(payload.get("name", ""))}
            self._fade.start()
            self._fade_timer.start()
            self.update()

        def end_live(self):
            """A watched build that stopped without a mosaic leaves nothing."""
            if self._live is not None:
                self.clear()

        def _fade_tick(self):
            if self._live is None or self._fade.elapsed() >= self._FADE_MS:
                self._fade_timer.stop()
            self.update()

        def _fit(self, ew: float, eh: float):
            """Where a picture covering ew x eh canvas px goes in the panel:
            (its rect, canvas px -> panel point)."""
            m = 26.0
            s = min((self.width() - 2 * m) / max(ew, 1.0), (self.height() - 2 * m) / max(eh, 1.0))
            s = max(s, 1e-6)
            dw, dh = ew * s, eh * s
            ox = (self.width() - dw) * 0.5
            oy = m + (self.height() - 2 * m - dh) * 0.5

            def tw(x, y):
                return QPointF(ox + float(x) * s, oy + float(y) * s)
            return QRectF(ox, oy, dw, dh), tw

        @staticmethod
        def _poly_path(polys, tw):
            return [QPolygonF([tw(x, y) for x, y in poly]) for poly in polys]

        def _paint_live(self, p):
            L = self._live
            rect, tw = self._fit(*L["extent"])
            p.fillRect(rect, QColor(0, 0, 0))          # no data yet is black, as in the mosaic
            t = (min(1.0, self._fade.elapsed() / float(self._FADE_MS))
                 if self._fade.isValid() else 1.0)
            if t < 1.0 and L["prev"] is not None:
                p.drawImage(rect, L["prev"])
            p.setOpacity(t)
            p.drawImage(rect, L["image"])
            p.setOpacity(1.0)

            outlines = L["outlines"]
            p.setBrush(Qt.BrushStyle.NoBrush)
            for i, (pos, polys) in enumerate(outlines):
                if i == len(outlines) - 1:
                    p.setPen(QPen(QColor(255, 255, 255, 235), 2.2))
                else:      # same colour per tile as the finished layout
                    r, g, b = self._PALETTE[pos % len(self._PALETTE)]
                    p.setPen(QPen(QColor(r, g, b, 150), 1.0))
                for qp in self._poly_path(polys, tw):
                    p.drawPolygon(qp)

            faint = QColor(self.palette().text().color()); faint.setAlpha(150)
            p.setPen(faint)
            head = self.tr("Building — tile {0} of {1}: {2}").format(L["step"], L["n"], L["name"])
            p.drawText(QRectF(8, 2, self.width() - 16, 20),
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                       self.fontMetrics().elidedText(head, Qt.TextElideMode.ElideRight,
                                                     max(10, self.width() - 16)))

        @staticmethod
        def _centroid(polys):
            """Area centroid of a tile's largest outline polygon (canvas px)."""
            best, best_a = None, 0.0
            for poly in polys:
                x, y = poly[:, 0].astype(np.float64), poly[:, 1].astype(np.float64)
                xn, yn = np.roll(x, -1), np.roll(y, -1)
                cr = x * yn - xn * y
                a = 0.5 * float(cr.sum())
                if abs(a) > abs(best_a):
                    best_a = a
                    best = (float(((x + xn) * cr).sum()) / (6.0 * a),
                            float(((y + yn) * cr).sum()) / (6.0 * a))
            if best is None and polys:
                best = (float(polys[0][:, 0].mean()), float(polys[0][:, 1].mean()))
            return best

        def _tile_label(self, tiles, i, anchor):
            name = (tiles[i].name or self.tr("tile {0}").format(i))
            if len(name) > 18:
                name = name[:17] + "…"
            if tiles[i].idx == anchor:
                name += "  ★"
            return name

        def _paint_picture(self, p, res, tiles):
            """The finished mosaic itself, each tile's real outline in its
            colour, and the overlaps that joined them drawn between centres."""
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            rect, tw = self._fit(*res.extent)
            p.drawImage(rect, res.picture)

            anchor = int(getattr(res, "anchor", 0))
            pos_by_idx = {t.idx: pos for pos, t in enumerate(tiles)}
            shade = QColor(0, 0, 0, 120)   # under every line, so it reads on a bright disk

            p.setBrush(Qt.BrushStyle.NoBrush)
            centres = []
            drawn = []
            for t in tiles:
                polys = res.outlines.get(t.idx) or []
                c = self._centroid(polys)
                centres.append(tw(*c) if c is not None else None)
                drawn.append(self._poly_path(polys, tw))
            for i, qps in enumerate(drawn):     # all shading first: no tile's
                lw = 2.6 if tiles[i].idx == anchor else 1.7    # outline is hidden by another's
                p.setPen(QPen(shade, lw + 1.4))
                for qp in qps:
                    p.drawPolygon(qp)
            for i, qps in enumerate(drawn):
                r, g, b = self._PALETTE[i % len(self._PALETTE)]
                lw = 2.6 if tiles[i].idx == anchor else 1.7
                p.setPen(QPen(QColor(r, g, b, 235), lw))
                for qp in qps:
                    p.drawPolygon(qp)

            # what joined the tiles: overlaps solid (thickness by confidence); limb
            # links (tiles that don't overlap, joined through the disk centre) dashed
            touching = getattr(res, "touching", None)
            edges, links = [], []
            for pr in (getattr(res, "pairs", None) or []):
                pi = pos_by_idx.get(pr.i); pj = pos_by_idx.get(pr.j)
                if pi is None or pj is None or centres[pi] is None or centres[pj] is None:
                    continue
                if touching is not None and (pr.i, pr.j) not in touching:
                    links.append((centres[pi], centres[pj]))
                else:      # thinner than the schematic's: the mosaic must show through
                    edges.append((centres[pi], centres[pj],
                                  0.8 + 1.7 * float(np.clip(pr.conf, 0.0, 1.0))))
            for a, b in links:
                p.setPen(QPen(QColor(0, 0, 0, 90), 2.2, Qt.PenStyle.DashLine))
                p.drawLine(a, b)
                p.setPen(QPen(QColor(255, 255, 255, 130), 1.0, Qt.PenStyle.DashLine))
                p.drawLine(a, b)
            for a, b, lw in edges:
                p.setPen(QPen(shade, lw + 1.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(a, b)
            for a, b, lw in edges:
                p.setPen(QPen(QColor(255, 255, 255, 200), lw,
                              Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(a, b)

            # centre dots + names on top
            p.setFont(QFont(self.font().family(), 9))
            for i, ctr in enumerate(centres):
                if ctr is None:
                    continue
                r, g, b = self._PALETTE[i % len(self._PALETTE)]
                p.setBrush(QBrush(QColor(r, g, b)))
                p.setPen(QPen(QColor(255, 255, 255, 230), 1.2))
                p.drawEllipse(ctr, 4.0, 4.0)
                name = self._tile_label(tiles, i, anchor)
                at = QPointF(ctr.x() + 7, ctr.y() - 6)
                p.setPen(QColor(0, 0, 0, 220))
                p.drawText(at + QPointF(1, 1), name)
                p.setPen(QColor(255, 255, 255))
                p.drawText(at, name)

        @staticmethod
        def _corners_mosaic(t: "Tile"):
            th = math.radians(t.theta)
            c, s = math.cos(th), math.sin(th)
            pts = []
            for px, py in ((0, 0), (t.w, 0), (t.w, t.h), (0, t.h)):
                pts.append((c * px - s * py + t.tx, s * px + c * py + t.ty))
            return pts

        def paintEvent(self, _ev):
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            p.fillRect(self.rect(), self.palette().base())

            if self._live is not None:
                self._paint_live(p)
                p.end()
                return

            txt = self.palette().text().color()
            faint = QColor(txt); faint.setAlpha(150)

            res = self._result
            tiles = list(getattr(res, "tiles", []) or [])
            if res is None or not tiles:
                p.setPen(faint)
                p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                           self.tr("Run a mosaic to see the tile layout"))
                p.end()
                return

            header = self.tr("Tile layout — {0} tiles, {1} overlaps").format(
                len(tiles), len(getattr(res, 'pairs', None) or []))
            if getattr(res, "picture", None) is not None and getattr(res, "extent", None):
                self._paint_picture(p, res, tiles)
                p.setPen(faint)
                p.drawText(8, 16, header)
                p.end()
                return

            W, H = self.width(), self.height()
            m = 26.0

            corners = [self._corners_mosaic(t) for t in tiles]
            allc = [pt for cc in corners for pt in cc]
            xs = [c[0] for c in allc]; ys = [c[1] for c in allc]
            minx, maxx = min(xs), max(xs)
            miny, maxy = min(ys), max(ys)
            bw = max(1.0, maxx - minx); bh = max(1.0, maxy - miny)
            scale = min((W - 2 * m) / bw, (H - 2 * m) / bh)
            offx = m + (W - 2 * m - bw * scale) * 0.5
            offy = m + (H - 2 * m - bh * scale) * 0.5

            def tw(pt):
                return QPointF(offx + (pt[0] - minx) * scale,
                               offy + (pt[1] - miny) * scale)

            # mosaic canvas bounds (dashed)
            p.setBrush(Qt.BrushStyle.NoBrush)
            pen = QPen(faint, 1.0); pen.setStyle(Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.drawRect(QRectF(tw((minx, miny)), tw((maxx, maxy))))

            anchor = int(getattr(res, "anchor", 0))
            pos_by_idx = {t.idx: pos for pos, t in enumerate(tiles)}

            # translucent tile rectangles (overlaps darken via alpha stacking)
            centres = []
            for i, cc in enumerate(corners):
                r, g, b = self._PALETTE[i % len(self._PALETTE)]
                poly = QPolygonF([tw(pt) for pt in cc])
                fill = QColor(r, g, b, 70)
                p.setBrush(QBrush(fill))
                is_anchor = (tiles[i].idx == anchor)
                p.setPen(QPen(QColor(r, g, b), 2.5 if is_anchor else 1.4))
                p.drawPolygon(poly)
                cx = sum(pt.x() for pt in poly) / 4.0
                cy = sum(pt.y() for pt in poly) / 4.0
                centres.append((cx, cy))

            # match-graph edges between overlapping tiles (thickness by confidence)
            for pr in (getattr(res, "pairs", None) or []):
                pi = pos_by_idx.get(pr.i); pj = pos_by_idx.get(pr.j)
                if pi is not None and pj is not None:
                    a, b = centres[pi], centres[pj]
                    lw = 1.0 + 3.0 * float(np.clip(pr.conf, 0.0, 1.0))
                    ec = QColor(txt); ec.setAlpha(190)
                    p.setPen(QPen(ec, lw))
                    p.drawLine(QPointF(*a), QPointF(*b))

            # centre dots + names on top
            p.setFont(QFont(self.font().family(), 9))
            for i, ctr in enumerate(centres):
                r, g, b = self._PALETTE[i % len(self._PALETTE)]
                p.setBrush(QBrush(QColor(r, g, b)))
                p.setPen(QPen(QColor(255, 255, 255, 210), 1))
                p.drawEllipse(QPointF(*ctr), 3.5, 3.5)
                p.setPen(txt)
                p.drawText(QPointF(ctr[0] + 7, ctr[1] - 6), self._tile_label(tiles, i, anchor))

            # header
            p.setPen(faint)
            p.drawText(8, 16, header)
            p.end()


    # A running worker is held here until it finishes, so neither dropping the
    # dialog's reference nor closing the dialog mid-run destroys a live QThread.
    _LIVE_THREADS: set = set()

    def _keep_until_finished(thread: QThread) -> None:
        _LIVE_THREADS.add(thread)
        thread.finished.connect(lambda t=thread: _LIVE_THREADS.discard(t))

    class _TileFootprint:
        """What TileLayoutView draws, without the pixels: the dialog keeps the
        last layout on screen, and keeping whole tiles for that would hold every
        panel in memory until the next run."""
        __slots__ = ("idx", "name", "w", "h", "tx", "ty", "theta")

        def __init__(self, t: Tile):
            self.idx, self.name, self.w, self.h = t.idx, t.name, t.w, t.h
            self.tx, self.ty, self.theta = t.tx, t.ty, t.theta

    class _LayoutSummary:
        """picture: a small copy of the finished mosaic (QImage) and extent, the
        canvas px it covers; outlines: tile idx -> real outline polygons in canvas
        px; touching: the pairs whose outlines overlap (the others are limb links).
        None / empty when there is no picture: the panel then draws the poses."""
        __slots__ = ("tiles", "pairs", "anchor", "picture", "extent", "outlines", "touching")

        def __init__(self, result: MosaicResult):
            self.tiles = [_TileFootprint(t) for t in result.tiles]
            self.pairs = list(result.pairs or [])
            self.anchor = result.anchor
            self.picture, self.extent, self.touching = None, None, None
            self.outlines = dict(getattr(result, "footprints", None) or {})
            pv = getattr(result, "preview", None)
            if pv is not None and self.outlines:
                try:
                    u8, ext = pv
                    h, w = u8.shape[:2]
                    self.picture = QImage(u8.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
                    self.extent = (int(ext[0]), int(ext[1]))
                except Exception as e:
                    print(f"[SurfaceMosaic] layout picture skipped: {e}")
                    self.picture, self.extent = None, None
            if self.picture is not None:
                try:
                    self.touching = _touching_pairs(self.outlines, self.pairs, self.extent)
                except Exception as e:     # then every link is drawn as an overlap
                    print(f"[SurfaceMosaic] layout overlap test skipped: {e}")

    class SurfaceMosaicWorker(QThread):
        progress = pyqtSignal(int, int, str)
        finished_ok = pyqtSignal(object)   # MosaicResult
        failed = pyqtSignal(str)
        live = pyqtSignal(object)          # one composited tile, watched (_LivePreview)

        LIVE_DWELL_S = 0.45                # each tile stays this long before the next goes in

        def __init__(self, sources: List[Any], cfg: SurfaceMosaicConfig, crop_pct: float = 0.0,
                     watch: bool = False):
            """`sources` in list order: a Tile (from an open view, already built
            and cropped on the GUI thread) or a file path, loaded and cropped here.
            watch: emit `live` as each tile is composited, and slow down so each
            can be seen going in."""
            # QThread workers use parent=None (SASpro convention)
            super().__init__(None)
            self._sources = list(sources)
            self._cfg = cfg
            self._crop_pct = float(crop_pct)
            self._watch = bool(watch)

        def _live_step(self, payload):
            self.live.emit(payload)
            self.msleep(int(self.LIVE_DWELL_S * 1000))

        def _load_tiles(self):
            paths = [s for s in self._sources if isinstance(s, str)]
            tiles, unreadable, done = [], [], 0
            for s in self._sources:
                if isinstance(s, str):
                    self.progress.emit(done, len(paths), _tr("Loading files"))
                    t = tile_from_file(len(tiles), s, self._crop_pct)
                    done += 1
                    if t is None:
                        unreadable.append(os.path.basename(s))
                        continue
                else:
                    t = s
                t.idx = len(tiles)
                tiles.append(t)
            self._sources = []                 # the tiles own the pixels from here
            return tiles, unreadable

        def run(self):
            try:
                tiles, unreadable = self._load_tiles()
                if len(tiles) < 2:
                    msg = _tr("Need at least two readable tiles to build a mosaic.")
                    if unreadable:
                        msg += "\n\n" + _tr("These files could not be read:") + "\n" + "\n".join(
                            f"  • {n}" for n in unreadable)
                    raise RuntimeError(msg)
                res = run_surface_mosaic(
                    tiles, self._cfg,
                    progress_cb=lambda a, b, s: self.progress.emit(int(a), int(b), str(s)),
                    live_cb=self._live_step if self._watch else None,
                )
                res.unreadable = unreadable
                try:                                   # the Tile layout panel's picture
                    res.preview = mosaic_preview(res.image, res.coverage)
                except Exception as e:
                    print(f"[SurfaceMosaic] layout picture skipped: {e}")
                self.finished_ok.emit(res)
            except Exception as e:  # surface the error to the GUI thread
                # the dialog offers the matching options for this one
                self.fail_kind = "no_overlap" if isinstance(e, NoOverlapError) else None
                self.fail_rotated = list(getattr(e, "rotated", []) or [])
                self.fail_notes = list(getattr(e, "notes", []) or [])
                self.failed.emit(str(e))


    class SurfaceMosaicDialog(QWidget):
        """
        Minimal first-draft UI: pick open views as tiles, choose a couple of
        options, run off-thread, push the result to a new view.
        Caller should set Qt.WidgetAttribute.WA_DeleteOnClose at the call site.
        """
        def __init__(self, doc_manager=None, parent=None):
            super().__init__(parent)
            self.setWindowTitle(self.tr("Surface Mosaic (Lunar / Solar / Planetary)"))
            self.doc_manager = doc_manager
            self._worker: Optional[SurfaceMosaicWorker] = None
            self._views: List[Tuple[str, Any]] = []
            self._settings = QSettings()
            self.setAcceptDrops(True)          # panel files / folders dropped anywhere on the tool

            # advanced params (edited via the Advanced dialog), seeded from defaults
            _d = SurfaceMosaicConfig()
            self._adv = {
                "enhance_matching": _d.enhance_matching,
                "match_msd_layers": _d.match_msd_layers,
                "match_msd_gains": tuple(_d.match_msd_gains),
                "orb_features": _d.orb_features,
                "feature_max_dim": _d.feature_max_dim,
                "lowe_ratio": _d.lowe_ratio,
                "min_inliers": _d.min_inliers,
                "ransac_thresh": _d.ransac_thresh,
                "min_overlap_px": _d.min_overlap_px,
                "min_overlap_ncc": _d.min_overlap_ncc,
                "sift_fallback": _d.sift_fallback,
                "phasecorr_fallback": _d.phasecorr_fallback,
                "limb_fallback": _d.limb_fallback,
                "local_warp_min_shift": _d.local_warp_min_shift,
                "multiband_bands": _d.multiband_bands,
                "radial_model": _d.radial_model,
                "gradient_fit": _d.gradient_fit,
                "ap_size": _d.ap_size,
                "quality_weighted_seam": _d.quality_weighted_seam,
            }

            outer = QVBoxLayout(self)
            cols = QHBoxLayout()

            # ---- left column: view selection + options + run ----
            left = QVBoxLayout()
            lbl_tiles = QLabel(self.tr("Tiles to mosaic (finished per-panel stacks): tick open views, "
                                       "or add or drop files:"))
            lbl_tiles.setWordWrap(True)
            left.addWidget(lbl_tiles)

            self.view_list = QListWidget()
            self.view_list.setSelectionMode(QListWidget.SelectionMode.NoSelection)
            self.view_list.setToolTip(self.tr(
                "Tick the box beside each panel to include. The first ticked row is the "
                "anchor the others are placed against. Drop files or a folder anywhere on "
                "this window to add them."))
            # a view dragged by its ⧉ tab onto the list ticks that view's row
            from setiastro.saspro.view_drop import install_view_drop
            install_view_drop(self.view_list, self._add_dropped_view)
            left.addWidget(self.view_list, 1)

            btn_row = QHBoxLayout()
            self.btn_refresh = QPushButton(self.tr("Refresh views"))
            self.btn_refresh.setToolTip(self.tr(
                "Rescan the open image windows, for example after opening or closing panels. "
                "Ticks and added files are kept."))
            self.btn_refresh.clicked.connect(self.refresh_views)
            btn_row.addWidget(self.btn_refresh)
            self.btn_selectall = QPushButton(self.tr("Select all"))
            self.btn_selectall.clicked.connect(self._toggle_select_all)
            btn_row.addWidget(self.btn_selectall)
            btn_row.addStretch(1)
            self.btn_add_files = QPushButton(self.tr("Add Files…"))
            self.btn_add_files.setToolTip(self.tr(
                "Add panel files without opening them in SASpro. They are read when you "
                "build the mosaic. You can also drop files or a folder onto this window."))
            self.btn_add_files.clicked.connect(self._pick_files)
            btn_row.addWidget(self.btn_add_files)
            self.btn_clear_files = QPushButton(self.tr("Clear Files"))
            self.btn_clear_files.setToolTip(self.tr("Remove every added file from the list "
                                                    "(open views stay)"))
            self.btn_clear_files.clicked.connect(self._clear_files)
            btn_row.addWidget(self.btn_clear_files)
            left.addLayout(btn_row)

            self.view_list.itemChanged.connect(self._update_selectall_label)

            crop_row = QHBoxLayout()
            lbl_crop = QLabel(self.tr("Trim tile edges:"))
            crop_row.addWidget(lbl_crop)
            self.spin_crop = QDoubleSpinBox()
            self.spin_crop.setRange(0.0, MAX_CROP_PCT)
            self.spin_crop.setDecimals(1)
            self.spin_crop.setSingleStep(0.5)
            self.spin_crop.setSuffix(" %")
            self.spin_crop.setSpecialValueText(self.tr("Off"))
            self.spin_crop.setValue(0.0)
            self.spin_crop.setToolTip(self.tr(
                "Cut this percentage off every edge of every tile (open views and files) "
                "before matching, to remove stacking edge artefacts. 5 % takes 5 % of the "
                "width from the left and from the right, and 5 % of the height from the top "
                "and from the bottom. The open images themselves are not changed."))
            lbl_crop.setToolTip(self.spin_crop.toolTip())
            crop_row.addWidget(self.spin_crop)
            crop_row.addStretch(1)
            left.addLayout(crop_row)

            opt_row = QHBoxLayout()
            self.chk_rotation = QCheckBox(self.tr("Solve rotation"))
            self.chk_rotation.setChecked(False)
            self.chk_photo = QCheckBox(self.tr("Equalise brightness"))
            self.chk_photo.setChecked(True)
            self.chk_localwarp = QCheckBox(self.tr("Local seam warp"))
            self.chk_localwarp.setChecked(True)
            self.chk_rotation.setToolTip(self.tr(
                "Also solve each panel's rotation, not only its position. Turn on for panels "
                "from different nights or camera angles. While on, the disk-edge placement and "
                "the disk brightness and gradient fits are not used."))
            self.chk_photo.setToolTip(self.tr(
                "Match the panels' brightness by scaling each one (multiply only, so black sky "
                "stays black). On a solar or lunar disk it follows the limb darkening when Solve "
                "rotation is off. Leave on."))
            self.chk_localwarp.setToolTip(self.tr(
                "Fix small leftover misalignment along each seam with a gentle warp, limited "
                "to a band around the seam; panel interiors are not warped. Leave on."))
            opt_row.addWidget(self.chk_rotation)
            opt_row.addWidget(self.chk_photo)
            opt_row.addWidget(self.chk_localwarp)
            opt_row.addStretch(1)
            lbl_blend = QLabel(self.tr("Blend Type:"))
            opt_row.addWidget(lbl_blend)
            self.cmb_blend = QComboBox()
            # display label -> internal cfg.blend key
            self.cmb_blend.addItem(self.tr("Feather"), "feather")
            self.cmb_blend.addItem("MultiBandBlender", "multiband")
            self.cmb_blend.setToolTip(self.tr(
                "How overlaps are joined. Feather: a smooth cross-fade (fast). MultiBandBlender: "
                "fine detail switches at a sharp seam while broad brightness blends over a wide "
                "zone, which hides brightness steps better."))
            lbl_blend.setToolTip(self.cmb_blend.toolTip())
            opt_row.addWidget(self.cmb_blend)
            left.addLayout(opt_row)

            lunar_row = QHBoxLayout()
            self.chk_lunar = QCheckBox(self.tr("Lunar solve and fit (Lunar Solver)"))
            self.chk_lunar.setChecked(False)
            self.chk_lunar.setToolTip(self.tr(
                "Moon only. Works like plate solving in Mosaic Master: the Lunar Solver solves "
                "each tile against the Moon's own surface, the tiles are fitted together from "
                "their solutions, and the overlaps then fine-tune the seams. Tiles that are "
                "rotated, mirrored, at another scale, from another night, or that overlap no "
                "other tile still fit in the right place. A tile the Lunar Solver can't solve is "
                "fitted to a solved one by its overlap. Solving takes about 15 seconds per tile "
                "when the file has no capture time; with one, the Lunar Solver's observing site "
                "is used too. A lunar solution already saved with an image is reused."))
            self.chk_lunar.toggled.connect(self._on_lunar_toggled)
            lunar_row.addWidget(self.chk_lunar)
            lunar_row.addStretch(1)
            # unchecked here; the saved choice is applied after the factory snapshot
            self.chk_watch = QCheckBox(self.tr("Watch it build"))
            self.chk_watch.setChecked(False)
            self.chk_watch.setToolTip(self.tr(
                "Shows each tile going into the mosaic in the Tile layout panel as it is "
                "blended, so you can watch the mosaic come together. Adds about half a second "
                "per tile. Off: the panel shows the tile layout when the mosaic is finished."))
            lunar_row.addWidget(self.chk_watch)
            left.addLayout(lunar_row)

            self.progress = QProgressBar()
            self.progress.setRange(0, 100)
            left.addWidget(self.progress)

            self.status = QLabel("")
            left.addWidget(self.status)

            run_row = QHBoxLayout()
            self.btn_advanced = QPushButton(self.tr("Advanced…"))
            self.btn_advanced.setToolTip(self.tr(
                "Matching, seam and blending parameters. The defaults suit most mosaics; change "
                "them only if panels fail to match or seams show."))
            self.btn_advanced.clicked.connect(self._open_advanced)
            run_row.addWidget(self.btn_advanced)
            run_row.addStretch(1)
            self.btn_run = QPushButton(self.tr("Build Mosaic"))
            self.btn_run.setToolTip(self.tr(
                "Align, equalize and blend the ticked panels in the background. The mosaic "
                "opens as a new image window."))
            self.btn_run.clicked.connect(self._on_run)
            run_row.addWidget(self.btn_run)
            self.btn_reset = make_reset_button(self)
            self.btn_reset.clicked.connect(self._reset_to_factory)
            run_row.addWidget(self.btn_reset)
            left.addLayout(run_row)
            # Grip + help: their own row at the bottom of the controls column
            from setiastro.saspro.shortcuts import ShortcutGrip
            grip_row = QHBoxLayout()
            grip_row.setContentsMargins(0, 0, 0, 0)
            grip_row.addWidget(ShortcutGrip("surface_mosaic", self))
            grip_row.addStretch(1)
            grip_row.addWidget(make_help_button("surface_mosaic", self))
            left.addLayout(grip_row)

            # ---- right column: tile layout overview ----
            right = QVBoxLayout()
            right.addWidget(QLabel(self.tr("Tile layout:")))
            self.layout_view = TileLayoutView()
            self.layout_view.setMinimumWidth(320)
            self.layout_view.setToolTip(self.tr(
                "Where each panel landed in the last build. Lines join panels that matched "
                "(thicker = more confident); ★ marks the anchor panel."))
            right.addWidget(self.layout_view, 1)

            cols.addLayout(left, 3)
            cols.addLayout(right, 4)
            outer.addLayout(cols, 1)

            # SetiAstro footer (spans both columns)
            footer = QLabel("Franklin Marek — www.setiastro.com")
            footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
            footer.setStyleSheet("color: gray; font-size: 10px;")
            outer.addWidget(footer)

            self.resize(940, 620)
            self.refresh_views()
            self._factory = snapshot_controls(self)
            self._factory_adv = dict(self._adv)
            self.chk_watch.setChecked(
                self._settings.value("surface_mosaic/watch_build", False, type=bool))
            self.chk_watch.toggled.connect(
                lambda on: self._settings.setValue("surface_mosaic/watch_build", bool(on)))

        def _reset_to_factory(self):
            """Options and the Advanced parameters back to their defaults; the
            chosen views and added files are left alone."""
            w = self._worker
            if w is not None and w.isRunning():
                return
            restore_controls(self._factory)
            self._adv = dict(self._factory_adv)

        def _on_lunar_toggled(self, on: bool):
            # the Moon placement sets every tile's rotation itself
            self.chk_rotation.setEnabled(not on)

        def _lunar_site(self):
            """The Lunar Solver's observing site (lat, lon E, 0 m), or None when
            it's off or was never set; used only for tiles with a capture time."""
            s = self._settings
            try:
                lat = s.value("lunar_solver/lat", None)
                lon = s.value("lunar_solver/lon", None)
                if lat is None or lon is None:        # the Lunar Solver's first-use default
                    lat, lon = float(s.value("latitude", 0.0)), float(s.value("longitude", 0.0))
                    use = not (abs(lat) < 1e-9 and abs(lon) < 1e-9)
                else:
                    lat, lon = float(lat), float(lon)
                    use = s.value("lunar_solver/use_site", True, type=bool)
                return (lat, lon, 0.0) if use else None
            except Exception:
                return None

        # ---- tile list: open views first, then added files ----
        # each row carries ("view", subwindow) or ("file", path) in UserRole
        _ROLE = Qt.ItemDataRole.UserRole

        def _add_row(self, text: str, src: Tuple[str, Any], checked: bool, tip: str = ""):
            it = QListWidgetItem(text)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
            it.setData(self._ROLE, src)
            if tip:
                it.setToolTip(tip)
            self.view_list.addItem(it)

        def _rows(self):
            for r in range(self.view_list.count()):
                it = self.view_list.item(r)
                yield it, it.data(self._ROLE)

        def _file_rows(self) -> List[Tuple[str, bool]]:
            return [(src[1], it.checkState() == Qt.CheckState.Checked)
                    for it, src in self._rows() if src and src[0] == "file"]

        def _update_count_status(self):
            n_files = len(self._file_rows())
            if n_files:
                self.status.setText(self.tr("{0} open view(s), {1} file(s).").format(
                    len(self._views), n_files))
            else:
                self.status.setText(self.tr("{0} open view(s).").format(len(self._views)))

        def refresh_views(self):
            """Rescan the open views. Ticks survive for views still open, and the
            added files stay in the list with their ticks."""
            ticked = {id(src[1]) for it, src in self._rows()
                      if src and src[0] == "view" and it.checkState() == Qt.CheckState.Checked}
            files = self._file_rows()
            self._views = list_open_views()
            self.view_list.blockSignals(True)
            self.view_list.clear()
            for title, sub in self._views:
                self._add_row(title, ("view", sub), id(sub) in ticked)
            for path, on in files:
                self._add_row(os.path.basename(path), ("file", path), on, path)
            self.view_list.blockSignals(False)
            self._update_count_status()
            self._update_selectall_label()

        def _view_row_for(self, dv):
            """The list row of the subwindow a dropped view belongs to, or None."""
            from setiastro.saspro.headless_utils import unwrap_docproxy
            for it, src in self._rows():
                if not src or src[0] != "view":
                    continue
                try:
                    view = src[1].widget()
                except Exception:                  # the subwindow was closed
                    continue
                if dv.view is not None:
                    if view is dv.view:
                        return it
                elif unwrap_docproxy(getattr(view, "document", None)) is dv.base:
                    return it
            return None

        def _add_dropped_view(self, dv):
            """A view dragged by its ⧉ tab onto the tile list: its row is ticked,
            as a click on its box would (after Refresh views if it isn't listed)."""
            it = self._view_row_for(dv)
            if it is None:
                self.refresh_views()
                it = self._view_row_for(dv)
            if it is None:
                point_at(self.view_list, QCoreApplication.translate(
                    "ViewDrop", "{0} is not one of the choices here.").format(dv.display_name()))
                return
            it.setCheckState(Qt.CheckState.Checked)
            self.view_list.scrollToItem(it)

        # ---- files ----
        def _pick_files(self):
            start = self._settings.value("surface_mosaic/last_dir", "", type=str) or ""
            exts = " ".join("*" + e for e in TILE_FILE_EXTS)
            paths, _ = QFileDialog.getOpenFileNames(
                self, self.tr("Add Panel Files"), start,
                self.tr("Images ({0});;All Files (*)").format(exts))
            if paths:
                self._settings.setValue("surface_mosaic/last_dir", os.path.dirname(paths[0]))
                self._add_files(paths, any_file=True)

        def _add_files(self, paths, any_file: bool = False) -> int:
            """Add panel files (picked, or dropped as files or folders), ticked.
            A folder adds its own image files, not its subfolders'. Dropped files
            must have an image extension; picked ones may be anything (the picker
            has All Files). Nothing is read until Build Mosaic."""
            found = []
            for p in paths:
                p = os.path.normpath(str(p))
                if os.path.isdir(p):
                    try:
                        names = sorted(os.listdir(p), key=str.casefold)
                    except OSError:
                        continue
                    found += [os.path.join(p, f) for f in names
                              if f.lower().endswith(TILE_FILE_EXTS) and not is_appledouble(f)
                              and os.path.isfile(os.path.join(p, f))]
                elif os.path.isfile(p) and (any_file or p.lower().endswith(TILE_FILE_EXTS)):
                    found.append(p)
            have = {os.path.normcase(path) for path, _on in self._file_rows()}
            added = 0
            self.view_list.blockSignals(True)
            for p in found:
                k = os.path.normcase(p)
                if k in have:
                    continue
                have.add(k)
                self._add_row(os.path.basename(p), ("file", p), True, p)
                added += 1
            self.view_list.blockSignals(False)
            self._update_count_status()
            self._update_selectall_label()
            return added

        def _clear_files(self):
            if self._busy():
                return
            for r in reversed(range(self.view_list.count())):
                src = self.view_list.item(r).data(self._ROLE)
                if src and src[0] == "file":
                    self.view_list.takeItem(r)
            self._update_count_status()
            self._update_selectall_label()

        def _busy(self) -> bool:
            w = self._worker
            return w is not None and w.isRunning()

        @staticmethod
        def _dropped_paths(e) -> List[str]:
            md = e.mimeData()
            if md is None or not md.hasUrls():
                return []
            return [u.toLocalFile() for u in md.urls() if u.isLocalFile()]

        def dragEnterEvent(self, e):
            if self._dropped_paths(e):
                e.acceptProposedAction()
            else:
                e.ignore()

        def dragMoveEvent(self, e):
            if self._dropped_paths(e):
                e.acceptProposedAction()
            else:
                e.ignore()

        def dropEvent(self, e):
            paths = self._dropped_paths(e)
            if not paths:
                e.ignore()
                return
            e.acceptProposedAction()
            if self._add_files(paths) == 0:
                self.status.setText(self.tr("No new image files in what was dropped."))

        def _checked_count(self) -> int:
            return sum(1 for r in range(self.view_list.count())
                       if self.view_list.item(r).checkState() == Qt.CheckState.Checked)

        def _toggle_select_all(self):
            n = self.view_list.count()
            if n == 0:
                return
            new_state = (Qt.CheckState.Unchecked if self._checked_count() == n
                         else Qt.CheckState.Checked)
            self.view_list.blockSignals(True)
            for r in range(n):
                self.view_list.item(r).setCheckState(new_state)
            self.view_list.blockSignals(False)
            self._update_selectall_label()

        def _update_selectall_label(self, *_):
            n = self.view_list.count()
            all_checked = (n > 0 and self._checked_count() == n)
            self.btn_selectall.setText(self.tr("Select none") if all_checked else self.tr("Select all"))
            self.btn_selectall.setEnabled(n > 0)

        def _selected_sources(self) -> List[Tuple[str, str, Any]]:
            """Ticked rows in list order: (kind, title, subwindow-or-path)."""
            return [(src[0], it.text(), src[1]) for it, src in self._rows()
                    if src and it.checkState() == Qt.CheckState.Checked]

        def _cfg_from_ui(self) -> SurfaceMosaicConfig:
            cfg = SurfaceMosaicConfig()
            cfg.solve_rotation = self.chk_rotation.isChecked()
            cfg.photometric = self.chk_photo.isChecked()
            cfg.local_warp = self.chk_localwarp.isChecked()
            cfg.blend = self.cmb_blend.currentData() or "feather"
            for k, v in self._adv.items():        # advanced overrides
                setattr(cfg, k, v)
            if self.chk_lunar.isChecked():
                cfg.lunar_solve = True
                cfg.solve_rotation = False
                cfg.lunar_site = self._lunar_site()
            return cfg

        # ---- advanced parameters ----
        def _open_advanced(self):
            dlg = QDialog(self)
            dlg.setWindowTitle(self.tr("Advanced — Surface Mosaic"))
            v = QVBoxLayout(dlg)

            # matching enhancement (the soft-data fix)
            _MAXL = 8
            gb_match = QGroupBox(self.tr("Matching enhancement (soft / unsharpened stacks)"))
            fm = QFormLayout(gb_match)
            chk_enh = QCheckBox(self.tr("Enable structure boost for matching"))
            chk_enh.setChecked(bool(self._adv["enhance_matching"]))
            chk_enh.setToolTip(self.tr(
                "Match on a copy of each panel with its mid-size detail boosted, so soft stacks "
                "still register. The mosaic itself is always built from the original pixels."))
            fm.addRow(chk_enh)
            sp_layers = QSpinBox(); sp_layers.setRange(2, _MAXL)
            sp_layers.setValue(int(self._adv["match_msd_layers"]))
            sp_layers.setToolTip(self.tr(
                "Number of detail layers in the boost (default 4). Each layer holds detail "
                "twice the size of the one before: 1, 2, 4, 8 pixels and so on."))
            fm.addRow(self.tr("Decomposition layers:"), sp_layers)

            gains0 = list(self._adv["match_msd_gains"])
            gain_spins = []
            gain_tip = self.tr(
                "Boost for this detail layer when matching (1 = unchanged). If soft panels "
                "won't register, raise layer 2 or 3 first. Defaults: 1, 6, 6, 1.")
            for i in range(_MAXL):
                sp = QDoubleSpinBox(); sp.setRange(0.0, 30.0); sp.setSingleStep(0.5)
                sp.setValue(float(gains0[i]) if i < len(gains0) else 1.0)
                sp.setToolTip(gain_tip)
                fm.addRow(self.tr("Layer {0} gain ({1}px):").format(i + 1, 2 ** i), sp)
                gain_spins.append(sp)

            def _update_layer_rows():
                n = sp_layers.value()
                for i, sp in enumerate(gain_spins):
                    vis = (i < n)
                    sp.setVisible(vis)
                    lab = fm.labelForField(sp)
                    if lab is not None:
                        lab.setVisible(vis)

            sp_layers.valueChanged.connect(lambda _=0: _update_layer_rows())
            _update_layer_rows()
            v.addWidget(gb_match)

            # matching robustness
            gb_reg = QGroupBox(self.tr("Registration"))
            fr = QFormLayout(gb_reg)
            sp_orb = QSpinBox(); sp_orb.setRange(500, 20000); sp_orb.setSingleStep(500)
            sp_orb.setValue(int(self._adv["orb_features"]))
            sp_orb.setToolTip(self.tr(
                "Most ORB feature points found per panel (default 4000). More can help on "
                "busy surfaces but is slower."))
            fr.addRow(self.tr("ORB features:"), sp_orb)
            sp_fmax = QSpinBox(); sp_fmax.setRange(400, 8000); sp_fmax.setSingleStep(100)
            sp_fmax.setValue(int(self._adv["feature_max_dim"]))
            sp_fmax.setToolTip(self.tr(
                "Features are found on a copy scaled so its long side is at most this many "
                "pixels (default 1600). Larger sees finer detail but is slower."))
            fr.addRow(self.tr("Feature detect max dim (px):"), sp_fmax)
            sp_lowe = QDoubleSpinBox(); sp_lowe.setRange(0.5, 0.95); sp_lowe.setSingleStep(0.05)
            sp_lowe.setValue(float(self._adv["lowe_ratio"]))
            sp_lowe.setToolTip(self.tr(
                "A feature match is kept only if it is clearly better than the next best "
                "(default 0.75). Raise it to accept more matches on sparse texture."))
            fr.addRow(self.tr("Lowe ratio (higher = looser):"), sp_lowe)
            sp_inl = QSpinBox(); sp_inl.setRange(4, 200)
            sp_inl.setValue(int(self._adv["min_inliers"]))
            sp_inl.setToolTip(self.tr(
                "Fewest agreeing feature matches needed to accept two panels as overlapping "
                "(default 12). Lower accepts weaker overlaps but risks false ones."))
            fr.addRow(self.tr("Min inliers:"), sp_inl)
            sp_ran = QDoubleSpinBox(); sp_ran.setRange(0.5, 10.0); sp_ran.setSingleStep(0.5)
            sp_ran.setValue(float(self._adv["ransac_thresh"]))
            sp_ran.setToolTip(self.tr(
                "How far, in pixels on the scaled copy, a feature match may miss and still "
                "count as agreeing (default 3). Higher is more forgiving."))
            fr.addRow(self.tr("RANSAC threshold (px):"), sp_ran)
            sp_ovl = QSpinBox(); sp_ovl.setRange(8, 512); sp_ovl.setSingleStep(8)
            sp_ovl.setValue(int(self._adv["min_overlap_px"]))
            sp_ovl.setToolTip(self.tr(
                "Smallest overlap side, in pixels, for which the fine position refinement is "
                "trusted (default 48)."))
            fr.addRow(self.tr("Min overlap for refine (px):"), sp_ovl)
            sp_ncc = QDoubleSpinBox(); sp_ncc.setRange(0.0, 0.9); sp_ncc.setSingleStep(0.05)
            sp_ncc.setValue(float(self._adv["min_overlap_ncc"]))
            sp_ncc.setToolTip(self.tr(
                "Every proposed placement must show at least this correlation (0–0.9) in the "
                "overlap (default 0.15). Raise it if panels land in the wrong place; lower it "
                "if real overlaps are rejected."))
            fr.addRow(self.tr("Min overlap NCC (reject ghosts):"), sp_ncc)
            chk_sift = QCheckBox(self.tr("SIFT feature fallback (soft texture)"))
            chk_sift.setChecked(bool(self._adv["sift_fallback"]))
            chk_sift.setToolTip(self.tr(
                "If ORB finds no match for a pair, retry with SIFT, which copes better with soft "
                "lunar mottling and granulation. Slower."))
            fr.addRow(chk_sift)
            chk_pc = QCheckBox(self.tr("Correlation-search fallback (no features)"))
            chk_pc.setChecked(bool(self._adv["phasecorr_fallback"]))
            chk_pc.setToolTip(self.tr(
                "If neither feature method works, search for the overlap by sliding patches of "
                "one panel over the other."))
            fr.addRow(chk_pc)
            chk_limb = QCheckBox(self.tr("Limb fallback (align disk edge; rotation off only)"))
            chk_limb.setChecked(bool(self._adv["limb_fallback"]))
            chk_limb.setToolTip(self.tr(
                "Place solar or lunar panels that show the disk edge by fitting one shared disk, "
                "even when they don't overlap each other. Only with Solve rotation off."))
            fr.addRow(chk_limb)
            v.addWidget(gb_reg)

            # seam / local warp
            gb_seam = QGroupBox(self.tr("Seam / local warp"))
            fs = QFormLayout(gb_seam)
            sp_lwms = QDoubleSpinBox(); sp_lwms.setRange(0.0, 5.0); sp_lwms.setSingleStep(0.1)
            sp_lwms.setValue(float(self._adv["local_warp_min_shift"]))
            sp_lwms.setToolTip(self.tr(
                "Skip the seam warp for a panel when the typical measured shift is below this, "
                "in pixels (default 0.5): smaller shifts are noise, not misalignment."))
            fs.addRow(self.tr("Local-warp min shift (px):"), sp_lwms)
            v.addWidget(gb_seam)

            # brightness / blending
            gb_bl = QGroupBox(self.tr("Brightness / Blending"))
            fb = QFormLayout(gb_bl)
            sp_bands = QSpinBox(); sp_bands.setRange(1, 10)
            sp_bands.setValue(int(self._adv["multiband_bands"]))
            sp_bands.setToolTip(self.tr(
                "Number of pyramid levels used by MultiBandBlender (default 5). Only used when "
                "Blend Type is MultiBandBlender."))
            fb.addRow(self.tr("Multiband bands:"), sp_bands)
            chk_radial = QCheckBox(self.tr("Radial disk brightness model (auto when limb found)"))
            chk_radial.setChecked(bool(self._adv["radial_model"]))
            chk_radial.setToolTip(self.tr(
                "When a solar or lunar disk edge is found, match brightness to one shared limb-"
                "darkening profile, so panels that don't overlap still agree. Only with Solve "
                "rotation off."))
            fb.addRow(chk_radial)
            chk_grad = QCheckBox(self.tr("Per-tile gradient surface fit (match panel gradients)"))
            chk_grad.setChecked(bool(self._adv["gradient_fit"]))
            chk_grad.setToolTip(self.tr(
                "Fit a smooth brightness surface to each panel so gradients (vignetting, an "
                "etalon sweet spot) match across seams. Only with Equalise brightness on and "
                "Solve rotation off."))
            fb.addRow(chk_grad)
            v.addWidget(gb_bl)

            # danger zone
            gb_danger = QGroupBox(self.tr("Don't touch unless you know what you're doing"))
            fd = QFormLayout(gb_danger)
            sp_ap = QSpinBox(); sp_ap.setRange(16, 256); sp_ap.setSingleStep(8)
            sp_ap.setValue(int(self._adv["ap_size"]))
            sp_ap.setToolTip(self.tr(
                "Box size, in pixels, for measuring the seam warp (default 64). Larger is "
                "steadier; smaller follows local distortion but is noisier."))
            fd.addRow(self.tr("Seam-warp patch size (px):"), sp_ap)
            chk_qseam = QCheckBox(self.tr("Quality-weighted seam (sharper tile wins)"))
            chk_qseam.setChecked(bool(self._adv["quality_weighted_seam"]))
            chk_qseam.setToolTip(self.tr(
                "In overlaps, give the sharper panel more weight. On (the default) is almost "
                "always right."))
            fd.addRow(chk_qseam)
            v.addWidget(gb_danger)

            # a form row's label shows its control's tooltip too
            for lay, w in ([(fm, sp_layers)] + [(fm, sp) for sp in gain_spins]
                           + [(fr, sp_orb), (fr, sp_fmax), (fr, sp_lowe), (fr, sp_inl),
                              (fr, sp_ran), (fr, sp_ovl), (fr, sp_ncc), (fs, sp_lwms),
                              (fb, sp_bands), (fd, sp_ap)]):
                lab = lay.labelForField(w)
                if lab is not None:
                    lab.setToolTip(w.toolTip())

            bb = QDialogButtonBox(
                QDialogButtonBox.StandardButton.Ok
                | QDialogButtonBox.StandardButton.RestoreDefaults
                | QDialogButtonBox.StandardButton.Cancel)
            v.addWidget(bb)

            def _restore():
                d = SurfaceMosaicConfig()
                chk_enh.setChecked(d.enhance_matching)
                sp_layers.setValue(d.match_msd_layers)
                dg = list(d.match_msd_gains)
                for i, sp in enumerate(gain_spins):
                    sp.setValue(float(dg[i]) if i < len(dg) else 1.0)
                _update_layer_rows()
                sp_orb.setValue(d.orb_features)
                sp_fmax.setValue(d.feature_max_dim)
                sp_lowe.setValue(d.lowe_ratio)
                sp_inl.setValue(d.min_inliers)
                sp_ran.setValue(d.ransac_thresh)
                sp_ovl.setValue(d.min_overlap_px)
                sp_ncc.setValue(d.min_overlap_ncc)
                chk_sift.setChecked(d.sift_fallback)
                chk_pc.setChecked(d.phasecorr_fallback)
                chk_limb.setChecked(d.limb_fallback)
                sp_lwms.setValue(d.local_warp_min_shift)
                sp_bands.setValue(d.multiband_bands)
                chk_radial.setChecked(d.radial_model)
                chk_grad.setChecked(d.gradient_fit)
                sp_ap.setValue(d.ap_size)
                chk_qseam.setChecked(d.quality_weighted_seam)

            bb.accepted.connect(dlg.accept)
            bb.rejected.connect(dlg.reject)
            bb.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(_restore)

            if dlg.exec():
                n = sp_layers.value()
                self._adv.update({
                    "enhance_matching": chk_enh.isChecked(),
                    "match_msd_layers": n,
                    "match_msd_gains": tuple(float(gain_spins[i].value()) for i in range(n)),
                    "orb_features": sp_orb.value(),
                    "feature_max_dim": sp_fmax.value(),
                    "lowe_ratio": sp_lowe.value(),
                    "min_inliers": sp_inl.value(),
                    "ransac_thresh": sp_ran.value(),
                    "min_overlap_px": sp_ovl.value(),
                    "min_overlap_ncc": sp_ncc.value(),
                    "sift_fallback": chk_sift.isChecked(),
                    "phasecorr_fallback": chk_pc.isChecked(),
                    "limb_fallback": chk_limb.isChecked(),
                    "local_warp_min_shift": sp_lwms.value(),
                    "multiband_bands": sp_bands.value(),
                    "radial_model": chk_radial.isChecked(),
                    "gradient_fit": chk_grad.isChecked(),
                    "ap_size": sp_ap.value(),
                    "quality_weighted_seam": chk_qseam.isChecked(),
                })

        # ---- run ----
        def _on_run(self):
            if self._busy():
                return
            sel = self._selected_sources()
            if len(sel) < 2:
                if self.view_list.count() < 2:
                    point_at(self.btn_add_files, self.tr(
                        "A mosaic needs at least two panels. Click Add Files… to pick them from "
                        "disk, drop the files or their folder on this window, or open them in "
                        "SASpro and click Refresh views."))
                else:
                    point_at(self.view_list, self.tr(
                        "Tick the box beside at least two panels in this list."))
                return
            crop = float(self.spin_crop.value())
            # views are copied here on the GUI thread (the document may change once
            # the dialog is free again); files are read by the worker
            sources = []
            for kind, title, obj in sel:
                if kind == "file":
                    sources.append(obj)
                else:
                    t = tile_from_subwindow(len(sources), title, obj, crop)
                    if t is not None:
                        sources.append(t)
            if len(sources) < 2:
                point_at(self.btn_refresh, self.tr(
                    "Fewer than two ticked panels still have an image (a window may have been "
                    "closed). Click Refresh views, then tick at least two panels."))
                return

            self.btn_run.setEnabled(False)
            self.btn_clear_files.setEnabled(False)
            self.status.setText(self.tr("Working…"))
            self.layout_view.clear()
            w = SurfaceMosaicWorker(sources, self._cfg_from_ui(), crop,
                                    watch=self.chk_watch.isChecked())
            w.progress.connect(self._on_progress)
            w.finished_ok.connect(self._on_done)
            w.failed.connect(self._on_fail)
            w.live.connect(self.layout_view.set_live)
            _keep_until_finished(w)
            self._worker = w
            w.start()

        def _on_progress(self, a: int, b: int, label: str):
            pct = int(100 * a / max(1, b))
            self.progress.setValue(min(100, pct))
            self.status.setText(f"{label}… ({a}/{b})")

        def _on_done(self, result):
            self.btn_run.setEnabled(True)
            self.btn_clear_files.setEnabled(True)
            # the layout panel keeps footprints only, so the tiles' pixels go with `result`
            self.layout_view.set_result(_LayoutSummary(result))
            unplaced = list(getattr(result, "unplaced", []) or [])
            unreadable = list(getattr(result, "unreadable", []) or [])
            lunar = bool(getattr(result, "lunar_mode", False))
            notes = list(getattr(result, "notes", []) or [])
            try:
                push_mosaic_to_view(result.image, title="Surface Mosaic",
                                    doc_manager=self.doc_manager,
                                    lunar_solution=getattr(result, "lunar_solution", None))
                if unplaced or unreadable:
                    self.status.setText(self.tr("Mosaic opened — {0} tile(s) left out.").format(
                        len(unplaced) + len(unreadable)))
                elif lunar:
                    how = list((getattr(result, "lunar_how", {}) or {}).values())
                    n_overlap = how.count("overlap")
                    if n_overlap:
                        self.status.setText(self.tr(
                            "Mosaic opened. Lunar-solved: {0}; fitted by their overlap: "
                            "{1}.").format(len(how) - n_overlap, n_overlap))
                    else:
                        self.status.setText(self.tr(
                            "Mosaic opened: all {0} tiles lunar-solved and fitted.").format(len(how)))
                if unreadable:
                    names = "\n".join(f"  • {n}" for n in unreadable)
                    QMessageBox.warning(
                        self, self.tr("Some files could not be read"),
                        self.tr("These files could not be loaded and were left out of the "
                                "mosaic:\n\n{0}").format(names))
                if not (unplaced or unreadable or lunar):
                    self.status.setText(self.tr("Mosaic opened in a new view."))
            except Exception as e:
                QMessageBox.critical(self, self.tr("Open failed"), str(e))
                self.status.setText(self.tr("Mosaic built, but couldn't open a view."))
                return
            if lunar and unplaced:
                # each note is "tile: why" — the solver's reason, or no overlap to tie it in
                QMessageBox.warning(
                    self, self.tr("Some tiles could not be fitted"),
                    self.tr("These tiles could not be fitted by the lunar solve, and no overlap "
                            "tied them to a fitted tile, so they were left out of the mosaic:"
                            "\n\n{0}").format("\n".join(f"  • {n}" for n in notes)))
                return
            if notes and not lunar:             # the Moon placement was asked for but fell back
                QMessageBox.information(self, self.tr("Built from the overlaps"), "\n\n".join(notes))
            if unplaced:
                turned = [n for n in (getattr(result, "rotated", []) or []) if n in unplaced]
                others = [n for n in unplaced if n not in turned]
                parts = []
                if others:
                    parts.append(self.tr(
                        "These tiles didn't share a reliable overlap with the rest and were "
                        "left out of the mosaic:\n\n{0}"
                        "\n\nThis usually means too little overlap or too little structure "
                        "(poor seeing). More overlap or sharper panels match best.").format(
                            "\n".join(f"  • {n}" for n in others)))
                if turned:
                    parts.append(self._turned_text(turned))
                self._offer_matching_retry(
                    self.tr("Some tiles could not be matched") if others
                    else self.tr("Some tiles are turned"),
                    "\n\n".join(parts), old=self._worker, partial=True, turned=bool(turned))

        def _on_fail(self, msg: str):
            self.btn_run.setEnabled(True)
            self.btn_clear_files.setEnabled(True)
            self.status.setText(self.tr("Failed."))
            self.layout_view.end_live()
            old, self._worker = self._worker, None
            if getattr(old, "fail_kind", None) == "no_overlap":
                turned = list(getattr(old, "fail_rotated", []) or [])
                if turned:
                    text = (self.tr("Fewer than two tiles could be placed together, so no mosaic "
                                    "was produced.") + "\n\n" + self._turned_text(turned))
                else:
                    text = self.tr("No reliable overlap was found between the selected tiles, so no "
                                   "mosaic was produced. This usually means too little overlap or too "
                                   "little structure (poor seeing). More overlap or sharper panels "
                                   "match best.")
                # why a requested Moon placement fell back to the overlaps
                notes = list(getattr(old, "fail_notes", []) or [])
                if notes:
                    text = "\n\n".join(notes + [text])
                self._offer_matching_retry(self.tr("Mosaic failed"), text, old=old,
                                           partial=False, turned=bool(turned))
                return
            QMessageBox.critical(self, self.tr("Mosaic failed"), msg)

        def _turned_text(self, names: List[str]) -> str:
            return self.tr(
                "These tiles are turned against the anchor (the first ticked tile). With Solve "
                "rotation off they could only be pasted unturned, which would be wrong, so they "
                "were left out:\n\n{0}").format("\n".join(f"  • {n}" for n in names))

        def _offer_matching_retry(self, title: str, text: str, *, old=None,
                                  partial: bool = False, turned: bool = False):
            """Tiles found no reliable overlap, or (`turned`) were left out for being
            turned while Solve rotation is off. Offer the options SASpro can change
            itself; each one builds the mosaic again."""
            off = [k for k in ("enhance_matching", "sift_fallback", "phasecorr_fallback",
                               "limb_fallback") if not self._adv.get(k)]
            actions = []
            if turned:
                detail = (self.tr("Turns on Solve rotation, which places turned tiles, then builds "
                                  "the mosaic again in a new view.") if partial
                          else self.tr("Turns on Solve rotation, which places turned tiles, then "
                                       "builds the mosaic again."))
                if self.chk_lunar.isChecked():
                    detail += " " + self.tr("Lunar solve and fit is turned off: it could not "
                                            "fit these tiles.")
                actions.append(Action(
                    "rotation", self.tr("Turn On Solve Rotation and Rebuild"), "recommended", detail))
            if off:
                actions.append(Action(
                    "fallbacks", self.tr("Turn On the Fallbacks and Rebuild"),
                    "neutral" if turned else "recommended",
                    self.tr("Turns on the matching boost and every matching fallback in "
                            "Advanced, then builds the mosaic again in a new view.") if partial
                    else self.tr("Turns on the matching boost and every matching fallback in "
                                 "Advanced, then builds the mosaic again.")))
            actions.append(Action(
                "advanced", self.tr("Adjust Matching and Rebuild…"), "advanced",
                self.tr("Opens Advanced; press OK there with your changes to build the mosaic "
                        "again in a new view.") if partial
                else self.tr("Opens Advanced; press OK there with your changes to build the "
                             "mosaic again.")))
            choice = ask_action(self, title, text, actions,
                                cancel_label=self.tr("Keep This Mosaic") if partial else None)
            if choice == "rotation":
                if self.chk_lunar.isChecked():
                    self.chk_lunar.setChecked(False)     # re-enables Solve rotation
                self.chk_rotation.setChecked(True)
            elif choice == "fallbacks":
                for k in off:
                    self._adv[k] = True
            elif choice == "advanced":
                before = dict(self._adv)
                self._open_advanced()
                if self._adv == before:
                    return
            else:
                return
            # the finished worker is about to be replaced: let its run() return first
            if old is not None and old.isRunning():
                old.wait(5000)
            self._on_run()