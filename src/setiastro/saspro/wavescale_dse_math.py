# saspro/wavescale_dse_math.py
"""Qt-free math of WaveScale Dark Enhancer (moved out of wavescalede.py, unchanged)."""
from __future__ import annotations
import numpy as np

from setiastro.saspro.widgets.wavelet_utils import (
    atrous_decompose as _atrous_decompose,
    build_spaced_kernel as _build_spaced_kernel,
    conv_sep_reflect as _conv_sep_reflect,
    _smooth_and_detail_fast,
    rgb_to_lab as _rgb_to_lab,
    lab_to_rgb as _lab_to_rgb,
    gauss_blur as _gauss_blur,
    run_row_bands as _run_row_bands,
    B3_KERNEL as _B3,
)


def _atrous_step(current: np.ndarray, scale: int, base_k: np.ndarray):
    """One à-trous scale, same operations as atrous_decompose: (smooth, detail)."""
    k = _build_spaced_kernel(base_k, scale)
    tmp = _conv_sep_reflect(current, k, axis=1)
    fused = _smooth_and_detail_fast(tmp, current, k)
    if fused is not None:
        return fused
    smooth = _conv_sep_reflect(tmp, k, axis=0)
    return smooth, current - smooth

def _resize_mask_nn(mask2d: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    H, W = target_hw
    if mask2d.shape == (H, W):
        return mask2d.astype(np.float32, copy=False)
    yi = (np.linspace(0, mask2d.shape[0] - 1, H)).astype(np.int32)
    xi = (np.linspace(0, mask2d.shape[1] - 1, W)).astype(np.int32)
    return mask2d[yi][:, xi].astype(np.float32, copy=False)

# Darkness mask (scales 2–4, negative parts, mean → normalize → gamma → smooth → mild S-curve)
def _darkness_mask(L: np.ndarray, n_scales: int, base_k: np.ndarray, gamma: float) -> np.ndarray:
    return _darkness_mask_finish(_darkness_mask_base(L, n_scales, base_k), gamma)

def _darkness_mask_base(L: np.ndarray, n_scales: int, base_k: np.ndarray) -> np.ndarray:
    """The gamma-independent part of _darkness_mask (the dialog caches it)."""
    # Only planes[1:4] are read, and the à-trous planes below index 4 do not
    # depend on how many scales follow, so decomposing min(n, 4) scales gives
    # the same planes[1:4] (for n < 4 that slice includes the residual).
    # Planes outside that slice are dropped as soon as they are made: keeping
    # every scale of a mosaic was a large part of the peak.
    n = min(int(n_scales), 4)
    current = L.astype(np.float32, copy=True)
    planes = [None] * (n + 1)
    for s in range(n):
        current, detail = _atrous_step(current, s, base_k)
        if 1 <= s < 4:
            planes[s] = detail
    planes[n] = current
    # mid-scales: 1:4 (0-based → skip 0)
    sel = [p for p in planes[1:4] if p is not None]
    if len(sel) == 0:
        return np.zeros_like(L, dtype=np.float32)
    # Elementwise steps run on row bands in parallel (numpy releases the GIL);
    # every pixel sees the same float32 operations as a whole-image call.
    combined = np.empty(sel[0].shape, dtype=np.float32)

    def _neg_mean_rows(sl):
        neg = [np.clip(-p[sl], 0, None) for p in sel]
        combined[sl] = np.mean(neg, axis=0).astype(np.float32)
    _run_row_bands(_neg_mean_rows, combined.shape[0])
    denom = float(np.max(combined) + 1e-8)

    def _norm_rows(sl):
        combined[sl] = combined[sl] / denom
    _run_row_bands(_norm_rows, combined.shape[0])
    return combined

def _darkness_mask_finish(m: np.ndarray, gamma: float) -> np.ndarray:
    """gamma → smooth → mild S-curve; never modifies m."""
    H = m.shape[0]
    if gamma != 1.0:
        p = np.empty(m.shape, dtype=np.float32)

        def _pow_rows(sl):
            p[sl] = np.power(m[sl], float(gamma), dtype=np.float32)
        _run_row_bands(_pow_rows, H)
        m = p
    m = _gauss_blur(m, sigma=3.0).astype(np.float32, copy=False)
    # gentle brighten of mids
    out = np.empty(m.shape, dtype=np.float32)

    def _curve_rows(sl):
        g = m[sl]
        out[sl] = np.clip(1.5 * g - 0.5 * (g * g), 0.0, 1.0).astype(np.float32)
    _run_row_bands(_curve_rows, H)
    return out


def _enhance_and_rebuild(planes: list, residual: np.ndarray, mask: np.ndarray,
                         boost_factor: float, decay_rate: float, hi: float) -> np.ndarray:
    """One Dark Enhancer iteration after the decomposition: for i >= 1,
    planes[i] -= clip(-planes[i], 0)·mask·(boost-1)·decay^i, then
    clip(residual + Σ planes, 0, hi). Row bands in parallel, same float32 ops
    per pixel as the whole-image version."""
    out = np.empty(residual.shape, dtype=np.float32)

    def _rows(sl):
        m = mask[sl]
        acc = residual[sl].astype(np.float32, copy=True)
        for i in range(len(planes)):
            p = planes[i][sl]
            if i != 0:      # skip highest frequency
                decay = decay_rate ** i
                neg = np.clip(-p, 0, None)
                enhancement = neg * m * (boost_factor - 1.0) * decay
                p = p - enhancement
            acc += p
        out[sl] = np.clip(acc, 0.0, hi)
    _run_row_bands(_rows, residual.shape[0])
    return out


def _walk_twice(L: np.ndarray, n_scales: int, base_k: np.ndarray) -> bool:
    """True where _enhance_L is the one to use: the scales would take more than a quarter of the free RAM.
    It gives the same pixels without keeping them, but walks the scales twice (about a fifth slower).
    Only while the kernel radius fits in the image: past that, SciPy's fallback is not repeatable, so the
    planes must be computed once."""
    try:
        import psutil
        if 4 * (int(n_scales) + 1) * L.size * 4 <= psutil.virtual_memory().available:
            return False
    except Exception:
        return False
    H, W = L.shape[:2]
    for s in range(int(n_scales)):
        if (_build_spaced_kernel(base_k, s).shape[0] // 2) > min(H, W):
            return False
    return True


def _enhance_L(L: np.ndarray, mask: np.ndarray, n_scales: int, base_k: np.ndarray,
               boost_factor: float, decay_rate: float, hi: float) -> np.ndarray:
    """One Dark Enhancer iteration on the luminance, without keeping every scale.

    Same values as decompose then _enhance_and_rebuild: the residual is the last
    smoothed image, and each detail plane is added in scale order, with the same
    float32 operations. The first walk only keeps the residual; the second walk
    rebuilds one plane at a time.
    """
    n = int(n_scales)
    current = L.astype(np.float32, copy=True)
    for s in range(n):
        current, _detail = _atrous_step(current, s, base_k)
    residual = current
    acc = np.empty(residual.shape, dtype=np.float32)

    def _start(sl):
        acc[sl] = residual[sl]
    _run_row_bands(_start, residual.shape[0])

    current = L.astype(np.float32, copy=True)
    for s in range(n):
        current, detail = _atrous_step(current, s, base_k)
        decay = decay_rate ** s

        def _rows(sl, detail=detail, decay=decay, s=s):
            p = detail[sl]
            if s != 0:
                neg = np.clip(-p, 0, None)
                enhancement = neg * mask[sl] * (boost_factor - 1.0) * decay
                p = p - enhancement
            acc[sl] += p
        _run_row_bands(_rows, acc.shape[0])
        del detail
    current = None

    def _clip(sl):
        np.clip(acc[sl], 0.0, hi, out=acc[sl])
    _run_row_bands(_clip, acc.shape[0])
    return acc

# Main compute (mono or RGB)
def compute_wavescale_dse(image: np.ndarray,
                          n_scales: int = 6,
                          boost_factor: float = 5.0,
                          mask_gamma: float = 1.0,
                          iterations: int = 2,
                          base_kernel: np.ndarray = _B3,
                          decay_rate: float = 0.5,
                          external_mask: np.ndarray | None = None  # ← NEW
                          ) -> tuple[np.ndarray, np.ndarray]:
    """
    WaveScale Dark Enhancer.
    Returns (output_image, darkness_mask_used).
    If external_mask is provided (2-D [0..1]), it will be multiplied into the darkness mask.
    """
    arr = np.asarray(image, dtype=np.float32)

    # normalize external mask now
    ext = None
    if external_mask is not None:
        m = np.asarray(external_mask)
        if m.ndim == 3:  # collapse RGB(A)
            m = m.mean(axis=2)
        m = np.clip(m.astype(np.float32), 0.0, 1.0)
        ext = _resize_mask_nn(m, arr.shape[:2])

    if arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] == 1):
        L = arr.squeeze().astype(np.float32, copy=True)  # [0..1]
        mask = np.zeros_like(L, dtype=np.float32)  # define for return
        for it in range(int(iterations)):
            mask = _darkness_mask(L, n_scales, base_kernel, mask_gamma)
            if ext is not None:
                mask = np.clip(mask * ext, 0.0, 1.0)  # ← combine here

            if _walk_twice(L, n_scales, base_kernel):
                L = _enhance_L(L, mask, n_scales, base_kernel, boost_factor, decay_rate, 1.0)
            else:
                planes = _atrous_decompose(L, n_scales, base_kernel)
                residual = planes.pop()
                L = _enhance_and_rebuild(planes, residual, mask, boost_factor, decay_rate, 1.0)

        out = L.astype(np.float32, copy=False)
        return out, mask.astype(np.float32, copy=False)

    # RGB path
    rgb = np.clip(arr[:, :, :3], 0.0, 1.0).astype(np.float32, copy=False)
    lab = _rgb_to_lab(rgb)
    L = lab[..., 0].astype(np.float32, copy=True)
    mask = np.zeros(L.shape, dtype=np.float32)  # define for return
    for it in range(int(iterations)):
        mask = _darkness_mask(np.clip(L / 100.0, 0.0, 1.0), n_scales, base_kernel, mask_gamma)
        if ext is not None:
            mask = np.clip(mask * ext, 0.0, 1.0)  # ← combine here

        if _walk_twice(L, n_scales, base_kernel):
            L = _enhance_L(L, mask, n_scales, base_kernel, boost_factor, decay_rate, 100.0)
        else:
            planes = _atrous_decompose(L, n_scales, base_kernel)
            residual = planes.pop()
            L = _enhance_and_rebuild(planes, residual, mask, boost_factor, decay_rate, 100.0)

    lab[..., 0] = L
    out_rgb = _lab_to_rgb(lab)
    return out_rgb.astype(np.float32, copy=False), mask.astype(np.float32, copy=False)
