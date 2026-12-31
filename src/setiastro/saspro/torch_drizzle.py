"""Bounded, device-resident projective drizzle accumulation."""
from __future__ import annotations

import math

import numpy as np


def _leftover(torch, res, gh, gw, inv_cell, x, y):
    """Leftover (dx, dy) of a polynomial registration at raw (x, y).

    The bilinear read numba_utils._res_shift does on the CPU, on tensors of
    any shape: `res` is the grid flattened to (gh * gw, 2), node (j, i) on
    raw pixel (i / inv_cell, j / inv_cell). Computed in the dtype of x.
    """
    fx = x * inv_cell
    fy = y * inv_cell
    i0 = fx.floor().clamp_(0, gw - 2)
    j0 = fy.floor().clamp_(0, gh - 2)
    tx = (fx - i0)[..., None]
    ty = (fy - j0)[..., None]
    idx = (j0 * gw + i0).long()
    r = res.to(fx.dtype)
    top = torch.lerp(r[idx], r[idx + 1], tx)
    bot = torch.lerp(r[idx + gw], r[idx + gw + 1], tx)
    out = torch.lerp(top, bot, ty)
    return out[..., 0], out[..., 1]


def _exact_drop_window(tm, h, w, half, scale, grow=0.0):
    """Rows and columns of output cells one exact drop can touch.

    The window is anchored per pixel at floor(min corner) -- the CPU kernel's
    own per-pixel bbox -- so it only has to be as wide as the drop: a quad of
    width W spans at most ceil(W) + 1 cells. That is tighter than a window
    centred on the drop (2 * ceil(W / 2) + 1), e.g. 4x4 instead of 5x5 for a
    rotated drop at 2x / drop shrink 1.0.

    Widths come from the real transform at a grid of sample pixels, because a
    homography stretches drops across the field. The slack covers the float32
    corner arithmetic the CPU uses and _exact_drop_weights reproduces.
    """
    M = np.asarray(tm, np.float64)
    gx, gy = np.meshgrid(np.linspace(0.0, max(w - 1, 0), 9),
                         np.linspace(0.0, max(h - 1, 0), 9))
    gx = gx.reshape(-1, 1) + np.array([-half, half, half, -half])
    gy = gy.reshape(-1, 1) + np.array([-half, -half, half, half])
    nx = M[0, 0] * gx + M[0, 1] * gy + M[0, 2]
    ny = M[1, 0] * gx + M[1, 1] * gy + M[1, 2]
    nw = M[2, 0] * gx + M[2, 1] * gy + M[2, 2]
    nw = np.where(nw == 0, 1e-12, nw)
    qx = nx / nw * scale
    qy = ny / nw * scale
    # grow: how much wider a polynomial's leftover can make a drop (its
    # corners each take their own leftover), in output pixels
    width_x = float((qx.max(1) - qx.min(1)).max()) + float(grow)
    width_y = float((qy.max(1) - qy.min(1)).max()) + float(grow)
    mag = max(float(np.abs(nx).max()), float(np.abs(ny).max()), float(max(h, w)))
    slack = 32.0 * 2.0**-24 * scale * mag / max(float(np.abs(nw).min()), 1e-12)
    rows = int(math.ceil(width_y * (1 + 1e-6) + slack)) + 1
    cols = int(math.ceil(width_x * (1 + 1e-6) + slack)) + 1
    return rows, cols


def _exact_drop_corners(torch, x, y, k):
    """Corners of each pixel's shrunk footprint in output coords, (B, 4).

    Built exactly as _drop_quad_proj does: np.float32(x + dx), float32
    projective numerators, then the divide in coordinate precision. Adjacent
    drops therefore share bit-identical corners and tile without gaps.
    """
    cd = k["dtype"]
    if cd == torch.float64:
        ux = (x.to(cd)[:, None] + k["cdx"]).float()
        uy = (y.to(cd)[:, None] + k["cdy"]).float()
    else:
        ux = x[:, None] + k["cdx"]
        uy = y[:, None] + k["cdy"]
    m = k["m"]
    cpx = ux * m[0][0] + uy * m[0][1] + m[0][2]
    cpy = ux * m[1][0] + uy * m[1][1] + m[1][2]
    cww = ux * m[2][0] + uy * m[2][1] + m[2][2]
    cww = torch.where(cww == 0, 1e-12, cww).to(cd)
    return cpx.to(cd) / cww * k["scale"], cpy.to(cd) / cww * k["scale"]


def _exact_drop_weights(torch, qx, qy, k):
    """Area each quad (B, 4) shares with every cell of its window.

    The integral is the one _quad_cell_overlap evaluates on the CPU: the
    contour integral of clamp(x, x0, x1) dy over the parts of the quad's
    edges inside the cell's row. Clamping is continuous, so an edge lying
    along a cell line contributes zero instead of being counted twice.

    It is arranged for a GPU that is limited by kernel launches rather than
    arithmetic (~35 us per launch on Windows, whatever the tensor size):

    * the four edges ride one tensor axis, so each step is one launch, not
      four;
    * the row clip depends only on the row and the column crossings only on
      the column, so both are computed on (B, 4, n) and combined once on
      (B, 4, rows, cols);
    * coordinates are local to the window, so the cell lines are the
      integers 0..n. The x0 * (t1 - t0) part of each term sums to zero
      around a closed contour, so it is left out rather than added at the
      magnitude of the canvas coordinate and cancelled.

    Returns weights (B, rows*cols), tx/ty (B, rows*cols) int64, and a (B,)
    mask of drops the CPU would deposit somewhere: non-degenerate, with a
    bbox that reaches the canvas.
    """
    bx = qx.amin(1, keepdim=True).floor()
    by = qy.amin(1, keepdim=True).floor()
    lx = qx - bx
    ly = qy - by
    nx = lx.roll(-1, 1)
    ny = ly.roll(-1, 1)
    ex = nx - lx
    ey = ny - ly
    # twice the signed area; a clockwise quad integrates to minus its area
    turn = (lx * ny - nx * ly).sum(1)

    # Walk every edge with x increasing. The integral of clamp(x) along an
    # edge does not depend on direction; ey keeps the edge's own sign.
    back = ex < 0
    sx = torch.where(back, nx, lx)
    sy = torch.where(back, ny, ly)
    adx = ex.abs()
    sdy = torch.where(back, -ey, ey)
    big = k["big"]
    # a vertical edge takes the dx -> 0+ limit; a horizontal one is
    # multiplied by ey == 0 below, so its finite stand-in never matters
    inv_x = torch.where(adx > 1.0 / big, adx.reciprocal(), big)
    inv_y = torch.where(sdy.abs() > 1.0 / big, sdy.reciprocal(), big)

    g = (k["ry"] - sy[..., None]) * inv_y[..., None]       # (B, 4, rows + 1)
    t0 = torch.minimum(g[..., :-1], g[..., 1:]).clamp_(min=0.0)
    t1 = torch.maximum(g[..., :-1], g[..., 1:]).clamp_(max=1.0)
    t1 = torch.maximum(t1, t0)[..., None]                   # empty if it misses the row
    t0 = t0[..., None]
    s = (k["cx"] - sx[..., None]) * inv_x[..., None]        # (B, 4, cols + 1)
    xi = (sx[..., None] - k["cx"][..., :-1])[..., None, :]  # start, from each column's left line

    lo = torch.clamp(s[..., None, :-1], t0, t1)             # (B, 4, rows, cols)
    hi = torch.clamp(s[..., None, 1:], t0, t1)
    # clamp(x, x0, x1) - x0 along the edge: 0 until lo, linear to hi, 1 after
    part = torch.addcmul(xi, lo + hi, (0.5 * adx)[..., None, None])
    part = torch.addcmul(t1 - hi, hi - lo, part)
    area = (part * ey[..., None, None]).sum(1)
    weights = (area.reshape(area.shape[0], -1) * turn.sign()[:, None]).clamp_(min=0.0)

    tx = bx.long() + k["col"]
    ty = by.long() + k["row"]
    reach = ((qx.amax(1) >= 0) & (bx[:, 0] < k["out_w"])
             & (qy.amax(1) >= 0) & (by[:, 0] < k["out_h"]) & (turn != 0))
    return weights, tx, ty, reach


# One source pixel per thread: DrizzleAccumulator.add()'s arithmetic in one pass.
# The tensor version makes a temporary for every step of it (up to 1 GB a block)
# and is limited by that traffic; here a drop never leaves the registers and a
# small private array. ACC is the accumulator's type. (SASPRO_DRIZZLE_FUSED_V1)
_FUSED_MAX_CELLS = 128
_FUSED_PIXELS = 1 << 22         # per launch: short enough for the Windows GPU watchdog
_FUSED_SOURCE = r'''
typedef long long i64;
__device__ __forceinline__ double lerp_(double a, double b, double t) {
  return t < 0.5 ? a + t * (b - a) : b - (b - a) * (1.0 - t); }
/* _leftover(): the polynomial's (dx, dy) at raw (x, y) */
__device__ __forceinline__ void leftover_(const float* res, int gh, int gw, double inv, double x, double y,
                                          double* rx, double* ry) {
  const double fx = x * inv, fy = y * inv;
  const double i0 = fmin(fmax(floor(fx), 0.0), (double)(gw - 2)), j0 = fmin(fmax(floor(fy), 0.0), (double)(gh - 2));
  const double tx = fx - i0, ty = fy - j0; const i64 k = (i64)(j0 * gw + i0);
  double out[2];
  for (int a = 0; a < 2; ++a) {
    const double top = lerp_(res[2 * k + a], res[2 * (k + 1) + a], tx);
    const double bot = lerp_(res[2 * (k + gw) + a], res[2 * (k + gw + 1) + a], tx);
    out[a] = lerp_(top, bot, ty);
  }
  *rx = out[0]; *ry = out[1];
}
/* D: scale, sigma, weight, half, res_inv.   I: first pixel, w, h, channels, out_w, out_h, kernel,
   rmax, rows, cols, gh (0: no leftover), gw */
extern "C" __global__ void drizzle_drop(const float* __restrict__ src, const float* __restrict__ m,
    const double* __restrict__ D, const i64* __restrict__ I, const float* __restrict__ res,
    ACC* __restrict__ num, ACC* __restrict__ cov) {
  const i64 at = I[0] + (i64)blockIdx.x * blockDim.x + threadIdx.x;
  const int w = (int)I[1], h = (int)I[2], C = (int)I[3];
  if (at >= (i64)w * h) return;
  const float* v = src + at * C;
  bool any = false; for (int c = 0; c < C; ++c) any |= v[c] != 0.0f;
  if (!any) return;                                   /* no data: nothing to add */
  const i64 out_w = I[4], out_h = I[5];
  const int kern = (int)I[6], rmax = (int)I[7], gh = (int)I[10], gw = (int)I[11];
  int rows = (int)I[8], cols = (int)I[9];
  const double S = D[0], sigma = D[1], wt = D[2], half = D[3], inv = D[4];
  const float x = (float)(at % w), y = (float)(at / w);
  const float px = m[0] * x + m[1] * y + m[2], py = m[3] * x + m[4] * y + m[5];
  float ww = m[6] * x + m[7] * y + m[8]; if (ww == 0.0f) ww = 1e-12f;
  double xx = (double)px / (double)ww * S, yy = (double)py / (double)ww * S;
  if (gh) { double rx, ry; leftover_(res, gh, gw, inv, x, y, &rx, &ry); xx += rx * S; yy += ry * S; }

  double W[MAXC]; i64 x0, y0; bool reach; double total = 0.0;
  if (kern == 3) {
    /* the area of the turned drop in every cell: _exact_drop_corners / _exact_drop_weights */
    double qx[4], qy[4];
    for (int k = 0; k < 4; ++k) {
      const double ax = (double)x + ((k == 1 || k == 2) ? half : -half), ay = (double)y + (k >= 2 ? half : -half);
      const float ux = (float)ax, uy = (float)ay;
      const float cx = ux * m[0] + uy * m[1] + m[2], cy = ux * m[3] + uy * m[4] + m[5];
      float cw = ux * m[6] + uy * m[7] + m[8]; if (cw == 0.0f) cw = 1e-12f;
      qx[k] = (double)cx / (double)cw * S; qy[k] = (double)cy / (double)cw * S;
      if (gh) { double rx, ry; leftover_(res, gh, gw, inv, ax, ay, &rx, &ry); qx[k] += rx * S; qy[k] += ry * S; }
    }
    const double x_lo = fmin(fmin(qx[0], qx[1]), fmin(qx[2], qx[3])), x_hi = fmax(fmax(qx[0], qx[1]), fmax(qx[2], qx[3]));
    const double y_lo = fmin(fmin(qy[0], qy[1]), fmin(qy[2], qy[3])), y_hi = fmax(fmax(qy[0], qy[1]), fmax(qy[2], qy[3]));
    const double bx = floor(x_lo), by = floor(y_lo);
    x0 = (i64)bx; y0 = (i64)by;
    const int n = rows * cols; for (int k = 0; k < n; ++k) W[k] = 0.0;
    double turn = 0.0;
    for (int k = 0; k < 4; ++k) {
      const int j = (k + 1) & 3;
      const double lx = qx[k] - bx, ly = qy[k] - by, nx = qx[j] - bx, ny = qy[j] - by;
      turn += lx * ny - nx * ly;
      const double ex = nx - lx, ey = ny - ly; const bool back = ex < 0.0;
      const double sx = back ? nx : lx, sy = back ? ny : ly, adx = fabs(ex), sdy = back ? -ey : ey;
      const double ix = adx > 1.0 / BIG ? 1.0 / adx : BIG, iy = fabs(sdy) > 1.0 / BIG ? 1.0 / sdy : BIG;
      for (int r = 0; r < rows; ++r) {
        const double g0 = (r - sy) * iy, g1 = ((r + 1) - sy) * iy;
        const double t0 = fmax(fmin(g0, g1), 0.0), t1 = fmax(fmin(fmax(g0, g1), 1.0), t0);
        for (int c = 0; c < cols; ++c) {
          const double lo = fmin(fmax((c - sx) * ix, t0), t1), hi = fmin(fmax(((c + 1) - sx) * ix, t0), t1);
          W[r * cols + c] += ((t1 - hi) + (hi - lo) * ((sx - c) + (lo + hi) * (0.5 * adx))) * ey;
        }
      }
    }
    const double sgn = turn > 0.0 ? 1.0 : (turn < 0.0 ? -1.0 : 0.0);
    for (int k = 0; k < n; ++k) W[k] = fmax(W[k] * sgn, 0.0);
    reach = x_hi >= 0.0 && bx < (double)out_w && y_hi >= 0.0 && by < (double)out_h && turn != 0.0;
  } else if (rmax == 0) {
    rows = cols = 1; x0 = (i64)xx; y0 = (i64)yy; W[0] = 1.0;
    reach = floor(xx) >= 0.0 && floor(xx) < (double)out_w && floor(yy) >= 0.0 && floor(yy) < (double)out_h;
  } else {
    rows = cols = 2 * rmax + 1; x0 = (i64)floor(xx) - rmax; y0 = (i64)floor(yy) - rmax;
    /* Per row and per column first, then one product or test a cell: doubles are what costs here.
       ax/ay: the overlap of a square drop, or the Gaussian's factor; bx: the squared distance */
    double ax[16], bx[16];
    const double g2 = 2.0 * sigma * sigma, lim = kern == 1 ? sigma * sigma : 9.0 * g2;
    for (int c = 0; c < cols; ++c) {
      const double tx = (double)(x0 + c), dx = tx + 0.5 - xx; bx[c] = dx * dx;
      ax[c] = kern == 0 ? fmax(fmin(tx + 1.0, xx + sigma) - fmax(tx, xx - sigma), 0.0)
            : kern == 2 && bx[c] <= lim ? exp(-bx[c] / g2) : 1.0;
    }
    for (int r = 0; r < rows; ++r) {
      const double ty = (double)(y0 + r), dy = ty + 0.5 - yy, by = dy * dy;
      const double ay = kern == 0 ? fmax(fmin(ty + 1.0, yy + sigma) - fmax(ty, yy - sigma), 0.0)
                      : kern == 2 && by <= lim ? exp(-by / g2) : 1.0;
      for (int c = 0; c < cols; ++c)
        W[r * cols + c] = kern == 0 || bx[c] + by <= lim ? ax[c] * ay : 0.0;
    }
    reach = floor(xx + rmax) >= 0.0 && floor(xx - rmax) < (double)out_w
         && floor(yy + rmax) >= 0.0 && floor(yy - rmax) < (double)out_h;
  }
  for (int r = 0; r < rows; ++r) for (int c = 0; c < cols; ++c) {
    const i64 tx = x0 + c, ty = y0 + r;
    if (tx < 0 || tx >= out_w || ty < 0 || ty >= out_h) W[r * cols + c] = 0.0;
    else total += W[r * cols + c];
  }
  if (total <= 1e-12) {
    /* the drop misses every cell centre: all of it goes where its middle is */
    const i64 fx = (i64)xx, fy = (i64)yy;
    if (reach && fx >= 0 && fx < out_w && fy >= 0 && fy < out_h) {
      const i64 o = (fy * out_w + fx) * C;
      for (int c = 0; c < C; ++c) if (v[c] != 0.0f) {
        atomicAdd(num + o + c, (ACC)((double)v[c] * wt)); atomicAdd(cov + o + c, (ACC)wt); }
      W[0] = 0.0;
    }
    if (!(total > 0.0)) return;
  }
  const double per = 1.0 / fmax(total, 1e-12), per_wt = per * wt;
  for (int r = 0; r < rows; ++r) for (int k = 0; k < cols; ++k) {
    const float q = (float)W[r * cols + k];
    if (!(q > 0.0f)) continue;
    const double qw = (double)q * per_wt; const ACC add = (ACC)qw;
    const i64 o = ((y0 + r) * out_w + x0 + k) * C;
    for (int c = 0; c < C; ++c) if (v[c] != 0.0f) {
      atomicAdd(num + o + c, (ACC)(qw * v[c])); atomicAdd(cov + o + c, add); }
  }
}
'''


def _compile_fused(torch, dev, dtype):
    """The compiled kernel for accumulators of *dtype*, or None where this
    PyTorch or card has no such thing (CUDA through NVRTC, ROCm through hipRTC;
    both come with PyTorch)."""
    if dev.type != "cuda" or not hasattr(torch.cuda, "_compile_kernel"):
        return None
    hip = bool(getattr(torch.version, "hip", None))
    if not hip and torch.cuda.get_device_capability(dev)[0] < 6:
        return None                     # no atomicAdd on doubles before Pascal
    from .quick_stack_gpu import _no_toolkit_headers
    src = (_FUSED_SOURCE.replace("ACC", "double" if np.dtype(dtype) == np.float64 else "float")
           .replace("MAXC", str(_FUSED_MAX_CELLS)).replace("BIG", "1e300"))
    with _no_toolkit_headers():
        return torch.cuda._compile_kernel(
            src, "drizzle_drop",
            nvcc_options=["-ffp-contract=off"] if hip else ["--fmad=false"])


def _scratch_cells(torch, dev):
    """Footprint cells per block that fit the device comfortably.

    Bigger blocks mean fewer launches, which is what costs time here. On
    CUDA the budget follows free memory (after the canvas is allocated);
    elsewhere it stays at a fixed, modest size.
    """
    if dev.type == "cuda":
        try:
            free, _ = torch.cuda.mem_get_info(dev)
            # blocks this process's allocator has cached but not handed out
            free += torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
        except Exception:
            free = 0
        scratch = min(1024**3, max(64 * 1024**2, int(free * 0.25)))
        # measured peak 80-125 bytes per footprint cell across kernels 0-3
        return scratch // 128
    return 2_097_152


class DrizzleAccumulator:
    """Keep numerator/coverage resident across frames; download only the result.

    Source pixels are processed in bounded blocks. Sparse CFA planes keep
    independent channel coverage, and clipped footprints are renormalized in
    the same way as the CPU projective deposit kernels.
    """

    _verified = set()
    _residual_ok = {}
    _fused_kernels = {}         # (device, dtype) -> compiled kernel or None
    _fused_ok = {}              # (device, dtype, kernel) -> kernel that passed both probes, or None

    @classmethod
    def create(cls, shape, dtype, scale, pixfrac, kernel, sigma, log):
        from .torch_rejection import _get_torch, _device, _is_directml_privateuse

        torch = _get_torch()
        dev = _device()
        if dev is None or dev.type == "cpu":
            return None
        if _is_directml_privateuse(dev):
            # torch-directml 0.2.5 can overwrite duplicate scatter_add indices
            # instead of summing them. This corrupts overlapping drizzle drops.
            log("DirectML lacks reliable scatter-add for overlapping drops; drizzle uses CPU.")
            return None
        if dev.type != "cuda" and np.dtype(dtype) == np.float64:
            log("64-bit drizzle accumulation uses CPU on this backend.")
            return None
        key = (str(dev), np.dtype(dtype).str, int(kernel))
        fused = cls._fused_for(torch, dev, dtype, kernel)
        if fused is None and key not in cls._verified:
            cls._verify(torch, dev, dtype, kernel)
            cls._verified.add(key)
        if dev.type == "cuda":
            free, _ = torch.cuda.mem_get_info(dev)
            required = int(np.prod(shape)) * np.dtype(dtype).itemsize * 2
            if required + 128 * 1024**2 > free * 0.8:
                log("Drizzle canvas exceeds GPU memory budget; using CPU.")
                return None
        return cls(torch, dev, shape, dtype, scale, pixfrac, kernel, sigma, fused=fused)

    @classmethod
    def _fused_for(cls, torch, dev, dtype, kernel):
        """The compiled kernel if it exists here and reproduces the CPU on both
        probes; None means the tensor version below does the work."""
        key = (str(dev), np.dtype(dtype).str, int(kernel))
        if key not in cls._fused_ok:
            ok = None
            try:
                if key[:2] not in cls._fused_kernels:
                    cls._fused_kernels[key[:2]] = None
                    cls._fused_kernels[key[:2]] = _compile_fused(torch, dev, dtype)
                fused = cls._fused_kernels[key[:2]]
                if fused is not None:
                    cls._verify(torch, dev, dtype, kernel, fused=fused)
                    cls._verify_residual(torch, dev, dtype, kernel, fused=fused)
                    ok = fused
            except Exception as e:
                print(f"[Drizzle] compiled GPU kernel not used: {type(e).__name__}: {str(e)[:300]}")
            cls._fused_ok[key] = ok
        return cls._fused_ok[key]

    @classmethod
    def _verify(cls, torch, dev, dtype, kernel, fused=None):
        """Probe the actual backend before trusting a resident accumulator."""
        from .legacy.numba_utils import drizzle_deposit_color_kernel_proj

        image = np.arange(1, 37, dtype=np.float32).reshape(3, 4, 3) / 36
        image[::2, :, 1] = 0
        transform = np.array([[1, .02, -.2], [0, 1, .3], [.001, 0, 1]], np.float32)
        probe = cls(torch, dev, (6, 8, 3), dtype, 2., .9, kernel, .45, fused=fused)
        try:
            probe.add(image, transform, .7)
            num = np.zeros((6, 8, 3), dtype)
            cov = np.zeros_like(num)
            num, cov = drizzle_deposit_color_kernel_proj(
                image, transform, num, cov, 2., .9, .7, kernel, .45)
            np.testing.assert_allclose(probe.numerator.cpu().numpy(), num, atol=2e-5, rtol=2e-5)
            np.testing.assert_allclose(probe.coverage.cpu().numpy(), cov, atol=2e-5, rtol=2e-5)
        finally:
            probe.close()

    def supports_residual(self) -> bool:
        """True when this backend deposits a polynomial frame (3x3 plus a
        leftover grid) the way the CPU kernel does. Probed once per device,
        accumulator dtype and kernel; a backend that fails it drizzles on the
        CPU instead of placing pixels it cannot be trusted with."""
        if self.fused is not None:
            return True                 # probed in _fused_for()
        torch = self.torch
        dtype = np.float64 if self.numerator.dtype == torch.float64 else np.float32
        key = (str(self.dev), np.dtype(dtype).str, int(self.kernel))
        ok = self._residual_ok.get(key)
        if ok is None:
            try:
                self._verify_residual(torch, self.dev, dtype, self.kernel)
                ok = True
            except Exception:
                ok = False
            type(self)._residual_ok[key] = ok
        return ok

    @classmethod
    def _verify_residual(cls, torch, dev, dtype, kernel, fused=None):
        from .legacy.numba_utils import drizzle_deposit_color_kernel_proj

        image = np.arange(1, 181, dtype=np.float32).reshape(6, 10, 3) / 180
        image[::2, :, 1] = 0
        transform = np.array([[1, .02, -.2], [-.02, 1, .3], [0, 0, 1]], np.float32)
        # a leftover with a shift, a tilt and a bend, 4 px between nodes
        jj, ii = np.meshgrid(np.arange(3.0), np.arange(4.0), indexing="ij")
        grid = np.stack([.31 + .04 * ii - .03 * jj + .02 * ii * jj,
                         -.27 + .05 * jj + .01 * ii * ii], -1).astype(np.float32)
        probe = cls(torch, dev, (14, 22, 3), dtype, 2., .9, kernel, .45, fused=fused)
        try:
            probe.add(image, transform, .7, residual=(grid, 4.0))
            num = np.zeros((14, 22, 3), dtype)
            cov = np.zeros_like(num)
            num, cov = drizzle_deposit_color_kernel_proj(
                image, transform, num, cov, 2., .9, .7, kernel, .45,
                res=grid, res_cell=4.0)
            np.testing.assert_allclose(probe.numerator.cpu().numpy(), num, atol=2e-5, rtol=2e-5)
            np.testing.assert_allclose(probe.coverage.cpu().numpy(), cov, atol=2e-5, rtol=2e-5)
        finally:
            probe.close()

    def __init__(self, torch, dev, shape, dtype, scale, pixfrac, kernel, sigma, fused=None):
        self.torch = torch
        self.fused = fused
        self.dev = dev
        self.shape = tuple(shape)
        self.scale = float(scale)
        self.kernel = int(kernel)
        radius = 0.5 * float(pixfrac) * self.scale
        self.pixfrac = float(pixfrac)
        self.radius = radius
        self.sigma = max(float(sigma) * self.scale if kernel == 2 else radius, 1e-6)
        if kernel == 2:
            self.rmax = max(0, int(math.ceil(3 * self.sigma)))
        elif kernel == 3:
            # unused by add(), which sizes the window from each frame's
            # transform; kept as the worst case of a pure 45 deg rotation
            self.rmax = int(math.ceil(radius * 1.4143))
        else:
            self.rmax = max(0, int(math.ceil(radius)))
        if (2 * self.rmax + 1) ** 2 > 4096:
            raise ValueError("Drizzle footprint exceeds GPU scratch budget")
        dt = torch.float64 if np.dtype(dtype) == np.float64 else torch.float32
        self.numerator = torch.zeros(shape, dtype=dt, device=dev)
        self.coverage = torch.zeros_like(self.numerator)
        self.cell_budget = _scratch_cells(torch, dev)

    def add(self, image, transform, weight, residual=None):
        """residual: (grid, cell) of a polynomial frame's leftover, as
        drizzle_poly.ForwardMap holds it -- grid (gh, gw, 2) float32 in
        reference pixels, cell the node spacing in raw pixels. Each pixel
        then lands at the 3x3's position plus the leftover read at it."""
        torch = self.torch
        image = np.asarray(image, dtype=np.float32)
        h, w = image.shape[:2]
        c = image.shape[2] if image.ndim == 3 else 1
        expected_c = self.shape[2] if len(self.shape) == 3 else 1
        if c != expected_c:
            raise ValueError("Drizzle source channels do not match the output canvas")
        # Match the CPU's float32 transform products, then do footprint math
        # in double on CUDA/CPU. MPS/DirectML only support float32 coordinates.
        coord_dtype = torch.float64 if self.dev.type in ("cuda", "cpu") else torch.float32
        tm = np.asarray(transform, np.float32)
        m = torch.as_tensor(tm, device=self.dev)
        out_h, out_w = self.shape[:2]
        rmax = self.rmax
        res_t = None
        grow = 0.0
        if residual is not None:
            g = np.ascontiguousarray(residual[0], dtype=np.float32)
            res_gh, res_gw = int(g.shape[0]), int(g.shape[1])
            res_inv = 1.0 / float(residual[1])
            res_t = torch.as_tensor(g.reshape(-1, 2), device=self.dev)
            # largest change of the leftover between neighbouring nodes, per
            # raw pixel: bounds how much it can widen one drop (twice over)
            slope = max(float(np.abs(np.diff(g, axis=0)).max()) if res_gh > 1 else 0.0,
                        float(np.abs(np.diff(g, axis=1)).max()) if res_gw > 1 else 0.0) * res_inv
            grow = 4.0 * slope * max(0.5 * self.pixfrac, 1e-4) * self.scale
        if self.kernel == 3:
            # the exact drop turns and stretches with the frame, so its
            # window comes from this frame's transform
            half = max(0.5 * self.pixfrac, 1e-4)  # as the CPU: never a point
            rows, cols = _exact_drop_window(tm, h, w, half, self.scale, grow)
            if rows * cols > 4096:
                raise ValueError("Drizzle footprint exceeds GPU scratch budget")
            if self.fused is not None and rows * cols <= _FUSED_MAX_CELLS:
                return self._add_fused(image, tm, weight, residual, rows, cols, half)
            cdt = torch.float64 if coord_dtype == torch.float64 else torch.float32
            k3 = {
                "dtype": coord_dtype,
                "m": [[float(v) for v in row] for row in tm],
                "scale": self.scale,
                "cdx": torch.tensor([[-half, half, half, -half]], dtype=cdt, device=self.dev),
                "cdy": torch.tensor([[-half, -half, half, half]], dtype=cdt, device=self.dev),
                "ry": torch.arange(rows + 1, dtype=coord_dtype, device=self.dev).view(1, 1, -1),
                "cx": torch.arange(cols + 1, dtype=coord_dtype, device=self.dev).view(1, 1, -1),
                "row": torch.arange(rows, device=self.dev).repeat_interleave(cols).view(1, -1),
                "col": torch.arange(cols, device=self.dev).repeat(rows).view(1, -1),
                "big": 1e300 if coord_dtype == torch.float64 else 1e30,
                "out_w": out_w,
                "out_h": out_h,
            }
            # the per-edge grid (B, 4, rows, cols) is the widest scratch
            cells = 4 * rows * cols
        else:
            side = 2 * rmax + 1
            cells = side * side
            if self.fused is not None and cells <= _FUSED_MAX_CELLS:
                return self._add_fused(image, tm, weight, residual, side, side, 0.0)
            offset = torch.arange(-rmax, rmax + 1, device=self.dev)
            oy, ox = torch.meshgrid(offset, offset, indexing="ij")
            ox, oy = ox.reshape(1, -1), oy.reshape(1, -1)
        # Launch count, not bandwidth, is what limits this stage, so blocks
        # are as large as the scratch budget allows.
        block = max(64, min(1 << 20, self.cell_budget // cells))
        numerator = self.numerator.reshape(-1, c)
        coverage = self.coverage.reshape(-1, c)
        with torch.no_grad():
            # One upload per frame. A per-block upload from pageable memory
            # blocks the host until the GPU drains, so launching the next
            # block could never overlap executing this one.
            flat = torch.as_tensor(np.ascontiguousarray(image.reshape(-1, c)),
                                   device=self.dev)
            for start in range(0, h * w, block):
                stop = min(start + block, h * w)
                values = flat[start:stop]
                index = torch.arange(start, stop, device=self.dev)
                x = (index % w).float()
                y = (index // w).float()
                px = m[0, 0] * x + m[0, 1] * y + m[0, 2]
                py = m[1, 0] * x + m[1, 1] * y + m[1, 2]
                ww = m[2, 0] * x + m[2, 1] * y + m[2, 2]
                ww = torch.where(ww == 0, 1e-12, ww).to(coord_dtype)
                xx = px.to(coord_dtype) / ww * self.scale
                yy = py.to(coord_dtype) / ww * self.scale
                if res_t is not None:
                    rx, ry = _leftover(torch, res_t, res_gh, res_gw, res_inv,
                                       x.to(coord_dtype), y.to(coord_dtype))
                    xx = xx + rx * self.scale
                    yy = yy + ry * self.scale
                if self.kernel == 3:
                    # exact drop: the quad image of the shrunk input pixel
                    qx, qy = _exact_drop_corners(torch, x, y, k3)
                    if res_t is not None:
                        # each corner takes the leftover at that corner, as
                        # _drop_quad_proj_res does on the CPU
                        rqx, rqy = _leftover(
                            torch, res_t, res_gh, res_gw, res_inv,
                            x.to(coord_dtype)[:, None] + k3["cdx"].to(coord_dtype),
                            y.to(coord_dtype)[:, None] + k3["cdy"].to(coord_dtype))
                        qx = qx + rqx * self.scale
                        qy = qy + rqy * self.scale
                    weights, tx, ty, intersects = _exact_drop_weights(torch, qx, qy, k3)
                elif rmax == 0:
                    tx, ty = xx.long()[:, None], yy.long()[:, None]
                    weights = torch.ones_like(tx, dtype=coord_dtype)
                else:
                    tx = xx.floor().long()[:, None] + ox
                    ty = yy.floor().long()[:, None] + oy
                    dx = tx + 0.5 - xx[:, None]
                    dy = ty + 0.5 - yy[:, None]
                    if self.kernel == 0:
                        overlap_x = (torch.minimum(tx + 1, xx[:, None] + self.sigma)
                                     - torch.maximum(tx, xx[:, None] - self.sigma)).clamp_min(0)
                        overlap_y = (torch.minimum(ty + 1, yy[:, None] + self.sigma)
                                     - torch.maximum(ty, yy[:, None] - self.sigma)).clamp_min(0)
                        weights = overlap_x * overlap_y
                    elif self.kernel == 1:
                        weights = ((dx * dx + dy * dy) <= self.sigma**2).to(coord_dtype)
                    else:
                        z = (dx * dx + dy * dy) / (2 * self.sigma**2)
                        weights = torch.where(z <= 9, (-z).exp(), 0.0)
                    # The CPU stores each kernel weight in float32 scratch,
                    # but sums its unrounded value for normalization.
                inside = (tx >= 0) & (tx < out_w) & (ty >= 0) & (ty < out_h)
                weights = torch.where(inside, weights, 0.0)
                total = weights.sum(dim=1, keepdim=True)
                normalized = weights.float().to(coord_dtype) / total.clamp_min(1e-12)
                target = (ty.clamp(0, out_h - 1) * out_w + tx.clamp(0, out_w - 1)).long()
                # Circle drops can miss all cell centers. CPU then deposits at
                # int(Xo),int(Yo), provided the footprint intersects the canvas.
                fallback = total[:, 0] <= 1e-12
                fx, fy = xx.long(), yy.long()
                if self.kernel != 3:
                    # (the exact drop reports its own bbox test, like the CPU's)
                    intersects = ((xx + rmax).floor() >= 0) & ((xx - rmax).floor() < out_w)
                    intersects &= ((yy + rmax).floor() >= 0) & ((yy - rmax).floor() < out_h)
                fallback &= intersects & (fx >= 0) & (fx < out_w) & (fy >= 0) & (fy < out_h)
                normalized[:, 0] = torch.where(fallback, 1.0, normalized[:, 0])
                target[:, 0] = torch.where(fallback, fy * out_w + fx, target[:, 0])
                for channel in range(c):
                    present = values[:, channel] != 0.0
                    cov = (normalized * float(weight) * present[:, None]).to(coverage.dtype)
                    val = torch.where(normalized > 0,
                        normalized * (values[:, channel].to(coord_dtype) * float(weight))[:, None],
                        0.0).to(numerator.dtype)
                    numerator[:, channel].scatter_add_(0, target.reshape(-1), val.reshape(-1))
                    coverage[:, channel].scatter_add_(0, target.reshape(-1), cov.reshape(-1))

    def _add_fused(self, image, tm, weight, residual, rows, cols, half):
        """add() with the compiled kernel; the caller has checked the drop's size."""
        torch, dev = self.torch, self.dev
        h, w = image.shape[:2]
        c = image.shape[2] if image.ndim == 3 else 1
        out_h, out_w = self.shape[:2]
        if residual is not None:
            g = np.ascontiguousarray(residual[0], dtype=np.float32)
            gh, gw, inv = int(g.shape[0]), int(g.shape[1]), 1.0 / float(residual[1])
            res = torch.as_tensor(g.reshape(-1), device=dev)
        else:
            gh, gw, inv, res = 0, 0, 0.0, torch.zeros(1, dtype=torch.float32, device=dev)
        src = torch.as_tensor(np.ascontiguousarray(image).reshape(-1), device=dev)
        m = torch.tensor(np.ascontiguousarray(tm).reshape(-1), device=dev)
        D = torch.tensor([self.scale, self.sigma, float(weight), half, inv],
                         dtype=torch.float64, device=dev)
        for start in range(0, h * w, _FUSED_PIXELS):
            n = min(_FUSED_PIXELS, h * w - start)
            I = torch.tensor([start, w, h, c, out_w, out_h, self.kernel, self.rmax,
                              rows, cols, gh, gw], dtype=torch.int64, device=dev)
            self.fused(grid=((n + 255) // 256, 1, 1), block=(256, 1, 1),
                       args=[src, m, D, I, res, self.numerator, self.coverage])

    def finish(self):
        result = self.torch.where(self.coverage >= 1e-8,
                                  self.numerator / self.coverage.clamp_min(1e-8), 0.0)
        return result.float().cpu().numpy()

    def close(self):
        self.numerator = None
        self.coverage = None
