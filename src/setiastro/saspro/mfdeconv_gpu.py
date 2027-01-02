# src/setiastro/saspro/mfdeconv_gpu.py
"""The torch solver's iteration, shared by the three MFDeconv engines.

Everything works on one colour channel at a time. The transforms and weights of a whole
RGB frame at once took about 18 image-sized buffers: with Super Resolution 2x a 12 MP
colour camera needed 10.4 GB and failed on an 8 GB card, while the same work channel by
channel gives the same image in less than half of that. The channels never mix in the
solve, except where a frame has no per-pixel noise map (see add_frame).

The engines pass their own torch module: each loads it on first use.
"""
from __future__ import annotations

import time

import numpy as np

__all__ = ["ConvOps", "add_frame", "finish_iteration", "plane"]


def plane(t, c):
    """Channel `c` of (C,H,W); a plane every channel shares, (H,W) or (1,H,W), as it is."""
    if t is None or t.ndim == 2:
        return t
    return t[c if t.shape[0] > 1 else 0]


def _stacked(t):
    """`t` as (C,H,W); for a mono (H,W) image a view of it."""
    return t if t.ndim == 3 else t[None]


def fft_good_size(n: int, even: bool = False) -> int:
    """Smallest m >= n with no prime factor above 7. cuFFT is fast there; on the raw
    padded sizes it measured 17-64 ms per 47 MP convolution and seconds for 3 channels.
    `even`: for the last axis. An odd real transform runs as a full complex one, in
    twice the memory and 1.7x the time (6561 x 8575 against 6561 x 8640)."""
    m = int(n)
    while True:
        k = m
        for p in (2, 3, 5, 7):
            while k % p == 0:
                k //= p
        if k == 1 and not (even and m % 2):
            return m
        m += 1


class ConvOps:
    """Forward (convolution with a frame's PSF) and adjoint (correlation with it) for the
    torch solver, by direct convolution or by FFT: the same reflect-padded 'same'
    operator either way (they agree to float rounding).

    Direct cost grows with the kernel area (19 px: ~50 ms, 41 px: 130 ms per 47 MP
    frame); the FFT path costs the same for any size, which is what a kernel holding a
    star's whole halo (70-110 px) needs. Per frame and channel: one kernel transform (the
    adjoint uses its conjugate), one inverse for the prediction, two forward/inverse pairs
    for the adjoint; the image transform is made once per iteration. "auto" times both
    ways on the real image size and keeps the faster, once per shape (`choice`); a device
    without FFT support (some DirectML builds) stays on direct.

    psfs, flip_psf: one kernel per frame, (k,k) or (C,k,k). conv2d correlates, so the
    forward pass gets the flipped kernel. conv_same: the engine's own direct convolution
    (cuDNN or not).
    """

    def __init__(self, torch, conv_same, psfs, flip_psf, shape_hw, dtype, device, *, mode="auto",
                 choice=None, status_cb=lambda s: None):
        self.torch, self.conv_same = torch, conv_same
        self.psfs, self.flip_psf = psfs, flip_psf
        self.H, self.W = int(shape_hw[0]), int(shape_hw[1])
        self.dtype, self.device = dtype, device
        self.fft = False
        self._xf = None                 # the image's transform, one plane per channel
        self._kf = (None, None)         # ((frame, channel), that kernel's transform)
        self._kt = {}                   # direct mode: kernels on the device
        kh, kw = (int(v) for v in psfs[0].shape[-2:])
        self.kh, self.kw = kh, kw
        mode = str(mode).lower()
        if mode == "direct" or any(tuple(k.shape[-2:]) != (kh, kw) for k in psfs):
            return
        self.Nh = fft_good_size(self.H + kh - 1)
        self.Nw = fft_good_size(self.W + kw - 1, even=True)
        choice = {} if choice is None else choice
        channels = int(psfs[0].shape[0]) if np.ndim(psfs[0]) == 3 else 1
        key = (self.H, self.W, kh, kw, channels, str(device), mode)
        if key in choice:                        # e.g. the second rejection pass: same answer
            self.fft = choice[key]
            return
        try:
            self.fft = self._choose(mode, channels, status_cb)
        except Exception as e:
            self.fft = False
            status_cb(f"MFDeconv: FFT convolution unavailable here ({type(e).__name__}); using direct")
        self.end()
        self._kt.clear()
        choice[key] = self.fft

    def _kernel_np(self, kernels, fidx, c):
        k = np.asarray(kernels[fidx])
        return np.ascontiguousarray(plane(k, c)), (c if k.ndim == 3 and k.shape[0] > 1 else 0)

    def _direct_kernel(self, flipped, fidx, c):
        k, c = self._kernel_np(self.flip_psf if flipped else self.psfs, fidx, c)
        key = (flipped, fidx, c)
        if key not in self._kt:
            self._kt[key] = self.torch.as_tensor(k, dtype=self.dtype, device=self.device)[None, None]
        return self._kt[key]

    def _direct(self, p, k):
        """The plane `p` correlated with the (1,1,kh,kw) kernel `k`."""
        if self.device.type != "cpu":
            return self.conv_same(p, k)
        # torch spreads a grouped convolution over the cores, but runs a single plane up to
        # 5x slower. Eight overlapping strips of it as a group give the same values.
        F = self.torch.nn.functional
        H, W = p.shape
        kh, kw = k.shape[-2:]
        q = F.pad(p[None, None], (kw // 2, kw - kw // 2 - 1, kh // 2, kh - kh // 2 - 1), mode="reflect")[0, 0]
        h = -(-H // 8)
        tops = [min(i * h, H - h) for i in range(8)]
        y = F.conv2d(self.torch.stack([q[a:a + h + kh - 1] for a in tops])[None], k.expand(8, 1, kh, kw), groups=8)[0]
        out = self.torch.empty_like(p)
        for a, strip in zip(tops, y):
            out[a:a + h] = strip
        return out

    def _kernel(self, fidx, c):
        k, c = self._kernel_np(self.psfs, fidx, c)
        if self._kf[0] != (fidx, c):
            self._kf = (None, None)              # the last one goes before the next one comes
            k = self.torch.as_tensor(k, dtype=self.dtype, device=self.device)[None]
            self._kf = ((fidx, c), self.torch.fft.rfft2(k, s=(self.Nh, self.Nw)))
        return self._kf[1]

    # The transforms take stacks of one, (1,H,W): for a bare plane torch returns the
    # spectrum in transposed memory order, and the inverse then rounds differently.

    def _pad(self, p):
        kh, kw = self.kh, self.kw
        return self.torch.nn.functional.pad(p[None, None], (kw // 2, kw - kw // 2 - 1, kh // 2, kh - kh // 2 - 1),
                                            mode="reflect")[0]

    def begin(self, x):
        """Once per iteration, before the frame loop: the transform every frame shares."""
        self.end()
        if self.fft:
            self._xf = [self.torch.fft.rfft2(self._pad(p), s=(self.Nh, self.Nw)) for p in _stacked(x)]

    def end(self):
        """After the frame loop: give the transforms' memory to the image update."""
        self._xf, self._kf = None, (None, None)

    def forward(self, x, fidx, c):
        """Channel `c` of `x` seen through frame `fidx`'s PSF, as a plane."""
        if not self.fft:
            return self._direct(plane(x, c), self._direct_kernel(True, fidx, c))
        y = self.torch.fft.irfft2(self._xf[c] * self._kernel(fidx, c), s=(self.Nh, self.Nw))
        return y[0, self.kh - 1:self.kh - 1 + self.H, self.kw - 1:self.kw - 1 + self.W]

    def adjoint(self, p, fidx, c):
        """The plane `p` (channel `c`) correlated with frame `fidx`'s PSF."""
        if not self.fft:
            return self._direct(p, self._direct_kernel(False, fidx, c))
        A = self.torch.fft.rfft2(self._pad(p), s=(self.Nh, self.Nw))
        A = A.mul_(self.torch.conj(self._kernel(fidx, c)))
        return self.torch.fft.irfft2(A, s=(self.Nh, self.Nw))[0, :self.H, :self.W]

    def _choose(self, mode, channels, status_cb):
        torch = self.torch
        x = torch.rand((self.H, self.W), dtype=self.dtype, device=self.device)

        def sync():
            if self.device.type == "cuda":
                torch.cuda.synchronize()

        def frame():                             # one channel of one frame
            self.fft = True
            self.begin(x)
            p = self.forward(x, 0, 0)
            self.adjoint(p, 0, 0)
            self.adjoint(p, 0, 0)
            sync()

        frame()                                  # also proves the device can do it
        if mode == "fft":
            return True
        t0 = time.perf_counter()
        frame()
        t_fft = time.perf_counter() - t0
        self.end()
        # Direct cost is proportional to the output pixels, so it is timed on a part of the
        # frame and scaled. Timing it on the full frame twice cost ~20 s per run for 314 px
        # SR kernels (~10 s a frame); a warm-up already far slower than FFT decides.
        h = min(self.H, max(self.H // 4, 4 * self.kh))
        w = self.W if self.kw <= 64 else min(self.W, max(self.W // 4, 4 * self.kw))
        part = x[:h, :w].contiguous()
        fwd, adj = self._direct_kernel(True, 0, 0), self._direct_kernel(False, 0, 0)

        def direct():
            t = time.perf_counter()
            p = self._direct(part, fwd)
            self._direct(p, adj)
            self._direct(p, adj)
            sync()
            return (time.perf_counter() - t) * (self.H * self.W) / (h * w)

        t_direct = direct()
        if t_direct < 3.0 * t_fft:               # close: time it again, warmed up
            t_direct = direct()
        pick = t_fft < t_direct
        status_cb(f"MFDeconv: {self.kh}x{self.kw} kernels: FFT {1000 * channels * t_fft:.0f} ms vs direct "
                  f"{1000 * channels * t_direct:.0f} ms per frame -> {'FFT' if pick else 'direct'}")
        return pick


def add_frame(torch, conv, x, num, den, fidx, y, *, r, weight_map, delta, per_pixel_huber, var, mask,
              delta_scale=None, hide=None, auto_cache=None, auto_renew=False, damp=0.0, down=None, up=None):
    """Add frame `fidx` to the update's numerator and denominator (num, den: changed in place).

    y: the frame, NumPy (H,W) or (C,H,W). var(c): its noise variance for channel c, or the
    whole map for c = None; None where the run has no variance maps. mask, hide, delta_scale:
    weights on the frame's own grid. down(t, r), up(t, r): between the super-resolution grid
    of x and the frame's.

    The weights of a channel need only that channel, unless they rest on one robust scale
    for the whole frame: no variance map, or a Huber limit that is not per pixel. Then the
    predictions of every channel are made first.
    """
    X, N, D = _stacked(x), _stacked(num), _stacked(den)
    C = int(X.shape[0])
    flat = y.ndim == 2

    def on_device(a):
        return torch.as_tensor(a, dtype=X.dtype, device=X.device)

    def weigh(yt, pred, v, pick):
        d, scale = delta, pick(delta_scale)
        if auto_cache is not None and not (per_pixel_huber and v is not None):
            if auto_cache[fidx] is None or auto_renew:
                res = yt - pred
                mad = torch.median(torch.abs(res - torch.median(res))) + 1e-6
                auto_cache[fidx] = float((-delta) * torch.clamp(1.4826 * mad, min=1e-6).item())
            d, scale = auto_cache[fidx], None
        w = weight_map(yt, pred, d, var_map=v, mask=pick(mask), delta_scale=scale)
        return w if hide is None else w * pick(hide)

    def damped(yt, pred, v):
        # damped RL (White 1994): residuals already within ~damp sigma stop driving the
        # update (y -> pred + G*(y - pred))
        if damp <= 0 or v is None:
            return yt
        u = torch.clamp((yt - pred) ** 2 / (v * (damp ** 2)), max=1.0)
        return pred + (u ** 9) * (10.0 - 9.0 * u) * (yt - pred)

    def predict(c):
        p = conv.forward(X, fidx, c)
        return down(p, r) if r > 1 else p

    def back(buf, w, t, c):
        a = w * t
        buf[c].add_(conv.adjoint(up(a, r) if r > 1 else a, fidx, c))

    together = C > 1 and (var is None or (delta < 0 and not per_pixel_huber))
    if together:
        pred = torch.stack([predict(c) for c in range(C)])
        v = None if var is None else var(None)
        yt = damped(on_device(y), pred, v)
        w = weigh(yt, pred, v, lambda t: t)
        for c in range(C):
            back(N, w[c], yt[c], c)
            back(D, w[c], pred[c], c)
        return
    for c in range(C):
        pred = predict(c)
        v = None if var is None else var(c)
        yt = damped(on_device(y if flat else y[c]), pred, v)
        w = weigh(yt, pred, v, lambda t: plane(t, c))
        del v
        back(N, w, yt, c)
        del yt
        back(D, w, pred, c)
        del w, pred


def finish_iteration(torch, x, num, den, u_prev, rstop, it, *, max_iters, min_iters, kappa, relax, eps,
                     paper_stop, paper_tol, early, status_cb, shrink=None, lift=None):
    """The end of iteration `it`: the clipped update num/den, the stop test, the new image.

    num, den and u_prev (the last clipped update; None on the first iteration) are reused
    as work space, so the caller takes back all four buffers. shrink(x_c), lift(new_c, c):
    an engine's own experiments on a channel. Returns (x, num, den, u_prev, stop).
    """
    X, N, D = _stacked(x), _stacked(num), _stacked(den)
    U = _stacked(u_prev) if (paper_stop and u_prev is not None) else None
    frozen = rstop is not None and rstop.freeze_map() is not None
    hi, lo = kappa * (1.0 - 1e-6), (1.0 / kappa) * (1.0 + 1e-6)
    sums, du_sum, du_n = {}, 0.0, 0
    for c in range(int(X.shape[0])):
        u, d = N[c], D[c]
        # before d.add_(eps), or it is always False
        neutral = (d.abs() < 1e-12) & (u.abs() < 1e-12)
        d.add_(eps)
        u.div_(d)
        u[neutral] = 1.0                         # no data: no update
        if shrink is not None:
            u.div_(shrink(X[c]))
        u.clamp_(1.0 / kappa, kappa)
        if frozen:
            # stopped regions keep their state: u -> 1 there (soft edges)
            run = 1.0 - rstop.freeze_plane(c)
            u.sub_(1.0).mul_(run).add_(1.0)
            if rstop.changed and U is not None:
                # measure like with like where a region has just stopped
                U[c].sub_(1.0).mul_(run).add_(1.0)
            del run
        d.copy_(X[c]).mul_(u).clamp_(min=0.0)    # den now holds the new image
        if lift is not None:
            d.add_(lift(d, c))
        if U is not None:
            # A pixel held at the kappa clamp repeats its update, so u_k/u_k-1 = 1 though
            # it still moves by kappa each step: count it at |u - 1|. Without this an r = 2
            # run at kappa 1.05 (every pixel clamped) "converged" at iteration 3.
            du = (u / U[c]).sub_(1.0).abs_()
            clamped = (u >= hi) | (u <= lo)
            du = torch.where(clamped, torch.maximum(du, torch.abs(u - 1.0)), du)
            del clamped
            if rstop is not None:
                rstop.add_crits(sums, du, ~neutral, c)
            else:
                eff = (~neutral).to(du.dtype)
                du_sum += float((du * eff).sum())
                du_n += int((~neutral).sum())
                del eff
            del du
        del neutral, u, d

    stop = False
    if paper_stop:
        # Sukurdeep et al. 2025, App. C: mean |u_k/u_k-1 - 1| over pixels with data
        if rstop is not None:
            crits, msgs, stop = rstop.step(it, crits=None if U is None else rstop.mean_crits(sums))
            if U is not None:
                status_cb(rstop.line(it, max_iters, crits))
            for m in msgs:
                status_cb(f"MFDeconv iter {it}: {m}")
        elif U is not None:
            crit = du_sum / du_n if du_n else 0.0
            status_cb(f"MFDeconv iter {it}/{max_iters}: mean|u_k/u_k-1 - 1| = {crit:.3e} (stop below {paper_tol:.0e})")
            stop = (it >= min_iters) and (crit < paper_tol)
    else:
        # only this rule reads the medians; each sorts the image in ~6 buffers of its size
        um = float(torch.median(torch.abs(num - 1.0)))
        rc = float(torch.median(torch.abs(den - x)) / (torch.median(torch.abs(x)) + 1e-8))
        stop = early.step(it, max_iters, um, rc)
    if stop:
        return den, num, None, u_prev, True
    x.mul_(1.0 - relax).add_(den.mul_(relax))
    if paper_stop:                               # this update is the next one's u_prev
        num, u_prev = (torch.empty_like(num) if u_prev is None else u_prev), num
    return x, num, den, u_prev, False
