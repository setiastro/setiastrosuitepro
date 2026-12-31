# src/setiastro/saspro/stacking_rgb_align.py
"""Colour-channel alignment for one-shot-colour stacks (Stacking Suite).

Red and blue land a little off green for two reasons, and they need different
fixes:

* Lateral colour from the lens or corrector. Fixed to the optics, radial, the
  same in every frame. Registration hardly moves it, so the master carries it
  just as each frame does, at far better signal to noise. One RGB Align EDGE fit
  on the master removes it ("master").
* Atmospheric dispersion. It grows as the target sinks and turns with the
  parallactic angle, so it changes all night. The master holds its average plus
  the spread around it; the average is a shift the master fit removes, the
  spread is a colour smear no warp of the master can undo. "frames" measures a
  shift of red and blue against green on every frame and folds it into that
  frame's registration warp, so each channel is still resampled once. The
  master pass then runs as well, for the lens part.

Settings key `stacking/rgb_align_mode`: "off", "master" (default) or "frames".
Colour (3-channel) data only; mono frames and masters are left alone.

The per-frame part runs inside registration's worker processes
(star_alignment._finalize_write_job), so this module imports only numpy and cv2
at the top. The master part uses RGB Align's own engine
(tool_cores/_rgb_align_engine.RGBAligner, model "edge-sep").
"""
from __future__ import annotations

import numpy as np

SETTINGS_KEY = "stacking/rgb_align_mode"
MODES = ("off", "master", "frames")
DEFAULT_MODE = "master"

# Aligned-frame header cards for the per-frame shift (FITS keys <= 8 chars).
# Drizzle reads them back: it places the frame's ORIGINAL pixels, so it has to
# move red and blue by the same amounts the registration warp did.
_CARDS = (("SASRGBRX", 0, 0, "Red x shift vs green (px, this frame)"),
          ("SASRGBRY", 0, 1, "Red y shift vs green (px, this frame)"),
          ("SASRGBBX", 2, 0, "Blue x shift vs green (px, this frame)"),
          ("SASRGBBY", 2, 1, "Blue y shift vs green (px, this frame)"))
_CARD_N = "SASRGBN"
# The same shift measured on the frame's raw CFA samples (CFA drizzle): a
# colour-difference debayer such as RCD builds red and blue partly from green,
# which pulls their star centres toward green (measured on Dwarf M31 subs: a
# night's 0.52 px dispersion swing read as 0.07 px after RCD). Drizzle deposits
# the raw samples, so it needs the shift they really have.
_CFA_CARDS = (("SASCFARX", 0, 0, "Red x shift vs green, raw CFA samples (px)"),
              ("SASCFARY", 0, 1, "Red y shift vs green, raw CFA samples (px)"),
              ("SASCFABX", 2, 0, "Blue x shift vs green, raw CFA samples (px)"),
              ("SASCFABY", 2, 1, "Blue y shift vs green, raw CFA samples (px)"))

# A measured shift larger than this is not dispersion: treated as a failed
# measurement and not applied.
MAX_FRAME_SHIFT_PX = 20.0
MIN_STARS = 15


def mode_from_settings(settings) -> str:
    try:
        v = str(settings.value(SETTINGS_KEY, DEFAULT_MODE) or DEFAULT_MODE).strip().lower()
    except Exception:
        v = DEFAULT_MODE
    return v if v in MODES else DEFAULT_MODE


def is_colour(img) -> bool:
    a = np.asarray(img) if img is not None else None
    return a is not None and a.ndim == 3 and a.shape[2] == 3


# ─────────────────────────────────────────────────────────────────────────────
# Per frame: measure, then fold into the registration transform
# ─────────────────────────────────────────────────────────────────────────────
def _robust_sigma(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    if v.size < 16:
        return 0.0
    med = float(np.median(v))
    return 1.4826 * float(np.median(np.abs(v - med)))


def _fit_shift_and_scale(d: np.ndarray, p: np.ndarray):
    """d (N,2) channel-minus-green offsets at p (N,2) positions from the frame
    centre. Fits d = s + k * p (a shift plus a radial scale: dispersion plus the
    lens's lateral colour), clipping outliers. Returns (s, k, rms, n_kept)."""
    keep = np.ones(len(d), bool)
    s, k, rms = np.zeros(2), 0.0, 0.0
    for _ in range(5):
        n = int(keep.sum())
        if n < MIN_STARS:
            return None
        A = np.zeros((2 * n, 3))
        A[:n, 0] = 1.0
        A[n:, 1] = 1.0
        A[:n, 2] = p[keep, 0]
        A[n:, 2] = p[keep, 1]
        b = np.concatenate([d[keep, 0], d[keep, 1]])
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        s, k = sol[:2], float(sol[2])
        r = np.hypot(d[:, 0] - (s[0] + k * p[:, 0]), d[:, 1] - (s[1] + k * p[:, 1]))
        rms = float(np.median(r[keep]))
        lim = max(3.0 * 1.4826 * rms, 0.05)
        new = r < lim
        if np.array_equal(new, keep):
            break
        keep = new
    n = int(keep.sum())
    if n < MIN_STARS:
        return None
    return s, k, rms, n


def measure_channel_shifts(img, *, max_stars: int = 400, box: int = 10):
    """Where red and blue sit against green on one frame, from its stars.

    Bright, isolated, unclipped stars are found in green; each one's centre is
    measured in all three channels with an iterated Gaussian-windowed centroid
    on a local-background-subtracted cut-out. The offsets are fitted as a shift
    plus a radial scale about the frame centre, so an uneven spread of stars
    does not let the lens's radial colour lean on the shift.

    Returns (result, note). result is None when nothing usable was measured,
    else {"R": (sx, sy), "B": (sx, sy), "kR": k, "kB": k, "n": stars,
    "rms": px}: the shift (px) of that channel's content against green, in this
    frame's own pixels.
    """
    import cv2
    a = np.asarray(img)
    if a.ndim != 3 or a.shape[2] != 3:
        return None, "not a 3-channel frame"
    H, W = a.shape[:2]
    if H < 4 * box or W < 4 * box:
        return None, "frame too small"

    # Stars are found on green, 2x2-binned on a big frame (the full-frame passes
    # were most of the time: 1.3 s on 26 MP); their centres are measured on
    # full-resolution cut-outs below.
    G = a[..., 1]
    b = 2 if H * W > 4_000_000 else 1
    if b > 1:
        Gs = cv2.resize(np.ascontiguousarray(G, dtype=np.float32), (W // b, H // b),
                        interpolation=cv2.INTER_AREA)
    else:
        Gs = np.ascontiguousarray(G, dtype=np.float32)
    Gs = np.nan_to_num(Gs, nan=0.0, posinf=0.0, neginf=0.0)
    sub = Gs[::4, ::4]
    sub = sub[sub != 0.0]
    if sub.size < 1000:
        return None, "almost no data in green"
    med = float(np.median(sub))
    sig = _robust_sigma(sub)
    if not sig > 0.0:
        return None, "green has no measurable noise"

    sm = cv2.GaussianBlur(Gs, (0, 0), 1.2 / b)
    kb = box // b
    mx = cv2.dilate(sm, np.ones((2 * kb + 1, 2 * kb + 1), np.uint8))
    pk = (sm >= mx) & (sm > med + 12.0 * sig)
    m = (box + 2) // b + 1
    pk[:m, :] = False
    pk[-m:, :] = False
    pk[:, :m] = False
    pk[:, -m:] = False
    ys, xs = np.nonzero(pk)
    if ys.size < MIN_STARS:
        return None, f"{ys.size} stars found in green"
    order = np.argsort(sm[ys, xs])[::-1][: 4 * max_stars]
    ys, xs = ys[order], xs[order]
    if b > 1:
        # the brightest full-resolution green pixel of each 2x2 block
        ys, xs = ys * b, xs * b
        blk = np.nan_to_num(np.stack([G[ys, xs], G[ys, xs + 1], G[ys + 1, xs], G[ys + 1, xs + 1]], 1))
        j = np.argmax(blk, axis=1)
        ys, xs = ys + (j // 2), xs + (j % 2)

    off = np.arange(-box, box + 1)
    cut = a[(ys[:, None, None] + off[None, :, None]),
            (xs[:, None, None] + off[None, None, :]), :].astype(np.float32)   # (N, k, k, 3)
    ok = np.isfinite(cut).all(axis=(1, 2, 3)) & (cut != 0.0).all(axis=(1, 2, 3))

    yy, xx = np.meshgrid(off.astype(np.float64), off.astype(np.float64), indexing="ij")
    rr = np.hypot(yy, xx)
    ring = rr >= box - 1.5
    bg = np.median(cut[:, ring, :], axis=1)                     # (N, 3)
    cs = cut - bg[:, None, None, :]

    # clipped: a flat top (several pixels at the cut-out's maximum) in any channel
    peak = cs.max(axis=(1, 2))                                  # (N, 3)
    near = (cs >= 0.98 * peak[:, None, None, :]).sum(axis=(1, 2))
    ok &= (near < 4).all(axis=1)

    # enough signal in red and blue too
    for c in (0, 2):
        sc = np.nan_to_num(np.asarray(a[::7, ::7, c], dtype=np.float32))
        sc = sc[sc != 0.0]
        sgc = _robust_sigma(sc) if sc.size >= 1000 else 0.0
        if not sgc > 0.0:
            return None, "a colour channel has no measurable noise"
        ok &= peak[:, c] > 8.0 * sgc

    idx = np.nonzero(ok)[0][:max_stars]
    if idx.size < MIN_STARS:
        return None, f"{idx.size} usable stars"
    cs = cs[idx].astype(np.float64)
    ys, xs = ys[idx], xs[idx]

    # window width from green's second moment (brightest 50)
    g = np.clip(cs[:50, :, :, 1], 0.0, None) * (rr <= 6.0)
    m2 = (g * rr ** 2).sum(axis=(1, 2)) / np.maximum(g.sum(axis=(1, 2)), 1e-12)
    sw = float(np.clip(np.sqrt(np.median(m2) / 2.0), 0.7, 4.0))

    cen = np.zeros((idx.size, 3, 2))
    inner = rr <= max(3.0, 2.0 * sw)
    for c in range(3):
        I = cs[:, :, :, c]
        Ip = np.clip(I, 0.0, None) * inner
        tot = np.maximum(Ip.sum(axis=(1, 2)), 1e-12)
        cx = (Ip * xx).sum(axis=(1, 2)) / tot
        cy = (Ip * yy).sum(axis=(1, 2)) / tot
        for _ in range(12):
            w = np.exp(-((xx[None] - cx[:, None, None]) ** 2 + (yy[None] - cy[:, None, None]) ** 2)
                       / (2.0 * sw * sw))
            Iw = I * w
            tw = Iw.sum(axis=(1, 2))
            tw = np.where(np.abs(tw) < 1e-12, 1e-12, tw)
            dx = (Iw * (xx[None] - cx[:, None, None])).sum(axis=(1, 2)) / tw
            dy = (Iw * (yy[None] - cy[:, None, None])).sum(axis=(1, 2)) / tw
            cx = np.clip(cx + 2.0 * dx, -box + 1.0, box - 1.0)
            cy = np.clip(cy + 2.0 * dy, -box + 1.0, box - 1.0)
            if float(np.max(np.abs(dx))) < 1e-4 and float(np.max(np.abs(dy))) < 1e-4:
                break
        cen[:, c, 0], cen[:, c, 1] = cx, cy

    p = np.stack([xs + cen[:, 1, 0] - (W - 1) / 2.0,
                  ys + cen[:, 1, 1] - (H - 1) / 2.0], axis=1)
    out = {"n": int(idx.size)}
    rms_all = []
    for c, name in ((0, "R"), (2, "B")):
        d = cen[:, c, :] - cen[:, 1, :]
        fit = _fit_shift_and_scale(d, p)
        if fit is None:
            return None, f"{name}: too few stars agree"
        s, kk, rms, n = fit
        if not np.all(np.isfinite(s)) or float(np.hypot(*s)) > MAX_FRAME_SHIFT_PX:
            return None, f"{name}: shift {s[0]:+.2f}, {s[1]:+.2f} px is not believable"
        out[name] = (float(s[0]), float(s[1]))
        out["k" + name] = float(kk)
        out["n"] = min(out["n"], int(n))
        rms_all.append(rms)
    out["rms"] = float(max(rms_all))
    return out, f"{out['n']} stars"


def describe_shifts(sh: dict, shape) -> str:
    """One log line: the shifts, and the lens part at the frame corner."""
    H, W = shape[:2]
    rc = 0.5 * float(np.hypot(W, H))
    return ("R {0:+.2f},{1:+.2f} B {2:+.2f},{3:+.2f} px; lens colour at the corner "
            "R {4:+.2f} B {5:+.2f} px; {6} stars, rms {7:.3f} px").format(
        sh["R"][0], sh["R"][1], sh["B"][0], sh["B"][1],
        sh.get("kR", 0.0) * rc, sh.get("kB", 0.0) * rc, sh.get("n", 0), sh.get("rms", 0.0))


def channel_shift_list(sh) -> list | None:
    """[(sx, sy)] for channels 0, 1, 2 (green is 0, 0), or None."""
    if not sh:
        return None
    try:
        return [tuple(map(float, sh["R"])), (0.0, 0.0), tuple(map(float, sh["B"]))]
    except Exception:
        return None


def shift_3x3(s) -> np.ndarray:
    """The translation that takes a green position to where this channel's
    content of it sits: T(+s). Registration's forward matrix M (frame -> ref)
    becomes M @ T(-s) for that channel: out_c(y) = ch_c(M^-1 y + s)."""
    T = np.eye(3)
    T[0, 2], T[1, 2] = -float(s[0]), -float(s[1])
    return T


def compose_affine(A2x3, s) -> np.ndarray:
    A = np.vstack([np.asarray(A2x3, np.float64).reshape(2, 3), [0.0, 0.0, 1.0]])
    return (A @ shift_3x3(s))[:2, :]


def compose_3x3(M3x3, s) -> np.ndarray:
    return np.asarray(M3x3, np.float64).reshape(3, 3) @ shift_3x3(s)


def write_cards(hdr, sh, *, cfa: bool = False) -> None:
    """The shift on an aligned frame's header: the frame's own pixels, or
    (cfa=True) its raw CFA samples. Writing the frame's own clears both."""
    cards = _CFA_CARDS if cfa else _CARDS
    if not cfa:
        clear_cards(hdr)
    if not sh:
        return
    for key, ch, ax, comment in cards:
        v = sh["R" if ch == 0 else "B"][ax]
        hdr[key] = (round(float(v), 5), comment)
    if not cfa:
        hdr[_CARD_N] = (int(sh.get("n", 0)), "Stars behind the colour shift (SASpro)")


def clear_cards(hdr) -> None:
    for key in [c[0] for c in _CARDS] + [_CARD_N] + [c[0] for c in _CFA_CARDS]:
        try:
            if key in hdr:
                del hdr[key]
        except Exception:
            pass


def read_cards(hdr, *, cfa: bool = False) -> list | None:
    """[(sx, sy)] per channel from an aligned frame's header, or None.
    cfa=True: the raw-CFA-sample shift, else the frame's own when that is
    all the header has."""
    for cards in ((_CFA_CARDS, _CARDS) if cfa else (_CARDS,)):
        try:
            if hdr is None or cards[0][0] not in hdr:
                continue
            v = [float(hdr[key]) for key, *_ in cards]
        except Exception:
            continue
        return [(v[0], v[1]), (0.0, 0.0), (v[2], v[3])]
    return None


def densify_cfa(sparse) -> np.ndarray:
    """Bilinear fill of a sparse CFA colour frame (0.0 where a channel has no
    sample): each channel is the weighted mean of its own samples in the 3x3
    around a pixel. Symmetric, so it moves no star centre; for measuring."""
    import cv2
    a = np.asarray(sparse, dtype=np.float32)
    k = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32)
    out = np.zeros_like(a)
    for c in range(a.shape[2]):
        v = np.ascontiguousarray(np.nan_to_num(a[..., c], nan=0.0, posinf=0.0, neginf=0.0))
        m = (v != 0).astype(np.float32)
        num = cv2.filter2D(v, -1, k, borderType=cv2.BORDER_CONSTANT)
        den = cv2.filter2D(m, -1, k, borderType=cv2.BORDER_CONSTANT)
        np.divide(num, den, out=out[..., c], where=den > 0)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Master: RGB Align's EDGE fit
# ─────────────────────────────────────────────────────────────────────────────
def _pair_offsets(pairs):
    try:
        src, dst = pairs
        d = np.asarray(dst, np.float64).reshape(-1, 2) - np.asarray(src, np.float64).reshape(-1, 2)
        return np.hypot(d[:, 0], d[:, 1])
    except Exception:
        return None


def _model_corner_disp(kind, X, shape):
    """Largest move of the frame corners and centre under a matrix model, or None."""
    H, W = shape[:2]
    pts = np.array([[0, 0], [W - 1, 0], [0, H - 1], [W - 1, H - 1], [(W - 1) / 2, (H - 1) / 2]], np.float64)
    try:
        M = np.asarray(X, np.float64)
    except Exception:
        return None
    if M.shape == (2, 3):
        M = np.vstack([M, [0, 0, 1]])
    if M.shape != (3, 3):
        return None
    q = np.c_[pts, np.ones(len(pts))] @ M.T
    q = q[:, :2] / q[:, 2:3]
    return float(np.max(np.hypot(*(q - pts).T)))


def _mask_moved_edges(src: np.ndarray, out: np.ndarray, grow: int = 3) -> np.ndarray:
    """0.0 is no-data. Where any channel of the input or the result is
    no-data, all three are, and that edge grows by `grow` px so the resampling
    taper of a moved channel along it goes too. Without this a moved red or
    blue edge leaves coloured fringes along the master's border."""
    import cv2
    top = float(np.finfo(np.float32).max)
    good = None
    for im in (src, out):       # finite and not 0.0 in all three channels, in OpenCV: 2 s -> 0.2 s on 26 MP
        for m in (cv2.inRange(im, (-top,) * 3, (top,) * 3),
                  cv2.inRange(cv2.compare(im, (0.0, 0.0, 0.0, 0.0), cv2.CMP_NE), (255,) * 3, (255,) * 3)):
            good = m if good is None else cv2.bitwise_and(good, m)
    good = good != 0
    if good.all():
        return out
    g = cv2.erode(good.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=int(grow),
                  borderType=cv2.BORDER_CONSTANT, borderValue=1).astype(bool)
    out = np.array(out, copy=True)
    out[~g] = 0.0
    return out


def align_master(img, progress=None):
    """RGB Align EDGE on a colour master. Returns (aligned, lines) where lines
    describe what was fitted, for the log and the header. Raises RuntimeError
    when it can't be done or the fit is not believable; the caller keeps the
    master as stacked."""
    import cv2
    from setiastro.saspro.tool_cores import _rgb_align_engine as eng
    a = np.asarray(img)
    if not is_colour(a):
        raise RuntimeError("not a 3-channel master")
    a = np.ascontiguousarray(a, dtype=np.float32)
    al = eng.RGBAligner(a, "edge-sep", sep_sigma=3.0)
    if callable(progress):
        al.progress_cb = lambda pct, msg: progress(msg)
    try:
        out = al.align()
    except Exception as e:      # "Too few stars to align Red to Green." and the like
        raise RuntimeError(str(e) or type(e).__name__)
    out = np.asarray(out, dtype=np.float32)
    if out.shape != a.shape or not (cv2.checkRange(out) or np.isfinite(out[np.isfinite(a)]).all()):
        raise RuntimeError("the aligned master is not usable")

    H, W = a.shape[:2]
    diag = float(np.hypot(W, H))
    lines = []
    for name, xf, pairs in (("Red", al.r_xform, al.r_pairs), ("Blue", al.b_xform, al.b_pairs)):
        kind, X = (xf if isinstance(xf, tuple) and len(xf) == 2 else (str(xf), None))
        offs = _pair_offsets(pairs)
        corner = _model_corner_disp(kind, X, a.shape)
        p95 = float(np.percentile(offs, 95)) if offs is not None and offs.size else None
        if corner is not None and p95 is not None and corner > max(3.0 * p95 + 2.0, 0.01 * diag):
            raise RuntimeError(
                f"{name}: the {kind} fit moves the frame up to {corner:.1f} px while its stars "
                f"are at most {p95:.1f} px off; not used")
        txt = f"{name}: {kind}"
        if offs is not None and offs.size:
            txt += (f" from {offs.size} star pairs, offsets median {float(np.median(offs)):.2f} px, "
                    f"95% {p95:.2f} px")
        if corner is not None:
            txt += f", largest move {corner:.2f} px"
        lines.append(txt)
    return _mask_moved_edges(a, out), lines


def run_off_gui_thread(fn):
    """fn() on a worker thread while a local event loop keeps the window
    painting, when called on the GUI thread; a plain call otherwise (worker
    thread, no QApplication: the command line)."""
    try:
        from PyQt6.QtCore import QCoreApplication, QEventLoop, QThread
    except Exception:
        return fn()
    app = QCoreApplication.instance()
    if app is None or QThread.currentThread() is not app.thread():
        return fn()

    class _T(QThread):
        def __init__(self):
            super().__init__(None)
            self.out = None
            self.err = None

        def run(self):
            try:
                self.out = fn()
            except BaseException as e:      # noqa: BLE001 - re-raised on the caller's thread
                self.err = e

    from setiastro.saspro.thread_keeper import start_owned_thread
    t = _T()
    loop = QEventLoop()
    t.finished.connect(loop.quit)
    start_owned_thread(t)
    if t.isRunning():
        loop.exec()
    else:
        t.wait()
    if t.err is not None:
        raise t.err
    return t.out
