# Copyright (c) 2026 Franklin Marek / SetiAstro (www.setiastro.com)
# Part of SetiAstro Suite Pro, licensed under the GNU GPL v3.
"""Pixel measurements behind Blink's frame analysis (2026-12-20).

Run once per frame in Blink's metrics pass, on the 1:2 stretched frame the
star measurement already uses. Qt-free. Blink_frame_rules judges the numbers.

Autocorrelation of the star field (tracking and doubled stars)
  The background is removed, only star pixels are kept and very bright stars
  are capped, so every star counts about the same. The autocorrelation then
  shows the AVERAGE star. Coma and tilt point different ways across the field
  and average out; a tracking error drags every star the same way and does
  not. Two numbers come out:
    ridge     axis ratio of the autocorrelation above 10 % of its peak:
              1.0-1.2 on good frames, 2-5 on trailed ones (Frank's IC 2169
              L 0103: 4.6), 1.3-1.8 for slightly oval stars
    side peak how far a second peak rises again after a dip (prominence):
              a doubled frame (guider jump, wind) shows the second image as
              a separate peak; 0.006-0.016 on normal frames, 0.11 on L 0098.
              A trail gives a ridge that falls steadily, never a second peak.

Satellite / plane trails
  On a 1024 px copy: whole-line Hough votes on a low threshold (faint trails),
  plus the segment finder of the first detector (bright short pieces), then
  every candidate is checked along its length (a 3 px band against bands 4-6
  px to each side); the longest run above 0.8 sigma, smoothed over 15 px, has
  to cover 22 % of the short side. Diffraction spikes (short, axis-aligned,
  through a bright star) and lines hugging the frame border are dropped here.
  Over the whole set (real_trails): lines that recur in the same place in 3+
  frames (the sensor's own) and amp-glow edge rays are dropped, and 4+
  parallel lines, most of them shorter than half the frame, are every star
  dragged the same way: a tracking failure, not trails. On Frank's archive
  the only two such frames (SNR G082 OIII 0078, SII 0063) are both that.
  On Frank's 3,120-frame benchmark: 26 of the first detector's 27 trails, plus
  about 30 faint ones it missed; his IC 2169 G 0055 trail (2 sigma per pixel).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

# autocorrelation
ACF_LAG = 48            # 1:2 px of lag examined each way
ACF_CROP = 2048         # centre crop measured (1:2 px)
ACF_STAR_SIGMA = 3.0
# trails
THUMB_LONG = 1024
STAR_SIGMA = 6.0
BIN_SIGMA = 1.5
MIN_FRAC = 0.22
RUN_SIG = 0.8
RUN_SMOOTH = 15
SHOW_SIG = 0.4          # the highlight follows the trail down to this
SHOW_GAP = 25           # thumbnail px of weaker trail it may bridge
SPIKE_FRAC = 0.35
MAX_CAND = 120


# ----------------------------------------------------------------------
# autocorrelation
# ----------------------------------------------------------------------
def _star_field(img: np.ndarray) -> np.ndarray:
    bg = cv2.GaussianBlur(img, (0, 0), 8)
    r = img - bg
    sub = r[::4, ::4]
    s = 1.4826 * float(np.median(np.abs(sub - np.median(sub))))
    r = np.clip(r, 0, None)
    r[r < ACF_STAR_SIGMA * s] = 0
    nz = r[r > 0]
    if nz.size == 0:
        return r
    hi = float(np.percentile(nz, 99.5))
    return np.minimum(r, hi)


def _acf(r: np.ndarray) -> np.ndarray | None:
    c = r - float(r.mean())
    h, w = c.shape
    L = ACF_LAG
    H, W = cv2.getOptimalDFTSize(h + L), cv2.getOptimalDFTSize(w + L)
    pad = np.zeros((H, W), np.float32)
    pad[:h, :w] = c
    F = cv2.dft(pad)                    # packed real spectrum: half the work
    a = cv2.idft(cv2.mulSpectrums(F, F, 0, conjB=True),
                 flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
    a = np.roll(np.roll(a, L, 0), L, 1)[:2 * L + 1, :2 * L + 1]
    if not a[L, L] > 0:
        return None
    return (a / a[L, L]).astype(np.float32)


def _blob(a: np.ndarray, thr: float) -> np.ndarray:
    L = ACF_LAG
    _, lab = cv2.connectedComponents((a > thr).astype(np.uint8))
    return lab == lab[L, L]


def _moments(a: np.ndarray, mask: np.ndarray, base: float):
    L = ACF_LAG
    yy, xx = np.mgrid[-L:L + 1, -L:L + 1]
    wgt = np.where(mask, a - base, 0.0)
    m = float(wgt.sum())
    if m <= 0:
        return float("nan"), float("nan"), float("nan")
    mxx = float((wgt * xx * xx).sum()) / m
    myy = float((wgt * yy * yy).sum()) / m
    mxy = float((wgt * xx * yy).sum()) / m
    tr, det = mxx + myy, mxx * myy - mxy * mxy
    d = math.sqrt(max(tr * tr / 4 - det, 0.0))
    l1, l2 = tr / 2 + d, max(tr / 2 - d, 1e-6)
    return math.sqrt(l1 / l2), 0.5 * math.degrees(math.atan2(2 * mxy, mxx - myy)), math.sqrt(l1)


def acf_shape(a: np.ndarray) -> dict:
    """Ridge axis ratio and the strongest second peak of an autocorrelation."""
    L = ACF_LAG
    ridge, ang, _ = _moments(a, _blob(a, 0.1), 0.1)
    _, _, r_core = _moments(a, _blob(a, 0.5), 0.5)
    if not math.isfinite(r_core):
        r_core = 1.0
    yy, xx = np.mgrid[-L:L + 1, -L:L + 1]
    rr = np.hypot(xx, yy)
    mx = cv2.dilate(a, np.ones((3, 3), np.uint8))
    cand = (a >= mx) & (rr >= max(4.0, 2.0 * r_core)) & (rr <= L - 2)
    best = (0.0, 0, 0)
    for py, px in zip(*np.nonzero(cand)):
        dx, dy = int(px - L), int(py - L)
        n = int(math.ceil(rr[py, px])) + 1
        t = np.linspace(0.0, 1.0, n, dtype=np.float32)
        prof = cv2.remap(a, (L + dx * t)[None, :], (L + dy * t)[None, :], cv2.INTER_LINEAR)[0]
        prom = float(a[py, px] - prof.min())
        if prom > best[0]:
            best = (prom, dx, dy)
    return {"ridge": ridge, "ridge_angle": ang, "side_peak": best[0],
            "side_offset": (best[1], best[2])}


# ----------------------------------------------------------------------
# trails
# ----------------------------------------------------------------------
def _clipped_sigma(img: np.ndarray) -> float:
    v = img[::2, ::2].ravel()
    s = float(np.std(v))
    for _ in range(4):
        v = v[np.abs(v) < 3 * s + 1e-6]
        if v.size == 0:
            break
        s = float(np.std(v))
    return s


def _chord(rho, theta, W, H):
    c, s = math.cos(theta), math.sin(theta)
    pts = []
    if abs(s) > 1e-9:
        for x in (0.0, W - 1.0):
            y = (rho - x * c) / s
            if 0 <= y <= H - 1:
                pts.append((x, y))
    if abs(c) > 1e-9:
        for y in (0.0, H - 1.0):
            x = (rho - y * s) / c
            if 0 <= x <= W - 1:
                pts.append((x, y))
    if len(pts) < 2:
        return None
    pts.sort()
    if math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) < 2:
        return None
    return pts[0], pts[-1]


def _contrast(r, sig, p0, p1):
    L = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    n = max(2, int(L))
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    ux, uy = (p1[0] - p0[0]) / L, (p1[1] - p0[1]) / L
    px, py = -uy, ux
    xs = p0[0] + (p1[0] - p0[0]) * t
    ys = p0[1] + (p1[1] - p0[1]) * t

    def band(offs):
        acc = np.zeros(n, np.float32)
        for o in offs:
            acc += cv2.remap(r, (xs + o * px).reshape(1, -1).astype(np.float32),
                             (ys + o * py).reshape(1, -1).astype(np.float32),
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)[0]
        return acc / len(offs)

    c = (band((-1, 0, 1)) - 0.5 * (band((-6, -5, -4)) + band((4, 5, 6)))) / sig
    return c, xs, ys


def _longest_run(mask):
    best, start = (0, 0, 0), None
    for i, m in enumerate(np.append(mask, False)):
        if m and start is None:
            start = i
        elif not m and start is not None:
            if i - start > best[0]:
                best = (i - start, start, i)
            start = None
    return best


def _extend_run(cs, i0, i1, lo=SHOW_SIG, gap=SHOW_GAP):
    """[i0, i1) grown each way while the smoothed contrast keeps coming back
    above ``lo`` within ``gap`` samples: the whole visible trail, for the
    highlight. The run itself (and so ``frac``) is what the filters use."""
    a, b = i0, i1
    j, last = i0 - 1, i0
    while j >= 0 and last - j <= gap:
        if cs[j] > lo:
            last = j
        j -= 1
    a = last
    j, last = i1, i1 - 1
    while j < len(cs) and j - last <= gap:
        if cs[j] > lo:
            last = j
        j += 1
    b = last + 1
    return a, b


def _through_star(gray, x0, y0, x1, y1):
    n = max(2, int(math.hypot(x1 - x0, y1 - y0)))
    t = np.linspace(-0.15, 1.15, n)
    xs = np.clip(x0 + (x1 - x0) * t, 0, gray.shape[1] - 1).astype(int)
    ys = np.clip(y0 + (y1 - y0) * t, 0, gray.shape[0] - 1).astype(int)
    big = cv2.dilate(gray, np.ones((7, 7), np.uint8))
    return bool(big[ys, xs].max() >= max(240, np.percentile(gray, 99.99)))


def _par(a, b):
    return abs((a - b + 90) % 180 - 90) < 3


def thumbnail(ds: np.ndarray) -> np.ndarray:
    """8-bit copy, THUMB_LONG px on the long side (the detector's scale)."""
    h, w = ds.shape[:2]
    f = THUMB_LONG / float(max(h, w))
    if f < 1.0:
        ds = cv2.resize(ds, (max(1, int(round(w * f))), max(1, int(round(h * f)))),
                        interpolation=cv2.INTER_AREA)
    return (np.clip(ds, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def trail_lines(gray: np.ndarray) -> list[dict]:
    """Straight lines that stand out along their length (see module doc)."""
    H, W = gray.shape
    short = min(H, W)
    if short < 64:
        return []
    r = gray.astype(np.float32) - cv2.medianBlur(gray, 31).astype(np.float32)
    sig = max(_clipped_sigma(r), 1.0)

    # Stars out: round, filled components above STAR_SIGMA. A thin piece of a
    # trail (even a diagonal one, whose box is square) does not fill its box.
    b6 = (r > STAR_SIGMA * sig).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(b6, connectivity=8)
    w_, h_, a_ = st[:, 2], st[:, 3], st[:, 4]
    span = np.maximum(w_, h_)
    compact = (span <= 3) | ((span <= 2 * np.minimum(w_, h_) + 2) & (a_ >= 0.4 * w_ * h_))
    compact[0] = False
    stars = cv2.dilate(compact[lab].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0

    cand = []
    # faint: whole-line votes on a light blur above BIN_SIGMA
    sm = cv2.GaussianBlur(np.where(stars, 0.0, r).astype(np.float32), (0, 0), 1.0)
    ssig = max(_clipped_sigma(sm), 0.3)
    b = ((sm > BIN_SIGMA * ssig) & ~stars).astype(np.uint8) * 255
    p = float((b > 0).mean())
    thr = int(p * short + 8 * math.sqrt(max(p * short, 1.0)) + 0.10 * short)
    hl = cv2.HoughLines(b, 1, np.pi / 720, thr)
    if hl is not None:
        cand += [(float(l[0][0]), float(l[0][1])) for l in hl[:MAX_CAND]]
    # bright pieces: thin components at 2.5 sigma, segment Hough
    b25 = (r > 2.5 * sig).astype(np.uint8)
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(b25, connectivity=8)
    w2, h2, a2 = st2[:, 2], st2[:, 3], st2[:, 4]
    span2 = np.maximum(w2, h2)
    thin = (span2 >= 24) & (a2 <= 0.35 * w2 * h2 + 4 * span2)
    thin[0] = False
    segs = cv2.HoughLinesP(thin[lab2].astype(np.uint8) * 255, 1, np.pi / 360,
                           threshold=int(0.12 * short), minLineLength=int(MIN_FRAC * short),
                           maxLineGap=int(0.03 * short))
    if segs is not None:
        for x1, y1, x2, y2 in (s[0] for s in segs[:MAX_CAND]):
            th = math.atan2(float(x2 - x1), -float(y2 - y1))
            if th < 0:
                th += math.pi
            cand.append((float(x1 * math.cos(th) + y1 * math.sin(th)), th))

    lines = []
    kern = np.ones(RUN_SMOOTH, np.float32) / RUN_SMOOTH
    for rho, theta in cand:
        ch = _chord(rho, theta, W, H)
        if ch is None:
            continue
        c, xs, ys = _contrast(r, sig, *ch)
        cs = np.convolve(c, kern, mode="same")
        n_run, i0, i1 = _longest_run(cs > RUN_SIG)
        if n_run < MIN_FRAC * short:
            continue
        x0, y0, x1, y1 = float(xs[i0]), float(ys[i0]), float(xs[i1 - 1]), float(ys[i1 - 1])
        s0, s1 = _extend_run(cs, i0, i1)
        ang = math.degrees(math.atan2(y1 - y0, x1 - x0)) % 180
        along = W if abs(ang - 90) > 45 else H
        seg = c[i0:i1]
        lines.append({"ang": round(ang, 2), "frac": round(n_run / along, 3),
                      "length": round(n_run / short, 3),
                      "contrast": round(float(np.median(seg)), 2),
                      "axis": bool(min(ang, abs(ang - 90), 180 - ang) < 3.0),
                      "end": [int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))],
                      "show": [int(round(float(xs[s0]))), int(round(float(ys[s0]))),
                               int(round(float(xs[s1 - 1]))), int(round(float(ys[s1 - 1])))]})

    # one trail gives a fan of near-identical candidates: keep the strongest
    lines.sort(key=lambda l: -l["length"] * l["contrast"])
    kept = []
    for l in lines:
        mx_, my_ = (l["end"][0] + l["end"][2]) / 2, (l["end"][1] + l["end"][3]) / 2
        dup = False
        for k in kept:
            # Near-parallel through the same point, or lying along a stronger
            # line end to end (a bright trail's pieces can differ by 2-3 deg).
            if (abs((l["ang"] - k["ang"] + 90) % 180 - 90) < 2.0
                    and _dist_to_line(mx_, my_, k["end"]) < 8) or (
                    _dist_to_line(l["end"][0], l["end"][1], k["end"]) < 8
                    and _dist_to_line(l["end"][2], l["end"][3], k["end"]) < 8):
                dup = True
                break
        if not dup:
            kept.append(l)

    def _on_border(l):
        x0, y0, x1, y1 = l["end"]
        return ((max(y0, y1) < 8 or min(y0, y1) > H - 9) and abs(y1 - y0) < 6) or \
               ((max(x0, x1) < 8 or min(x0, x1) > W - 9) and abs(x1 - x0) < 6)

    return [l for l in kept if not _on_border(l)
            and not (l["axis"] and l["frac"] < SPIKE_FRAC and _through_star(gray, *l["end"]))]


def drop_streaks(lines: list[dict]) -> tuple[list[dict], int]:
    """(lines left, streaks). Four or more parallel lines, most of them
    shorter than half the frame, are every star dragged the same way: all of
    them are taken out, long ones too (a dragged bright star leaves a long
    line), and their number is returned. Satellite trains are parallel as
    well, but their lines are mostly long."""
    groups = [[l for l in lines if _par(l["ang"], m["ang"])] for m in lines]
    big = max(groups, key=len, default=[])
    if len(big) >= 4 and float(np.median([l["frac"] for l in big])) < 0.5:
        angs = [l["ang"] for l in big]
        return [l for l in lines if not any(_par(l["ang"], a) for a in angs)], len(big)
    return lines, 0


def _dist_to_line(px, py, end) -> float:
    x0, y0, x1, y1 = end
    L = math.hypot(x1 - x0, y1 - y0) or 1.0
    return abs((px - x0) * (y1 - y0) - (py - y0) * (x1 - x0)) / L


def same_place(l, l2) -> bool:
    """Same line over mostly the same stretch. A geostationary satellite trails
    along the same line in consecutive frames, but over a different stretch."""
    if abs((l["ang"] - l2["ang"] + 90) % 180 - 90) > 1.5:
        return False
    x0, y0, x1, y1 = l2["end"]
    L = math.hypot(x1 - x0, y1 - y0) or 1.0
    mx, my = (l["end"][0] + l["end"][2]) / 2, (l["end"][1] + l["end"][3]) / 2
    if _dist_to_line(mx, my, l2["end"]) >= 4:
        return False
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    a = sorted(((l["end"][0] - x0) * ux + (l["end"][1] - y0) * uy,
                (l["end"][2] - x0) * ux + (l["end"][3] - y0) * uy))
    return min(a[1], L) - max(a[0], 0.0) >= 0.5 * min(a[1] - a[0], L)


def edge_ray(l, shape, tol=8) -> bool:
    """Short, one end on a frame edge, leaving it within 20 deg of straight
    out: an amp-glow ray. Real short corner trails cut the corner obliquely."""
    if l["frac"] >= 0.25:
        return False
    H, W = shape
    x0, y0, x1, y1 = l["end"]
    on = []
    for x, y in ((x0, y0), (x1, y1)):
        on.append([e for e, hit in (("l", x <= tol), ("r", x >= W - 1 - tol),
                                    ("t", y <= tol), ("b", y >= H - 1 - tol)) if hit])
    if bool(on[0]) == bool(on[1]):
        return False
    edge = (on[0] or on[1])[0]
    ang = l["ang"] % 180
    off = min(ang, 180 - ang) if edge in "lr" else abs(ang - 90)
    return off < 20


def real_trails(analyses: list) -> list[dict]:
    """Per frame ``{"trails": [...], "streaks": n}``: the trails without lines
    that recur in the same place in 3 or more frames of the same size (the
    sensor's own lines) or amp-glow rays, and how many parallel streaks
    (dragged stars, drop_streaks) were found instead."""
    by_shape: dict = {}
    for i, a in enumerate(analyses):
        if a and a.get("lines") is not None:
            by_shape.setdefault(tuple(a["thumb_shape"]), []).append(i)
    out = [{"trails": [], "streaks": 0} for _ in analyses]
    for idxs in by_shape.values():
        pool = [(i, l) for i in idxs for l in analyses[i]["lines"]]
        for i in idxs:
            shape = analyses[i]["thumb_shape"]
            mine = [l for l in analyses[i]["lines"]
                    if len({j for j, l2 in pool if same_place(l, l2)}) < 3]
            left, streaks = drop_streaks(mine)
            out[i] = {"trails": [l for l in left if not edge_ray(l, shape)],
                      "streaks": streaks}
    return out


# ----------------------------------------------------------------------
def analyze_frame(ds: np.ndarray) -> dict | None:
    """Autocorrelation shape and trail candidates for one 1:2 frame in [0, 1]."""
    img = np.asarray(ds, dtype=np.float32)
    if img.ndim == 3:
        img = img.mean(axis=2)
    h, w = img.shape
    if min(h, w) < 2 * ACF_LAG + 16:
        return None
    out: dict = {}
    # centre crop with a margin for the background blur
    ch, cw = min(h, ACF_CROP), min(w, ACF_CROP)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    m = 32
    ya, xa = max(0, y0 - m), max(0, x0 - m)
    yb, xb = min(h, y0 + ch + m), min(w, x0 + cw + m)
    field = _star_field(np.ascontiguousarray(img[ya:yb, xa:xb]))
    field = field[y0 - ya:y0 - ya + ch, x0 - xa:x0 - xa + cw]
    a = _acf(field)
    if a is not None:
        out.update(acf_shape(a))
    gray = thumbnail(img)
    out["thumb_shape"] = list(gray.shape)
    out["lines"] = trail_lines(gray)
    return out


# ----------------------------------------------------------------------
# Detect Satellite Trails: a mark has to be a LINE (Frank 12-20)
#
# The satellite models also fire on cosmic rays. On Frank's IC 410 frames
# (AI5 checkpoint u4 step 3000) those marks are 31-58 px long and 4-6 px
# wide; his real trails are 1,500-7,900 px, and the shortest real piece seen
# (a trail entering at a frame edge) about 200 px. Marks that are part of a
# line at least this long are kept; the rest are dropped.
SAT_MIN_TRAIL_PX = 150
_LINE_ELONG = 3.0       # a mark only defines a direction this many times longer than wide
_LINE_MIN_DEF = 20.0    # ...and at least this long (px)
_LINE_ANGLE = math.sin(math.radians(6.0))
_LINE_COVER = 0.3       # pieces must cover this much of a group's span

# Amp-glow rays (Frank 12-20): a short straight line running in from the
# frame edge. On his IC 410 Ha_0102 the AI5 checkpoint marks one 475 px long
# from the right edge (x 7813 to the last column). Same shape test as
# edge_ray() above: within 20 deg of straight out, under a quarter of the way
# across, and the mark must reach the frame's own edge in the mask BEFORE the
# edge exclusion. That last test matters: on his G_0055 a real 200 px streak
# starts 103 px below the top edge, and the 128 px exclusion alone would have
# made it look like it came from the edge. Real trails cross the frame or cut
# a corner obliquely; real edge trails on his frames run over half way across.
# (AI4 marks the same ray in every frame but ends it 300 px short of the edge;
# the fixed-pattern map removes those.)
SAT_EDGE_ZONE_PX = 256  # an end this close to the exclusion border is a candidate
_RAY_ANGLE = math.sin(math.radians(20.0))
_RAY_FRAC = 0.25
_RAY_TOUCH = 8          # the unexcluded mark must come this close to the frame edge


def _edge_ray_side(p0, p1, ux, uy, span, shape, border, zone):
    """The frame edge ("l", "r", "t" or "b") a kept line from p0 to p1
    (direction ux, uy) would be an amp-glow ray from, or None. Shape only;
    long_trail_mask confirms it on the unexcluded mask."""
    H, W = int(shape[0]), int(shape[1])
    b = max(0, int(border))
    best = None
    for x, y in (p0, p1):
        for d, edge in ((x - b, "l"), (W - 1 - b - x, "r"),
                        (y - b, "t"), (H - 1 - b - y, "b")):
            if best is None or d < best[0]:
                best = (d, edge)
    if best is None or best[0] > zone:
        return None
    if best[1] in "lr":
        straight = abs(uy) <= _RAY_ANGLE
        across = W
    else:
        straight = abs(ux) <= _RAY_ANGLE
        across = H
    return best[1] if (straight and span < _RAY_FRAC * max(across, 1)) else None


def _touches(st_row, edge, shape, tol=_RAY_TOUCH) -> bool:
    """Does a component (cv2 stats row) reach that frame edge?"""
    H, W = int(shape[0]), int(shape[1])
    x0, y0, w, h = (int(v) for v in st_row[:4])
    return {"l": x0 <= tol, "r": x0 + w - 1 >= W - 1 - tol,
            "t": y0 <= tol, "b": y0 + h - 1 >= H - 1 - tol}[edge]


def min_trail_px(shape, setting: float = SAT_MIN_TRAIL_PX) -> float:
    """The minimum length for a frame: the setting, but never more than a
    quarter of the short side (small or heavily binned frames)."""
    try:
        short = float(min(int(shape[0]), int(shape[1])))
    except Exception:
        return float(setting)
    return float(max(1.0, min(float(setting), 0.25 * short)))


def long_trail_mask(mask: np.ndarray, min_len: float = SAT_MIN_TRAIL_PX,
                    raw_mask: np.ndarray | None = None, border: int = 0,
                    edge_zone: float = SAT_EDGE_ZONE_PX):
    """Keep only the marks of a trail mask that belong to a line at least
    ``min_len`` px long -> (kept mask, longest line in px).

    With ``raw_mask`` (the same mask before the ``border`` px edge exclusion)
    amp-glow rays are dropped as well: a line with one end near the border,
    running straight in, under a quarter of the way across, whose mark in
    ``raw_mask`` reaches the frame's own edge.

    A line is one mark that long, or several marks on one line (same
    direction, centres within a few px of it) spanning that long with the
    pieces covering at least 30 % of the span: a faint trail the mask breaks
    into pieces. Small dots on a kept line stay with it. Isolated short marks
    (cosmic rays, hot pixels) are dropped."""
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2 or not m.any():
        return np.zeros(m.shape, dtype=bool), 0.0
    n, lab, st, _cen = cv2.connectedComponentsWithStats(
        m.astype(np.uint8), connectivity=8)
    k = n - 1
    cx = np.zeros(k); cy = np.zeros(k); ux = np.ones(k); uy = np.zeros(k)
    ln = np.zeros(k); wd = np.zeros(k)
    px = np.zeros(k, np.int64); py = np.zeros(k, np.int64)
    for j in range(k):
        x0, y0, w, h = (int(v) for v in st[j + 1, :4])
        ys, xs = np.nonzero(lab[y0:y0 + h, x0:x0 + w] == j + 1)
        px[j], py[j] = int(xs[0]) + x0, int(ys[0]) + y0
        xs = xs.astype(np.float64) + x0
        ys = ys.astype(np.float64) + y0
        cx[j], cy[j] = xs.mean(), ys.mean()
        if xs.size >= 3:
            c = np.cov(np.vstack([xs - cx[j], ys - cy[j]]))
            ev, evec = np.linalg.eigh(c)
            ux[j], uy[j] = evec[0, 1], evec[1, 1]
        a = (xs - cx[j]) * ux[j] + (ys - cy[j]) * uy[j]
        b = -(xs - cx[j]) * uy[j] + (ys - cy[j]) * ux[j]
        ln[j] = float(a.max() - a.min() + 1.0)
        wd[j] = float(b.max() - b.min() + 1.0)

    defines = (ln >= _LINE_MIN_DEF) & (ln >= _LINE_ELONG * wd)
    parent = list(range(k))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    idx = np.flatnonzero(defines)
    for p in idx[np.argsort(-ln[idx])]:
        q = idx[ln[idx] <= ln[p]]
        q = q[q != p]
        if q.size == 0:
            continue
        dist = np.abs(-(cx[q] - cx[p]) * uy[p] + (cy[q] - cy[p]) * ux[p])
        tol = np.maximum(6.0, 2.0 * np.maximum(wd[p], wd[q]))
        sin = np.abs(ux[p] * uy[q] - uy[p] * ux[q])
        for j in q[(dist <= tol) & (sin <= _LINE_ANGLE)]:
            parent[find(int(j))] = find(int(p))

    groups: dict = {}
    for j in idx:
        groups.setdefault(find(int(j)), []).append(int(j))
    keep = np.zeros(n, dtype=bool)
    longest = float(ln.max()) if k else 0.0
    kept_lines = []
    raw_cc = []             # raw-mask labels, computed only if a candidate turns up

    def _is_ray(members, r, lo, hi, span) -> bool:
        edge = _edge_ray_side((cx[r] + lo * ux[r], cy[r] + lo * uy[r]),
                              (cx[r] + hi * ux[r], cy[r] + hi * uy[r]),
                              ux[r], uy[r], span, m.shape, border, edge_zone)
        if edge is None:
            return False
        if not raw_cc:
            raw = np.asarray(raw_mask, dtype=bool)
            if raw.shape != m.shape:
                return False
            _n, rl, rs, _c = cv2.connectedComponentsWithStats(
                raw.astype(np.uint8), connectivity=8)
            raw_cc.extend((rl, rs))
        rl, rs = raw_cc
        for j in members:
            lbl = int(rl[py[j], px[j]])
            if lbl > 0 and _touches(rs[lbl], edge, m.shape):
                return True
        return False
    for members in groups.values():
        r = max(members, key=lambda j: ln[j])
        t = (cx[members] - cx[r]) * ux[r] + (cy[members] - cy[r]) * uy[r]
        lo = float(np.min(t - ln[members] / 2.0))
        hi = float(np.max(t + ln[members] / 2.0))
        span = hi - lo
        cover = float(ln[members].sum()) / max(span, 1.0)
        if ln[r] >= min_len or (span >= min_len and cover >= _LINE_COVER):
            if raw_mask is not None and _is_ray(members, r, lo, hi, span):
                continue
            keep[np.asarray(members) + 1] = True
            longest = max(longest, span)
            kept_lines.append((r, lo, hi))
    if not kept_lines:
        return np.zeros(m.shape, dtype=bool), longest
    # dots and short pieces lying on a kept line, within its span
    rest = np.flatnonzero(~keep[1:])
    for r, lo, hi in kept_lines:
        if rest.size == 0:
            break
        dist = np.abs(-(cx[rest] - cx[r]) * uy[r] + (cy[rest] - cy[r]) * ux[r])
        t = (cx[rest] - cx[r]) * ux[r] + (cy[rest] - cy[r]) * uy[r]
        on = (dist <= np.maximum(6.0, 2.0 * wd[r])) & (t >= lo - 20) & (t <= hi + 20)
        keep[rest[on] + 1] = True
        rest = rest[~on]
    return keep[lab], longest
