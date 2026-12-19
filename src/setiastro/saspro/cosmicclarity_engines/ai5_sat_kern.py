# src/setiastro/saspro/cosmicclarity_engines/ai5_sat_kern.py
# SetiAstro Suite Pro -- Cosmic Clarity 5: satellite trails, the removal step's compiled inner loop.
#
# Copyright (c) 2026 Franklin Marek / SetiAstro
"""
One window of a trail's strip, compiled (numba, no GIL): the pixels of the window, the sky under them (a straight
fit through the strip's two flanks), and the trail's cross profile (the MEDIAN per fine step across the line).

ai5_sat_strip.py does this for every window of every line it fits, follows and takes out: hundreds of windows a
trail. In numpy each window is two dozen small array calls made one after another on one core; here it is one call
that releases the GIL, so the windows of a pass run side by side on a thread pool.

The arithmetic is the reference (numpy) form's, operation for operation: the same pixel order, medians as the middle
value (or the mean of the two middle values) of the sorted run, and the two flank means summed the way numpy sums a
contiguous array (in pairs, blocks of eight). ai5_sat_strip keeps the numpy form as the fallback when numba is not
there, and the two are compared bit for bit on real frames before a release.

numpy and numba only.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit


@njit(nogil=True, cache=True)
def _pairsum(a, lo, n):
    """the sum of a[lo:lo + n] in numpy's order (pairwise, eight running sums per block of up to 128)"""
    if n < 8:
        res = 0.0
        for i in range(n):
            res += a[lo + i]
        return res
    if n <= 128:
        r0 = a[lo]; r1 = a[lo + 1]; r2 = a[lo + 2]; r3 = a[lo + 3]
        r4 = a[lo + 4]; r5 = a[lo + 5]; r6 = a[lo + 6]; r7 = a[lo + 7]
        m = n - (n % 8)
        i = 8
        while i < m:
            r0 += a[lo + i]; r1 += a[lo + i + 1]; r2 += a[lo + i + 2]; r3 += a[lo + i + 3]
            r4 += a[lo + i + 4]; r5 += a[lo + i + 5]; r6 += a[lo + i + 6]; r7 += a[lo + i + 7]
            i += 8
        res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
        while i < n:
            res += a[lo + i]
            i += 1
        return res
    n2 = n // 2
    n2 -= n2 % 8
    return _pairsum(a, lo, n2) + _pairsum(a, lo + n2, n - n2)


@njit(nogil=True, cache=True)
def _npsum(a, lo, n):
    """the sum of a[lo:lo + n] as numpy's reduction makes it: pairwise within runs of 8,192, the runs added in turn"""
    res = 0.0
    i = 0
    while i < n:
        m = min(8192, n - i)
        res = res + _pairsum(a, lo + i, m)
        i += m
    return res


@njit(nogil=True, cache=True)
def _med_sorted(s, lo, n):
    """the median of the sorted run s[lo:lo + n], as np.median gives it"""
    h = lo + n // 2
    if n % 2 == 1:
        return s[h]
    return (s[h - 1] + s[h]) / 2.0


@njit(nogil=True, cache=True)
def window(res, img, M, S, unit, cx, cy, dx, dy, ua, ub, V, w_in, bw, nc, py, px, minok, minsel, want_px):
    """One window of the line through (cx, cy) along (dx, dy): the pixels with ua <= u < ub and |v| <= V that hold
    data (img != 0), of phase (py, px) when py >= 0.

    res: the picture to read (float32). unit: read it in its phase's noise units, (res - M) / S; else as it is.
    The sky is a straight fit through the two flanks (|v| > w_in); the profile P is the median per step of bw across
    |v| <= w_in (nc steps; a step with fewer than four pixels is NaN, with N = 0).

    -> (status, pixels of all phases in the window, flank noise, P, N, index, u, v, dz, ya, yb, xa, xb)
    status 0 = good; 1 = no box; 2 = fewer than minok pixels (all phases); 3 = fewer than minsel of this phase;
    4 = a flank too thin for a sky; 5 = a NaN or an infinity in the data (the caller takes the numpy form).
    index: the pixels' places in the box (row-major), handed back with u, v, dz only when want_px."""
    H, W = img.shape
    nx = -dy; ny = dx
    e = np.empty(0, np.float64); ei = np.empty(0, np.int64)
    # the box of the window's four corners
    x0 = cx + dx * ua + nx * (-V); x1 = cx + dx * ua + nx * V
    x2 = cx + dx * ub + nx * (-V); x3 = cx + dx * ub + nx * V
    y0 = cy + dy * ua + ny * (-V); y1 = cy + dy * ua + ny * V
    y2 = cy + dy * ub + ny * (-V); y3 = cy + dy * ub + ny * V
    xmin = min(min(x0, x1), min(x2, x3)); xmax = max(max(x0, x1), max(x2, x3))
    ymin = min(min(y0, y1), min(y2, y3)); ymax = max(max(y0, y1), max(y2, y3))
    xa = int(max(0.0, math.floor(xmin))); xb = int(min(float(W), math.ceil(xmax) + 1.0))
    ya = int(max(0.0, math.floor(ymin))); yb = int(min(float(H), math.ceil(ymax) + 1.0))
    if xb - xa < 4 or yb - ya < 4:
        return 1, 0, 0.0, e, e, ei, e, e, e, ya, yb, xa, xb
    cap = (yb - ya) * (xb - xa)
    u = np.empty(cap, np.float64); v = np.empty(cap, np.float64); z = np.empty(cap, np.float64)
    idx = np.empty(cap, np.int64)
    nok = 0; n = 0; wbox = xb - xa
    for y in range(ya, yb):
        fy = float(y) - cy
        for x in range(xa, xb):
            fx = float(x) - cx
            uu = fx * dx + fy * dy
            if not (uu >= ua and uu < ub):
                continue
            vv = fx * nx + fy * ny
            if not (abs(vv) <= V):
                continue
            if img[y, x] == 0:
                continue
            nok += 1
            if py >= 0 and ((y % 2) != py or (x % 2) != px):
                continue
            if unit:
                z[n] = (float(res[y, x]) - M[y % 2, x % 2]) / S[y % 2, x % 2]
            else:
                z[n] = float(res[y, x])
            u[n] = uu; v[n] = vv; idx[n] = (y - ya) * wbox + (x - xa)
            n += 1
    if nok < minok:
        return 2, nok, 0.0, e, e, ei, e, e, e, ya, yb, xa, xb
    if n < minsel:
        return 3, nok, 0.0, e, e, ei, e, e, e, ya, yb, xa, xb
    # the sky: medians and mean places of the two flanks
    nlo = 0; nhi = 0
    for i in range(n):
        if not math.isfinite(z[i]):
            return 5, nok, 0.0, e, e, ei, e, e, e, ya, yb, xa, xb
        if abs(v[i]) > w_in:
            if v[i] < 0:
                nlo += 1
            elif v[i] > 0:
                nhi += 1
    if nlo < 20 or nhi < 20:
        return 4, nok, 0.0, e, e, ei, e, e, e, ya, yb, xa, xb
    zl = np.empty(nlo, np.float64); zh = np.empty(nhi, np.float64)
    vl_ = np.empty(nlo, np.float64); vh_ = np.empty(nhi, np.float64)
    a = 0; b = 0
    for i in range(n):
        if abs(v[i]) > w_in:
            if v[i] < 0:
                zl[a] = z[i]; vl_[a] = v[i]; a += 1
            elif v[i] > 0:
                zh[b] = z[i]; vh_[b] = v[i]; b += 1
    zl.sort(); zh.sort()
    ml = _med_sorted(zl, 0, nlo); mh = _med_sorted(zh, 0, nhi)
    vl = _npsum(vl_, 0, nlo) / nlo; vh = _npsum(vh_, 0, nhi) / nhi
    dz = np.empty(n, np.float64)
    nfl = 0
    for i in range(n):
        dz[i] = z[i] - (ml + (mh - ml) * (v[i] - vl) / (vh - vl))
        if abs(v[i]) > w_in:
            nfl += 1
    fl = np.empty(nfl, np.float64)
    a = 0
    for i in range(n):
        if abs(v[i]) > w_in:
            fl[a] = dz[i]; a += 1
    fl.sort()
    m1 = _med_sorted(fl, 0, nfl)
    for i in range(nfl):
        fl[i] = abs(fl[i] - m1)
    fl.sort()
    sfl = max(1.4826 * _med_sorted(fl, 0, nfl), 1e-12)
    # the cross profile: the median of dz per step of v
    P = np.full(nc, np.nan); N = np.zeros(nc, np.float64)
    if nc > 0:
        cnt = np.zeros(nc + 1, np.int64)
        kk = np.empty(n, np.int64)
        for i in range(n):
            if abs(v[i]) <= w_in:
                k = int((v[i] + w_in) / bw)
                if k < 0:
                    k = 0
                elif k > nc - 1:
                    k = nc - 1
                kk[i] = k
                cnt[k + 1] += 1
            else:
                kk[i] = -1
        for j in range(nc):
            cnt[j + 1] += cnt[j]
        buf = np.empty(cnt[nc], np.float64)
        pos = cnt[:nc].copy()
        for i in range(n):
            k = kk[i]
            if k >= 0:
                buf[pos[k]] = dz[i]
                pos[k] += 1
        for j in range(nc):
            m = cnt[j + 1] - cnt[j]
            if m >= 4:
                seg = buf[cnt[j]:cnt[j + 1]]
                seg.sort()
                P[j] = _med_sorted(seg, 0, m); N[j] = m
    if want_px:
        return 0, nok, sfl, P, N, idx[:n].copy(), u[:n].copy(), v[:n].copy(), dz, ya, yb, xa, xb
    return 0, nok, sfl, P, N, ei, e, e, e, ya, yb, xa, xb


@njit(nogil=True, cache=True)
def wbox(img, cx, cy, dx, dy, ua, ub, V, gate, ua0, stp, nb, minok):
    """The blend weights of one window of the removal, over the window's box: the triangle along the line (1 in the
    middle of [ua, ub), 0.05 at its ends) on the pixels that hold data, and the trail's ON / OFF gate per pixel.

    -> (status, pixels in the window, weights (float32, 0 outside the window), gate (float32), ya, yb, xa, xb)
    status 0 = good; 1 = no box; 2 = fewer than minok pixels."""
    H, W = img.shape
    nx = -dy; ny = dx
    e = np.empty((0, 0), np.float32)
    x0 = cx + dx * ua + nx * (-V); x1 = cx + dx * ua + nx * V
    x2 = cx + dx * ub + nx * (-V); x3 = cx + dx * ub + nx * V
    y0 = cy + dy * ua + ny * (-V); y1 = cy + dy * ua + ny * V
    y2 = cy + dy * ub + ny * (-V); y3 = cy + dy * ub + ny * V
    xmin = min(min(x0, x1), min(x2, x3)); xmax = max(max(x0, x1), max(x2, x3))
    ymin = min(min(y0, y1), min(y2, y3)); ymax = max(max(y0, y1), max(y2, y3))
    xa = int(max(0.0, math.floor(xmin))); xb = int(min(float(W), math.ceil(xmax) + 1.0))
    ya = int(max(0.0, math.floor(ymin))); yb = int(min(float(H), math.ceil(ymax) + 1.0))
    if xb - xa < 4 or yb - ya < 4:
        return 1, 0, e, e, ya, yb, xa, xb
    wwin = np.zeros((yb - ya, xb - xa), np.float32)
    gt = np.empty((yb - ya, xb - xa), np.float32)
    hl = (ub - ua) / 2.0
    nok = 0
    for y in range(ya, yb):
        fy = float(y) - cy
        for x in range(xa, xb):
            fx = float(x) - cx
            uu = fx * dx + fy * dy
            k = int((uu - ua0) / stp)
            if k < 0:
                k = 0
            elif k > nb - 1:
                k = nb - 1
            gt[y - ya, x - xa] = gate[k]
            if not (uu >= ua and uu < ub):
                continue
            vv = fx * nx + fy * ny
            if not (abs(vv) <= V):
                continue
            if img[y, x] == 0:
                continue
            nok += 1
            wwin[y - ya, x - xa] = max(1.0 - abs((uu - ua) / hl - 1.0), 0.05)
    if nok < minok:
        return 2, nok, e, e, ya, yb, xa, xb
    return 0, nok, wwin, gt, ya, yb, xa, xb


# ---------------------------------------------------------------------------------------------------------------------
# What ai5_sat_strip does with a window once its pixels, sky and profile are there: the same steps, compiled, so that
# a whole window is one call without the GIL. Each helper repeats numpy's own arithmetic (np.interp, np.convolve with
# three weights, np.gradient, np.bincount, np.median) operation for operation.
# ---------------------------------------------------------------------------------------------------------------------

@njit(nogil=True, cache=True)
def _interp1(x, xp, fp, n, left, right):
    """np.interp for one x: xp[0 .. n) ascending"""
    if x != x:
        return x
    if x < xp[0]:
        return left
    if x > xp[n - 1]:
        return right
    hi = n - 1
    if x >= xp[hi]:
        return fp[hi]
    lo = 0
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if x >= xp[mid]:
            lo = mid
        else:
            hi = mid
    if xp[lo] == x:
        return fp[lo]
    slope = (fp[lo + 1] - fp[lo]) / (xp[lo + 1] - xp[lo])
    r = slope * (x - xp[lo]) + fp[lo]
    if r != r:
        r = slope * (x - xp[lo + 1]) + fp[lo + 1]
        if r != r and fp[lo] == fp[lo + 1]:
            r = fp[lo]
    return r


@njit(nogil=True, cache=True)
def _fill(P, N, cen, nc, Pf, Nf):
    """the steps that hold too few pixels (NaN), from their neighbours -> False when too many are empty"""
    ng = 0
    for j in range(nc):
        if math.isfinite(P[j]):
            ng += 1
    if ng < max(4, nc // 2):
        return False
    xg = np.empty(ng, np.float64); pg = np.empty(ng, np.float64); qg = np.empty(ng, np.float64)
    a = 0
    for j in range(nc):
        if math.isfinite(P[j]):
            xg[a] = cen[j]; pg[a] = P[j]; qg[a] = N[j]; a += 1
    for j in range(nc):
        Pf[j] = _interp1(cen[j], xg, pg, ng, pg[0], pg[ng - 1])
        q = _interp1(cen[j], xg, qg, ng, qg[0], qg[ng - 1])
        Nf[j] = q if q >= 1.0 else 1.0
    return True


@njit(nogil=True, cache=True)
def _smooth3(P, n, out):
    """weights 1/4, 1/2, 1/4 with the ends repeated"""
    for i in range(n):
        a = P[i - 1] if i > 0 else P[0]
        c = P[i + 1] if i < n - 1 else P[n - 1]
        out[i] = (a * 0.25 + P[i] * 0.5) + c * 0.25


@njit(nogil=True, cache=True)
def _gradient(f, n, h, out):
    """np.gradient(f, h) for n >= 2"""
    out[0] = (f[1] - f[0]) / h
    out[n - 1] = (f[n - 1] - f[n - 2]) / h
    for i in range(1, n - 1):
        out[i] = (f[i + 1] - f[i - 1]) / (2.0 * h)


@njit(nogil=True, cache=True)
def _med3(q, n, out):
    """the median of each value and its two neighbours (the ends repeated)"""
    for i in range(n):
        a = q[i - 1] if i > 0 else q[0]
        b = q[i]
        c = q[i + 1] if i < n - 1 else q[n - 1]
        if a > b:
            a, b = b, a
        if b > c:
            b, c = c, b
        if a > b:
            a, b = b, a
        out[i] = b


@njit(nogil=True, cache=True)
def _steps(v, dz, use, n, w_in, bw, nc, P, N):
    """the median of dz per step of v over the pixels marked in use (binned_raw): P NaN and N 0 where a step holds
    fewer than four"""
    cnt = np.zeros(nc + 1, np.int64)
    kk = np.empty(n, np.int64)
    for i in range(n):
        if use[i]:
            k = int((v[i] + w_in) / bw)
            if k < 0:
                k = 0
            elif k > nc - 1:
                k = nc - 1
            kk[i] = k
            cnt[k + 1] += 1
        else:
            kk[i] = -1
    for j in range(nc):
        cnt[j + 1] += cnt[j]
    buf = np.empty(cnt[nc], np.float64)
    pos = cnt[:nc].copy()
    for i in range(n):
        k = kk[i]
        if k >= 0:
            buf[pos[k]] = dz[i]
            pos[k] += 1
    for j in range(nc):
        m = cnt[j + 1] - cnt[j]
        if m >= 4:
            seg = buf[cnt[j]:cnt[j + 1]]
            seg.sort()
            P[j] = _med_sorted(seg, 0, m); N[j] = m
        else:
            P[j] = np.nan; N[j] = 0.0


@njit(nogil=True, cache=True)
def model(P, N, sfl, u, v, dz, cen, nc, bw, w_in, fwhm, follow, ua, ub):
    """The trail's light on the pixels of one window, from the window's profile (remove_line's inner part): the
    trail's own peak down to the first valley either side; a BRIGHT trail is then followed along the window
    (brightness and sideways shift per 4 px piece). -> (the window holds the trail, light per pixel)"""
    n = len(v)
    e = np.empty(0, np.float64)
    Pf = np.empty(nc, np.float64); Nf = np.empty(nc, np.float64)
    if not _fill(P, N, cen, nc, Pf, Nf):
        return False, e
    Ps = np.empty(nc, np.float64)
    _smooth3(Pf, nc, Ps)
    sP = np.empty(nc, np.float64)
    c0 = 1.2533 * sfl
    for j in range(nc):
        sP[j] = c0 / math.sqrt(Nf[j]) * 0.61
    lim = max(2.5, 0.75 * fwhm + 1.0)
    jp = 0
    best = Ps[0] if abs(cen[0]) <= lim else -np.inf
    for j in range(1, nc):
        val = Ps[j] if abs(cen[j]) <= lim else -np.inf
        if val > best:
            best = val; jp = j
    if Ps[jp] / sP[jp] < 4.5:
        return False, e
    for j in range(nc):
        if Ps[j] < 0.0:
            Ps[j] = 0.0
    keep = np.zeros(nc, np.bool_)
    keep[jp] = True
    for s_ in (-1, 1):
        j = jp; low = Ps[jp]
        while 0 <= j + s_ < nc:
            j += s_
            if Ps[j] < 1.0 * sP[j] or Ps[j] > low + 1.0 * sP[j]:
                break
            if Ps[j] < low:
                low = Ps[j]
            keep[j] = True
    pmax = -np.inf
    for j in range(nc):
        if not keep[j]:
            Ps[j] = 0.0
        if Ps[j] > pmax:
            pmax = Ps[j]
    T = np.empty(n, np.float64)
    for i in range(n):
        T[i] = _interp1(v[i], cen, Ps, nc, 0.0, 0.0)
    if not (follow and pmax > 6.0 * sfl and ub - ua >= 48):
        return True, T
    # a BRIGHT trail: follow it along the window
    stp = 4.0
    nb = int(math.ceil((ub - ua) / stp))
    g = np.empty(n, np.int64)
    inn = np.empty(n, np.bool_)
    rs = np.zeros(nb, np.float64); ts = np.zeros(nb, np.float64); npx = np.zeros(nb, np.float64)
    for i in range(n):
        k = int((u[i] - ua) / stp)
        if k < 0:
            k = 0
        elif k > nb - 1:
            k = nb - 1
        g[i] = k
        inn[i] = abs(v[i]) <= w_in
        f = 1.0 if inn[i] else 0.0
        rs[k] += (dz[i] - T[i]) * f
        ts[k] += T[i]
        npx[k] += f
    star0 = np.empty(nb, np.bool_)
    for b in range(nb):
        star0[b] = rs[b] > 0.15 * ts[b] + 3.0 * sfl * math.sqrt(npx[b] if npx[b] >= 1.0 else 1.0)
    free = np.empty(nb, np.float64); nfree = 0
    isfree = np.empty(nb, np.bool_)
    for b in range(nb):
        st = False
        for q in range(max(0, b - 2), min(nb, b + 3)):
            if star0[q]:
                st = True
        isfree[b] = not st
        if not st:
            free[nfree] = float(b); nfree += 1
    a = np.ones(nb, np.float64); sh = np.zeros(nb, np.float64)
    wgt = np.ones(n, np.float64)
    dP = np.empty(nc, np.float64)
    Tv = np.empty(n, np.float64); dTv = np.empty(n, np.float64)
    Spp = np.empty(nb, np.float64); Spd = np.empty(nb, np.float64); Sdd = np.empty(nb, np.float64)
    S1 = np.empty(nb, np.float64); S2 = np.empty(nb, np.float64)
    a1 = np.empty(nb, np.float64); d1 = np.empty(nb, np.float64)
    fa = np.empty(nb, np.float64); fd = np.empty(nb, np.float64)
    a2 = np.empty(nb, np.float64); d2 = np.empty(nb, np.float64)
    am = np.empty(nb, np.float64); dm = np.empty(nb, np.float64)
    vi = np.empty(n, np.float64); di = np.empty(n, np.float64)
    P2 = np.empty(nc, np.float64); N2 = np.empty(nc, np.float64)
    P2f = np.empty(nc, np.float64); N2f = np.empty(nc, np.float64); P2s = np.empty(nc, np.float64)
    for rnd in range(3):
        _gradient(Ps, nc, bw, dP)
        for i in range(n):
            x = v[i] - sh[g[i]]
            Tv[i] = _interp1(x, cen, Ps, nc, 0.0, 0.0)
            dTv[i] = _interp1(x, cen, dP, nc, 0.0, 0.0)
        if rnd:
            for i in range(n):
                wgt[i] = 1.0 if abs(dz[i] - a[g[i]] * Tv[i]) < 4.0 * sfl + 0.3 * a[g[i]] * Tv[i] else 0.0
        for b in range(nb):
            Spp[b] = 0.0; Spd[b] = 0.0; Sdd[b] = 0.0; S1[b] = 0.0; S2[b] = 0.0
        for i in range(n):
            k = g[i]
            Spp[k] += Tv[i] * Tv[i] * wgt[i]
            Spd[k] += Tv[i] * dTv[i] * wgt[i]
            Sdd[k] += dTv[i] * dTv[i] * wgt[i]
            S1[k] += Tv[i] * dz[i] * wgt[i]
            S2[k] += dTv[i] * dz[i] * wgt[i]
        for b in range(nb):
            det = Spp[b] * Sdd[b] - Spd[b] * Spd[b]
            lim2 = Spp[b] * Sdd[b]
            if not (lim2 >= 1e-300):
                lim2 = 1e-300
            if det > 1e-9 * lim2:
                a1[b] = (S1[b] * Sdd[b] - S2[b] * Spd[b]) / det
                b1 = (Spp[b] * S2[b] - Spd[b] * S1[b]) / det
            else:
                a1[b] = 1.0
                b1 = 0.0
            d1[b] = -b1 / a1[b] if a1[b] > 0.3 else 0.0
        if nfree >= 3:
            for q in range(nfree):
                fa[q] = a1[int(free[q])]; fd[q] = d1[int(free[q])]
            for b in range(nb):
                a2[b] = _interp1(float(b), free, fa, nfree, fa[0], fa[nfree - 1])
                d2[b] = _interp1(float(b), free, fd, nfree, fd[0], fd[nfree - 1])
        else:
            for b in range(nb):
                a2[b] = 1.0; d2[b] = 0.0
        _med3(a2, nb, am); _med3(d2, nb, dm)
        for b in range(nb):
            q = am[b]
            if q < 0.7:
                q = 0.7
            elif q > 1.4:
                q = 1.4
            a[b] = q
            q = sh[b] + dm[b]
            if q < -0.6:
                q = -0.6
            elif q > 0.6:
                q = 0.6
            sh[b] = q
        for i in range(n):
            vi[i] = v[i] - sh[g[i]]
            q = a[g[i]]
            di[i] = dz[i] / (q if q >= 0.3 else 0.3)
        _steps(vi, di, inn, n, w_in, bw, nc, P2, N2)
        if _fill(P2, N2, cen, nc, P2f, N2f):
            if rnd < 2:
                _smooth3(P2f, nc, P2s)
            else:
                for j in range(nc):
                    P2s[j] = P2f[j]
            for j in range(nc):
                q = P2s[j]
                if q < 0.0:
                    q = 0.0
                Ps[j] = q if keep[j] else 0.0
    for i in range(n):
        T[i] = a[g[i]] * _interp1(v[i] - sh[g[i]], cen, Ps, nc, 0.0, 0.0)
    return True, T


@njit(nogil=True, cache=True)
def window_model(res, img, M, S, cx, cy, dx, dy, ua, ub, V, w_in, bw, nc, cen, fwhm, follow, py, px, minok, minsel):
    """One window of the removal for one layer and phase: its pixels, sky and profile (window), then the trail's
    light on them (model). -> (status, the window holds the trail, index of the pixels in the box, light per pixel);
    status as window's."""
    st, nok, sfl, P, N, idx, u, v, dz, ya, yb, xa, xb = window(res, img, M, S, False, cx, cy, dx, dy, ua, ub, V, w_in, bw, nc, py, px,
                                                               minok, minsel, True)
    if st != 0:
        return st, False, idx, dz
    sig, T = model(P, N, sfl, u, v, dz, cen, nc, bw, w_in, fwhm, follow, ua, ub)
    return 0, sig, idx, T


@njit(nogil=True, cache=True)
def peaks(P, N, sfl, cen, nc, bw):
    """Up to three peaks of one window's cross profile (fit_line's inner part): 5 sigma or more, at least 2 px apart,
    brightest first. -> (how many, place across the line, height, width at half height)"""
    vp = np.zeros(3, np.float64); am = np.zeros(3, np.float64); wd = np.zeros(3, np.float64)
    Pf = np.empty(nc, np.float64); Nf = np.empty(nc, np.float64)
    if not _fill(P, N, cen, nc, Pf, Nf):
        return 0, vp, am, wd
    Ps = np.empty(nc, np.float64)
    _smooth3(Pf, nc, Ps)
    c0 = 1.2533 * sfl
    cand = np.empty(nc, np.int64); ncand = 0
    for j in range(1, nc - 1):
        sP = c0 / math.sqrt(Nf[j]) * 0.61
        if Ps[j] / sP >= 5.0 and Ps[j] >= Ps[j - 1] and Ps[j] >= Ps[j + 1]:
            cand[ncand] = j; ncand += 1
    # brightest first; equal heights keep their order (a stable sort)
    for i in range(1, ncand):
        j = cand[i]; key = -Ps[j]
        q = i - 1
        while q >= 0 and -Ps[cand[q]] > key:
            cand[q + 1] = cand[q]; q -= 1
        cand[q + 1] = j
    taken = np.empty(3, np.int64); nt = 0
    for i in range(ncand):
        j = cand[i]
        ok = True
        for t in range(nt):
            if not (abs(cen[j] - cen[taken[t]]) >= 2.0):
                ok = False
        if ok:
            taken[nt] = j; nt += 1
        if nt == 3:
            break
    for t in range(nt):
        j = taken[t]
        a_ = max(0, j - 3); b_ = min(nc, j + 4)
        s1 = 0.0; s0 = 0.0
        for q in range(a_, b_):
            wq = Ps[q] - 0.3 * Ps[j]
            if wq < 0.0:
                wq = 0.0
            s1 += wq * cen[q]
            s0 += wq
        vp[t] = s1 / (s0 if s0 >= 1e-12 else 1e-12)
        half = 0.5 * Ps[j]
        e0 = j
        while e0 > 0 and Ps[e0 - 1] > half:
            e0 -= 1
        e1 = j
        while e1 + 1 < nc and Ps[e1 + 1] > half:
            e1 += 1
        am[t] = Ps[j]; wd[t] = (e1 - e0 + 1) * bw
    return nt, vp, am, wd


@njit(nogil=True, cache=True)
def window_peaks(res, img, M, S, cx, cy, dx, dy, ua, ub, V, w_in, bw, nc, cen, minok):
    """One window of a line fit: its profile in noise units (window), then its peaks (peaks).
    -> (status as window's, how many peaks, place, height, width)"""
    st, nok, sfl, P, N, idx, u, v, dz, ya, yb, xa, xb = window(res, img, M, S, True, cx, cy, dx, dy, ua, ub, V, w_in, bw, nc, -1, -1,
                                                               minok, 0, False)
    if st != 0:
        z3 = np.zeros(3, np.float64)
        return st, 0, z3, z3, z3
    nt, vp, am, wd = peaks(P, N, sfl, cen, nc, bw)
    return 0, nt, vp, am, wd


@njit(nogil=True, cache=True)
def core_profile(u, v, z, ts, half, w_in, bw, nc):
    """The line's own cross profile for the ON / OFF map: the median of z per step of v over the pixels inside a
    window the line was fitted through (|u - t| <= half for a centre t in ts, ascending) and within w_in of the line.
    -> (status, pixels used, P, N); status 0 good, 5 = a NaN in the data (the caller takes the numpy form)."""
    n = len(u); nt = len(ts)
    use = np.empty(n, np.bool_)
    ncore = 0
    for i in range(n):
        if z[i] != z[i]:
            return 5, 0, np.empty(0, np.float64), np.empty(0, np.float64)
        ok = False
        if nt > 0 and abs(v[i]) <= w_in:
            # the nearest centre below and the nearest at or above
            lo = 0; hi = nt
            while lo < hi:
                mid = (lo + hi) >> 1
                if ts[mid] < u[i]:
                    lo = mid + 1
                else:
                    hi = mid
            j0 = lo - 1 if lo > 0 else 0
            j1 = lo if lo < nt else nt - 1
            ok = abs(u[i] - ts[j0]) <= half or abs(u[i] - ts[j1]) <= half
        use[i] = ok
        if ok:
            ncore += 1
    P = np.empty(nc, np.float64); N = np.empty(nc, np.float64)
    if ncore >= 200:
        _steps(v, z, use, n, w_in, bw, nc, P, N)
    return 0, ncore, P, N


@njit(nogil=True, cache=True)
def strip_sums(u, v, z, sf, cen, P0, nc, ua0, stp, nb, dls):
    """The ON / OFF map's sums per piece of the line: the trail's light against the template P0 (pixels far above it,
    a star, left out), the same on the parallel lines dls beside it, the pixel count and the flank noise.
    -> (num, den, count, noise sum, parallel num (line, piece), parallel den)"""
    n = len(u); nd = len(dls)
    num = np.zeros(nb, np.float64); den = np.zeros(nb, np.float64)
    cnt = np.zeros(nb, np.int64); sfs = np.zeros(nb, np.float64)
    pn = np.zeros((nd, nb), np.float64); pd = np.zeros((nd, nb), np.float64)
    for i in range(n):
        k = int((u[i] - ua0) / stp)
        if k < 0:
            k = 0
        elif k > nb - 1:
            k = nb - 1
        Tv = _interp1(v[i], cen, P0, nc, 0.0, 0.0)
        wz = 1.0 if z[i] < 2.0 * Tv + 5.0 * sf[i] else 0.0
        zc = -4.0 * sf[i]
        if z[i] >= zc:
            zc = z[i]
        num[k] += Tv * zc * wz
        den[k] += Tv * Tv * wz
        cnt[k] += 1
        sfs[k] += sf[i]
        for q in range(nd):
            Tk = _interp1(v[i] - dls[q], cen, P0, nc, 0.0, 0.0)
            wk = 1.0 if z[i] < 2.0 * Tk + 5.0 * sf[i] else 0.0
            pn[q, k] += Tk * zc * wk
            pd[q, k] += Tk * Tk * wk
    return num, den, cnt, sfs, pn, pd


# ----------------------------------------------------------------------------- the finder's pre-processing
# (ai5_satellite: a frame put in noise units per 2x2 phase and halved, before the area reduction to the finder's
# size). One pass over the frame per plane, in row blocks on the same threads. The numpy form it replaces made a
# dozen whole-frame arrays per plane. Same arithmetic, in single precision: (pixel - sky) / noise per phase, the four
# values of a 2x2 cell added as (top pair) + (bottom pair), which is the order numpy's mean over those two axes
# uses (found by experiment on numpy 1.24 and 2.2), then divided by four.
@njit(nogil=True, cache=True)
def all_data(x, c, y0, y1):
    """Plane c of x (H, W, C), rows y0..y1: is every pixel finite and not zero (no pixel without data)?"""
    for y in range(y0, y1):
        for j in range(x.shape[1]):
            v = x[y, j, c]
            if v == 0.0 or not math.isfinite(v):
                return False
    return True


@njit(nogil=True, cache=True)
def units_half(x, c, M, S, out, i0, i1):
    """out[i0:i1] = the mean over each 2x2 cell of (pixel - M[phase]) / S[phase] (float32; a pixel that is not
    finite counts as 0.0). x: (H, W, C) float32, M and S: (2, 2) float32, out: (H // 2, W // 2) float32."""
    m00 = M[0, 0]; m01 = M[0, 1]; m10 = M[1, 0]; m11 = M[1, 1]
    s00 = S[0, 0]; s01 = S[0, 1]; s10 = S[1, 0]; s11 = S[1, 1]
    four = np.float32(4.0); zero = np.float32(0.0)
    for i in range(i0, i1):
        ya = 2 * i; yb = ya + 1
        for j in range(out.shape[1]):
            xa = 2 * j; xb = xa + 1
            a = x[ya, xa, c]; b = x[ya, xb, c]; d = x[yb, xa, c]; e = x[yb, xb, c]
            if not math.isfinite(a):
                a = zero
            if not math.isfinite(b):
                b = zero
            if not math.isfinite(d):
                d = zero
            if not math.isfinite(e):
                e = zero
            a = (a - m00) / s00; b = (b - m01) / s01; d = (d - m10) / s10; e = (e - m11) / s11
            out[i, j] = ((a + b) + (d + e)) / four


@njit(nogil=True, cache=True)
def ok_half(x, c, out, i0, i1):
    """out[i0:i1] = the share of each 2x2 cell's pixels that hold data (finite and not zero): 0, 0.25 ... 1."""
    quarter = np.float32(0.25)
    for i in range(i0, i1):
        ya = 2 * i
        for j in range(out.shape[1]):
            xa = 2 * j
            n = 0
            for dy in range(2):
                for dx in range(2):
                    v = x[ya + dy, xa + dx, c]
                    if v != 0.0 and math.isfinite(v):
                        n += 1
            out[i, j] = np.float32(n) * quarter


# ----------------------------------------------------------------------------- the blend of a trail's windows
@njit(nogil=True, cache=True)
def blend_prod(T, gt, wwin, orig, sat, ya, xa):
    """One window, one layer, in place: T (the trail's light on the window's box) times the ON / OFF gate, zero on
    a clipped pixel (orig >= sat: it holds no trail light to take out), times the window's blend weight. All float32:
    numpy's  T *= gt;  T[orig >= sat] = 0;  T * wwin."""
    for i in range(T.shape[0]):
        for j in range(T.shape[1]):
            t = T[i, j] * gt[i, j]
            if orig[ya + i, xa + j] >= sat:
                t = np.float32(0.0)
            T[i, j] = t * wwin[i, j]


@njit(nogil=True, cache=True)
def any_pos(w, ya, yb, xa, xb):
    for y in range(ya, yb):
        for x in range(xa, xb):
            if w[y, x] > 0:
                return True
    return False


@njit(nogil=True, cache=True)
def finish_layer(wacc, acc, out, model, ya, yb, xa, xb, diff, want_diff):
    """One box of a finished trail, one layer: the blended light t = acc / max(wacc, 1e-6) where a window weighed in
    (else 0) leaves the picture (out -= t) and joins the model (model += t); acc is cleared for the next trail.
    diff (the box's size) takes the model's change when want_diff. float32 throughout, as the numpy form."""
    eps = np.float32(1e-6); zero = np.float32(0.0)
    for y in range(ya, yb):
        for x in range(xa, xb):
            w = wacc[y, x]
            if w > 0:
                den = w if w > eps else eps
                t = acc[y, x] / den
            else:
                t = zero
            m0 = model[y, x]
            out[y, x] = out[y, x] - t
            m1 = m0 + t
            model[y, x] = m1
            if want_diff:
                diff[y - ya, x - xa] = m1 - m0
            acc[y, x] = zero


@njit(nogil=True, cache=True)
def fitp_sub(fitp, diffs, n, ya, yb, xa, xb):
    """fitp[box] -= the mean over the n layers of diffs[l] (float32: added in turn, divided by n: np.mean(axis=0))"""
    fn = np.float32(n)
    for y in range(ya, yb):
        for x in range(xa, xb):
            s = diffs[0, y - ya, x - xa]
            for l in range(1, n):
                s = s + diffs[l, y - ya, x - xa]
            fitp[y, x] = fitp[y, x] - s / fn


# ----------------------------------------------------------------------------- the calming pass
@njit(nogil=True, cache=True)
def calm_window(out, mod, img, cx, cy, dx, dy, ua, ub, uh, V, w_in, sp, py, px, flick, wig):
    """One window of the calming pass (ai5_sat_strip.calm_pass), one layer, one 2x2 phase (py < 0: every pixel).
    The window's box is the line between ua and ub, V to either side; its own pixels are those from ua to uh.

    -> (status, n, rows, columns, sky, new)
    status 0: n pixels to calm, at (rows, columns) of the frame, with the sky under each and its left-over BEFORE the
    dark limit (the caller applies that with numpy's own tanh and writes sky + new). 1: no box, or nothing of the
    model in it. 2: a flank with under 12 pixels, or no pixel to calm. 5: a value that is not finite among them (the
    caller redoes the window in numpy, whose median treats those its own way)."""
    H, W = img.shape
    nx = -dy; ny = dx
    ei = np.empty(0, np.int64); ef = np.empty(0, np.float64)
    x0 = cx + dx * ua + nx * (-V); x1 = cx + dx * ua + nx * V
    x2 = cx + dx * ub + nx * (-V); x3 = cx + dx * ub + nx * V
    y0 = cy + dy * ua + ny * (-V); y1 = cy + dy * ua + ny * V
    y2 = cy + dy * ub + ny * (-V); y3 = cy + dy * ub + ny * V
    xmin = min(min(x0, x1), min(x2, x3)); xmax = max(max(x0, x1), max(x2, x3))
    ymin = min(min(y0, y1), min(y2, y3)); ymax = max(max(y0, y1), max(y2, y3))
    xa = int(max(0.0, math.floor(xmin))); xb = int(min(float(W), math.ceil(xmax) + 1.0))
    ya = int(max(0.0, math.floor(ymin))); yb = int(min(float(H), math.ceil(ymax) + 1.0))
    if xb - xa < 4 or yb - ya < 4:
        return 1, 0, ei, ei, ef, ef
    anym = False
    for y in range(ya, yb):
        for x in range(xa, xb):
            if mod[y, x] > 0:
                anym = True
                break
        if anym:
            break
    if not anym:
        return 1, 0, ei, ei, ef, ef
    thr = np.float32(3.0 * sp)
    nb = (yb - ya) * (xb - xa)
    lov = np.empty(nb, np.float32); hiv = np.empty(nb, np.float32)
    lou = np.empty(nb, np.float64); hiu = np.empty(nb, np.float64)
    ty = np.empty(nb, np.int64); tx = np.empty(nb, np.int64); tv = np.empty(nb, np.float64)
    nlo = 0; nhi = 0; nt = 0
    bad = False
    for y in range(ya, yb):
        if py >= 0 and (y % 2) != py:
            continue
        fy = float(y) - cy
        for x in range(xa, xb):
            if px >= 0 and (x % 2) != px:
                continue
            fx = float(x) - cx
            uu = fx * dx + fy * dy
            if not (uu >= ua and uu < uh):
                continue
            vv = fx * nx + fy * ny
            if not (abs(vv) <= V):
                continue
            if img[y, x] == 0:
                continue
            m = mod[y, x]
            if abs(vv) > w_in and m == 0:
                o = out[y, x]
                if not math.isfinite(o):
                    bad = True
                if vv < 0:
                    lov[nlo] = o; lou[nlo] = vv; nlo += 1
                elif vv > 0:
                    hiv[nhi] = o; hiu[nhi] = vv; nhi += 1
            if m > thr:
                if not (math.isfinite(m) and math.isfinite(out[y, x])):
                    bad = True
                ty[nt] = y; tx[nt] = x; tv[nt] = vv; nt += 1
            elif not math.isfinite(m):
                bad = True
    if nlo < 12 or nhi < 12 or nt == 0:
        return 2, 0, ei, ei, ef, ef
    if bad:
        return 5, 0, ei, ei, ef, ef
    zl = lov[:nlo].copy(); zh = hiv[:nhi].copy()
    zl.sort(); zh.sort()
    ml = float(_med_sorted(zl, 0, nlo)); mh = float(_med_sorted(zh, 0, nhi))
    vl = _npsum(lou, 0, nlo) / nlo; vh = _npsum(hiu, 0, nhi) / nhi
    sky = np.empty(nt, np.float64); new = np.empty(nt, np.float64)
    sp32 = np.float32(sp); fl32 = np.float32(flick); c02 = np.float32(0.02); one32 = np.float32(1.0)
    for i in range(nt):
        y = ty[i]; x = tx[i]; vv = tv[i]
        # the model's slope across the trail: np.gradient over the box (one-sided at the box's edges)
        # (np.float64, not float(): numba's float() leaves a float32 as float32, and numpy takes this difference in double)
        if x == xa:
            gx = np.float64(mod[y, x + 1]) - np.float64(mod[y, x])
        elif x == xb - 1:
            gx = np.float64(mod[y, x]) - np.float64(mod[y, x - 1])
        else:
            gx = (np.float64(mod[y, x + 1]) - np.float64(mod[y, x - 1])) / 2.0
        if y == ya:
            gy = np.float64(mod[y + 1, x]) - np.float64(mod[y, x])
        elif y == yb - 1:
            gy = np.float64(mod[y, x]) - np.float64(mod[y - 1, x])
        else:
            gy = (np.float64(mod[y + 1, x]) - np.float64(mod[y - 1, x])) / 2.0
        gv = abs(gx * nx + gy * ny)
        s = ml + (mh - ml) * (vv - vl) / (vh - vl)
        tt = mod[y, x] / sp32
        a = fl32 * tt
        f = (one32 + a * a) + c02 * tt
        q = wig * gv / sp
        rough = math.sqrt(np.float64(f) + q * q)
        dev = np.float64(out[y, x]) - s
        k = (dev / (sp * rough) - 3.0) / 3.0
        if k < 0.0:
            k = 0.0
        elif k > 1.0:
            k = 1.0
        g = 1.0 / rough
        new[i] = dev * (g + (1.0 - g) * k * k * (3.0 - 2.0 * k))
        sky[i] = s
    return 0, nt, ty[:nt].copy(), tx[:nt].copy(), sky, new
