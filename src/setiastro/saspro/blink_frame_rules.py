# Copyright (c) 2026 Franklin Marek / SetiAstro (www.setiastro.com)
# Part of SetiAstro Suite Pro, licensed under the GNU GPL v3.
"""Frank's first-pass frame rules for Blink's Pre-flag quality (2026-12-19).

Each frame is judged against its filter twice: against every frame of the
same target, filter, exposure, binning and frame size (all nights), and
against its own night of them (no gap of more than six hours), and the larger
z counts. The filter set catches a night that is soft, bright or hazy all
through; the night catches a slip within a good night. (Until 12-20 only the
night counted: on 3,120 of Frank's subs, 54 of 55 frames 3+ sigma soft for
their filter went unmarked because their whole night was soft; feedback
relayed by Frank.) Not split by pointing: SGP's RA / DEC are the mount's, and
on Frank's IC 2169 nights they drift 0.2-0.7 degrees on a 1.2 degree field.
Every number becomes a robust z-score (median, 1.4826 x MAD), with a floor on
the sigma so a very steady set cannot turn noise into outliers.

  bad light     sky background 5 sigma or more above the night or the set
                (light pollution, the Moon, dawn / dusk); 3-5 sigma is a note.
                The set is what catches a night bright all through: Frank's
                IC 2169 dawn run (12-19) was its own night, its median sky was
                itself twilight, and 17 of its 20 frames went unflagged
                against it. A saturated sky is bad light and nothing else: the
                "stars" found in it are noise
  focus         FWHM 5 sigma or more above the night or the set, or 2x the ideal star
                size for the optics in the header; 3-5 sigma is a note
  tracking      the average star from the autocorrelation of the star field
                (blink_frame_analysis) stretched 2:1 or more, or 5 sigma
                above the night; 1.5:1 or 3-5 sigma is a note. A night
                stretched 2:1 all through gets notes only. Also eccentricity
                (median or 80th percentile) 5 sigma or more above the night,
                and 4+ parallel star streaks (a drag mid-exposure, which
                leaves the stars round for most of it)
  guider jump   a second image of every star (a second autocorrelation peak,
                prominence 0.05 or 5 sigma; 3-5 sigma is a note), or 1.6x the
                stars of both neighbouring frames with those two normal
  clouds        3 sigma or more fewer stars than the night, and none of the
                above, not even as a note
  trails        satellite / plane trails: a note, never a flag (rejection in
                the stack takes them out)

Ideal star size: 2.0" seeing combined with the aperture's diffraction
(APTDIA, else FOCALLEN / 5.5), in pixels from FOCALLEN and XPIXSZ (which
already includes binning), combined with the 3.3 px floor of Blink's 1:2
stretched measurement. On 3,120 of Frank's subs the sharpest frames sit at
0.85x that and the median at 1.2x. A night that is 2x ideal all through is
soft optics or a lens, not a focus slip, so it gets a note, not a flag.

These are flags for a person to look at. Nothing is dropped from the stack.
No Qt and no file I/O here: Blink passes in the numbers it already measured.
"""
from __future__ import annotations

import math
from datetime import datetime

import numpy as np

GAP_HOURS = 6.0        # a longer gap between frames starts a new night
MIN_NIGHT = 8          # a smaller night is judged against all its nights
MIN_SET = 5            # a smaller set is not judged at all
Z_BAD = 5.0
Z_NOTE = 3.0
Z_CLOUDS = 3.0
JUMP_RATIO = 1.6       # stars vs the busier neighbour for a guider jump
JUMP_NEIGHBOUR_Z = 3.0
JUMP_MIN_SKY = 0.85    # a darker sky shows more faint stars, not doubled ones
SEEING_ARCSEC = 2.0
FLOOR_PX = 3.3         # native px: the smallest FWHM Blink's 1:2 measure gives
F_RATIO_GUESS = 5.5
FOCUS_X_IDEAL = 2.0
RIDGE_BAD = 2.0        # autocorrelation axis ratio: trailed stars
RIDGE_NOTE = 1.5
SIDE_BAD = 0.05        # second autocorrelation peak: a second image of every star
MEASURE_X_IDEAL = 0.75  # below this the detections are not stars
BAD_FWHM = 30.0        # Blink's placeholder when a frame could not be measured
SKY_SATURATED = 0.95   # Blink's background is a fraction of full scale

# (kind, value) floors on the robust sigma: "rel" is a fraction of the median
_FLOORS = {
    "sky": ("rel", 0.05),
    # 2 % (0.05 px on a 2.5 px star, about what the measurement resolves):
    # at 5 % the steadiest sets (lbn809 B, 2.3 % spread) hid subs 4-5 sigma
    # soft for their filter; 2 % marks all 124 such subs of 3,120 (12-20)
    "fwhm": ("rel", 0.02),
    "ecc": ("abs", 0.03),
    "trail": ("abs", 0.03),
    "log_stars": ("abs", 0.10),
    "ridge": ("abs", 0.20),
    "side_peak": ("abs", 0.005),
}

# Order of the reasons in the Quality column, most telling first. Light
# leads: a bright sky also costs faint stars, which moves FWHM and shape.
_BAD_ORDER = ("light", "tracking", "focus", "guider", "clouds")


def _num(value) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return v if math.isfinite(v) else float("nan")


def parse_obs_time(value):
    """DATE-OBS as a datetime, or None."""
    if value is None:
        return None
    s = str(value).strip().replace("Z", "").replace("'", "")
    if not s:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S",
                "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(s[:26], fmt)
        except ValueError:
            continue
    return None


def ideal_fwhm_px(focal_mm, pixel_um, aperture_mm=None) -> float:
    """Smallest FWHM Blink should measure for these optics, in native px."""
    fl, px = _num(focal_mm), _num(pixel_um)
    if not (fl > 0 and px > 0):
        return float("nan")
    scale = 206.265 * px / fl                      # arcsec per pixel
    d_mm = _num(aperture_mm)
    if not d_mm > 0:
        d_mm = fl / F_RATIO_GUESS
    diffraction = 1.03 * 550e-9 / (d_mm / 1000.0) * 206265.0
    true_px = math.hypot(SEEING_ARCSEC, diffraction) / scale
    return math.hypot(true_px, FLOOR_PX)


def samples_from_records(records) -> list[dict]:
    """judge_frames samples from the Stacking Suite's measuring records
    (stacking_measure_worker.analyze_preview: Blink's numbers plus the header
    cards), one per record; the same fields MetricsPanel._quality_samples
    gives in Blink. A record that is not a dict becomes an unmeasured sample."""
    from setiastro.saspro.blink_frame_analysis import real_trails
    nan = float("nan")
    recs = [r if isinstance(r, dict) else {} for r in records]
    analyses = [r.get("an") if isinstance(r.get("an"), dict) else None for r in recs]
    try:
        trails = real_trails(analyses)
    except Exception:
        trails = [{"trails": [], "streaks": 0} for _ in recs]
    out = []
    for r, an, tr in zip(recs, analyses, trails):
        h = r.get("hdr") or {}
        an = an or {}
        stars, sky = _num(r.get("stars")), _num(r.get("sky"))
        dx, dy = (an.get("side_offset") or (nan, nan))[:2]
        exp = _num(h.get("EXPOSURE", h.get("EXPTIME")))
        size = (h.get("NAXIS1"), h.get("NAXIS2"))
        out.append({
            "ok": math.isfinite(stars) and math.isfinite(sky),
            "sky": sky,
            "stars": int(stars) if math.isfinite(stars) else 0,
            "ecc": _num(r.get("ecc")),
            "fwhm": _num(r.get("fwhm")),
            "noise": _num(r.get("noise")),
            "patch": _num(r.get("patch")),
            "trail": _num(r.get("trail")),
            "obj": str(h.get("OBJECT") or ""),
            "filt": str(h.get("FILTER") or ""),
            "exposure": "{0:g}s".format(exp) if math.isfinite(exp) else "",
            "bin": int(_num(h.get("XBINNING"))) if _num(h.get("XBINNING")) > 0 else 1,
            "size": size if all(size) else None,
            "time": parse_obs_time(h.get("DATE-OBS")),
            "ideal_fwhm": ideal_fwhm_px(h.get("FOCALLEN"),
                                        h.get("XPIXSZ", h.get("PIXSIZE")),
                                        h.get("APTDIA")),
            "ridge": _num(an.get("ridge")),
            "side_peak": _num(an.get("side_peak")),
            "side_dist": math.hypot(_num(dx), _num(dy)) * _num(an.get("scale")),
            "sat_lines": tr["trails"],
            "streaks": tr["streaks"],
        })
    return out


def _measured(s) -> bool:
    if not s.get("ok", True):
        return False
    return math.isfinite(_num(s.get("sky"))) and math.isfinite(_num(s.get("stars")))


def _shape_ok(s) -> bool:
    """Blink stores FWHM 30 / ecc 1.0 when it found no stars to measure."""
    fw, ecc = _num(s.get("fwhm")), _num(s.get("ecc"))
    return (_num(s.get("stars")) > 0 and 0 < fw < BAD_FWHM
            and math.isfinite(ecc) and ecc < 1.0)


def _value(s, metric) -> float:
    if metric == "log_stars":
        n = _num(s.get("stars"))
        return math.log(max(1.0, n)) if math.isfinite(n) else float("nan")
    if metric in ("fwhm", "ecc", "trail") and not _shape_ok(s):
        return float("nan")
    return _num(s.get(metric))


def _stats(samples, idxs) -> dict:
    """Median and floored robust sigma of each metric over these frames."""
    out = {}
    for metric, (kind, floor) in _FLOORS.items():
        vals = np.array([_value(samples[i], metric) for i in idxs], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if vals.size < 3:
            out[metric] = (float("nan"), float("nan"))
            continue
        med = float(np.median(vals))
        mad = 1.4826 * float(np.median(np.abs(vals - med)))
        sig = max(mad, floor * abs(med) if kind == "rel" else floor)
        out[metric] = (med, sig)
    ratios = [_num(samples[i].get("fwhm")) / _num(samples[i].get("ideal_fwhm"))
              for i in idxs if _shape_ok(samples[i])]
    ratios = [r for r in ratios if math.isfinite(r)]
    out["ratio_med"] = float(np.median(ratios)) if len(ratios) >= 3 else float("nan")
    return out


def _z(samples, i, metric, stats, direction=+1) -> float:
    med, sig = stats[metric]
    x = _value(samples[i], metric)
    if not (math.isfinite(x) and math.isfinite(med) and sig > 0):
        return float("nan")
    return direction * (x - med) / sig


def _group_key(s):
    return (str(s.get("obj") or ""), str(s.get("filt") or ""),
            str(s.get("exposure") or ""), s.get("bin"), s.get("size"))


def _nights(samples, idxs):
    """Time-ordered runs with no gap over GAP_HOURS. Untimed frames: one run."""
    timed = [i for i in idxs if isinstance(samples[i].get("time"), datetime)]
    untimed = [i for i in idxs if i not in set(timed)]
    timed.sort(key=lambda i: (samples[i]["time"], i))
    runs, cur = [], []
    for i in timed:
        if cur and (samples[i]["time"] - samples[cur[-1]]["time"]).total_seconds() > GAP_HOURS * 3600:
            runs.append(cur)
            cur = []
        cur.append(i)
    if cur:
        runs.append(cur)
    if untimed:
        runs.append(untimed)
    return runs


def _empty():
    return {"judged": False, "bad": [], "notes": []}


def judge_frames(samples: list[dict]) -> list[dict]:
    """Apply the rules. ``samples`` are Blink's quality samples plus ``time``
    (datetime or None) and ``ideal_fwhm`` (native px or NaN).

    Each result is ``{"judged", "bad", "notes"}``; ``bad`` and ``notes`` are
    lists of ``(code, info)`` with the numbers for the Quality column.
    """
    results = [_empty() for _ in samples]
    groups: dict = {}
    for i, s in enumerate(samples):
        groups.setdefault(_group_key(s), []).append(i)

    for idxs in groups.values():
        pool = [i for i in idxs if _measured(samples[i])]
        if len(pool) < MIN_SET:
            continue
        pool_stats = _stats(samples, pool)
        for night in _nights(samples, idxs):
            meas = [i for i in night if _measured(samples[i])]
            stats = _stats(samples, meas) if len(meas) >= MIN_NIGHT else pool_stats
            _judge_night(samples, meas, stats, results, pool_stats)
    return results


def _judge_night(samples, night, stats, results, pool_stats=None):
    sky_med = stats["sky"][0]
    pool = pool_stats if pool_stats is not None else stats

    def zz(i, metric, direction=+1):
        """(z, stats, base): against the night and against the whole filter
        set, the larger. base "filter" when the set's numbers are the ones
        that count (also for a night too small to be its own reference)."""
        zn = _z(samples, i, metric, stats, direction)
        zp = _z(samples, i, metric, pool, direction) if pool is not stats else float("nan")
        if math.isfinite(zp) and not zn >= zp:
            return zp, pool, "filter"
        return zn, stats, "filter" if stats is pool else "night"

    for pos, i in enumerate(night):
        s = samples[i]
        r = results[i]
        r["judged"] = True
        zb, sky_st, sky_base = zz(i, "sky")
        zf, fw_st, fw_base = zz(i, "fwhm")
        ze_ecc, ecc_st, ecc_base = zz(i, "ecc")
        ze_trail, trail_st, trail_base = zz(i, "trail")
        zs, st_st, st_base = zz(i, "log_stars", direction=-1)   # + = fewer stars
        fw, ideal = _num(s.get("fwhm")), _num(s.get("ideal_fwhm"))
        ratio = fw / ideal if _shape_ok(s) and ideal > 0 else float("nan")
        sky = _num(s.get("sky"))
        stars = int(_num(s.get("stars")) or 0)

        ref_med = sky_st["sky"][0]
        pct = 100.0 * (sky / ref_med - 1.0) if ref_med > 0 else float("nan")
        if sky >= SKY_SATURATED:
            r["bad"].append(("light", {"z": zb, "pct": pct, "saturated": True}))
            continue
        if zb >= Z_NOTE:
            (r["bad"] if zb >= Z_BAD else r["notes"]).append(
                ("light", {"z": zb, "pct": pct, "base": sky_base}))

        focus = {"z": zf, "fwhm": fw, "fwhm_med": fw_st["fwhm"][0],
                 "ratio": ratio, "ideal": ideal, "base": fw_base}
        if zf >= Z_BAD:
            r["bad"].append(("focus", focus))
        elif ratio >= FOCUS_X_IDEAL and stats["ratio_med"] < FOCUS_X_IDEAL:
            r["bad"].append(("focus_ideal", focus))
        elif zf >= Z_NOTE:
            r["notes"].append(("focus", focus))
        elif ratio >= FOCUS_X_IDEAL:
            r["notes"].append(("soft_optics", focus))

        # Tracking: the autocorrelation's average star, or SEP's eccentricity.
        # One reason, from whichever says more.
        ze = max((z for z in (ze_ecc, ze_trail) if math.isfinite(z)), default=float("nan"))
        ecc_level = 2 if ze >= Z_BAD else 1 if ze >= Z_NOTE else 0
        ridge, zr = _num(s.get("ridge")), _z(samples, i, "ridge", stats)
        ridge_med = stats["ridge"][0]
        trailed_night = ridge_med >= RIDGE_BAD
        if (ridge >= RIDGE_BAD and not trailed_night) or zr >= Z_BAD:
            acf_level = 2
        elif ridge >= RIDGE_NOTE or zr >= Z_NOTE:
            acf_level = 1
        else:
            acf_level = 0
        n_st = _num(s.get("streaks"))
        streaks = int(n_st) if math.isfinite(n_st) else 0
        if acf_level < 2 and streaks >= 4:
            r["bad"].append(("tracking", {"kind": "streaks", "n": streaks}))
        elif acf_level or ecc_level:
            if acf_level >= ecc_level:
                info = {"kind": "acf", "z": zr, "ridge": ridge, "ridge_med": ridge_med}
                level = acf_level
            else:
                use_trail = math.isfinite(ze_trail) and ze_trail >= ze
                key = "trail" if use_trail else "ecc"
                key_st, key_base = (trail_st, trail_base) if use_trail else (ecc_st, ecc_base)
                info = {"kind": "ecc", "z": ze, "ecc": _value(s, key), "ecc_med": key_st[key][0],
                        "base": key_base}
                level = ecc_level
            (r["bad"] if level == 2 else r["notes"]).append(("tracking", info))

        # Guider jump / wind: a second image of every star, or (Frank's rule)
        # twice the stars of the frames either side.
        side, zd = _num(s.get("side_peak")), _z(samples, i, "side_peak", stats)
        jump = _neighbour_ratio(samples, night, pos, stats)
        sky_x = sky / sky_med if sky_med > 0 else float("nan")
        if side >= SIDE_BAD or zd >= Z_BAD:
            r["bad"].append(("guider", {"kind": "acf", "z": zd, "dist": _num(s.get("side_dist"))}))
        elif (jump >= JUMP_RATIO and not sky_x < JUMP_MIN_SKY
                and not ratio < MEASURE_X_IDEAL):
            r["bad"].append(("guider", {"kind": "stars", "x": jump}))
        elif zd >= Z_NOTE:
            r["notes"].append(("guider", {"kind": "acf", "z": zd, "dist": _num(s.get("side_dist"))}))

        # Clouds only when nothing else explains the missing stars. A soft-
        # optics note is on every frame of such a night, so it does not count;
        # nor does a satellite trail.
        other = r["bad"] or [c for c, _ in r["notes"] if c not in ("soft_optics", "sat")]
        if zs >= Z_CLOUDS and not other and not ratio < MEASURE_X_IDEAL:
            r["bad"].append(("clouds", {"z": zs, "stars": stars,
                                        "stars_med": math.exp(st_st["log_stars"][0]),
                                        "base": st_base}))
        r["bad"].sort(key=lambda kv: _BAD_ORDER.index(kv[0].split("_")[0]))

        lines = s.get("sat_lines") or []
        if lines:
            r["notes"].append(("sat", {"n": len(lines),
                                       "frac": max(_num(l.get("frac")) for l in lines)}))


def _neighbour_ratio(samples, night, pos, stats) -> float:
    """Stars over the busier neighbour's, when both neighbours are normal."""
    if pos == 0 or pos >= len(night) - 1:
        return float("nan")
    a, b = night[pos - 1], night[pos + 1]
    for j in (a, b):
        zj = _z(samples, j, "log_stars", stats)
        if not (math.isfinite(zj) and abs(zj) < JUMP_NEIGHBOUR_Z):
            return float("nan")
    na, nb = _num(samples[a].get("stars")), _num(samples[b].get("stars"))
    n = _num(samples[night[pos]].get("stars"))
    if not (na > 0 and nb > 0 and n > 0):
        return float("nan")
    return n / max(na, nb)


def findings(result, tr=None) -> list[tuple[str, str, bool]]:
    """Every reason for one frame as ``(category, text, flagged)``.

    Categories: light, focus, tracking, guider, clouds (flags and their
    notes), sat (satellite / plane trails, never a flag) and notes."""
    tr = tr or (lambda s: s)
    if not result or not result.get("judged"):
        return []

    def _ratio(d):
        return d["ridge"], d["ridge_med"] if math.isfinite(d["ridge_med"]) else d["ridge"]

    def _one(code, d) -> str:
        if code == "light":
            if d.get("saturated"):
                return tr("bad light (LP, Moon or dawn / dusk): the sky is saturated")
            if not math.isfinite(d["pct"]):
                return tr("bad light (LP, Moon or dawn / dusk): brighter sky, {0:.0f}\u03c3").format(
                    d["z"])
            return tr("bad light (LP, Moon or dawn / dusk): sky +{0:.0f}%, {1:.0f}\u03c3").format(
                d["pct"], d["z"])
        if code == "focus":
            if d.get("base") == "filter":
                # The whole night may be soft: seeing as much as focus.
                return tr("soft stars (seeing or focus): FWHM {0:.1f} vs {1:.1f} px for this filter, "
                          "{2:.0f}\u03c3").format(d["fwhm"], d["fwhm_med"], d["z"])
            return tr("out of focus: FWHM {0:.1f} vs {1:.1f} px, {2:.0f}\u03c3").format(
                d["fwhm"], d["fwhm_med"], d["z"])
        if code == "focus_ideal":
            return tr("out of focus: FWHM {0:.1f} px, {1:.1f}x the ideal {2:.1f} px").format(
                d["fwhm"], d["ratio"], d["ideal"])
        if code == "tracking":
            if d.get("kind") == "acf":
                return tr("tracking / guiding: stars {0:.1f}x longer than wide (normal for the night: {1:.1f}x)").format(
                    *_ratio(d))
            if d.get("kind") == "streaks":
                return tr("tracking / guiding: stars dragged into {0} parallel streaks").format(
                    d["n"])
            if d.get("base") == "filter":
                return tr("tracking / guiding: eccentricity {0:.2f} vs {1:.2f} for this filter, "
                          "{2:.0f}\u03c3").format(d["ecc"], d["ecc_med"], d["z"])
            return tr("tracking / guiding: eccentricity {0:.2f} vs {1:.2f}, {2:.0f}\u03c3").format(
                d["ecc"], d["ecc_med"], d["z"])
        if code == "guider":
            if d.get("kind") == "acf":
                if math.isfinite(d["dist"]):
                    return tr("doubled stars (guider jump / wind): second image {0:.0f} px away").format(
                        d["dist"])
                return tr("doubled stars (guider jump / wind)")
            return tr("guider jump / wind: {0:.1f}x the stars of the frames either side").format(
                d["x"])
        if code == "clouds":
            if d.get("base") == "filter":
                return tr("haze / clouds: {0} stars vs {1:.0f} for this filter, {2:.1f}\u03c3").format(
                    d["stars"], d["stars_med"], d["z"])
            return tr("haze / clouds: {0} stars vs {1:.0f}, {2:.1f}\u03c3").format(
                d["stars"], d["stars_med"], d["z"])
        return ""

    def _note(code, d) -> str:
        if code == "light":
            if not math.isfinite(d["pct"]):
                return tr("brighter sky: {0:.1f}\u03c3").format(d["z"])
            return tr("brighter sky: +{0:.0f}%, {1:.1f}\u03c3").format(d["pct"], d["z"])
        if code == "focus":
            if d.get("base") == "filter":
                return tr("softer stars: FWHM {0:.1f} vs {1:.1f} px for this filter, {2:.1f}\u03c3").format(
                    d["fwhm"], d["fwhm_med"], d["z"])
            return tr("softer stars: FWHM {0:.1f} vs {1:.1f} px, {2:.1f}\u03c3").format(
                d["fwhm"], d["fwhm_med"], d["z"])
        if code == "soft_optics":
            return tr("soft all night: FWHM {0:.1f}x the ideal {1:.1f} px").format(
                d["ratio"], d["ideal"])
        if code == "tracking":
            if d.get("kind") == "acf":
                return tr("slightly stretched stars: {0:.1f}x longer than wide (normal for the night: {1:.1f}x)").format(
                    *_ratio(d))
            if d.get("base") == "filter":
                return tr("more oblong stars: eccentricity {0:.2f} vs {1:.2f} for this filter, "
                          "{2:.1f}\u03c3").format(d["ecc"], d["ecc_med"], d["z"])
            return tr("more oblong stars: eccentricity {0:.2f} vs {1:.2f}, {2:.1f}\u03c3").format(
                d["ecc"], d["ecc_med"], d["z"])
        if code == "guider":
            if math.isfinite(d["dist"]):
                return tr("faint second image of the stars, {0:.0f} px away").format(d["dist"])
            return tr("faint second image of the stars")
        if code == "sat":
            if d["n"] > 1:
                return tr("{0} satellite / plane trails").format(d["n"])
            return tr("satellite / plane trail across {0:.0f}% of the frame").format(
                100.0 * d["frac"])
        return ""

    out = []
    for code, d in result.get("bad") or []:
        t = _one(code, d)
        if t:
            out.append((code.split("_")[0], t, True))
    for code, d in result.get("notes") or []:
        t = _note(code, d)
        if t:
            out.append(("sat" if code == "sat" else "notes", t, False))
    return out


def describe(result, tr=None) -> tuple[str, str]:
    """(verdict, note) text for the Quality column. ``tr`` translates.
    A flagged frame's satellite trail still shows, after the verdict."""
    f = findings(result, tr)
    bad = [t for _c, t, flag in f if flag]
    if bad:
        return "; ".join(bad + [t for c, t, _f in f if c == "sat"]), ""
    return "", "; ".join(t for _c, t, _f in f)
