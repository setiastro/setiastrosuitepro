# src/setiastro/saspro/aavso_transform.py
# SASpro - Copyright (c) Franklin Marek / www.setiastro.com. GPLv3.
"""
Transformation of tri-colour (OSC / DSLR) photometry to the standard Johnson B,
V and Cousins Rc system, for AAVSO reports with TRANS=YES.

AAVSO asks observers to transform multi-filter magnitudes. Its usual route is
TG (Transformation Generator), which fits the coefficients from images of a
standard field (M67, NGC 7790, M11), and TA (Transform Applier), which applies
them. Here the coefficients come from the comparison stars in the target field
itself: the local Gaia XP library gives every star to G 15 Johnson B/V and
Cousins R calibrated on Landolt standards to 0.01-0.015 mag
(gaia_xp_photometry), so any star field is a standard field. The fit runs over
every frame, with a free zero point per frame, so transparency changes don't
leak into the slopes.

Coefficients, with AAVSO TG's names. Lower case is instrumental: b, g and r
are the blue, green and red channels, and g stands in for TG's v.
    Tbv    1 / slope of (b - g) against (B - V)
    Tb_bv  slope of (B - b) against (B - V)
    Tv_bv  slope of (V - g) against (B - V)
    Tvr    1 / slope of (g - r) against (V - R)
    Tv_vr  slope of (V - g) against (V - R)
    Tr_vr  slope of (R - r) against (V - R)

Applied as TA applies them, with the comparison ensemble's per-frame zero
points in place of a single comparison star:
    (B - V) = Tbv (b - g) + Zbv
    (V - R) = Tvr (g - r) + Zvr
    B = b + Zb + Tb_bv (B - V)
    V = g + Zv + Tv_bv (B - V)      [Tv_vr (V - R) when B can't be used]
    R = r + Zr + Tr_vr (V - R)

No Qt here: the export does the prompting.
"""
from __future__ import annotations

import datetime as _dt
import warnings
from dataclasses import dataclass, field, asdict, replace
from typing import Dict, Optional, Tuple, Any

import numpy as np

# The colour each coefficient is fitted against, and whether it is the
# inverse of the fitted slope (the colour coefficients are).
COEFFS = {
    "Tbv":   ("B-V", True),
    "Tb_bv": ("B-V", False),
    "Tv_bv": ("B-V", False),
    "Tvr":   ("V-R", True),
    "Tv_vr": ("V-R", False),
    "Tr_vr": ("V-R", False),
}
COEFF_ORDER = ("Tbv", "Tb_bv", "Tv_bv", "Tvr", "Tv_vr", "Tr_vr")

# Comparison stars are used only inside these colours. A linear colour term
# stops describing very red stars, and TG's standard fields have few of them.
COLOUR_RANGE = {"B-V": (-0.3, 1.7), "V-R": (-0.2, 1.0)}

MIN_STARS = 10        # comparison stars a coefficient fit needs
MIN_SPAN = 0.30       # mag of colour (10th-90th percentile) it needs
MAX_SIGMA = 0.05      # largest 1-sigma error on a coefficient (x |value| above 1)
CAT_SIGMA = 0.02      # catalog colour error assumed in the fit weights


@dataclass
class Coefficient:
    value: float
    sigma: float
    r2: float
    n: int
    lo: float           # 10th-90th percentile colour of the stars that set it
    hi: float
    origin: str = "field"   # "field" or "saved <date>"
    xmin: float = float("nan")   # full colour range of those stars
    xmax: float = float("nan")

    def usable(self) -> bool:
        return (np.isfinite(self.value) and np.isfinite(self.sigma)
                and self.n >= MIN_STARS and (self.hi - self.lo) >= MIN_SPAN
                and self.sigma <= MAX_SIGMA * max(1.0, abs(self.value)))


@dataclass
class TransformSet:
    coeffs: Dict[str, Coefficient] = field(default_factory=dict)
    date: str = ""
    n_frames: int = 0

    def get(self, name: str) -> Optional[Coefficient]:
        c = self.coeffs.get(name)
        return c if (c is not None and c.usable()) else None

    def has(self, *names: str) -> bool:
        return all(self.get(n) is not None for n in names)

    def to_dict(self) -> Dict[str, Any]:
        return {"date": self.date, "n_frames": int(self.n_frames),
                "coeffs": {k: asdict(v) for k, v in self.coeffs.items()}}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TransformSet":
        ts = cls(date=str(d.get("date", "")), n_frames=int(d.get("n_frames", 0) or 0))
        for k, v in (d.get("coeffs") or {}).items():
            if k in COEFFS and isinstance(v, dict):
                try:
                    ts.coeffs[k] = Coefficient(**v)
                except TypeError:
                    continue
        return ts

    def subfields(self, used=COEFF_ORDER) -> str:
        """The coefficients as AAVSO NOTES subfields, the way TA writes them:
        '|Tv_bv=0.0090|Tv_bvErr=0.0100'. They go at the very end of NOTES."""
        out = ""
        for k in used:
            c = self.get(k)
            if c is not None:
                out += f"|{k}={c.value:.4f}|{k}Err={c.sigma:.4f}"
        return out

    def origin_text(self, used=COEFF_ORDER) -> str:
        """'fitted in-field', 'saved 2026-12-04', or 'fitted in-field;
        Tr_vr saved 2026-12-01' for a mix."""
        cs = [(k, self.get(k)) for k in used if self.get(k) is not None]
        saved = [(k, c.origin) for k, c in cs if c.origin != "field"]
        if not saved:
            return "fitted in-field"
        origins = sorted({o for _k, o in saved})
        if len(saved) == len(cs) and len(origins) == 1:
            return origins[0]
        return "fitted in-field; " + ", ".join(f"{k} {o}" for k, o in saved)

    def colour_range(self, name: str):
        """(min, max) colour of the stars behind coefficient `name`."""
        c = self.coeffs.get(name)
        if c is None:
            return None
        if np.isfinite(c.xmin) and np.isfinite(c.xmax):
            return c.xmin, c.xmax
        return c.lo, c.hi

    def table(self) -> str:
        """TG-style table for the log and the summary."""
        lines = []
        for k in COEFF_ORDER:
            c = self.coeffs.get(k)
            if c is None:
                continue
            col = COEFFS[k][0]
            state = "" if c.usable() else "   (not used)"
            src = "" if c.origin == "field" else f"   [{c.origin}]"
            lo, hi = self.colour_range(k)
            lines.append(f"{k:<6} {c.value:+.3f} ± {c.sigma:.3f}   r² {c.r2:.3f}   "
                         f"N {c.n}   {col} {lo:.2f}…{hi:.2f}{src}{state}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------
def _wls(x, y, w):
    """Weighted straight line: slope, intercept, slope sigma (scaled by the
    reduced chi-square when that exceeds 1), r^2 (unweighted, as TG shows)."""
    W = float(np.sum(w))
    xm = float(np.sum(w * x)) / W
    ym = float(np.sum(w * y)) / W
    sxx = float(np.sum(w * (x - xm) ** 2))
    if sxx <= 0:
        return np.nan, np.nan, np.nan, np.nan
    b = float(np.sum(w * (x - xm) * (y - ym))) / sxx
    a = ym - b * xm
    res = y - a - b * x
    dof = max(1, x.size - 2)
    chi2r = float(np.sum(w * res ** 2)) / dof
    sig = float(np.sqrt(max(1.0, chi2r) / sxx))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - float(np.sum(res ** 2)) / ss_tot if ss_tot > 0 else np.nan
    return b, a, sig, r2


def fit_slope(q: np.ndarray, x: np.ndarray, *, min_frames: int = 1,
              max_iter: int = 10):
    """Fit q[i, j] = Z[j] + T * x[i] over stars i and frames j.

    q is (n_stars, n_frames) with NaN where a star wasn't measured; x is the
    star's catalog colour. Alternates a per-frame zero point with a weighted
    line through the per-star levels, clipping stars beyond 3 robust sigma.
    Returns (T, sigma_T, r2, n_used, lo, hi, kept_mask) or None; lo/hi
    are the 10th and 90th percentile colours of the stars used.
    """
    q = np.asarray(q, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if q.ndim != 2 or q.shape[0] != x.size:
        return None
    nf = np.sum(np.isfinite(q), axis=1)
    keep = np.isfinite(x) & (nf >= max(1, int(min_frames)))
    if np.count_nonzero(keep) < 3:
        return None

    T = 0.0
    result = None
    for _ in range(max_iter):
        qk = q[keep]
        xk = x[keep]
        Z = np.nanmedian(qk - T * xk[:, None], axis=0)          # per frame
        Z = np.where(np.isfinite(Z), Z, 0.0)
        d = q - Z[None, :]
        Q = np.nanmedian(d, axis=1)                              # per star
        res = d - Q[:, None]
        n_i = np.maximum(np.sum(np.isfinite(res), axis=1), 1)
        mad = np.nanmedian(np.abs(res), axis=1)
        sem = np.where(n_i > 1, 1.4826 * mad / np.sqrt(n_i), 0.05)
        w = 1.0 / (np.maximum(np.nan_to_num(sem, nan=0.05), 0.002) ** 2 + CAT_SIGMA ** 2)

        ok = keep & np.isfinite(Q)
        if np.count_nonzero(ok) < 3:
            return None
        b, a, sig, r2 = _wls(x[ok], Q[ok], w[ok])
        if not np.isfinite(b):
            return None
        r = Q - a - b * x
        med = np.nanmedian(r[ok])
        s = max(1.4826 * float(np.nanmedian(np.abs(r[ok] - med))), 0.01)
        new_keep = (np.isfinite(x) & (nf >= max(1, int(min_frames)))
                    & np.isfinite(r) & (np.abs(r - med) <= 3.0 * s))
        converged = abs(b - T) < 1e-5 and np.array_equal(new_keep, keep)
        T = b
        result = (b, sig, r2, int(np.count_nonzero(ok)), ok)
        if np.count_nonzero(new_keep) < 3:
            break
        keep = new_keep
        if converged:
            break
    if result is None:
        return None
    b, sig, r2, n, ok = result
    lo, hi = np.percentile(x[ok], [10, 90])
    return b, sig, r2, n, float(lo), float(hi), ok


def _in_range(colour, name):
    lo, hi = COLOUR_RANGE[name]
    return np.isfinite(colour) & (colour >= lo) & (colour <= hi)


def fit_transform(inst: Dict[str, np.ndarray], cat: Dict[str, np.ndarray]) -> TransformSet:
    """Fit every coefficient the data allow.

    inst: {"b","g","r"} instrumental magnitudes, each (n_stars, n_frames).
    cat:  {"B","V","R"} catalog magnitudes, each (n_stars,); NaN where
          unknown (a Sloan r' "R" must be passed as NaN).
    """
    b, g, r = (np.asarray(inst[k], dtype=np.float64) for k in ("b", "g", "r"))
    B, V, R = (np.asarray(cat[k], dtype=np.float64) for k in ("B", "V", "R"))
    nfr = b.shape[1] if b.ndim == 2 else 0
    min_frames = max(1, nfr // 4)
    bv = np.where(_in_range(B - V, "B-V"), B - V, np.nan)
    vr = np.where(_in_range(V - R, "V-R"), V - R, np.nan)

    problems = {
        "Tbv":   (b - g, bv),
        "Tb_bv": (B[:, None] - b, bv),
        "Tv_bv": (V[:, None] - g, bv),
        "Tvr":   (g - r, vr),
        "Tv_vr": (V[:, None] - g, vr),
        "Tr_vr": (R[:, None] - r, vr),
    }
    ts = TransformSet(date=_dt.date.today().isoformat(), n_frames=int(nfr))
    for name, (q, x) in problems.items():
        try:
            with np.errstate(invalid="ignore", divide="ignore"):
                fr = fit_slope(q, x, min_frames=min_frames)
        except Exception:
            fr = None
        if fr is None:
            continue
        s, sig, r2, n, lo, hi, ok = fr
        if COEFFS[name][1]:               # colour coefficient: invert the slope
            if not np.isfinite(s) or abs(s) < 1e-3:
                continue
            val, sig = 1.0 / s, sig / (s * s)
        else:
            val = s
        ts.coeffs[name] = Coefficient(float(val), float(sig), float(r2), int(n),
                                      float(lo), float(hi),
                                      xmin=float(np.min(x[ok])), xmax=float(np.max(x[ok])))
    return ts


def merge_saved(ts: TransformSet, saved: Optional[TransformSet]) -> TransformSet:
    """Fill coefficients the field couldn't set from a saved set."""
    if saved is None:
        return ts
    out = TransformSet(coeffs=dict(ts.coeffs), date=ts.date, n_frames=ts.n_frames)
    for k in COEFF_ORDER:
        if out.get(k) is None and saved.get(k) is not None:
            c = saved.coeffs[k]
            out.coeffs[k] = replace(c, origin=(c.origin if c.origin != "field"
                                               else f"saved {saved.date}"))
    return out


# ---------------------------------------------------------------------------
# Applying
# ---------------------------------------------------------------------------
def _robust_zp(z: np.ndarray):
    """Per-frame ensemble zero point from z[i, j] = (catalog - instrumental
    - colour term): stars clipped at 3 MAD-sigma (floor 0.05 mag) on their
    run medians, then the per-frame median, its SEM and the count."""
    z_star = np.nanmedian(z, axis=1)
    keep = np.isfinite(z_star)
    for _ in range(3):
        if not np.any(keep):
            break
        med = np.nanmedian(z_star[keep])
        sd = max(1.4826 * float(np.nanmedian(np.abs(z_star[keep] - med))), 0.05)
        prev = keep.copy()
        keep &= np.abs(z_star - med) <= 3.0 * sd
        if np.array_equal(keep, prev):
            break
    zk = z[keep]
    if zk.shape[0] == 0:
        nan = np.full(z.shape[1], np.nan)
        return nan, nan, np.zeros(z.shape[1], dtype=int), keep
    zp = np.nanmedian(zk, axis=0)
    n = np.sum(np.isfinite(zk), axis=0)
    mad = np.nanmedian(np.abs(zk - zp[None, :]), axis=0)
    sem = np.where(n > 1, 1.4826 * mad / np.sqrt(np.maximum(n, 1)), np.nan)
    return zp, sem, n, keep


@dataclass
class Ensemble:
    """Per-frame zero points for one coefficient set and one comp ensemble."""
    ts: TransformSet
    zp: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = field(default_factory=dict)
    colour_mean: Dict[str, float] = field(default_factory=dict)
    n_comps: Dict[str, int] = field(default_factory=dict)
    comps_used: Dict[str, np.ndarray] = field(default_factory=dict)

    def bands(self):
        """Bands this ensemble can transform: {"B": True, "V": "bv"|"vr", "R": True}."""
        out = {}
        if "bv" in self.zp and "b" in self.zp:
            out["B"] = "bv"
        if "bv" in self.zp and "v_bv" in self.zp:
            out["V"] = "bv"
        elif "vr" in self.zp and "v_vr" in self.zp:
            out["V"] = "vr"
        if "vr" in self.zp and "r" in self.zp:
            out["R"] = "vr"
        return out


def build_ensemble(ts: TransformSet, inst: Dict[str, np.ndarray],
                   cat: Dict[str, np.ndarray], *, min_comps: int = 3) -> Ensemble:
    """Zero points of every transformation equation the coefficients allow,
    from the comparison stars' instrumental (n_stars, n_frames) and catalog
    magnitudes (as fit_transform takes them)."""
    b, g, r = (np.asarray(inst[k], dtype=np.float64) for k in ("b", "g", "r"))
    B, V, R = (np.asarray(cat[k], dtype=np.float64) for k in ("B", "V", "R"))
    bv = np.where(_in_range(B - V, "B-V"), B - V, np.nan)
    vr = np.where(_in_range(V - R, "V-R"), V - R, np.nan)
    ens = Ensemble(ts=ts)

    def put(key, z, colour):
        ok = np.sum(np.isfinite(z), axis=1) > 0
        if np.count_nonzero(ok) < min_comps:
            return
        zp, sem, n, keep = _robust_zp(z)
        if not np.any(np.isfinite(zp)):
            return
        ens.zp[key] = (zp, sem, n)
        ens.n_comps[key] = int(np.count_nonzero(keep))
        ens.comps_used[key] = keep
        ens.colour_mean[key] = float(np.nanmedian(colour[keep])) if np.any(keep) else 0.0

    with np.errstate(invalid="ignore"):
        c = ts.get("Tbv")
        if c is not None:
            put("bv", bv[:, None] - c.value * (b - g), bv)
        c = ts.get("Tvr")
        if c is not None:
            put("vr", vr[:, None] - c.value * (g - r), vr)
        c = ts.get("Tb_bv")
        if c is not None:
            put("b", B[:, None] - b - c.value * bv[:, None], bv)
        c = ts.get("Tv_bv")
        if c is not None:
            put("v_bv", V[:, None] - g - c.value * bv[:, None], bv)
        c = ts.get("Tv_vr")
        if c is not None:
            put("v_vr", V[:, None] - g - c.value * vr[:, None], vr)
        c = ts.get("Tr_vr")
        if c is not None:
            put("r", R[:, None] - r - c.value * vr[:, None], vr)
    return ens


def apply(ens: Ensemble, inst: Dict[str, np.ndarray], err: Dict[str, np.ndarray]):
    """Transform one star's per-frame instrumental b, g, r (with 1-sigma mag
    errors) to B, V, R.

    Returns {"B"|"V"|"R": (mag, err)} for the bands the ensemble can
    transform, plus "B-V"/"V-R" (colour, err) when available. Errors include
    the star's own photon noise through every term, the zero points' SEMs,
    and the coefficients' errors times the star's colour offset from the
    comparison stars' median colour.
    """
    ts = ens.ts
    b = np.asarray(inst["b"], dtype=np.float64)
    g = np.asarray(inst["g"], dtype=np.float64)
    r = np.asarray(inst["r"], dtype=np.float64)
    eb = np.asarray(err["b"], dtype=np.float64)
    eg = np.asarray(err["g"], dtype=np.float64)
    er = np.asarray(err["r"], dtype=np.float64)
    sem0 = lambda k: np.nan_to_num(ens.zp[k][1])          # noqa: E731
    out = {}
    bands = ens.bands()
    with np.errstate(invalid="ignore"):
        colour = {}
        if "bv" in ens.zp:
            T = ts.get("Tbv")
            BV = T.value * (b - g) + ens.zp["bv"][0]
            dC = BV - ens.colour_mean["bv"]
            e_coef = (T.sigma / T.value) * dC
            var_ZC = sem0("bv") ** 2 + e_coef ** 2
            colour["bv"] = (BV, var_ZC, T.value)
            out["B-V"] = (BV, np.sqrt(T.value ** 2 * (eb ** 2 + eg ** 2) + var_ZC))
        if "vr" in ens.zp:
            T = ts.get("Tvr")
            VR = T.value * (g - r) + ens.zp["vr"][0]
            dC = VR - ens.colour_mean["vr"]
            e_coef = (T.sigma / T.value) * dC
            var_ZC = sem0("vr") ** 2 + e_coef ** 2
            colour["vr"] = (VR, var_ZC, T.value)
            out["V-R"] = (VR, np.sqrt(T.value ** 2 * (eg ** 2 + er ** 2) + var_ZC))

        def band(m, e_m, other, e_other, sign, zkey, coef, ckey):
            # M = m + Z + t * C,  C = Tc * (sign * (m - other)) + Zc
            # sign = +1 when the colour is (m - other) [b in b-g, g in g-r],
            # -1 when it is (other - m) [g in b-g, r in g-r].
            C, var_ZC, Tc = colour[ckey]
            t = ts.get(coef)
            M = m + ens.zp[zkey][0] + t.value * C
            dM_dm = 1.0 + sign * t.value * Tc
            dM_do = -sign * t.value * Tc
            dC = C - ens.colour_mean[zkey]
            var = (dM_dm ** 2 * e_m ** 2 + dM_do ** 2 * e_other ** 2
                   + sem0(zkey) ** 2 + t.value ** 2 * var_ZC
                   + (t.sigma * dC) ** 2)
            return M, np.sqrt(var)

        if "B" in bands:
            out["B"] = band(b, eb, g, eg, +1, "b", "Tb_bv", "bv")
        if bands.get("V") == "bv":
            out["V"] = band(g, eg, b, eb, -1, "v_bv", "Tv_bv", "bv")
            if "vr" in colour and "v_vr" in ens.zp and ts.get("Tv_vr") is not None:
                # Frames with no usable blue measurement (a red star near its
                # minimum) take V from V - R rather than being dropped.
                Vb, eVb = out["V"]
                Vr, eVr = band(g, eg, r, er, +1, "v_vr", "Tv_vr", "vr")
                use = ~np.isfinite(Vb)
                out["V"] = (np.where(use, Vr, Vb), np.where(use, eVr, eVb))
        elif bands.get("V") == "vr":
            out["V"] = band(g, eg, r, er, +1, "v_vr", "Tv_vr", "vr")
        if "R" in bands:
            out["R"] = band(r, er, g, eg, -1, "r", "Tr_vr", "vr")
    return out


# ---------------------------------------------------------------------------
# Held-out check: does transforming help at the target's brightness and colour?
# ---------------------------------------------------------------------------
# A coefficient's sigma says how well the slope is known, not whether
# transforming helps. On a camera whose instrumental colours are compressed
# (b - g moving 0.2 mag per mag of B - V, Tbv 4-5: an OSC sensor with no IR
# cut), a rich field pins Tbv to +-0.09 and it passes the gate, yet Tbv x
# (b - g) multiplies every frame's colour noise by 4-5: on David0944's
# ASI585MC NGC 3532 master transformed B scattered 0.64 mag against 0.13
# untransformed. Transforming pays where the colour error it removes beats the
# noise it adds, which depends on the star: bright stars gain, faint ones
# lose. So each band is checked on comparison stars held out of the fit,
# the ones nearest the target in brightness and instrumental colour.
CHECK_MIN_STARS = 8              # held-out comps a band's check needs
CHECK_NEAREST = (15, 50)         # comps compared: n // 3, clipped to this
CHECK_MAX_FRAMES = 400           # frames the check uses (evenly spaced): colour
                                 # terms are star properties, and 400 frames pin
                                 # an RMS; all 4000 of a long run cost ~10 s
CHECK_TOLERANCE = 1.05           # transform unless it is >5% worse: AAVSO asks for
                                 # transformed data, and a band its colour term
                                 # barely moves (Tr_vr ~0.05) ties either way
_CHECK_CHANNEL = {"B": "b", "V": "g", "R": "r"}


@dataclass
class BandCheck:
    """Held-out comparison of transformed vs untransformed magnitudes."""
    band: str
    keep: Optional[bool]        # True transform, False leave as measured, None unchecked
    n: int = 0                  # held-out comps compared
    rms_t: float = float("nan")  # robust RMS per frame of (transformed - catalog)
    rms_u: float = float("nan")  # same, ensemble zero point and no colour term
    v_lo: float = float("nan")   # catalog V span of the comps compared
    v_hi: float = float("nan")
    folds: int = 0


def _robust_rms(d: np.ndarray) -> float:
    """1.4826 x median |d|: sigma for unbiased Gaussian residuals, and it grows
    with a bias as well as with scatter, which is what matters to a report."""
    a = np.asarray(d, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(1.4826 * np.median(np.abs(a))) if a.size else float("nan")


def _fold_ids(level: np.ndarray):
    """Fold of each comparison star: stars ranked by brightness and dealt out
    in turn, so every fold spans the full brightness range. Leave-one-out
    when sparse; 5 folds up to 60 stars, then 3 (each fold fit is a full
    fit_transform)."""
    n = int(level.size)
    k = n if n < 10 else (5 if n < 60 else 3)
    order = np.argsort(np.where(np.isfinite(level), level, np.inf), kind="stable")
    fold = np.empty(n, dtype=int)
    fold[order] = np.arange(n) % max(k, 1)
    return fold, k


def check_bands(inst: Dict[str, np.ndarray], cat: Dict[str, np.ndarray], bands,
                saved: Optional[TransformSet] = None,
                target: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, BandCheck]:
    """For each band in `bands` (B/V/R, as Ensemble.bands() gives them),
    compare transformed with untransformed magnitudes on held-out comps.

    Every comp is transformed by coefficients and zero points fitted on the
    other folds, exactly as the export fits them (field fit, gaps filled from
    `saved`); its untransformed magnitude takes the other folds' per-frame
    ensemble zero point with no colour term. The comps nearest the target in
    the band's instrumental magnitude and colour (b - g for B and V, g - r
    for R; each axis scaled by the comps' spread) are compared by robust RMS
    per frame. keep is True when transforming is no worse there (within
    CHECK_TOLERANCE).

    inst/cat are as fit_transform takes them; target is the target's
    per-frame {"b","g","r"} instrumental magnitudes (None: all comps).
    """
    b, g, r = (np.asarray(inst[k], dtype=np.float64) for k in ("b", "g", "r"))
    if b.ndim == 1:
        b, g, r = b[:, None], g[:, None], r[:, None]
    tgt = None
    if target is not None:
        tgt = {c: np.atleast_1d(np.asarray(target[c], dtype=np.float64)) for c in ("b", "g", "r")}
    if b.shape[1] > CHECK_MAX_FRAMES:
        fr = np.unique(np.linspace(0, b.shape[1] - 1, CHECK_MAX_FRAMES).round().astype(int))
        b, g, r = b[:, fr], g[:, fr], r[:, fr]
        if tgt is not None and all(v.size == inst["b"].shape[1] for v in tgt.values()):
            tgt = {c: v[fr] for c, v in tgt.items()}
    ins = {"b": b, "g": g, "r": r}
    C = {k: np.asarray(cat[k], dtype=np.float64) for k in ("B", "V", "R")}
    n, nf = b.shape
    want = [B for B in ("B", "V", "R") if B in (bands or {})]
    out: Dict[str, BandCheck] = {}
    if not want:
        return out
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN medians
        fold, k = _fold_ids(np.nanmedian(g, axis=1) if nf else np.full(n, np.nan))
        dt = {B: np.full((n, nf), np.nan) for B in want}
        du = {B: np.full((n, nf), np.nan) for B in want}
        for f in range(k):
            te = fold == f
            tr = ~te
            if np.count_nonzero(tr) < 3 or not np.any(te):
                continue
            ins_tr = {c: v[tr] for c, v in ins.items()}
            cat_tr = {c: v[tr] for c, v in C.items()}
            ts_f = merge_saved(fit_transform(ins_tr, cat_tr), saved)
            ens_f = build_ensemble(ts_f, ins_tr, cat_tr)
            o = apply(ens_f, {c: v[te] for c, v in ins.items()},
                      {c: np.zeros_like(v[te]) for c, v in ins.items()})
            for B in want:
                if B in o:
                    dt[B][te] = o[B][0] - C[B][te, None]
                ch = _CHECK_CHANNEL[B]
                zp = _robust_zp(C[B][tr, None] - ins[ch][tr])[0]
                du[B][te] = ins[ch][te] + zp[None, :] - C[B][te, None]

        for B in want:
            ch = _CHECK_CHANNEL[B]
            lvl = np.nanmedian(ins[ch], axis=1)
            col = np.nanmedian(b - g if B in ("B", "V") else g - r, axis=1)
            ok = (np.isfinite(lvl) & np.any(np.isfinite(dt[B]), axis=1)
                  & np.any(np.isfinite(du[B]), axis=1))
            n_ok = int(np.count_nonzero(ok))
            if n_ok < CHECK_MIN_STARS:
                out[B] = BandCheck(B, None, n=n_ok, folds=k)
                continue
            d2 = np.zeros(n)
            if tgt is not None:
                t = tgt
                t_lvl = np.nanmedian(t[ch])
                t_col = np.nanmedian(t["b"] - t["g"] if B in ("B", "V") else t["g"] - t["r"])
                if np.isfinite(t_lvl):
                    s = max(1.4826 * float(np.nanmedian(np.abs(lvl[ok] - np.nanmedian(lvl[ok])))), 0.05)
                    d2 = d2 + ((lvl - t_lvl) / s) ** 2
                if np.isfinite(t_col):
                    cc = np.where(np.isfinite(col), col, np.nanmedian(col[ok]))
                    s = max(1.4826 * float(np.nanmedian(np.abs(cc[ok] - np.nanmedian(cc[ok])))), 0.01)
                    d2 = d2 + ((cc - t_col) / s) ** 2
            kk = min(n_ok, int(np.clip(n_ok // 3, *CHECK_NEAREST)))
            cand = np.where(ok)[0]
            pick = cand[np.argsort(d2[cand], kind="stable")[:kk]]
            rt = _robust_rms(dt[B][pick])
            ru = _robust_rms(du[B][pick])
            keep = (bool(rt <= CHECK_TOLERANCE * ru)
                    if (np.isfinite(rt) and np.isfinite(ru)) else None)
            vv = C["V"][pick]
            vv = vv[np.isfinite(vv)]
            out[B] = BandCheck(B, keep, n=int(pick.size), rms_t=rt, rms_u=ru,
                               v_lo=float(vv.min()) if vv.size else float("nan"),
                               v_hi=float(vv.max()) if vv.size else float("nan"),
                               folds=k)
    return out


# ---------------------------------------------------------------------------
# Target guard: is the transformed point less accurate than the one it replaces?
# ---------------------------------------------------------------------------
# The held-out check judges the comparison stars nearest the target, whose
# colors spread around the target's, so it can misjudge the target itself.
# The target's own frame-to-frame scatter is measured both ways, from
# consecutive-frame differences (they cancel the star's slow real change; a
# fast one leaks into both series alike).  Read against B/V/R, a band left
# as measured (TB/TG/TR) is off by the color correction the transformation
# would have applied, the median of (transformed - as measured) over the
# run, which is well determined however noisy the frames are.  AAVSO asks
# for transformed data, so a band is left as measured only where
# transforming makes each point clearly worse on the standard system: its
# scatter exceeds sqrt(correction^2 + scatter as measured^2) by more than
# TARGET_TOLERANCE.  That happens when
# the target's color sits near the comps' and the color term mostly adds
# noise, as on a camera with compressed colors.  A bright star off the
# comps' colors transforms however much noise the color term adds, because
# the correction outweighs it.
TARGET_TOLERANCE = 1.25          # transformed may be up to 25% worse per point: a
                                 # color term that barely moves the band (Tr_vr ~0.05)
                                 # is a tie the scatter estimates can tip either way,
                                 # and AAVSO asks for transformed data
TARGET_NOISE_FLOOR = 0.01        # mag per frame: a transformed scatter below this
                                 # always transforms
TARGET_MIN_PAIRS = 50            # consecutive frame pairs the guard needs; fewer
                                 # and the scatter estimates are too loose to act on


@dataclass
class NoiseCheck:
    """The target, transformed vs as measured, on the standard system."""
    band: str
    keep: Optional[bool]          # True transform, False leave as measured, None unchecked
    p2p_t: float = float("nan")   # robust per-frame scatter, transformed
    p2p_u: float = float("nan")   # same, as measured (ensemble zero point, no color term)
    shift: float = float("nan")   # median (transformed - as measured): the color correction
    pairs: int = 0

    @property
    def err_u(self) -> float:
        """Per-frame error of the as-measured band read as B/V/R."""
        return float(np.hypot(self.shift, self.p2p_u))


def p2p_scatter(m) -> Tuple[float, int]:
    """(per-frame scatter, pairs) of a time series from its consecutive
    differences: their standard deviation / sqrt(2), after clipping at 4
    MAD-sigma (a cosmic ray or a bad frame).  Slow real variation cancels;
    missing frames are skipped, so their neighbours pair up.  The clipped
    standard deviation, not the MAD itself: the MAD is too loose to compare
    two scatters at 50 pairs (a 1.08 ratio read above 1.25 one time in six,
    against one in a hundred)."""
    a = np.asarray(m, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    if a.size < 2:
        return float("nan"), 0
    d = np.diff(a)
    med = np.median(d)
    s = 1.4826 * np.median(np.abs(d - med))
    if s > 0:
        d = d[np.abs(d - med) < 4.0 * s]
    return float(np.std(d) / np.sqrt(2.0)), int(a.size - 1)


def check_target_noise(res_t: Dict[str, Any], inst_c: Dict[str, np.ndarray],
                       cat: Dict[str, np.ndarray], inst_t: Dict[str, np.ndarray],
                       bands=("B", "V", "R"), order=None) -> Dict[str, NoiseCheck]:
    """For each band in `bands` that `res_t` (apply()'s output for the
    target) holds, compare the target transformed with the band as measured
    (its channel plus the comps' per-frame ensemble zero point against
    catalog B/V/R, as TB/TG/TR are written).  keep is False when the
    transformed per-frame scatter exceeds both TARGET_NOISE_FLOOR and
    TARGET_TOLERANCE x the as-measured band's error read as B/V/R,
    sqrt(shift^2 + p2p_u^2).

    inst_c / cat are the comps' (n_stars, n_frames) instrumental and catalog
    magnitudes as fit_transform takes them, inst_t the target's per-frame
    {"b","g","r"}; `order` puts frames in time order (None: as stored).
    """
    out: Dict[str, NoiseCheck] = {}
    idx = None if order is None else np.asarray(order, dtype=int)
    for B in bands:
        if B not in (res_t or {}):
            continue
        ch = _CHECK_CHANNEL[B]
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)     # all-NaN frames
            zc = np.asarray(cat[B], dtype=np.float64)[:, None] - np.asarray(inst_c[ch], dtype=np.float64)
            zp = _robust_zp(zc)[0]
            mt = np.asarray(res_t[B][0], dtype=np.float64)
            mu = np.asarray(inst_t[ch], dtype=np.float64) + zp
        if idx is not None and idx.size == mt.size == mu.size:
            mt, mu = mt[idx], mu[idx]
        # both series on the same frames, so the pairs match
        both = np.isfinite(mt) & np.isfinite(mu)
        st, n_t = p2p_scatter(mt[both])
        su, _n = p2p_scatter(mu[both])
        shift = float(np.median(mt[both] - mu[both])) if np.any(both) else float("nan")
        nc = NoiseCheck(B, None, p2p_t=st, p2p_u=su, shift=shift, pairs=n_t)
        if n_t >= TARGET_MIN_PAIRS and np.isfinite(st) and np.isfinite(nc.err_u):
            nc.keep = not (st > TARGET_TOLERANCE * nc.err_u and st > TARGET_NOISE_FLOOR)
        out[B] = nc
    return out


# ---------------------------------------------------------------------------
# Saved sets (the caller keeps the JSON, e.g. in QSettings)
# ---------------------------------------------------------------------------
def camera_key(header) -> str:
    """Which saved set applies: camera, telescope and filter from the header.
    Colour terms belong to that combination, not to the observer."""
    def s(*keys):
        for k in keys:
            try:
                v = header.get(k) if header is not None else None
            except Exception:
                v = None
            if v not in (None, ""):
                return " ".join(str(v).split())
        return ""
    parts = [s("INSTRUME", "CAMERA"), s("TELESCOP"), s("FILTER")]
    parts = [p for p in parts if p]
    return " | ".join(parts) if parts else "default"


def saved_set(store: Dict[str, Any], key: str) -> Optional[TransformSet]:
    d = (store or {}).get(key)
    if not isinstance(d, dict):
        return None
    try:
        return TransformSet.from_dict(d)
    except Exception:
        return None


def remember(store: Dict[str, Any], key: str, ts: TransformSet) -> Dict[str, Any]:
    """Store the field-fitted, usable coefficients of `ts` under `key`,
    keeping earlier values for any it couldn't fit."""
    store = dict(store or {})
    old = saved_set(store, key)
    keep = TransformSet(date=ts.date, n_frames=ts.n_frames)
    for k in COEFF_ORDER:
        c = ts.coeffs.get(k)
        if c is not None and c.usable() and c.origin == "field":
            keep.coeffs[k] = replace(c, origin=f"saved {ts.date}")
        elif old is not None and old.get(k) is not None:
            keep.coeffs[k] = old.coeffs[k]
    if keep.coeffs:
        store[key] = keep.to_dict()
    return store
