# build_hr_backdrop.py -- the Gaia backdrop for WIMI's H-R diagram.
#
# Gaia stars within 100 pc with a good parallax, binned into a density map in
# (BP-RP, M_G). The app ships only the map (data/gaia/hr_backdrop_100pc.npz),
# never queries for it.
#
#   python gaia/build_hr_backdrop.py [raw_cache.npz]
#
# The query result is cached in raw_cache.npz (default: beside this script) so
# the map can be rebinned without asking the archive again.

import os
import sys
import time
import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "src", "setiastro", "data", "gaia", "hr_backdrop_100pc.npz")

RELEASE = "DR4"
# 100 pc, parallax better than 10 sigma, DR4's own astrometry-quality flag
# (without it 5-sigma alone keeps ~10x too many stars within 100 pc).
WHERE = ("parallax >= 10 AND parallax > 10 * parallax_error "
         "AND unreliable_astrometry = 'False' "
         "AND bp_rp IS NOT NULL AND phot_g_mean_mag IS NOT NULL")
ADQL = ("SELECT phot_g_mean_mag, bp_rp, parallax, ruwe "
        f"FROM gaia{RELEASE.lower()}.gaia_source WHERE {WHERE}")

# Bins: BP-RP -0.75..5.25 in 0.0125 mag, M_G -5..20 in 0.025 mag.
X0, X1, DX = -0.75, 5.25, 0.0125
Y0, Y1, DY = -5.0, 20.0, 0.025


def fetch(cache):
    if os.path.isfile(cache):
        d = np.load(cache)
        print(f"cached: {cache} ({d['g'].size:,} rows)")
        return d["g"], d["bp_rp"], d["plx"], d["ruwe"]
    from astroquery.gaia import Gaia
    Gaia.ROW_LIMIT = -1
    t0 = time.time()
    print("querying the ESA Gaia archive ...")
    print(ADQL)
    # Anonymous jobs stop at 50,000 rows, so ask in sky chunks: source_id
    # carries the HEALPix level-12 pixel in its top bits, so equal id ranges
    # are equal sky areas. A chunk that reaches the cap is split again.
    SID_MAX = 12 * 4 ** 12 * 2 ** 35
    CAP = 50000
    todo = [(k * SID_MAX // 32, (k + 1) * SID_MAX // 32) for k in range(32)]
    parts = []
    while todo:
        lo, hi = todo.pop(0)
        q = f"{ADQL} AND source_id >= {lo} AND source_id < {hi}"
        for wait in (0, 5, 20, 60):
            if wait:
                time.sleep(wait)
            try:
                t = Gaia.launch_job_async(q).get_results()
                break
            except Exception as e:                       # 429 / 5xx: retry
                print(f"  retry after {e}")
        else:
            raise RuntimeError("the archive kept failing")
        if len(t) >= CAP:
            mid = (lo + hi) // 2
            todo[:0] = [(lo, mid), (mid, hi)]
            print(f"  chunk at the cap, split: {lo}..{hi}")
            continue
        parts.append(t)
        print(f"  {len(t):6,} rows  (total {sum(len(p) for p in parts):,})")
    print(f"{sum(len(p) for p in parts):,} rows in {time.time() - t0:.0f} s")
    g = np.concatenate([np.asarray(t["phot_g_mean_mag"], dtype=np.float32) for t in parts])
    bp_rp = np.concatenate([np.asarray(t["bp_rp"], dtype=np.float32) for t in parts])
    plx = np.concatenate([np.asarray(t["parallax"], dtype=np.float64) for t in parts])
    ruwe = np.concatenate([np.asarray(np.ma.filled(t["ruwe"], np.nan), dtype=np.float32)
                           for t in parts])
    np.savez_compressed(cache, g=g, bp_rp=bp_rp, plx=plx, ruwe=ruwe)
    return g, bp_rp, plx, ruwe


def main():
    cache = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "hr_backdrop_raw.npz")
    g, bp_rp, plx, ruwe = fetch(cache)
    ok = np.isfinite(g) & np.isfinite(bp_rp) & (plx > 0)
    g, bp_rp, plx = g[ok], bp_rp[ok], plx[ok]
    mg = g + 5.0 * np.log10(plx / 100.0)          # M_G = G + 5 log10(plx_mas / 100)
    nx = int(round((X1 - X0) / DX))
    ny = int(round((Y1 - Y0) / DY))
    H, _, _ = np.histogram2d(bp_rp, mg, bins=[nx, ny], range=[[X0, X1], [Y0, Y1]])
    counts = np.minimum(H.T, 65535).astype(np.uint16)        # rows = M_G, columns = BP-RP
    inside = int(H.sum())
    print(f"{g.size:,} stars, {inside:,} inside the map, peak bin {int(H.max())}")
    wd = int(np.sum(mg > 3.0 * bp_rp + 9.0))                 # a rough white-dwarf split
    print(f"white dwarfs (rough): {wd:,}")
    np.savez_compressed(
        OUT, counts=counts,
        x_range=np.array([X0, X1], dtype=np.float64),
        y_range=np.array([Y0, Y1], dtype=np.float64),
        n_stars=np.int64(g.size),
        release=np.array(RELEASE),
        selection=np.array(WHERE),
        built=np.array(datetime.date.today().isoformat()))
    print(f"wrote {os.path.abspath(OUT)} ({os.path.getsize(OUT) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
