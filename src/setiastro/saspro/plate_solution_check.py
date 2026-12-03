# src/setiastro/saspro/plate_solution_check.py
# SetiAstro Suite Pro -- does this image's plate solution actually fit it?
#
# Copyright (c) 2026 Franklin Marek / SetiAstro

"""
SPCC, SSSC and NBExtract look stars up by sky position, so they trust the
image's WCS. A wrong solution does not make them fail: detected stars still
land within a few arcseconds of SOME catalog star by chance, the calibration
runs on those, and the result is quietly wrong.

wcs_match_test() tells the two apart without knowing how deep the catalog or
the image goes. It counts detections with a catalog star within the match
radius, then counts again with every detection shifted a fixed distance in
eight directions, far more than any usable solution is ever off. Those
shifted counts are pure coincidence at this field's own star density, so they
measure chance directly. A right solution beats chance many times over; a
wrong one (another field, a mirror image, a wrong scale) matches at about
chance, however many Gaia groups are installed.
"""

from __future__ import annotations

import math

import numpy as np
from PyQt6.QtCore import QCoreApplication, QSettings
from PyQt6.QtWidgets import QMessageBox

MATCH_RADIUS_ARCSEC = 3.0      # the radius SPCC and SSSC match with
BINNED_MATCH_MAX_ARCSEC = 6.0  # ceiling for a solution found on a binned copy
DECOY_OFFSET_ARCSEC = 60.0     # far past any usable solution's error
MIN_CATALOG_STARS = 15         # fewer in the field: too little to judge
MIN_DETECTIONS = 10
CHANCE_P = 0.01                # this many matches this likely by chance = bad


def _tr(text: str) -> str:
    return QCoreApplication.translate("PlateSolutionCheck", text)


def _header_number(header, key: str) -> float | None:
    """A numeric card from an astropy Header or a plain dict, or None."""
    try:
        value = header.get(key) if hasattr(header, "get") else None
    except Exception:
        return None
    if isinstance(value, (tuple, list)):
        value = value[0] if value else None
    if isinstance(value, dict):
        value = value.get("value")
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def match_radius_arcsec(*headers) -> float:
    """How close a detection must sit to a catalog star to be that star.

    3" for a normal solution. A solution found on a binned copy (SOLVBIN,
    plate_solver's retry for out-of-focus or faint stars) is only as precise
    as the binned pixels it was fitted on. On stevecoh's out-of-focus
    NGC 7380 a 4x4 solve put the brighter stars a median 2.05" from Gaia
    (p90 2.95"), against 1.12" for the full-resolution solve, and a 3" match
    dropped 23 % of them. For such a solution the radius is its own
    95th-percentile error (SOLVP95), capped at BINNED_MATCH_MAX_ARCSEC. Every
    full-resolution solve keeps exactly 3".

    The first header that carries SOLVBIN decides. A document's wcs_header
    is a WCS-only copy without the SOLV* cards, so callers pass the
    original_header as well.
    """
    for header in headers:
        if header is None:
            continue
        binned = _header_number(header, "SOLVBIN")
        if binned is None:
            continue
        p95 = _header_number(header, "SOLVP95")
        if binned < 2 or p95 is None:
            return MATCH_RADIUS_ARCSEC
        return float(min(BINNED_MATCH_MAX_ARCSEC, max(MATCH_RADIUS_ARCSEC, p95)))
    return MATCH_RADIUS_ARCSEC


def dialog_match_radius(dlg) -> float:
    """match_radius_arcsec for a calibration dialog's active image."""
    headers = [getattr(dlg, "current_header", None)]
    try:
        doc = dlg.doc_manager.get_active_document()
        meta = getattr(doc, "metadata", None) or {}
        headers += [meta.get("original_header"), meta.get("fits_header"), meta.get("header")]
    except Exception:
        pass
    return match_radius_arcsec(*headers)


def _unit(ra_deg, dec_deg) -> np.ndarray:
    ra = np.radians(np.asarray(ra_deg, dtype=np.float64))
    dec = np.radians(np.asarray(dec_deg, dtype=np.float64))
    c = np.cos(dec)
    return np.column_stack([c * np.cos(ra), c * np.sin(ra), np.sin(dec)])


def _shift(ra_deg, dec_deg, east_arcsec: float, north_arcsec: float):
    """Move sky positions by a small offset, in arcsec east and north."""
    dec = np.clip(np.asarray(dec_deg, dtype=np.float64) + north_arcsec / 3600.0,
                  -90.0, 90.0)
    cosd = np.maximum(np.cos(np.radians(dec)), 1e-6)
    ra = np.asarray(ra_deg, dtype=np.float64) + east_arcsec / 3600.0 / cosd
    return np.mod(ra, 360.0), dec


def _chance_p(matched: int, chance: float) -> float:
    """P(at least `matched` coincidences) for a Poisson mean of `chance`."""
    if matched <= 0:
        return 1.0
    if chance <= 0.0:
        return 0.0
    from scipy.special import gammainc       # P(X >= m) = P(m, mean), regularised
    return float(gammainc(matched, chance))


def wcs_match_test(det_ra, det_dec, cat_ra, cat_dec,
                   radius_arcsec: float = MATCH_RADIUS_ARCSEC,
                   offset_arcsec: float = DECOY_OFFSET_ARCSEC) -> dict:
    """
    How many detections sit on a catalog star, against how many would by chance.

    det_*: detected stars' sky positions through the WCS under test.
    cat_*: catalog stars over the detections plus offset_arcsec of margin.

    Returns a dict:
      verdict  "good", "bad", or "unknown" when there is too little to judge
      matched  detections with a catalog star within radius_arcsec
      chance   mean count with the detections shifted (coincidences)
      p        chance of `matched` or more coincidences
      n_det    detections tested
      n_cat    catalog stars inside the detections' own footprint
    """
    from scipy.spatial import cKDTree

    det_ra = np.asarray(det_ra, dtype=np.float64).ravel()
    det_dec = np.asarray(det_dec, dtype=np.float64).ravel()
    cat_ra = np.asarray(cat_ra, dtype=np.float64).ravel()
    cat_dec = np.asarray(cat_dec, dtype=np.float64).ravel()
    out = {"verdict": "unknown", "matched": 0, "chance": 0.0, "p": 1.0,
           "n_det": int(det_ra.size), "n_cat": 0}
    if det_ra.size == 0 or cat_ra.size == 0:
        return out

    # Catalog stars in the field itself (the read carries a margin for the
    # shifted copies). RA is taken relative to the field so 0/360 can't split it.
    ra0 = float(np.median(det_ra))
    d_rel = np.mod(det_ra - ra0 + 180.0, 360.0) - 180.0
    c_rel = np.mod(cat_ra - ra0 + 180.0, 360.0) - 180.0
    n_cat = int(np.count_nonzero(
        (c_rel >= d_rel.min()) & (c_rel <= d_rel.max())
        & (cat_dec >= det_dec.min()) & (cat_dec <= det_dec.max())))

    tree = cKDTree(_unit(cat_ra, cat_dec))
    chord = 2.0 * math.sin(math.radians(radius_arcsec / 3600.0) / 2.0)

    def _count(ra, dec) -> int:
        d, _ = tree.query(_unit(ra, dec), k=1, distance_upper_bound=chord)
        return int(np.count_nonzero(np.isfinite(d)))

    matched = _count(det_ra, det_dec)
    shifted = []
    for k in range(8):
        a = k * math.pi / 4.0
        shifted.append(_count(*_shift(det_ra, det_dec,
                                      offset_arcsec * math.cos(a),
                                      offset_arcsec * math.sin(a))))
    chance = float(np.mean(shifted))
    p = _chance_p(matched, chance)
    out.update(matched=matched, chance=chance, p=p, n_cat=n_cat)

    if n_cat < MIN_CATALOG_STARS or det_ra.size < MIN_DETECTIONS:
        return out
    # Bad: no better than chance, or so close to it that coincidences would
    # be a large share of the stars the calibration then uses.
    out["verdict"] = "bad" if (p > CHANCE_P or matched < 2.0 * chance) else "good"
    return out


def check_gaia_library(sky_coords,
                       radius_arcsec: float = MATCH_RADIUS_ARCSEC) -> dict | None:
    """wcs_match_test against the local Gaia library; None when it isn't installed."""
    from setiastro.saspro.gaia_database import get_library
    lib = get_library()
    if not lib.installed_bands():
        return None
    sc = np.asarray(sky_coords, dtype=np.float64)
    ra, dec = sc[:, 0], sc[:, 1]
    pad = (DECOY_OFFSET_ARCSEC + float(radius_arcsec)) / 3600.0
    dec_min = max(-90.0, float(dec.min()) - pad)
    dec_max = min(90.0, float(dec.max()) + pad)
    cosd = max(1e-6, math.cos(math.radians(max(abs(dec_min), abs(dec_max)))))
    ra_min = float(ra.min()) - pad / cosd
    ra_max = float(ra.max()) + pad / cosd
    if ra_min < 0.0 or ra_max > 360.0:         # the box crosses 0h: read the band
        ra_min, ra_max = 0.0, 360.0
    cat_ra, cat_dec = lib.positions_in_box(ra_min, ra_max, dec_min, dec_max)
    return wcs_match_test(ra, dec, cat_ra, cat_dec, radius_arcsec=float(radius_arcsec))


def _have_blind_index() -> bool:
    try:
        from setiastro.saspro.gaia_quad_index import get_quad_library
        return bool(get_quad_library().any_installed())
    except Exception:
        return False


def ask_about_plate_solution(parent, res: dict, tool: str) -> str:
    """The prompt, with its fixes as buttons (widgets/action_prompt.py).
    Returns "resolve" (Gaia blind re-solve), "solve" (the Plate Solver's
    usual chain), "library" (open the Gaia Library to build a Blind Solve
    Index), "continue" or "cancel"."""
    have_index = _have_blind_index()
    if res["matched"] <= 0:
        found = _tr("No Gaia catalog star lines up with any of the {0:,} stars "
                    "found in this image, though {1:,} catalog stars lie in "
                    "this field.").format(res["n_det"], res["n_cat"])
    else:
        found = _tr("Gaia catalog stars line up with only {0:,} of the {1:,} "
                    "stars found in this image: little more than chance alone "
                    "gives in this field (about {2:,.0f})."
                    ).format(res["matched"], res["n_det"], res["chance"])
    text = found + "\n\n" + _tr(
        "The plate solution on this image is most likely inaccurate, so {0} "
        "would calibrate against the wrong stars.").format(tool)
    from setiastro.saspro.widgets.action_prompt import Action, ask_action
    actions = []
    if have_index:
        actions.append(Action(
            "resolve", _tr("Re-solve and Retry"), "recommended",
            _tr("Solves the image again with the Gaia blind solver, which ignores the "
                "current solution and finds the field from the star pattern alone, "
                "then runs this step again.")))
    else:
        actions.append(Action(
            "solve", _tr("Plate Solve and Retry"), "recommended",
            _tr("Solves the image again with the Plate Solver, then runs this step again.")))
        actions.append(Action(
            "library", _tr("Build a Blind Solve Index"), "advanced",
            _tr("Opens the Gaia Library, where a Blind Solve Index can be built. "
                "With one, images can be re-solved from their stars alone.")))
    actions.append(Action(
        "continue", _tr("Continue Anyway"), "risky",
        _tr("Calibrates against the stars this solution points at; the result "
            "is likely wrong.")))
    choice = ask_action(parent, _tr("Plate Solution Looks Wrong"), text, actions)
    return choice or "cancel"


def _main_window_of(widget):
    """The main window (it has the Plate Solver action), from any child."""
    w = widget
    while w is not None:
        if hasattr(w, "act_plate_solve"):
            return w
        w = w.parent() if hasattr(w, "parent") else None
    try:
        from PyQt6.QtWidgets import QApplication
        for top in QApplication.topLevelWidgets():
            if hasattr(top, "act_plate_solve"):
                return top
    except Exception:
        pass
    return None


def offer_plate_solve(parent, doc, *, tool: str, text: str = "") -> bool:
    """`doc` has no plate solution (or none this tool can use). Offer to solve
    it now, as buttons (widgets/action_prompt.py). Returns True when it was
    solved and the caller should carry on (retry its step); False otherwise.

        if not has_wcs:
            if not offer_plate_solve(self, doc, tool=self.tr("Magnitude")):
                return
            # solved: carry on with the step
    """
    from setiastro.saspro.widgets.action_prompt import Action, ask_action
    msg = text or _tr(
        "{0} needs a plate-solved image: one whose header records where in the "
        "sky it points. This image isn't solved yet.").format(tool)
    choice = ask_action(parent, _tr("Image Not Plate-Solved"), msg, [
        Action("solve", _tr("Plate Solve and Retry"), "recommended",
               _tr("Solves the image with the Plate Solver, then carries on.")),
        Action("open", _tr("Open the Plate Solver"), "advanced",
               _tr("Opens the Plate Solver window, to pick the solver and its "
                   "settings yourself.")),
    ], icon="info")
    main = _main_window_of(parent)
    if choice == "open":
        act = getattr(main, "act_plate_solve", None)
        if act is not None:
            act.trigger()
        return False
    if choice != "solve" or doc is None or getattr(doc, "image", None) is None:
        return False
    # Solve; on failure plate_solver offers the missing-solver fixes (Gaia
    # Library, Locate ASTAP, astrometry.net key, the Plate Solver window)
    # and solves again once one is set up.
    from setiastro.saspro.plate_solver import solve_doc_with_fixes
    try:
        return bool(solve_doc_with_fixes(parent, doc, QSettings(), solve_parent=main or parent))
    except Exception as e:
        QMessageBox.warning(parent, _tr("Plate Solve Failed"),
                            _tr("The Plate Solver could not solve this image:\n\n{0}").format(e))
        return False


def resolve_active_doc(dlg, *, blind: bool = True) -> tuple[bool, str]:
    """Re-solve the dialog's active document in place: the Gaia blind solver
    (blind=True) or the Plate Solver's usual chain."""
    from setiastro.saspro.plate_solver import plate_solve_doc_inplace
    dm = getattr(dlg, "doc_manager", None)
    doc = dm.get_active_document() if dm is not None else None
    if doc is None or getattr(doc, "image", None) is None:
        return False, _tr("No active image.")
    parent = getattr(dlg, "main_win", None) or dlg
    try:
        ok, res = plate_solve_doc_inplace(parent, doc, QSettings(), gaia_blind=blind)
    except Exception as e:
        return False, str(e)
    return (True, "") if ok else (False, str(res))


def check_dialog_plate_solution(dlg, sky_coords, *, tool: str, log_tag: str) -> str:
    """
    For a calibration dialog that has just put its SEP detections through the
    image's WCS. Returns "ok" to carry on, "stop" to end the step here, or
    "resolved" when the image was just re-solved and the step should start over.
    Headless runs never prompt: a solution that looks wrong stops them.
    """
    radius = dialog_match_radius(dlg)
    try:
        res = check_gaia_library(sky_coords, radius_arcsec=radius)
    except Exception as e:
        print(f"[{log_tag}] Plate solution check skipped: {e}")
        return "ok"
    if res is None:
        return "ok"                        # no local Gaia library to check against
    print(f"[{log_tag}] Plate solution check: {res['matched']:,} of "
          f"{res['n_det']:,} detections on a Gaia star within {radius:.1f}\", "
          f"chance ~{res['chance']:.1f} "
          f"(p={res['p']:.2g}), {res['n_cat']:,} catalog stars in the field "
          f"-> {res['verdict']}")
    if res["verdict"] != "bad":
        return "ok"
    if getattr(dlg, "_headless", False):
        print(f"[{log_tag}] The plate solution looks wrong; stopping (headless run).")
        return "stop"

    choice = ask_about_plate_solution(dlg, res, tool)
    if choice == "continue":
        print(f"[{log_tag}] Continuing on a plate solution that looks wrong (user's choice).")
        return "ok"
    if choice == "library":
        main = getattr(dlg, "main_win", None)
        act = getattr(main, "act_gaia_database", None)
        if act is not None:
            act.trigger()
        return "stop"
    if choice not in ("resolve", "solve"):
        return "stop"
    blind = choice == "resolve"
    ok, msg = resolve_active_doc(dlg, blind=blind)
    if ok:
        print(f"[{log_tag}] Re-solved ({'Gaia blind' if blind else 'Plate Solver'}); "
              f"starting the step over.")
        return "resolved"
    QMessageBox.warning(dlg, _tr("Re-solve Failed"),
                        (_tr("The Gaia blind solver could not solve this image:\n\n{0}") if blind
                         else _tr("The Plate Solver could not solve this image:\n\n{0}")
                         ).format(msg))
    return "stop"
