# src/setiastro/saspro/tool_specs/solve.py
"""
Plate solve, described once. A ToolSpec of kind "header": it returns a WCS
header and writes files. Its params give the options AND, where an option maps
straight onto a solver setting, the setting key (`Param.setting`). The seed
settings that depend on several options at once (manual RA/Dec, radius) are
computed in `_derived_settings`. `plate_solve_cli` derives its parser and the
settings it hands the solver from this.
"""
from __future__ import annotations

from setiastro.saspro.ops.tool_registry import CliSpec, Param, ToolSpec, register
from setiastro.saspro.ops.tool_cli import row_order_param

SOLVER_PREF = {
    "all": "both",
    "gaia": "gaia_only",
    "astap": "astap_only",
    "astrometry": "astrometry_only",
}


def _derived_settings(v: dict) -> dict:
    """Seed settings that depend on more than one option."""
    out: dict = {}
    manual = (v["ra"] is not None and v["dec"] is not None)
    out["astap/seed_mode"] = "manual" if manual else "auto"
    if manual:
        # --ra is DEGREES. The setting it lands in is read back by
        # _parse_ra_input_to_deg, which exists for a GUI text box and has to
        # guess whether what a human typed is hours or degrees:
        #
        #     x = float(s); return x if x > 24.0 else x * 15.0
        #
        # That guess is right for the dialog -- RA is conventionally written in
        # hours -- and wrong for a value this CLI already knows is in degrees.
        # Every target with RA below 24 degrees was being multiplied by 15:
        #
        #     M31  at  10.685 deg  ->  160.3 deg   (150 deg off)
        #     M33  at  23.462 deg  ->  351.9 deg   (328 deg off)
        #     NGC 253 at 11.888 deg -> 178.3 deg
        #
        # The first 1h36m of RA, which is where a good part of the autumn
        # sky sits. A seed that wrong is worse than none: the spiral search
        # quarters a patch of sky the field is not in, fails slowly, and only
        # then falls through to the blind path -- which is exactly the "much
        # slower than a normal solve" the N.I.N.A. reports describe, appearing
        # and disappearing with the target.
        #
        # Writing hours instead of degrees puts the value in the branch the
        # parser handles correctly, and is unambiguous by construction: RA in
        # hours is always <= 24, so there is no guess left to get wrong.
        # Declination needs no such care -- its parser reads a lone number as
        # degrees, which it is.
        out["astap/manual_ra"] = str(float(v["ra"]) / 15.0)
        out["astap/manual_dec"] = str(v["dec"])
    out["astap/seed_radius_mode"] = "value" if v["radius"] is not None else "auto"
    if v["radius"] is not None:
        out["astap/seed_radius_value"] = float(v["radius"])
    out["astap/seed_fov_mode"] = "compute"
    return out


_P = dict(in_preset=False)      # solve has no preset: options feed the settings and the run itself

SOLVE = register(ToolSpec(
    id="solve", name="Plate solve", kind="header",
    summary="Plate-solve images headlessly (WCS header plus optional FITS/.wcs/.ini files).",
    params=[
        Param("input", "str", None, "Input image, or input directory with --batch.", short="-i", **_P),
        Param("output", "str", None, "Output FITS path, or output directory with --batch. "
              "Omit with --in-place.", short="-o", **_P),
        Param("batch", "bool", False, "Treat --input as a directory and solve every image in it.", **_P),
        Param("in_place", "bool", False, "Write the solved header back over the input file "
              "instead of to a new one.", **_P),
        row_order_param(),

        Param("solver", "choice", "all", "Which backends to try (default: all, in the usual "
              "fallback order).", choices=sorted(SOLVER_PREF), group="solver",
              setting="plate_solver/preference", setting_value=SOLVER_PREF.__getitem__, **_P),
        Param("blind", "bool", True, "Use the local quad index when the header carries no "
              "RA/Dec (default: on).", negatable=True, group="solver",
              setting="plate_solver/blind_quads", setting_value=bool, **_P),
        Param("force_blind", "bool", False, "Ignore any RA/Dec in the header and locate the field "
              "from the star pattern. Use when the coordinates are "
              "wrong rather than missing.", group="solver",
              setting="plate_solver/force_blind", setting_value=bool, **_P),
        Param("stretch_backend", "choice", "auto", "Which kernels the internal stretch uses. 'auto' "
              "(default) picks numpy for a single image and "
              "numba for --batch: the solver performs exactly "
              "one stretch per frame, and numba costs ~700ms to "
              "import plus JIT compilation to save ~100ms of "
              "arithmetic, so it only pays off amortised over "
              "many frames. 'numba' forces the JIT kernels, "
              "'numpy' forces the plain ones. The solution is "
              "identical either way.", choices=["auto", "numpy", "numba"], group="solver", **_P),
        Param("pointing", "bool", False, "Pointing only: solve for centre, scale and rotation "
              "and stop there. Skips the SIP distortion fit and "
              "detects a few hundred stars instead of over a "
              "thousand, which is all a mount needs to centre and "
              "a rotator needs to turn. For N.I.N.A., SGP and "
              "anything else solving to point a telescope rather "
              "than to measure a frame. The CD matrix is identical "
              "either way; what is dropped is the polynomial on top "
              "of it.", group="solver",
              setting="plate_solver/pointing_only", setting_value=bool, **_P),

        Param("ra", "float", None, "Seed RA in degrees (requires --dec).", group="manual seed", **_P),
        Param("dec", "float", None, "Seed Dec in degrees (requires --ra).", group="manual seed", **_P),
        Param("scale", "float", None, "Pixel scale in arcsec/px.", group="manual seed",
              setting="astap/manual_scale_arcsec", setting_value=float, setting_when_set=True, **_P),
        Param("radius", "float", None, "ASTAP cone search radius in degrees (default: auto).",
              group="manual seed", **_P),

        Param("wcs", "bool", False, "Also write a .wcs sidecar (header-only FITS) beside "
              "the output, the way ASTAP and Astrometry.net do. May "
              "be used on its own to solve WITHOUT rewriting the "
              "image.", group="sidecar", **_P),
        Param("wcs_only", "bool", False, "Solve and write ONLY the sidecar, leaving the image "
              "untouched. Same effect as --wcs with no output, said "
              "out loud so a script declares its intent and a "
              "contradictory -o is caught rather than obeyed.", group="sidecar", **_P),
        Param("wcs_path", "str", None, "Explicit path for the sidecar. Single-image mode "
              "only; implies --wcs.", group="sidecar", **_P),
        Param("ini", "bool", False, "Also write an ASTAP-style .ini result file (plain "
              "KEY=VALUE: PLTSOLVD, CRVAL/CRPIX, the CD matrix). "
              "This is what N.I.N.A. and other ASTAP-driven "
              "software read back, and it needs no FITS parser. "
              "A failed solve still writes PLTSOLVD=F with the "
              "reason. May be used on its own.", group="sidecar", **_P),
        Param("ini_only", "bool", False, "Solve and write ONLY the .ini, leaving the image "
              "untouched.", group="sidecar", **_P),
        Param("ini_path", "str", None, "Explicit path for the .ini. Single-image mode only; "
              "implies --ini.", group="sidecar", **_P),

        Param("json", "bool", False, "Emit the result as JSON on stdout. Implies --quiet.",
              group="output", **_P),
        Param("quiet", "bool", False, "Suppress solver progress; show it only on failure.",
              group="output", **_P),
        Param("index_status", "bool", False, "Report which blind-solve quad index layers are built, "
              "then exit.", group="output", **_P),
    ],
    cli=CliSpec(
        prog="setiastrosuitepro solve",
        description="Plate-solve images headlessly (in-house Gaia blind/seeded, "
                    "ASTAP, Astrometry.net).",
        epilog="Exit codes: 0 all solved, 1 one or more failed, 2 usage/IO error.",
        settings_derived=_derived_settings,
    ),
))
