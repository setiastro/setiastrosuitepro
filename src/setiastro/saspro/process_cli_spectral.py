# src/setiastro/saspro/process_cli_spectral.py
"""
SPCC, SSSC and NBExtract as `setiastrosuitepro process` tools.

    setiastrosuitepro process spcc -i stack.fits -o spcc.fits
    setiastrosuitepro process sssc -i stack.fits -o sssc.fits --camera-label "2600MC"
    setiastrosuitepro process nbextract -i duo.fits -o m16.fits   (m16_Ha.fits, m16_OIII.fits)
    setiastrosuitepro process spcc --list-curves

These three are not pixel tools (tool_specs / tool_cores). Each needs a
plate-solved colour image, the Gaia and curve libraries and a hidden window to
run in, and NBExtract writes two new images instead of changing the one it is
given. So the command line runs them the way a script or a Function Bundle step
does, through the app's own headless entry points
(spectral_calibration_preset.run_calibration_via_preset and
NBExtractDialog.run_headless), and their options are read off the app's command
table (ops/commands.py): the keys are exactly those ctx.run_command takes, and a
setting gives the same result here as in the app.

They stay out of ops.tool_registry.TOOLS on purpose: a tool there is taken to
fill in its own defaults (ops.command_runner._tool_filled_keys), and
NBExtract's defaults come from its command entry.

No Qt or numpy at import, so `process --help` and `process list` stay cheap.

Written by Franklin Marek
www.setiastro.com
"""
from __future__ import annotations

import sys

from setiastro.saspro.ops.tool_registry import Param, ToolFailed, ToolSpec

# Command ids in the app's command table, and what the command line calls them.
_SFCC, _SSSC, _NBX = "sfcc", "sssc", "nbextract"
_TITLE = {_SFCC: "SPCC", _SSSC: "SSSC", _NBX: "NBExtract"}
_TOOL_ID = {_SFCC: "spcc", _SSSC: "sssc", _NBX: "nbextract"}

_PARAM_TYPE = {"enum": "choice", "dict": "json"}
_CURVE_KEYS = ("sensor", "r_filter", "g_filter", "b_filter", "lp_filter", "lp_filter2")
_NONE = "(None)"
_P = "setiastrosuitepro process "


# ── Options, from the command table ─────────────────────────────────────────

def _params(cid: str) -> list[Param]:
    """The tool's options: the same keys, types and ranges as its command entry."""
    from setiastro.saspro.ops.commands import get_spec
    out = []
    for ps in get_spec(cid).presets:
        text = (ps.desc or ps.help or "").strip()
        ptype = _PARAM_TYPE.get(ps.type, ps.type)
        default, flag = ps.default, None
        if cid in (_SFCC, _SSSC):
            if ps.key in _CURVE_KEYS or ps.key in ("white_reference", "osc_camera"):
                text += " Names as --list-curves shows them; case doesn't matter."
            if "left out" not in text:
                text += f" Default: as last set in the {_TITLE[cid]} window."
        elif ps.key == "preset":
            # "--preset" is the process command's own (a whole preset as JSON), and
            # "SII / Hβ" is no fun to type: a plain string, matched by _filter_type.
            ptype, flag, default = "str", "--filter", None
            text = ("Dual-band filter: Ha / OIII, SII / OIII, SII / Hβ (or SII / Hb) or "
                    "Custom. Spaces and case don't matter, and a product name such as "
                    "L-eXtreme works too. Default: read from the image's FILTER keyword or "
                    "file name, as the NBExtract window does, else Ha / OIII.")
        out.append(Param(ps.key, ptype, default, text,
                         choices=list(ps.enum) if (ps.enum and ptype == "choice") else None,
                         min=ps.min, max=ps.max, flag=flag))
    return out


# ── SPCC / SSSC ──────────────────────────────────────────────────────────────

def _quiet_popups():
    """Progress goes to the console: no status window pops up on the desktop
    part-way through a run (the calibration popup and the plate solver's)."""
    from setiastro.saspro import plate_solver
    plate_solver.set_status_popup_enabled(False)


def _library() -> tuple:
    """(white references, filters, sensors) as the windows list them."""
    from setiastro.saspro.resources import sasp_data_path
    from setiastro.saspro.spectral_calibration_preset import curve_names
    return curve_names(str(sasp_data_path))


def _cameras() -> dict:
    """The OSC cameras as the windows list them."""
    from setiastro.saspro.resources import sasp_data_path
    from setiastro.saspro.spectral_calibration_preset import osc_camera_list
    return osc_camera_list(str(sasp_data_path))


def _match_camera(preset: dict, title: str) -> dict:
    """--osc-camera: the camera by name, forgiving case and punctuation, or a
    unique part of it ("asi533", "seestar s50"). It sets R, G and B (and SPCC's
    sensor), so naming those as well is an error. "mono" or "none": a mono
    camera + filters."""
    if preset.get("osc_camera") is None:
        return preset
    p = dict(preset)
    text = str(p["osc_camera"]).strip()
    if text.lower() in ("", "none", "(none)", "mono"):
        p["osc_camera"] = ""
        return p
    clash = [k for k in ("sensor", "r_filter", "g_filter", "b_filter") if p.get(k) is not None]
    if clash:
        flags = ", ".join("--" + k.replace("_", "-") for k in clash)
        raise ToolFailed(f"{title}: --osc-camera sets the R, G and B curves"
                         + ("" if title == "SSSC" else " and the sensor")
                         + f" from the camera; leave out {flags}.")
    from setiastro.saspro.spectral_osc import match_camera
    cams = _cameras()
    hit = match_camera(cams, text)
    if hit is None:
        from setiastro.saspro.spectral_osc import _norm
        near = [n for n in cams if _norm(text) and _norm(text) in _norm(n)]
        why = (f"'{text}' matches {len(near)} cameras: " + "; ".join(near[:8])
               + ("…" if len(near) > 8 else "") + ". Give more of the name."
               if near else f"no OSC camera is called '{text}'.")
        raise ToolFailed(f"{title}: {why} The names this computer has: "
                         f"{_P}{_TOOL_ID[_SFCC if title == 'SPCC' else _SSSC]} --list-curves")
    p["osc_camera"] = hit
    return p


def _match_names(preset: dict) -> dict:
    """Library names matched regardless of case: --sensor imx571 means IMX571,
    and "none" means no filter. A name that matches nothing is left as typed,
    so the run stops with the window's own "not in your curve library"."""
    keys = [k for k in ("white_reference",) + _CURVE_KEYS if preset.get(k) is not None]
    if not keys:
        return preset
    seds, filters, sensors = _library()
    p = dict(preset)
    for k in keys:
        s = str(p[k]).strip()
        if k != "white_reference" and s.lower() in ("", "none", "(none)"):
            p[k] = _NONE
            continue
        pool = seds if k == "white_reference" else sensors if k == "sensor" else filters
        if s in pool:
            p[k] = s
            continue
        if k == "sensor":
            from setiastro.saspro.spectral_osc import RETIRED_SENSORS
            cam = RETIRED_SENSORS.get(s.upper())
            if cam:
                raise ToolFailed(f"The sensor curve {s} is no longer in the curve library. "
                                 f"Use --osc-camera \"{cam}\" instead (leave out --sensor "
                                 "and --r/g/b-filter).")
        hits = [n for n in pool if n.lower() == s.lower()]
        if len(hits) == 1:
            p[k] = hits[0]
        elif k not in ("white_reference", "sensor"):
            from setiastro.saspro.spectral_nb import canonical
            nb = canonical(s)        # nb_ha_7nm -> NB_HA_7NM, built from its name
            if nb:
                p[k] = nb
    return p


def list_curves(stream=None) -> int:
    """`process spcc --list-curves`: every name the curve options take."""
    stream = stream or sys.stdout
    from setiastro.saspro.process_cli import _ensure_app
    _ensure_app()               # the user's own curves sit in the app's data folder
    seds, filters, sensors = _library()
    from setiastro.saspro.spectral_calibration_preset import _user_custom_path

    def block(title: str, names):
        stream.write(title + "\n")
        for n in names or ["(none)"]:
            stream.write(f"  {n}\n")
        stream.write("\n")

    block("White references (--white-reference). G2V, the Sun, is the usual one:", seds)
    cams = _cameras()
    block("One-shot colour cameras, DSLRs and smart telescopes (--osc-camera; "
          "sets R, G and B, and SPCC's sensor):",
          [f"{n}   [{c.get('sensor') or '?'}]" if c.get("sensor") else n for n, c in cams.items()])
    block("Sensors (--sensor, SPCC only, mono cameras):", sensors)
    block("Filters (--r-filter, --g-filter, --b-filter for a mono camera; --lp-filter, "
          "--lp-filter2 for either; none for no filter):", filters)
    stream.write("Narrowband filters need no curve: name the line and width, e.g.\n"
                 "  --r-filter NB_SII_7NM --g-filter NB_HA_7NM --b-filter NB_OIII_7NM\n"
                 "  --lp-filter NB_OIII_7NM+HA_7NM   (a dual-band filter on a colour camera)\n"
                 "Lines: HA, HB, OIII, SII, NII, or a wavelength in nm (NB_589.0_10NM).\n\n")
    stream.write("Names with spaces need quotes. Your own curves come from "
                 f"{_user_custom_path()}; add them in the app's Curve Manager.\n")
    return 0


def _plain(v):
    """A JSON-safe copy of a run's summary (numpy numbers and arrays included)."""
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    tolist = getattr(v, "tolist", None)
    if callable(tolist):
        return _plain(tolist())
    return v


def _report(ctx, tool_id: str, summary: dict) -> None:
    reports = getattr(ctx, "reports", None)
    if reports is not None:
        reports.append({"tool": tool_id, **_plain(dict(summary or {}))})


def _calibrator(cid: str):
    title, tid = _TITLE[cid], _TOOL_ID[cid]

    def run(doc, preset, ctx):
        from setiastro.saspro.process_cli import _need_colour
        _need_colour(doc, title)
        _quiet_popups()
        p = _match_names(_match_camera(preset, title))
        from setiastro.saspro.sfcc import HeadlessCalibrationError
        from setiastro.saspro.spectral_calibration_preset import run_calibration_via_preset
        try:
            # The command line's stand-in main window is the app: its doc manager
            # commits the result to `doc` as one edit, its _log is the console.
            result = run_calibration_via_preset(cid, app=ctx.main, doc=doc, preset=p)
        except HeadlessCalibrationError as e:
            msg = str(e).strip()
            low = msg.lower()
            if any(w in low for w in ("curve", "filter", "sensor", "white reference")):
                msg = msg.rstrip(".") + f". The names this computer has: {_P}{tid} --list-curves"
            raise ToolFailed(f"{title}: {msg}") from e
        _report(ctx, tid, result)

    return run


# ── NBExtract ────────────────────────────────────────────────────────────────

def _filter_type(text) -> str | None:
    """A --filter value as one of NBExtract's filter names, or None."""
    from setiastro.saspro.ops.commands import get_spec
    from setiastro.saspro.nb_filter_names import DUAL_CLASS_PRESETS, classify_filter_name
    names = next(ps.enum for ps in get_spec(_NBX).presets if ps.key == "preset")

    def key(s) -> str:
        s = str(s).lower().replace("β", "b").replace("α", "a")
        s = s.replace("hbeta", "hb").replace("halpha", "ha")
        s = "".join(c for c in s if c.isalnum())
        return s.replace("o3", "oiii").replace("s2", "sii")

    k = key(text)
    for n in names:
        if key(n) == k:
            return n
    return DUAL_CLASS_PRESETS.get(classify_filter_name(str(text)))


def _nbextract_settings(doc, preset: dict) -> tuple[dict, str]:
    """The preset a run uses, as a script's would be (the command entry's
    defaults filled in, then checked), with the filter decided; and a line
    saying where the filter came from."""
    from setiastro.saspro.ops.commands import get_spec
    from setiastro.saspro.ops.command_runner import CommandError, _merge_defaults, _validate_preset
    p = dict(preset or {})
    asked = p.pop("filter", None)          # run_headless's own spelling of the key
    asked = p.get("preset", asked)
    if asked is not None and str(asked).strip():
        name = _filter_type(asked)
        if name is None:
            raise ToolFailed(f"NBExtract: --filter {asked!r} is not a dual-band filter it knows. "
                             "Use Ha / OIII, SII / OIII, SII / Hβ or Custom.")
        why = f"filter {name}"
    else:
        # The window's own rule: the FILTER keyword, else the file name.
        from setiastro.saspro.nb_filter_names import dual_preset_for_document
        hit = dual_preset_for_document(doc)
        if hit:
            name = hit[0]
            where = "FILTER keyword" if hit[2] == "keyword" else "file name"
            why = f"filter {name}, from the image's {where} ({hit[1]})"
        else:
            name = "Ha / OIII"
            why = "filter Ha / OIII: the image doesn't name a dual-band filter (--filter sets it)"
    p["preset"] = name
    if name == "Custom":
        # The window would fall back on whatever it last showed; a command has
        # to say what it means.
        missing = [k for k in ("center1_nm", "center2_nm", "bw1_nm", "bw2_nm") if p.get(k) is None]
        if missing:
            raise ToolFailed("NBExtract: --filter Custom needs "
                             + ", ".join("--" + k.replace("_", "-") for k in missing))
    spec = get_spec(_NBX)
    p = _merge_defaults(spec, p)
    try:
        _validate_preset(spec, p)
    except CommandError as e:
        raise ToolFailed(f"NBExtract: {e}") from e
    return p, why


def _lines_of(p: dict) -> list[str]:
    """The two line names NBExtract gives its images for the preset `p`."""
    if p["preset"] == "Custom":
        return [str(p.get("line1_name") or "").strip() or "Line1",
                str(p.get("line2_name") or "").strip() or "Line2"]
    from setiastro.saspro.nbextract import FILTER_PRESETS
    return list(FILTER_PRESETS[p["preset"]])


def nbextract_lines(doc, preset: dict) -> list[str]:
    """The lines a run on `doc` will write, known before it runs, so the
    command line can name the files and refuse to overwrite them up front."""
    return _lines_of(_nbextract_settings(doc, preset)[0])


def _run_nbextract(doc, preset, ctx):
    from setiastro.saspro.process_cli import _need_colour
    _need_colour(doc, "NBExtract")
    p, why = _nbextract_settings(doc, preset)
    ctx.log(why)
    planned = _lines_of(p)
    _quiet_popups()

    from PyQt6.QtWidgets import QWidget
    from setiastro.saspro.nbextract import NBExtractDialog, NBExtractError
    from setiastro.saspro.sfcc import HeadlessCalibrationError
    from setiastro.saspro.spectral_calibration_preset import (
        _TargetDocManager, _ensure_solved, _sasp_data_path)

    class _Host(QWidget):
        """Stands in for the main window NBExtract opens its two images in: it
        finds it by `mdi` and calls _spawn_subwindow_for, which has nothing to
        open here (the doc manager already reported each image to ctx)."""
        mdi = None

        def _spawn_subwindow_for(self, _doc):
            pass

        def _log(self, msg):
            ctx.log(str(msg))

    dm = _TargetDocManager(ctx.main.doc_manager, doc)    # active document = this file
    host = _Host()
    host.doc_manager = dm
    dlg = None
    try:
        dlg = NBExtractDialog(dm, _sasp_data_path(ctx.main), parent=host)
        _ensure_solved(dlg, host, doc, ctx.log)           # as SPCC: solve an unsolved image first
        out = [d for d in (dlg.run_headless(doc=doc, preset=p) or []) if d is not None]
        stats = dict(getattr(dlg, "_nb_cal_stats", None) or {})
    except (NBExtractError, HeadlessCalibrationError) as e:
        raise ToolFailed(f"NBExtract: {e}") from e
    finally:
        if dlg is not None:
            try:
                dlg.close()
                dlg.deleteLater()
            except RuntimeError:
                pass
        host.deleteLater()
    if len(out) != 2:
        raise ToolFailed(f"NBExtract: made {len(out)} image(s), not 2")

    lines = {}
    for i, d in enumerate(out):
        meta = getattr(d, "metadata", None) or {}
        line = str(meta.get("NBExtract_line") or planned[i])
        ctx.line_outputs.append((line, d))
        lines[line] = {"center_nm": meta.get("NBExtract_center_nm"),
                       "bw_nm": meta.get("NBExtract_bw_nm"),
                       "q": meta.get("NBExtract_Q1" if i == 0 else "NBExtract_Q2")}
    made = {id(d) for d in out}
    ctx.extra_docs[:] = [x for x in ctx.extra_docs if id(x) not in made]
    meta0 = getattr(out[0], "metadata", None) or {}
    _report(ctx, "nbextract", {
        "filter": p["preset"], "lines": lines,
        "cal_stars": meta0.get("NBExtract_n_cal_stars", stats.get("n_used")),
        "condition_number": stats.get("k"), "warning": stats.get("warn") or None,
        "matrix": meta0.get("NBExtract_A_matrix"),
    })


# ── The tools ───────────────────────────────────────────────────────────────

_CAL_NOTES = (
    "Needs a colour image with stars, best linear (not yet stretched) and after "
    "gradient removal. It must be plate-solved or solvable: an unsolved image is "
    "solved first with your plate-solve settings, and the solution is written "
    "into the output's header. The stars' spectra come from your Gaia library, "
    "as in the window.\n\n"
    "Every option left out takes the setting saved in the {title} window, so set "
    "the optical chain up there once and the command needs no options. {extra}")


def _spcc() -> ToolSpec:
    t = ToolSpec(
        "spcc", "SPCC",
        "colour-calibrate from the spectra of the stars in the image, through your "
        "sensor and filter curves.",
        run=_calibrator(_SFCC), params=_params(_SFCC),
        aliases=["sfcc"], supports_mono=False, needs_stars=True,
        notes=_CAL_NOTES.format(title="SPCC", extra=(
            "--list-curves lists the white references, sensors and filters this computer "
            "has, your own Curve Manager curves included. SSSC (process sssc) is the newer "
            "method and needs no sensor curve.")),
        examples=[
            _P + "spcc -i stack.fits -o spcc.fits",
            _P + "spcc -i stack.fits -o spcc.fits --sensor IMX455 --r-filter ASTRODON_E-SERIES_R "
                 "--g-filter ASTRODON_E-SERIES_G --b-filter ASTRODON_E-SERIES_B --lp-filter none",
            _P + "spcc --list-curves",
        ])
    t.list_curves = list_curves
    return t


def _sssc() -> ToolSpec:
    t = ToolSpec(
        "sssc", "SSSC",
        "colour-calibrate by solving the camera's response from the spectra of the stars "
        "in the image, through your filter curves (no sensor curve).",
        run=_calibrator(_SSSC), params=_params(_SSSC),
        aliases=[], supports_mono=False, needs_stars=True,
        notes=_CAL_NOTES.format(title="SSSC", extra=(
            "--list-curves lists the white references and filters. Each run is added to "
            "SSSC's session history for its filters and --camera-label, as a run in the "
            "window is.")),
        examples=[
            _P + "sssc -i stack.fits -o sssc.fits",
            _P + 'sssc -i stack.fits -o sssc.fits --camera-label "2600MC Esprit100" '
                 "--neutralize true",
            _P + "sssc -i ./stacks -o ./calibrated --batch --json",
        ])
    t.list_curves = list_curves
    return t


def _nbextract() -> ToolSpec:
    from setiastro.saspro.ops.commands import get_spec
    t = ToolSpec(
        "nbextract", "NBExtract",
        "split a colour image shot through a dual-band filter into its two emission "
        "lines, calibrated from the spectra of the stars in the image.",
        run=_run_nbextract, params=_params(_NBX),
        aliases=list(get_spec(_NBX).aliases), supports_mono=False, needs_stars=True,
        notes=(
            "Writes two mono images named after -o: -o m16.fits writes m16_Ha.fits and "
            "m16_OIII.fits. With --batch each input's own name goes in the output folder. "
            "The input image itself is not written. In a pipeline NBExtract must be the "
            "last step.\n\n"
            "Needs a plate-solved image (an unsolved one is solved first with your "
            "plate-solve settings) and a local Gaia XP library. Options left out take the "
            "defaults shown, not the window's last settings, so a command gives the same "
            "result on any computer. For a narrower filter give its bandwidths, e.g. "
            "--bw1-nm 3 --bw2-nm 3. --filter Custom needs --center1-nm, --center2-nm, "
            "--bw1-nm and --bw2-nm."),
        examples=[
            _P + "nbextract -i duoband.fits -o m16.fits      (m16_Ha.fits, m16_OIII.fits)",
            _P + 'nbextract -i duoband.fits -o m16.fits --filter "SII / OIII" '
                 "--bw1-nm 3 --bw2-nm 3",
            _P + "nbextract -i ./masters -o ./lines --batch --json",
        ])
    t.line_outputs = nbextract_lines
    return t


_TOOLS: dict[str, ToolSpec] | None = None


def tools() -> dict[str, ToolSpec]:
    """{tool id: ToolSpec} for the three, built on first use."""
    global _TOOLS
    if _TOOLS is None:
        _TOOLS = {t.id: t for t in (_spcc(), _sssc(), _nbextract())}
    return _TOOLS


def _norm(name) -> str:
    return str(name or "").strip().lower().replace("-", "_")


def resolve(name) -> ToolSpec | None:
    """The tool a name (id or alias, any case) means, or None."""
    key = _norm(name)
    for t in tools().values():
        if key == t.id or key in (_norm(a) for a in t.aliases):
            return t
    return None
