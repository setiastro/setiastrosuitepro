# ops/command_runner.py
from __future__ import annotations
from types import SimpleNamespace
from typing import Any, Dict, Optional, Callable
import difflib
import inspect

from setiastro.saspro.ops.commands import get_spec, normalize_cid, CommandSpec

class CommandError(RuntimeError):
    pass


def _registry_tool(name: str):
    """The tool registry's entry (ops/tool_registry.py) for an id or alias, or None."""
    try:
        import importlib
        importlib.import_module("setiastro.saspro.tool_cores")   # registers the tool specs; no cores load
        from setiastro.saspro.ops.tool_registry import resolve
        return resolve(name)
    except Exception:
        return None


# Settings a tool reads that its help doesn't list (older spellings, paths a
# preset carries). _hint_unknown_settings stays quiet about them.
# The SyQon ones belonged to its discontinued standalone models; a script that
# still sends them runs the matching Studio model (syqon_presets).
_SYQON_KEYS = {
    "ai5", "cli_path", "device", "disable_gpu", "engine_mode", "exe", "exe_path", "family", "linear",
    "make_stars", "mode", "model_kind", "model_path", "mtf_target_median", "overlap", "pad", "pad_edges",
    "pad_pixels", "processing_path", "protect_galaxies", "shadow_clip", "show_extracted_stars",
    "starnet_exe", "stars_extract", "strength", "stride", "tile_size", "tool", "use_amp", "use_mtf",
}
_ALSO_READ = {
    "abe": {"exclusion_areas", "exclusion_polygons", "manual_sample_count", "multiscale", "seed"},
    "background_neutral": {"pedestal", "rect_px"},
    "convo": {"bil_d", "bil_sigma_color", "bil_sigma_space", "center", "denoise_algo", "gau_sigma",
              "lum_only", "med_size", "nlm_dist", "nlm_h", "nlm_patch", "wav_mode", "wav_sigma",
              "wav_wavelet"},
    "cosmic_clarity": {"chunk_size", "compat_mode", "correct_conservative", "correct_model_version",
                       "denoise_compat_mode", "denoise_lite", "denoise_walking", "overlap", "overlap_pct",
                       "stellar_correct_mode", "target_median", "temp_stretch"},
    "curves": {"control_points", "handles", "kind", "name", "scene_points"},
    "export_fits": {"auto_number", "beside_source", "dest_mode", "fmt", "folder", "format",
                    "format_options", "include_paired_stars", "mode_all_open", "output_dir", "tag"},
    "function_bundle": {"targets"},
    "geom_rescale": {"method", "scale"},
    "ghs": {"function", "ghs_BP", "ghs_D", "ghs_HP", "ghs_LP", "ghs_b", "name", "strength"},
    "graxpert": {"settings"},
    "levels": {"step_name"},
    "linear_fit": {"ref_idx", "ref_name", "ref_uid"},
    "nbextract": {"filter"},
    "plate_solve": {"blind", "force_blind", "preference", "scale_arcsec", "solver_pref"},
    "remove_green": {"neutral_mode", "preserve", "strength", "target_channel", "value"},
    "remove_stars": _SYQON_KEYS,
    "satchroma": {"use_mask"},
    "sfcc": {"camera_label", "max_stars", "n_ctrl"},
    "srgc": {"name"},
    "sssc": {"sensor"},
    "star_stretch": {"amount", "saturation", "scnr", "stretch_amount"},
    "stat_stretch": {"match_reference_image"},
    "syqon_prism": _SYQON_KEYS,
    "syqon_starless": _SYQON_KEYS,
    "white_balance": {"fallback", "no_fallback", "reuse_cached_sources", "sigma", "white_balance_fallback"},
}


def _hint_unknown_settings(ctx, spec: CommandSpec, preset: Dict[str, Any]) -> None:
    """Log settings the tool doesn't have, with the nearest real name. Only a hint: the tool still runs."""
    known = {ps.key for ps in spec.presets} | _tool_filled_keys(spec.id)
    quiet = _ALSO_READ.get(spec.id, set())
    for key in preset:
        name = str(key)
        if name in known or name in quiet or name.startswith("_"):
            continue
        if spec.id.startswith("syqon_") and name.startswith(("studio_", "parallax_", "prism_", "starless_")):
            continue
        near = difflib.get_close_matches(name.lower(), sorted(known), n=1, cutoff=0.6)
        if near:
            tail = f"Did you mean '{near[0]}'?"
        elif known:
            tail = "Its settings: " + ", ".join(sorted(known)) + "."
        else:
            tail = "It has no settings."
        try:
            ctx.log(f"{spec.id}: '{name}' is not one of its settings. {tail}")
        except Exception:
            pass


def _hint_unknown_step_settings(ctx, steps) -> None:
    """The same hint for the steps a script gives function_bundle."""
    for st in steps if isinstance(steps, (list, tuple)) else ():
        if not isinstance(st, dict) or not isinstance(st.get("preset"), dict):
            continue
        cid = str(st.get("command_id") or "")
        tool = None if get_spec(cid) else _registry_tool(cid)
        spec = _tool_command_spec(tool) if tool is not None else get_spec(cid)
        if spec is not None:            # steps such as pixel_math have no settings list to check
            _hint_unknown_settings(ctx, spec, st["preset"])


def _tool_command_spec(tool) -> CommandSpec:
    from setiastro.saspro.ops.tool_command_adapter import script_spec_for
    return script_spec_for(tool)


def _tool_filled_keys(cid: str) -> set:
    """Preset keys a migrated tool's core fills in itself from its ToolSpec, whose
    defaults are the tool dialog's. Scripts leave those to the core, so a script's
    defaults cannot drift from the dialog's through this table."""
    try:
        import importlib
        importlib.import_module("setiastro.saspro.tool_cores")   # registers the tool specs; no cores load
        from setiastro.saspro.ops.tool_registry import TOOLS
        tool = TOOLS.get(cid)
        return {p.key for p in tool.params if p.in_preset} if tool is not None else set()
    except Exception:
        return set()


def _merge_defaults(spec: CommandSpec, preset: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(preset or {})
    skip = _tool_filled_keys(spec.id)
    for ps in spec.presets:
        if ps.key not in out and ps.default is not None and ps.key not in skip:
            out[ps.key] = ps.default
    return out


def _validate_preset(spec: CommandSpec, preset: Dict[str, Any]) -> None:
    # light validation only; don't be annoying for scripts
    for ps in spec.presets:
        if (not ps.optional) and (ps.key not in preset):
            raise CommandError(f"{spec.id}: missing required preset key '{ps.key}'")

        if ps.key not in preset:
            continue

        v = preset[ps.key]
        t = ps.type

        try:
            if t == "float":
                preset[ps.key] = float(v)
            elif t == "int":
                preset[ps.key] = int(v)
            elif t == "bool":
                preset[ps.key] = bool(v)
            elif t == "str":
                preset[ps.key] = str(v)
            elif t == "enum":
                sv = str(v).lower()
                if ps.enum and sv not in [e.lower() for e in ps.enum]:
                    raise CommandError(f"{spec.id}: '{ps.key}' must be one of {ps.enum}, got {v}")
                preset[ps.key] = v
        except CommandError:
            raise
        except Exception:
            raise CommandError(f"{spec.id}: bad value for '{ps.key}': {v!r}")

        # numeric limits
        if ps.type in ("float", "int"):
            fv = float(preset[ps.key])
            if ps.min is not None and fv < ps.min:
                raise CommandError(f"{spec.id}: '{ps.key}' < min {ps.min}")
            if ps.max is not None and fv > ps.max:
                raise CommandError(f"{spec.id}: '{ps.key}' > max {ps.max}")


def _resolve_target_doc(ctx, target_doc=None, on_base: bool=False):
    """
    Resolve a doc for scripts:
    - if target_doc passed: use it
    - else prefer DocManager active doc (ROI-aware)
    - else use ctx.active_document()
    - if on_base True, swap to focused base doc when possible
    """
    doc = target_doc

    if doc is None:
        # ✅ Prefer DocManager (it knows about ROI, LiveViewDocument, etc.)
        app = getattr(ctx, "app", None)
        dm  = getattr(app, "doc_manager", None) if app is not None else None
        if dm is not None:
            try:
                doc = dm.get_active_document()
            except Exception:
                doc = None

        if doc is None:
            try:
                doc = ctx.active_document()
            except Exception:
                doc = None

    if doc is None:
        raise CommandError("No active document to run command on.")

    if on_base:
        app = getattr(ctx, "app", None)
        dm  = getattr(app, "doc_manager", None) if app is not None else None
        if dm is not None:
            try:
                base = dm.get_focused_base_document()
                if base is not None:
                    doc = base
            except Exception:
                pass
        else:
            # fallback to view.base_document if it exists
            try:
                view = ctx.active_view()
                base_doc = getattr(view, "base_document", None)
                if base_doc is not None:
                    doc = base_doc
            except Exception:
                pass

    return doc


def _load_callable(spec: CommandSpec, app_window=None) -> Callable:
    """
    Find the executor for this command. Priority:
    1) spec.callable_name + import_path
    2) spec.headless_method on app_window
    """
    if spec.import_path and spec.callable_name:
        mod = __import__(spec.import_path, fromlist=[spec.callable_name])
        fn = getattr(mod, spec.callable_name, None)
        if callable(fn):
            return fn
        raise CommandError(f"{spec.id}: callable '{spec.callable_name}' not found in {spec.import_path}")

    if app_window and spec.headless_method:
        fn = getattr(app_window, spec.headless_method, None)
        if callable(fn):
            return fn
        raise CommandError(f"{spec.id}: app has no headless method '{spec.headless_method}'")

    raise CommandError(f"{spec.id}: no executor defined in CommandSpec")


def _open_tool_window(ctx, spec: CommandSpec, preset: Dict[str, Any]):
    """
    Open the tool's window for the user. `preset` holds the script's own settings
    only, so without any the window opens the way the menu opens it. The opener is
    a main window method, a function of the tool's module, or the menu action.
    """
    app = getattr(ctx, "app", None)
    opener = getattr(app, spec.ui_method, None) if spec.ui_method else None
    if callable(opener):
        takes = "preset" in inspect.signature(opener).parameters
        return opener(preset=preset) if takes else opener()
    if preset and spec.ui_method and spec.import_path:
        opener = getattr(__import__(spec.import_path, fromlist=[spec.ui_method]), spec.ui_method, None)
        if callable(opener) and "preset" in inspect.signature(opener).parameters:
            return opener(app, preset=preset)
    # A command without settings (Flip, Invert) has no window: its action runs it.
    find = getattr(app, "_find_action_by_cid", None)
    act = find(spec.id) if spec.presets and callable(find) else None
    if act is None:
        raise CommandError(f"{spec.id}: has no window to open")
    act.trigger()
    return None


def _run_registry_tool(ctx, tool, preset: Dict[str, Any], *, target_doc, on_base: bool):
    """Run a tool that has a registry entry but no row in the command table."""
    doc = _resolve_target_doc(ctx, target_doc=target_doc, on_base=on_base)
    if getattr(doc, "image", None) is None:
        raise CommandError(f"{tool.id}: the document has no image")
    # No .main: the edit may go to an image that isn't the active view, and a
    # failure has to reach the script, not a message box.
    run_ctx = SimpleNamespace(log=ctx.log, warn=ctx.log, main=None, raise_errors=True)
    try:
        tool.run(doc, preset, run_ctx)
    except Exception as e:
        from setiastro.saspro.ops.tool_command_adapter import as_setting_names
        raise CommandError(f"{tool.id}: {as_setting_names(str(e))}") from e
    remember = getattr(getattr(ctx, "app", None), "remember_last_headless_command", None)
    if callable(remember):
        try:
            remember(command_id=tool.id, preset=dict(preset), description=tool.name)
        except Exception:
            pass
    return None


def run_command(ctx, command_id: str, preset: Optional[Dict[str, Any]] = None,
                *, target_doc=None, on_base: bool=False, open_ui: bool=False):
    """
    Script entry point:
    - Normalizes CID
    - merges defaults
    - validates preset
    - resolves target doc
    - runs headless executor
    """
    cid = normalize_cid(command_id)
    spec = get_spec(cid)
    tool = None
    if spec is None:
        # CLAHE, Levels, Pedestal, RGB Align, Saturation and Texture & Clarity
        # are described by the tool registry only.
        tool = _registry_tool(cid)
        if tool is None:
            raise CommandError(f"Unknown command_id '{command_id}' (normalized='{cid}')")
        spec = get_spec(tool.id)        # a name only the registry knows, of a listed command
        if spec is not None:
            tool = None
        else:
            spec = _tool_command_spec(tool)

    _hint_unknown_settings(ctx, spec, preset or {})
    if spec.id == "function_bundle":
        _hint_unknown_step_settings(ctx, (preset or {}).get("steps"))

    given = set(preset or {})
    preset = _merge_defaults(spec, dict(preset or {}))
    _validate_preset(spec, preset)

    if open_ui:
        return _open_tool_window(ctx, spec, {k: v for k, v in preset.items() if k in given})
    if tool is not None:
        return _run_registry_tool(ctx, tool, preset, target_doc=target_doc, on_base=on_base)

    doc = _resolve_target_doc(ctx, target_doc=target_doc, on_base=on_base)
    app = getattr(ctx, "app", None)

    fn = _load_callable(spec, app_window=app)


    try:
        sig = inspect.signature(fn)
        kwargs = {}

        for name, p in sig.parameters.items():
            lname = name.lower()

            # ignore *args/**kwargs params
            if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                continue

            # ctx / context
            if "ctx" in lname or "context" in lname:
                kwargs[name] = ctx
                continue

            # app / main window
            if lname in ("app", "main", "mw", "window", "app_window") or "main_window" in lname:
                kwargs[name] = app
                continue

            # doc / target_doc
            if lname in ("doc", "document", "target", "target_doc", "active_doc") or "document" in lname:
                kwargs[name] = doc
                continue

            # preset / params
            if lname in ("preset", "params", "options", "settings"):
                kwargs[name] = preset
                continue

        # Pick the call shape by binding the signature, then call once: a
        # TypeError raised inside the tool must not run it again another way.
        # Pure kwargs first (best match for the headless via_preset funcs),
        # then the common module-level patterns.
        shapes = [((), kwargs), ((app, doc, preset), {}), ((doc, preset), {}), ((doc,), {}), ((preset,), {})]
        for args, kw in shapes:
            try:
                sig.bind(*args, **kw)
            except TypeError:
                continue
            return fn(*args, **kw)
        return fn(preset)

    except Exception as e:
        raise CommandError(f"{spec.id}: executor failed: {e}") from e
