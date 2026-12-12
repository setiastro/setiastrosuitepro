# Tool layer: one description per tool

`ops/tool_registry.py` is where a tool is described once. It imports no Qt, no
numpy and no cv2, so the command line, scripts and the app can all read it cheaply.
The app uses it: `process_cli.py` (the `process` command), the shortcut/drop path and the
tool dialogs all run the tools registered here. All 18 image-in/image-out tools are
migrated (`tool_cores.TOOL_MODULES`); `cc` and `solve` are described here too, as
`OTHER_TOOLS`, and their command lines are built from those descriptions.

## The pieces

- `Param`: one option of a tool (`key`, `type`, `default`, `help`, optional
  `choices`, `min`, `max`). `key` is the preset key the app's shortcuts already use.
  Types: `float`, `int`, `bool`, `choice`, `str`, `json`, plus `path` and `list`, which
  `ops/commands.py` presets also use (the type is not validated).
- `ToolSpec`: id, name, summary, `params`, `aliases`, `examples`, the image modes it
  supports, and the functions that run it: a legacy `run(doc, preset, ctx)` or a
  new `core(image, params, tc)`. A tool with a `core` but no `run` is
  committed through `ops/apply_result.py` (see `ops/tool_context.py` for `ToolContext`).
  `ToolSpec.defaults()` returns the preset defaults.
- `CliSpec`: extra command-line rules for tools that are not image-in/image-out
  (file and header tools). Those live in `OTHER_TOOLS`, pixel tools in `TOOLS`.
- `register(spec)` / `resolve(name)`: fill and query the registry. `resolve`
  accepts the id, any alias (case and `-`/`_` insensitive) and the app's long
  command-id spellings.
- `declare(id, name, summary, module=..., hooks=...)` and `ToolSpec.bind(...)`:
  lazy loading. `declare` registers a tool from a light file without importing the
  code that runs it; each hook is a `LazyAttr` that imports the heavy module on
  first call. The heavy module ends with `SPEC.bind(core=core, ...)`, which puts the
  real functions in place of the proxies.

## How a tool is registered

    # tool_specs/<tool>.py   (light: no numpy, no Qt)
    declare("my_tool", "My Tool", "What it does.",
            params=[Param("amount", "float", 1.0, "Strength", min=0, max=2)])

The heavy module (`tool_cores/<tool>.py`) holds the code and binds it to the spec.

## Migrating a tool

Read `tool_cores/MIGRATION.md`: it has the recipe (a light `tool_specs/<tool>.py`, a Qt-free
`tool_cores/<tool>.py` with `core(image, params, tc)`, the entry in `TOOL_MODULES`, the dialog
calling the core and `ops/apply_result.py`, the legacy `process_cli.py` entry deleted) and what
"done" means. `tests/tool_layer/test_core_contract.py`, `test_lazy_tool_cores.py` and
`test_cores_load_without_qt.py` pick a new tool up from `TOOL_MODULES`.

## One calculation per tool

The dialog's preview, its Apply, Replay, shortcuts, drops, scripts and the `process`
command run the same function, so their results cannot drift apart:

- Curves: `curves_math.apply_curves(img01, luts)` with LUTs from `curves_math.curve_lut`
  / `curve_luts` / `curve_lut_from_scene`. Points become a curve by one rule
  (`curves_preset._points_norm_to_scene`): (0, 0) and (1, 1) are added unless the lowest
  point sits on the bottom edge (a moved black point) or the highest on the top edge (a
  moved white point), which is how the editor draws it. A mono image takes K and L* only;
  a single-curve preset with a colour mode acts as K there (`curves_math.single_curve_key`).
- ABE: the mask blend, clipped to [0, 1], is `tool_cores.abe._blend_mask_float` for the
  dialog and the headless run.
- The other migrated tools: `tool_cores/<tool>.py`'s `core`, called by the dialog and by
  `run_core_on_document`.

## The rule

**ToolSpec is the single description of a tool it covers.** The older table in
`ops/commands.py` (CommandSpec / PresetSpec) must not say anything different.
`ops/tool_command_adapter.py` provides the means:

- `command_spec_for(tool_spec)` builds the CommandSpec from the ToolSpec.
- `compare_with_command_spec(tool_spec)` lists every disagreement (id, image modes,
  preset keys, types, defaults, choices, limits); an empty list means they agree.

`tests/tool_layer/test_spec_matches_command_table.py` runs the comparison for every tool in
`TOOL_MODULES` and compares it with `KNOWN_DIFFERENCES`, the committed list of disagreements
that exist today (some tools have no CommandSpec at all; the image modes, preset keys,
defaults and ranges differ for others). A new disagreement fails the test; so does a
resolved one that is still listed, so the table only shrinks. The maintainer decides per tool
whether to fix the ToolSpec or `ops/commands.py`. Until the table is empty the rule above is
a goal, not a guarantee.

The comparison does not look at aliases, examples, group, ui_method, headless_method,
import_path, replay_apply_name or prose (name, notes, summary, descriptions), and
`command_spec_for(...)` is not a drop-in replacement for a hand-written CommandSpec.
Defaults compare strictly by type (`True` differs from `1`); NaN equals NaN.

`register` keeps "last registration of an id wins" and drops the old spec's aliases. An
alias (or id) that already belongs to a different tool raises `ValueError`. `kind` must
be `pixels`, `file` or `header`.
