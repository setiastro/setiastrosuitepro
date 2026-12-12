# Migrating a tool onto the tool layer

Pilot to copy: `tool_cores/stat_stretch.py` (core, `resolve_params`, `step_name`,
`log_line`, `describe`) plus how `stat_stretch.py` (the dialog) calls it.

A migrated tool is two modules: `tool_specs/<tool_id>.py`, the light declaration, and
`tool_cores/<tool_id>.py`, the code, which has a `core(image, preset, tc) -> float32 ndarray`.

- `tool_specs/<tool_id>.py` holds `PARAMS` and `DECL = declare(id, name, summary, hooks=(...),
  run="_run" (only if the tool keeps its own run), params=PARAMS, aliases, notes, mask,
  honors_mask, needs_stars)`. `hooks` names which of core/step_name/describe/log_line/edit_metadata
  exist. No numpy/cv2/Qt import: importing it registers the tool, and `process --help` must stay cheap.
- `tool_cores/<tool_id>.py` imports `DECL, PARAMS` from it and ends with
  `SPEC = DECL.bind(core=core, step_name=step_name, ..., run=_run)`; the spec in `TOOLS` is that
  same object, whose lazy proxies are replaced by the real functions. The core module is imported
  the first time something calls `spec.core(...)` etc. (or imports it, as the dialogs do).
- Add the id to `TOOL_MODULES` in `tool_cores/__init__.py`.
  `tests/tool_layer/test_lazy_tool_cores.py` checks the declaration equals the loaded spec.

Rules:

1. The core takes and returns arrays. No widget, no dialog, no `QMessageBox`, no
   document, no `QSettings`, no running `QApplication`. Settings arrive in `tc.settings`.
   Report problems with `tc.warn(...)` or `raise ToolFailed(...)`.
2. `core.resolve_params(preset)` returns the FULL parameter set: missing keys take the
   tool defaults and values land on the grid the dialog's controls use (spin-box
   decimals, integer sliders), so a shortcut gives the same pixels whichever way it runs.
   The defaults are the dialog's defaults. `ops/command_runner` leaves the keys a ToolSpec
   declares to the core, so a script gets the same defaults as the dialog.
2a. **The core must not write into its input.** `run_core_on_document` hands the core
   `ops.apply_result.source_float(doc.image)`: for a float32 image in range that is the
   document's own array, not a copy. Integer images are divided by their dtype's maximum;
   a float image whose maximum is above 5 is divided by it, unless the spec sets
   `scale_float_source=False` (Levels). Work on a copy (`np.clip(...)`, `astype(...)`,
   `.copy()`) before any in-place operation. `apply_result` copies an `out` that shares
   memory with the document's image, so a core that returns its input unchanged is safe.
3. Masks. By default (`honors_mask=True`) the core does NOT blend the mask:
   `apply_result` reads the document's active mask and blends the result toward the
   source. A tool that keeps its own mask reading (protect mode, invert, a mask it
   computes itself, a preview that already has the mask in it) sets
   `honors_mask=False`, blends exactly as before, and hands `apply_result` the
   already-blended result: no `base=`/`mask=`, just `masked=<bool>` for the label.
   Keep the old behaviour exactly; say so in your report.
4. `step_name(params, masked)` must return exactly the label the old code gave the undo
   step. `log_line(params, masked)` the console line the old apply wrote, if there was one.
5. The dialog keeps its widgets and calls the core (preview and apply) and
   `ops.apply_result.apply_result(...)` instead of its own blend + `doc.apply_edit`.
   Remove the dialog's private blend helper if nothing else uses it. Look, layout and
   shortcuts must not change. `main=` is the window `apply_result` should do the
   after-edit bookkeeping for (stop autostretch, console line from `log_line`,
   replay record); pass `main=None` (the default) when the dialog does that itself.
   `describe=False` likewise skips `spec.describe` when the caller writes those
   console lines itself.
6. In `process_cli.py` delete the tool's `_run_*` function and its `_register(Tool(...))`
   block; keep its `Param` list by moving it into `tool_specs/<tool>.py` unchanged (same keys,
   types, defaults, min, max, choices, flags, notes, examples, aliases, `mask=` text).
   Output that goes through `ctx.masks` (for `--save-mask`) must still work: see how
   the wavescale tools append to it and keep that contract.
7. Tools that create extra documents (ABE's background model) return them through the
   context; see the old `_run_abe` and keep `extra_docs` behaviour identical.

## Done means

- `pytest tests/characterization tests/tool_layer` is green with NO edit to anything
  under `tests/characterization/golden/` and no weakened assertion. Run it from your worktree.
  Same pixels, same undo names, same masked results, same registry table. (`tests/` is not
  tracked in this repository; the suites are kept locally.)
- Your tool is picked up automatically by `tests/tool_layer/test_core_contract.py`.
- One commit per tool, message `Move <tool> onto the tool layer`.

## Edit metadata and undo label

The edit's metadata always has `step_name`, `command_id` and `preset`. A tool that
recorded more (bit depth, mask bookkeeping, its own parameter dict) says so in ONE way:

- `ToolSpec.edit_metadata(params, masked, out, tc) -> dict`, an optional hook (`tc` may
  be None); or, for values only known while the core runs, a dict the core (or the
  caller) leaves in `tc.info["edit_metadata"]`.
- Merge order, later wins: standard keys, `tc.info["edit_metadata"]`, the hook. A tool
  that needs a different `step_name` value in the metadata sets it there.
- The undo label is `spec.step_name(params, masked)` (else `spec.name`). To label the
  undo step differently, set `tc.info["undo_name"]`; the metadata `step_name` is not
  changed by it.

`apply_result` has no `step=` or `extra_meta=` arguments; use these.

## Result kinds: tools that are not image-in/image-out

`ToolSpec.kind` says what a tool produces:

| kind     | produces                                   | lives in            | example |
|----------|--------------------------------------------|---------------------|---------|
| `pixels` | a new image for a document (`core`/`run`)  | `TOOLS`             | everything above |
| `file`   | a file written by a file-in/file-out engine | `OTHER_TOOLS`      | `cc` (Cosmic Clarity) |
| `header` | a WCS header, plus files written around it | `OTHER_TOOLS`       | `solve` (plate solve) |

Only `pixels` tools go in `TOOLS`, so `process list`, `--save-mask` and the core
contract tests never see the others. They have no `core`/`run`; they are
described in `tool_specs/<tool>.py` (pure data, no Qt/numpy/engine import, so
`--help` stays cheap) and their command line is DERIVED by `ops/tool_cli.py`:

- `Param` carries the CLI shape (`short`, `dest`, `group`, `required`,
  `negatable` for `--x/--no-x`, `flag`) and `in_preset=False` for CLI-only options.
- `ToolSpec.cli` (a `CliSpec`) holds the per-tool rules: `preset_base` (keys present
  even when no option sets them), `preset_fixed` (constants layered on after the
  options), `preset_post`, `settings_derived`, and `engine` (for `file` tools,
  `engine(inp, out, preset, progress_cb)`, importing the heavy module lazily).
- `tool_cli.build_command_parser` (sub-commands, cc) / `build_parser` (one tool,
  solve) build argparse; `preset_from_args` builds the engine preset (a `Param.key`
  IS the preset key); `apply_settings` writes `Param.setting` options, then the
  `settings_derived` ones, into a settings store (solve).

A new file/header tool: write `tool_specs/<tool>.py`, `register(ToolSpec(kind=..., cli=CliSpec(...)))`,
and have the command line call `tool_cli`. Do not hand-write an argparse parser.
