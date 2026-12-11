# Tool layer: one description per tool

`ops/tool_registry.py` is where a tool is described once. It imports no Qt, no
numpy and no cv2, so the command line, scripts and the app can all read it cheaply.
Nothing in the app calls it yet; tools will move over one at a time.
`process_cli.TOOLS` is the old table (with its own `Tool` class); the registry will
replace it in a later PR of this series.

## The pieces

- `Param`: one option of a tool (`key`, `type`, `default`, `help`, optional
  `choices`, `min`, `max`). `key` is the preset key the app's shortcuts already use.
  Types: `float`, `int`, `bool`, `choice`, `str`, `json`, plus `path` and `list`, which
  `ops/commands.py` presets also use (the type is not validated).
- `ToolSpec`: id, name, summary, `params`, `aliases`, `examples`, the image modes it
  supports, and the functions that run it: a legacy `run(doc, preset, ctx)` or a
  new `core(image, params, tc)`. A tool with a `core` but no `run` needs
  `ops/apply_result.py`, `ops/tool_context.py`, `ops/tool_cli.py` and
  `tool_cores/MIGRATION.md`, which are added in later PRs of this series. `ToolSpec.defaults()` returns the preset defaults.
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

## How a tool will register

    # tool_specs/<tool>.py   (light: no numpy, no Qt)
    declare("my_tool", "My Tool", "What it does.",
            params=[Param("amount", "float", 1.0, "Strength", min=0, max=2)])

The heavy module (`tool_cores/<tool>.py`) holds the code and binds it to the spec.

## The rule

**ToolSpec is the single description of a tool it covers.** The older table in
`ops/commands.py` (CommandSpec / PresetSpec) must not say anything different.
`ops/tool_command_adapter.py` enforces that:

- `command_spec_for(tool_spec)` builds the CommandSpec from the ToolSpec.
- `compare_with_command_spec(tool_spec)` lists every disagreement (id, image modes,
  preset keys, types, defaults, choices, limits); an empty list means they agree.

Once tools are registered, a test runs the comparison for each of them and fails on
any difference, so one description cannot change without the other.

The comparison does not look at aliases, examples, group, ui_method, headless_method,
import_path, replay_apply_name or prose (name, notes, summary, descriptions), and
`command_spec_for(...)` is not a drop-in replacement for a hand-written CommandSpec.
Defaults compare strictly by type (`True` differs from `1`); NaN equals NaN.

`register` keeps "last registration of an id wins" and drops the old spec's aliases. An
alias (or id) that already belongs to a different tool raises `ValueError`. `kind` must
be `pixels`, `file` or `header`.
