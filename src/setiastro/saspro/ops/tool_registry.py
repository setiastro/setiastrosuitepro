# src/setiastro/saspro/ops/tool_registry.py
"""
The one place a tool is described.

A `ToolSpec` says what a tool is called, what it takes (typed `Param`s) and how
to run it. The command line, the in-app shortcuts and drops, and scripts all
look tools up here instead of keeping their own tables.

A migrated tool has a `core`: a plain function `core(image, params, tc)` that
takes a float32 array and returns a float32 array (`tc` is a ToolContext,
ops/tool_context.py, added in a later PR of this series). A tool that has not moved yet keeps its old
`run(doc, preset, ctx)`; callers cannot tell the difference.

Nothing in the app uses this module yet. ops/tool_command_adapter.py checks a
spec against the older command table in ops/commands.py.

This module imports no Qt and no numpy-heavy code, so it is cheap to import.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:   # annotations only; the registry has no runtime dependency on these
    from setiastro.saspro.ops.tool_context import ToolContext   # added in a later PR of this series


def __getattr__(name: str):
    # `from ...tool_registry import ToolContext, ToolFailed` keeps working; the names live
    # in ops/tool_context.py and are only imported when someone asks for them.
    if name in ("ToolContext", "ToolFailed", "context_from_legacy"):
        from setiastro.saspro.ops import tool_context
        return getattr(tool_context, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ── typed options ───────────────────────────────────────────────────────────

@dataclass
class Param:
    """One tool option. `key` is the preset key the app's own shortcuts use."""
    key: str
    # "float" | "int" | "bool" | "choice" | "str" | "json", plus "path" and "list",
    # which ops/commands.py PresetSpecs also use. Not validated: it is passed through
    # to the CommandSpec adapter, which must not reject what commands.py already has.
    type: str
    default: Any                  # what the tool uses when the key is absent
    help: str
    choices: list[str] | None = None
    min: float | None = None
    max: float | None = None
    flag: str | None = None       # override the derived --kebab-case flag
    # Command-line shape, for tools whose parser is derived from the spec
    # (ops/tool_cli.py, added in a later PR of this series). All optional; a pixel tool never sets them.
    dest: str | None = None       # argparse dest when it differs from the one the flag implies
    short: str | None = None      # short spelling, e.g. "-i"
    group: str | None = None      # argument-group title in --help
    required: bool = False
    negatable: bool = False       # bool only: --x/--no-x (BooleanOptionalAction) instead of store_true
    in_preset: bool = True        # False: a CLI-only option (paths) that is not part of the preset
    setting: str | None = None    # header tools: the settings key this option is written to
    setting_value: Callable[[Any], Any] | None = None   # transform applied on the way to `setting`
    setting_when_set: bool = False    # write `setting` only when the option was given

    @property
    def option(self) -> str:
        return self.flag or "--" + self.key.replace("_", "-")


# ── command-line description (file / header tools) ─────────────────────────

@dataclass
class CliSpec:
    """
    How a tool that is not image-in/image-out is run from the command line.
    The parser, the preset and the settings are all derived from the spec's
    `params` plus these few rules; see ops/tool_cli.py (added in a later PR of this series).
    """
    command: str = ""             # sub-command word (cc) or "" for a tool with a parser of its own
    prog: str = ""
    description: str = ""
    epilog: str = ""
    preset_base: dict = field(default_factory=dict)    # preset keys present even when no option sets them
    preset_fixed: dict = field(default_factory=dict)   # constants layered on after the options
    preset_post: Callable[[dict], None] | None = None  # last-step fix-ups of the preset
    settings_derived: Callable[[dict], dict] | None = None   # settings computed from several options
    engine: Callable[..., Any] | None = None           # kind "file": engine(inp, out, preset, progress_cb)


KINDS = ("pixels", "file", "header")


# ── the spec ────────────────────────────────────────────────────────────────

@dataclass
class ToolSpec:
    id: str                                   # the app's command id
    name: str
    summary: str
    run: Callable[[Any, dict, Any], None] | None = None   # legacy: run(doc, preset, ctx)
    params: list[Param] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)
    notes: str = ""
    examples: list[str] = field(default_factory=list)
    mask: str = ""        # what --save-mask writes; empty: the tool has no mask
    # migrated tools
    core: Callable[[Any, dict, ToolContext], Any] | None = None
    step_name: Callable[[dict, bool], str] | None = None      # (params, masked) -> undo label
    describe: Callable[[dict, ToolContext, bool], None] | None = None   # console detail
    log_line: Callable[[dict, bool], str] | None = None       # one console line after an apply
    honors_mask: bool = True
    # Which images the tool accepts; ops/tool_command_adapter.py compares these
    # with the same flags on ops/commands.CommandSpec.
    supports_mono: bool = True
    supports_rgb: bool = True
    supports_linear: bool = True
    supports_nonlinear: bool = True
    needs_stars: bool = False     # the core fails ("Too few stars") on an image without real stars
    # What the tool produces. "pixels": a new image for a document (core/run).
    # "file": a file-in/file-out engine. "header": a WCS header plus files.
    # Only "pixels" tools live in TOOLS; the others go to OTHER_TOOLS.
    kind: str = "pixels"
    cli: CliSpec | None = None
    # Extra metadata recorded with the edit, on top of the standard keys
    # (step_name, command_id, preset): (params, masked, out, tc) -> dict.
    # Used by ops/apply_result.py (added in the next PR of this series).
    edit_metadata: Callable[[dict, bool, Any, Any], dict] | None = None

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"tool {self.id!r}: kind must be one of {KINDS}, not {self.kind!r}")
        if self.core is not None and self.run is None:
            self.run = lambda doc, preset, ctx, _s=self: _run_core_on_document(_s, doc, preset, ctx)
        if self.run is None and self.kind == "pixels":
            raise ValueError(f"tool {self.id!r} has neither a core nor a run function")

    def bind(self, **hooks) -> "ToolSpec":
        """Put the real functions in place of the lazy ones (the heavy module calls this on import)."""
        for k, v in hooks.items():
            if v is not None:
                setattr(self, k, v)
        return self

    @property
    def migrated(self) -> bool:
        return self.core is not None

    def defaults(self) -> dict:
        return {p.key: p.default for p in self.params}


# Alias for the name `Tool`. process_cli.py has its own, separate `Tool` class and
# TOOLS table and does not import this module yet; a later PR of this series replaces them.
Tool = ToolSpec

TOOLS: dict[str, ToolSpec] = {}
OTHER_TOOLS: dict[str, ToolSpec] = {}     # kind "file" / "header"; kept out of TOOLS on purpose
_ALIASES: dict[str, str] = {}


def _norm(name: str) -> str:
    return str(name or "").strip().lower().replace("-", "_")


def register(spec: ToolSpec) -> ToolSpec:
    """
    Add a spec. The last registration of an id wins and drops the aliases of the spec it
    replaces. Aliases are stripped and lower-cased like `resolve` does. A name (id or
    alias) that already belongs to a DIFFERENT tool raises ValueError.
    """
    if spec.kind != "pixels":
        OTHER_TOOLS[spec.id] = spec
        return spec
    names = [_norm(spec.id)]
    for a in spec.aliases:
        if _norm(a) and _norm(a) not in names:
            names.append(_norm(a))
    for n in names:
        owner = _ALIASES.get(n)
        if owner is not None and owner != spec.id:
            raise ValueError(f"tool {spec.id!r}: name {n!r} already belongs to tool {owner!r}")
    for k in [k for k, v in _ALIASES.items() if v == spec.id]:
        del _ALIASES[k]
    TOOLS[spec.id] = spec
    for n in names:
        _ALIASES[n] = spec.id
    return spec


def resolve(name: str) -> ToolSpec | None:
    key = _norm(name)
    if key in _ALIASES:
        return TOOLS[_ALIASES[key]]
    # The app's own normaliser knows the long spellings ("statistical stretch").
    try:
        from setiastro.saspro.command_ids import normalize_command_id
    except ImportError:
        return None
    cid = normalize_command_id(name)
    return TOOLS.get(cid)


def _run_core_on_document(spec: ToolSpec, doc, preset: dict, ctx) -> None:
    # ops/apply_result.py arrives in the next PR of this series.
    try:
        from setiastro.saspro.ops.apply_result import run_core_on_document
    except ModuleNotFoundError as e:
        if e.name != "setiastro.saspro.ops.apply_result":
            raise
        raise RuntimeError(
            f"tool {spec.id!r} has a core but no run function, so it needs "
            "setiastro.saspro.ops.apply_result, which is added in a later PR of this series"
        ) from e
    run_core_on_document(spec, doc, preset, ctx)


# ── lazy tools ──────────────────────────────────────────────────────────────

class LazyAttr:
    """
    Stands in for a function that lives in a heavy module (`tool_cores.<tool>`):
    the module is imported the first time the function is called or looked into
    (`spec.core.resolve_params`), not when the registry is filled. Once the module
    is loaded it replaces these proxies on its spec (`ToolSpec.bind`).
    """
    def __init__(self, module: str, attr: str):
        self._module = module
        self._attr = attr

    def _target(self):
        import importlib
        return getattr(importlib.import_module(self._module), self._attr)

    def __call__(self, *a, **k):
        return self._target()(*a, **k)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._target(), name)

    def __repr__(self):
        return f"<lazy {self._module}.{self._attr}>"


_HOOKS = ("core", "step_name", "describe", "log_line", "edit_metadata")


def declare(id: str, name: str, summary: str, *, module: str | None = None, hooks=("core",),
            run: str | None = None, **meta) -> ToolSpec:
    """
    Register a pixel tool WITHOUT importing the code that runs it. `hooks` names
    which of core/step_name/describe/log_line/edit_metadata the tool has; `run` names
    its own legacy `run(doc, preset, ctx)` function when it keeps one. Each becomes a
    `LazyAttr` of `module` (default `tool_cores.<id>`); the heavy module finishes the
    job with `spec.bind(core=core, ...)` when it is imported.
    """
    module = module or f"setiastro.saspro.tool_cores.{id}"
    kw = {h: LazyAttr(module, h) for h in hooks}
    if run:
        kw["run"] = LazyAttr(module, run)
    return register(ToolSpec(id, name, summary, **kw, **meta))
