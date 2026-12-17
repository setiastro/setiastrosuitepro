# src/setiastro/saspro/ops/tool_cli.py
"""
Derive a command line from a ToolSpec: the argparse parser, the preset handed
to a file engine, and the settings handed to a solver. The options, defaults
and the option-to-preset mapping live once, in the spec's `params` and `cli`.

Imports no Qt, numpy or engine, so `--help` stays cheap.
"""
from __future__ import annotations

import argparse
from typing import Any, Iterable

from setiastro.saspro.ops.tool_registry import Param, ToolSpec

# --row-order, on every command that writes an image (process, pipeline, cc, solve).
# "source" is Save As's "Same as source"; legacy/image_manager.fits_row_order_for_save
# turns the choice into the save.
ROW_ORDERS = ("source", "top-down", "bottom-up")
ROW_ORDER_HELP = ("FITS row order: source (the input's own: a bottom-up FITS, such as Siril's, "
                  "stays bottom-up), top-down or bottom-up. Other formats are always top-down. "
                  "Default: source.")


def row_order_param(**kw) -> Param:
    """The --row-order option for a ToolSpec's command line (not part of any preset)."""
    return Param("row_order", "choice", "source", ROW_ORDER_HELP, choices=list(ROW_ORDERS),
                 in_preset=False, **kw)


def dest_of(p: Param) -> str:
    """The argparse attribute an option lands in."""
    return p.dest or p.option.lstrip("-").replace("-", "_")


def add_params(parser: argparse.ArgumentParser, params: Iterable[Param]) -> None:
    """Add every option; `Param.group` options go into a titled argument group."""
    groups: dict[str, Any] = {}
    for p in params:
        target = parser
        if p.group:
            if p.group not in groups:
                groups[p.group] = parser.add_argument_group(p.group)
            target = groups[p.group]
        names = ([p.short] if p.short else []) + [p.option]
        kw: dict[str, Any] = {"help": p.help}
        if p.dest:
            kw["dest"] = p.dest
        if p.type == "bool":
            kw["action"] = argparse.BooleanOptionalAction if p.negatable else "store_true"
            kw["default"] = p.default
        else:
            if p.type == "float":
                kw["type"] = float
            elif p.type == "int":
                kw["type"] = int
            if p.choices is not None:
                kw["choices"] = p.choices
            if p.required:
                kw["required"] = True
            kw["default"] = p.default
        target.add_argument(*names, **kw)


def build_parser(spec: ToolSpec) -> argparse.ArgumentParser:
    """One parser for a tool that has a command line of its own (solve)."""
    c = spec.cli
    ap = argparse.ArgumentParser(prog=c.prog, description=c.description,
                                 epilog=c.epilog or None)
    add_params(ap, spec.params)
    return ap


def build_command_parser(prog: str, description: str,
                         specs: Iterable[ToolSpec]) -> argparse.ArgumentParser:
    """A parser with one sub-command per spec (cc)."""
    ap = argparse.ArgumentParser(prog=prog, description=description)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for spec in specs:
        add_params(sub.add_parser(spec.cli.command, help=spec.summary), spec.params)
    return ap


_COERCE = {"bool": bool, "int": int, "float": float, "str": str, "choice": str}


def option_values(spec: ToolSpec, args) -> dict:
    """{param key: parsed value} for every option of the spec."""
    return {p.key: getattr(args, dest_of(p)) for p in spec.params}


def preset_from_args(spec: ToolSpec, args) -> dict:
    """The preset a file engine is handed: base, then each option, then constants."""
    c = spec.cli
    preset = dict(c.preset_base)
    for p in spec.params:
        if not p.in_preset:
            continue
        v = getattr(args, dest_of(p))
        fn = _COERCE.get(p.type)
        preset[p.key] = fn(v) if fn else v
    preset.update(c.preset_fixed)
    if c.preset_post:
        c.preset_post(preset)
    return preset


def apply_settings(spec: ToolSpec, args, store) -> None:
    """Write the options that map to a setting, then the derived ones, into `store`."""
    for p in spec.params:
        if not p.setting:
            continue
        v = getattr(args, dest_of(p), None)
        if p.setting_when_set and v is None:
            continue
        store.setValue(p.setting, p.setting_value(v) if p.setting_value else v)
    d = spec.cli.settings_derived
    if d:
        for k, v in d(option_values(spec, args)).items():
            store.setValue(k, v)
