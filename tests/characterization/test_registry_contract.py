# tests/characterization/test_registry_contract.py
"""
The shape of every command-line surface: which tools exist, what options they
take, with what types, defaults and ranges. After the refactor the new
registry must still describe exactly this.
"""
from __future__ import annotations

import _support


def test_process_tools_table(golden):
    from setiastro.saspro import process_cli
    snap = {}
    for tid, t in sorted(process_cli.TOOLS.items()):
        snap[tid] = {
            "name": t.name,
            "aliases": sorted(t.aliases),
            "mask": bool(t.mask),
            "params": [
                {"key": p.key, "type": p.type, "default": p.default, "min": p.min,
                 "max": p.max, "choices": p.choices, "option": p.option}
                for p in t.params
            ],
        }
    golden.check("process_tools", snap)


def test_process_tool_count_and_ids(golden):
    from setiastro.saspro import process_cli
    golden.check("process_tool_ids", sorted(process_cli.TOOLS))


def test_process_aliases_resolve(golden):
    from setiastro.saspro import process_cli
    names = ["stat_stretch", "stat-stretch", "Statistical Stretch", "abe", "no_such_tool"]
    golden.check("process_resolve",
                 {n: (getattr(process_cli.resolve_tool(n), "id", None)) for n in names})


def test_cc_parser_signature(golden):
    from setiastro.saspro import cli
    golden.check("cc_parser", _support.parser_signature(cli.build_cc_parser()))


def test_solve_parser_signature(golden):
    from setiastro.saspro import plate_solve_cli
    golden.check("solve_parser", _support.parser_signature(plate_solve_cli.build_parser()))


def test_report_parser_signature(golden):
    from setiastro.saspro import cli
    golden.check("report_parser", _support.parser_signature(cli.build_report_parser()))


def test_cc_subcommand_list(golden):
    from setiastro.saspro import cli
    golden.check("cc_subcommands", cli._cc_subcommands())


def test_each_process_tool_has_a_cli_parser():
    """Every table entry must build its own option parser (flags derive from it)."""
    from setiastro.saspro import process_cli
    for t in process_cli.TOOLS.values():
        ap = process_cli._tool_parser(t)
        dests = {a.dest for a in ap._actions}
        for p in t.params:
            assert "opt__" + p.key in dests, f"{t.id}: no option for {p.key}"
