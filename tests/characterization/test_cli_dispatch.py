# tests/characterization/test_cli_dispatch.py
"""Which handler `cli.main(argv)` sends each command line to."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from setiastro.saspro import cli


@pytest.fixture
def routed(monkeypatch):
    calls = []

    def rec(name):
        def f(*a, **k):
            calls.append((name, a, k))
            return 0
        return f

    for n in ("_run_cc", "_run_solve", "_run_process", "_run_report", "_launch_gui"):
        monkeypatch.setattr(cli, n, rec(n))
    return calls


@pytest.mark.parametrize("argv,handler,arg", [
    (["cc", "denoise", "-i", "a"], "_run_cc", ["denoise", "-i", "a"]),
    (["cosmicclarity", "sharpen"], "_run_cc", ["sharpen"]),
    (["CC", "both"], "_run_cc", ["both"]),
    (["sharpen", "-i", "a"], "_run_cc", ["sharpen", "-i", "a"]),
    (["solve", "-i", "a", "-o", "b"], "_run_solve", ["-i", "a", "-o", "b"]),
    (["platesolve", "-i", "a"], "_run_solve", ["-i", "a"]),
    (["report"], "_run_report", []),
    (["process", "abe", "-i", "a"], "_run_process", ["abe", "-i", "a"]),
])
def test_command_routing(routed, argv, handler, arg):
    assert cli.main(argv) == 0
    assert [(c[0], c[1][0]) for c in routed] == [(handler, arg)]


def test_no_arguments_opens_gui(routed):
    cli.main([])
    assert routed[0][0] == "_launch_gui" and routed[0][1] == ()


def test_existing_path_opens_in_gui(routed, tmp_path):
    f = tmp_path / "x.fits"
    f.write_bytes(b"")
    cli.main([str(f)])
    assert routed[0][0] == "_launch_gui"
    assert routed[0][2] == {"open_paths": [str(f)]} or routed[0][1] == ([str(f)],)


def test_unknown_flag_is_an_error(routed, capsys):
    assert cli.main(["--frobnicate"]) == 2
    assert routed == []
    assert "unknown option" in capsys.readouterr().err


def test_help_and_version_do_not_launch_anything(routed, capsys):
    assert cli.main(["--help"]) == 0
    assert cli.main(["--version"]) == 0
    assert routed == []
    out = capsys.readouterr().out
    for word in ("process", "solve", "cc"):
        assert word in out


def _declared_subcommands():
    src = (Path(cli.__file__).parent / "__main__.py").read_text()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "CLI_SUBCOMMANDS":
            return {e.value for e in node.value.elts}
    raise AssertionError("CLI_SUBCOMMANDS not found")


@pytest.mark.parametrize("name", sorted(_declared_subcommands()
                                        - {"-h", "--help", "--h", "-help", "help", "-?", "/?", "/h",
                                           "--version", "version"}))
def test_every_declared_subcommand_is_handled(routed, name):
    """__main__ lets these through to the CLI; cli.main must not open the GUI for them."""
    try:
        cli.main([name])
    except SystemExit:
        pass
    assert [c[0] for c in routed if c[0] == "_launch_gui"] == []


def test_benchmark_is_not_available_headless(routed, capsys):
    """'benchmark' is reserved in CLI_SUBCOMMANDS but runs only from the GUI: exit 2, say so on stderr."""
    assert cli.main(["benchmark"]) == 2
    assert routed == []
    err = capsys.readouterr().err
    assert "benchmark" in err and "not available" in err
