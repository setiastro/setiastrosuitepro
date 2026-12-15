# src/setiastro/saspro/ops/tool_context.py
"""
What a tool core may ask of the app. Qt-free and numpy-free, so it is cheap to
import from the registry, a core or a test.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


class ToolFailed(RuntimeError):
    """A tool could not run; the message is the reason shown to the user."""


@dataclass
class ToolContext:
    """
    Everything a core is allowed to use besides its image and parameters.
    Nothing here is Qt. `settings` is a plain dict the caller fills in, so a
    core never reads QSettings itself.
    """
    log: Callable[[str], None] = lambda msg: None
    warn: Callable[[str], None] = lambda msg: None
    progress: Callable[[int, int], bool] = lambda done, total: True   # False = cancel
    settings: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)      # a core may leave notes for `describe`
    is_mono: bool = False


def context_from_legacy(ctx, *, is_mono: bool = False) -> ToolContext:
    """A ToolContext over the CLI/app run context (anything with .log and .warn)."""
    return ToolContext(
        log=getattr(ctx, "log", None) or (lambda m: None),
        warn=getattr(ctx, "warn", None) or (lambda m: None),
        is_mono=is_mono,
    )
