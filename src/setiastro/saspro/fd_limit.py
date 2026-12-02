# src/setiastro/saspro/fd_limit.py
# Copyright (c) Franklin Marek / SetiAstro (www.setiastro.com). GPLv3.
"""Raise the per-process open-file limit (macOS and Linux; nothing to do on Windows).

macOS starts an app launched from Finder with a soft limit of 256 open files.
Work on hundreds of frames runs out of descriptors past that, and the failures
can be silent: memory-mapped FITS while stacking, and very likely the macOS open
panel itself when hundreds of files are selected (users see a random subset).

The hard limit there is usually "unlimited", but macOS refuses RLIM_INFINITY for
RLIMIT_NOFILE and any soft limit above kern.maxfilesperproc (setrlimit(2)), and
that cap differs from Mac to Mac. A single fixed target (the old 65536) fails
with EINVAL on some Macs and leaves the limit at 256 without a word. So: try a
descending ladder and keep the first value the kernel accepts.

Standard library only and cheap. gui_entry calls it at start-up so every tool
gets it; modules that need it also call it when imported on their own (headless
runs). Idempotent: the work is done once per process, and child processes
inherit the raised limit.
"""
from __future__ import annotations

import sys

# Highest first. 65536 is plenty for SASpro (thousands of memmapped frames).
_LADDER = (65536, 49152, 32768, 24576, 16384, 12288, 10240, 8192, 4096, 2048, 1024)
_done = None


def raise_open_file_limit():
    """Raise the soft RLIMIT_NOFILE as far as this system allows, up to 65536.
    Returns (before, after), or None on Windows or if the limit can't be read."""
    global _done
    if _done is not None:
        return _done
    if sys.platform.startswith("win"):
        return None
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    except Exception:
        return None
    before = soft
    inf = resource.RLIM_INFINITY
    if soft != inf:
        cap = None if hard == inf else int(hard)
        tries = [t for t in _LADDER if t > soft and (cap is None or t <= cap)]
        if cap is not None and soft < cap < _LADDER[0]:
            tries.insert(0, cap)            # a finite hard limit below the top: try it first
        for target in tries:
            try:
                resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
                soft = target
                break
            except (ValueError, OSError):
                continue                    # above kern.maxfilesperproc (macOS): try lower
    _done = (before, soft)
    if soft != before:
        print(f"[fd_limit] open-file limit raised from {before} to {soft}")
    elif soft != inf and soft < 1024:
        print(f"[fd_limit] open-file limit stays at {soft} (hard limit {hard}); "
              f"loading hundreds of files at once may fail")
    return _done
