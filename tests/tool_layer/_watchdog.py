"""Stall watchdog for the tool-layer tests.

A stall was seen twice (idle process, ~3% CPU, minutes long). The cause was a
SwapManager lock re-entered from a document __del__ run by the garbage
collector; this makes any future stall print every thread's stack instead of
hanging silently. It never kills the run. (A conftest.py would be the natural
home, but a second conftest.py shadows tests/characterization/conftest.py
because the test folders are not packages.)
"""
import faulthandler
import sys

SECONDS = 420
_started = False


def start():
    global _started
    if _started:
        return
    _started = True
    sys.stderr.write(f"\n[watchdog] thread stacks are dumped every {SECONDS}s; "
                     "a dump means a test is stuck.\n")
    faulthandler.dump_traceback_later(SECONDS, repeat=True, file=sys.stderr)
