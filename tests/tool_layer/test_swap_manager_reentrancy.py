"""A document collected by the GC while SwapManager holds a lock must not deadlock."""
import os
import sys
import threading

import pytest
import _watchdog

_watchdog.start()
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def test_gc_during_pin_state_does_not_deadlock():
    from setiastro.saspro import swap_manager
    sm = swap_manager.SwapManager()
    done = []

    def run():
        # emulate what the GC did: delete_state() while pin_state holds the lock
        with sm._pins_lock:
            sm.delete_state("x")
        with sm._cache_lock:
            sm.delete_state("y")
        done.append(1)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(10)
    try:
        assert done, "delete_state deadlocked on a lock held by the same thread"
    finally:
        sm.cleanup_all()
