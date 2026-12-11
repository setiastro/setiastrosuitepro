"""A document collected by the GC while SwapManager holds a lock must not deadlock.

delete_state() takes _cache_lock/_pins_lock; the GC can run a document's
__del__ -> delete_state() on the same thread inside pin_state() while it
already holds them, so the locks must be re-entrant.
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

SRC = str(Path(__file__).resolve().parents[1] / "src")

SCRIPT = textwrap.dedent("""
    import threading
    from setiastro.saspro import swap_manager
    sm = swap_manager.SwapManager()
    done = []

    def run():
        with sm._pins_lock:
            sm.delete_state("x")
        with sm._cache_lock:
            sm.delete_state("y")
        done.append(1)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(10)
    raise SystemExit(0 if done else 3)
""")


def test_delete_state_under_held_locks_does_not_deadlock(tmp_path):
    env = dict(os.environ, PYTHONPATH=SRC, QT_QPA_PLATFORM="offscreen",
               HOME=str(tmp_path), XDG_CONFIG_HOME=str(tmp_path),
               XDG_DATA_HOME=str(tmp_path), XDG_CACHE_HOME=str(tmp_path))
    r = subprocess.run([sys.executable, "-c", SCRIPT], env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, ("delete_state deadlocked on a lock held by the "
                               f"same thread (rc={r.returncode})\n{r.stderr[-500:]}")
