import os, shutil, tempfile, uuid, atexit, threading
from collections import OrderedDict
import numpy as np

import queue
import threading

class _SwapIOWorker:
    def __init__(self, get_path_fn, on_done_fn=None):
        self._get_path = get_path_fn
        self._on_done = on_done_fn
        self._q = queue.Queue()
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, name="SwapIOWorker", daemon=True)
        self._t.start()

    def submit_save(self, swap_id: str, arr: np.ndarray):
        # make a safe copy for background write
        safe = np.ascontiguousarray(arr)  # forces contiguous copy if needed
        self._q.put(("save", swap_id, safe))

    def submit_delete(self, swap_id: str):
        self._q.put(("delete", swap_id, None))

    def shutdown(self):
        self._stop.set()
        self._q.put(("stop", None, None))

    def _run(self):
        while not self._stop.is_set():
            kind, swap_id, payload = self._q.get()
            if kind == "stop":
                break
            try:
                if kind == "save":
                    path = self._get_path(swap_id)
                    np.save(path, payload, allow_pickle=False)
                    if self._on_done:
                        self._on_done("save", swap_id, True, None)
                elif kind == "delete":
                    path = self._get_path(swap_id)
                    try:
                        if os.path.exists(path):
                            os.remove(path)
                    except Exception:
                        pass
                    if self._on_done:
                        self._on_done("delete", swap_id, True, None)
            except Exception as e:
                if self._on_done:
                    self._on_done(kind, swap_id, False, e)
            finally:
                self._q.task_done()

import os, shutil, tempfile, uuid, atexit, threading, queue, time
from collections import OrderedDict
import numpy as np


# QSettings key for the user-chosen undo/history swap root.
SWAP_WORKDIR_SETTINGS_KEY = "paths/swap_workdir"

# QSettings key (bool, off by default): keep only the latest undo state in RAM.
LOW_RAM_HISTORY_SETTINGS_KEY = "history/low_ram"

# wait_for_writes: how much may wait for the disk while many states are saved.
# A third of the free RAM when that is more: a machine with plenty never waits.
PENDING_WRITE_BYTES = 3_000_000_000


def default_swap_workdir() -> str:
    """Historical default: <tempdir>/SetiAstroSuitePro_Swap (often /tmp)."""
    return os.path.join(tempfile.gettempdir(), "SetiAstroSuitePro_Swap")


def resolve_swap_workdir() -> str:
    """Return the swap root: Preferences override if set, else the default."""
    custom = ""
    try:
        from PyQt6.QtCore import QSettings
        custom = str(
            QSettings().value(SWAP_WORKDIR_SETTINGS_KEY, "", type=str) or ""
        ).strip()
    except Exception:
        custom = ""
    root = os.path.expanduser(custom) if custom else default_swap_workdir()
    try:
        os.makedirs(root, exist_ok=True)
    except Exception:
        root = default_swap_workdir()
        os.makedirs(root, exist_ok=True)
    return root


def _free_ram() -> int:
    """Free RAM in bytes, 0 when it cannot be read."""
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        return 0


def low_ram_history_enabled() -> bool:
    """The Preferences choice: only the latest undo state stays in RAM."""
    try:
        from PyQt6.QtCore import QSettings
        return bool(QSettings().value(LOW_RAM_HISTORY_SETTINGS_KEY, False, type=bool))
    except Exception:
        return False


# Each session dir names its owning process, so a second SASpro starting up
# never deletes the undo history of one that is still running.
_OWNER_FILE = "owner.pid"
# A dir without an owner file came from a build that did not write one; that
# build may still be running, so it must sit idle this long before removal.
_UNOWNED_MIN_IDLE_S = 3 * 24 * 3600


def _process_start_time(pid: int):
    try:
        import psutil
        return float(psutil.Process(pid).create_time())
    except Exception:
        return None


def _write_session_owner(session_dir: str) -> None:
    try:
        pid = os.getpid()
        st = _process_start_time(pid)
        with open(os.path.join(session_dir, _OWNER_FILE), "w") as f:
            f.write(f"{pid} {'' if st is None else repr(st)}")
    except Exception:
        pass


def _newest_mtime(path: str) -> float:
    newest = os.path.getmtime(path)
    with os.scandir(path) as it:
        for e in it:
            try:
                newest = max(newest, e.stat().st_mtime)
            except OSError:
                pass
    return newest


def _session_in_use(path: str) -> bool:
    """True when a running process owns *path*, or when that cannot be ruled out."""
    owner = os.path.join(path, _OWNER_FILE)
    if not os.path.isfile(owner):
        try:
            return (time.time() - _newest_mtime(path)) < _UNOWNED_MIN_IDLE_S
        except Exception:
            return True
    try:
        with open(owner) as f:
            parts = f.read().split()
        pid = int(parts[0])
        started = float(parts[1]) if len(parts) > 1 else None
    except Exception:
        return True
    try:
        import psutil
    except Exception:
        return True
    if not psutil.pid_exists(pid):
        return False
    now_started = _process_start_time(pid)
    if started is None or now_started is None:
        return True
    # Same PID but a different start time: the PID was reused, owner is gone.
    return abs(now_started - started) < 2.0


def _cleanup_orphaned_swap_sessions(root: str, keep_dir: str | None = None) -> None:
    """
    Best-effort removal of leftover session UUID dirs under *root*.

    OOM / hard kills skip atexit cleanup; those dirs otherwise sit forever
    (and on tmpfs, forever in RAM). Dirs owned by a running SASpro (another
    window, another install) are left alone.
    """
    try:
        if not root or not os.path.isdir(root):
            return
        keep = os.path.abspath(keep_dir) if keep_dir else None
        for name in os.listdir(root):
            path = os.path.join(root, name)
            if not os.path.isdir(path):
                continue
            if keep and os.path.abspath(path) == keep:
                continue
            # Session dirs are uuid4 hex (32) or uuid4 str (36 with dashes)
            compact = name.replace("-", "")
            if len(compact) != 32 or any(c not in "0123456789abcdef" for c in compact.lower()):
                continue
            if _session_in_use(path):
                continue
            try:
                shutil.rmtree(path, ignore_errors=True)
            except Exception:
                pass
    except Exception:
        pass


# Undo images are written in slices, and the writer checks for shutdown between
# slices, so closing SASpro never waits for a whole image to reach the disk.
_WRITE_CHUNK_BYTES = 64 * 1024 * 1024


def _remove_quietly(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _save_npy_interruptible(path: str, arr: np.ndarray, stop) -> bool:
    """
    np.save(path, arr) in slices. Returns False, and leaves no file, when
    *stop* is set part way. The bytes match np.save's (same .npy 1.0 header).
    """
    import io
    arr = np.ascontiguousarray(arr)
    fmt = np.lib.format
    try:
        hdr = io.BytesIO()
        fmt.write_array_header_1_0(hdr, fmt.header_data_from_array_1_0(arr))
    except Exception:
        # A dtype the 1.0 header cannot describe: write it in one piece.
        np.save(path, arr, allow_pickle=False)
        return True
    data = memoryview(arr.reshape(-1).view(np.uint8))
    try:
        with open(path, "wb") as f:
            f.write(hdr.getvalue())
            for i in range(0, len(data), _WRITE_CHUNK_BYTES):
                if stop.is_set():
                    break
                f.write(data[i:i + _WRITE_CHUNK_BYTES])
            else:
                return True
    except BaseException:
        _remove_quietly(path)
        raise
    _remove_quietly(path)
    return False


# A write that failed is tried again after these waits, then at the last one.
_RETRY_AFTER_S = (5.0, 30.0, 120.0)


class SwapManager:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
        return cls._instance

    def __init__(
        self,
        *,
        cache_bytes: int = 5_000_000_000,
        max_hot_states: int = 5,              # best-effort "keep last N hot" if you pin them
        write_immediately: bool = True,       # enqueue disk write right away (still non-blocking)
    ):
        if self._initialized:
            return
        self._initialized = True

        self.swap_root = resolve_swap_workdir()
        _cleanup_orphaned_swap_sessions(self.swap_root)
        self.temp_dir = os.path.join(self.swap_root, str(uuid.uuid4()))
        os.makedirs(self.temp_dir, exist_ok=True)
        _write_session_owner(self.temp_dir)
        atexit.register(self.cleanup_all)

        # LRU of in-RAM states: swap_id -> ndarray
        self._cache = OrderedDict()
        self._cache_bytes = int(cache_bytes)
        self._cache_used = 0
        self._cache_lock = threading.RLock()

        # pin counts: swap_id -> int
        self._pins = {}
        self._pins_lock = threading.RLock()

        # bookkeeping
        self._on_disk = set()         # swap_ids we believe have a file
        self._pending_write = set()   # swap_ids currently queued/writing
        self._pending_data = {}       # swap_id -> the array waiting for its write (held in RAM until then)
        # Guards _pending_data; notified when one leaves. The cache's own lock, not a second one: a document the GC
        # collects while either is held calls delete_state, and two locks could then wait for each other for good.
        self._pending_cv = threading.Condition(self._cache_lock)
        self._tombstone = set()       # swap_ids deleted (ignore late writer)

        # States the disk refused (full, unplugged). They stay in RAM; the
        # writer tries one of them again after a pause, and the rest once that
        # worked. (SASPRO_UNDO_WRITE_RETRY_V1)
        self._failed = {}             # swap_id -> bytes
        self._fail_streak = 0
        self._retry_at = 0.0
        self._told = 0                # 0 nothing, 1 "writes fail", 2 "over the RAM limit"
        self._listener = None

        # Low-RAM history: the cache holds the latest saved state only, whatever
        # is pinned; every other state is read back from its file.
        self._low_ram = low_ram_history_enabled()
        self._unwritten = set()       # low-RAM: states whose write failed, so RAM has the only copy

        self._max_hot_states = int(max_hot_states)
        self._write_immediately = bool(write_immediately)

        # background I/O worker
        self._ioq = queue.Queue()
        self._stop = threading.Event()
        self._io_thread = threading.Thread(target=self._io_loop, name="SwapIO", daemon=True)
        self._io_thread.start()

    # ---------------- paths ----------------

    def get_swap_path(self, swap_id: str) -> str:
        return os.path.join(self.temp_dir, f"{swap_id}.npy")

    def _arr_nbytes(self, a: np.ndarray) -> int:
        try:
            return int(a.nbytes)
        except Exception:
            return 0

    # ---------------- pinning ----------------

    def pin_state(self, swap_id: str):
        if not swap_id:
            return
        with self._pins_lock:
            self._pins[swap_id] = self._pins.get(swap_id, 0) + 1

    def unpin_state(self, swap_id: str):
        if not swap_id:
            return
        with self._pins_lock:
            n = self._pins.get(swap_id, 0)
            if n <= 1:
                self._pins.pop(swap_id, None)
            else:
                self._pins[swap_id] = n - 1
        if 0 < n <= 1:
            self._trim_cache()      # it may leave RAM now

    def _is_pinned(self, swap_id: str) -> bool:
        with self._pins_lock:
            return self._pins.get(swap_id, 0) > 0

    # ---------------- low-RAM history ----------------

    @property
    def low_ram(self) -> bool:
        return self._low_ram

    def set_low_ram(self, on: bool) -> None:
        """Switch low-RAM history on or off; takes effect at once."""
        with self._cache_lock:
            self._low_ram = bool(on)
            if self._low_ram and self._cache:
                self._keep_only_locked(next(reversed(self._cache)))

    def _keep_only_locked(self, keep_id: str) -> None:
        """Drop every cached state but keep_id. One still waiting for its write
        is held by _pending_data until the file is there."""
        for k in list(self._cache):
            if k == keep_id or k in self._unwritten:
                continue
            v = self._cache.pop(k)
            self._cache_used -= self._arr_nbytes(v)
            if (k not in self._on_disk) and (k not in self._tombstone):
                self._enqueue_write(k, v)

    def _keep_unwritten(self, swap_id: str, arr: np.ndarray) -> None:
        """A write failed (disk full): with low-RAM history nothing else may
        hold this state, so it goes back to the cache and stays there."""
        with self._cache_lock:
            if swap_id in self._tombstone or swap_id not in self._pending_data:
                return                      # deleted meanwhile
            self._unwritten.add(swap_id)
            if swap_id not in self._cache:
                self._cache[swap_id] = arr
                self._cache.move_to_end(swap_id, last=False)
                self._cache_used += self._arr_nbytes(arr)

    # ---------------- RAM cache ----------------

    def _cache_put(self, swap_id: str, arr: np.ndarray, replacing: str | None = None):
        if arr is None:
            return
        n = self._arr_nbytes(arr)
        if n <= 0:
            return

        with self._cache_lock:
            # refresh if exists
            old = self._cache.pop(swap_id, None)
            if old is not None:
                self._cache_used -= self._arr_nbytes(old)

            self._cache[swap_id] = arr
            self._cache_used += n

            if self._low_ram:
                self._keep_only_locked(swap_id)
            else:
                self._evict_if_needed_locked(self._arr_nbytes(self._cache.get(replacing)))

    def _cache_get(self, swap_id: str):
        with self._cache_lock:
            arr = self._cache.pop(swap_id, None)
            if arr is None:
                return None
            self._cache[swap_id] = arr  # MRU
            return arr

    def _trim_cache(self):
        with self._cache_lock:
            self._evict_if_needed_locked()

    def _evict_if_needed_locked(self, leaving: int = 0):
        """
        Evict LRU until under budget. Only a state whose file is complete may
        leave RAM: a state that is in neither place cannot be undone, and a
        project saved at that moment lost it. Pinned states stay too.

        A state without a file is queued for writing and stays; the writer
        calls _trim_cache() once the file is there. (SASPRO_UNDO_HOT_UNTIL_WRITTEN_V1)

        leaving: bytes of a state that is about to be deleted.
        """
        limit = self._cache_bytes + leaving
        if self._cache_used <= limit:
            return
        for k in list(self._cache.keys()):  # LRU -> MRU
            if self._is_pinned(k) or k in self._pending_write:
                continue
            v = self._cache.get(k)
            if v is None:       # deleted meanwhile (a document's __del__ on this thread)
                continue
            if k not in self._on_disk and k not in self._tombstone:
                if k not in self._failed:       # those wait for their retry
                    self._enqueue_write(k, v)
                continue
            self._cache.pop(k, None)
            self._cache_used -= self._arr_nbytes(v)
            if self._cache_used <= limit:
                return

    # ---------------- async I/O ----------------

    def _enqueue_write(self, swap_id: str, arr: np.ndarray):
        if not swap_id or arr is None:
            return
        if swap_id in self._tombstone:
            return
        if swap_id in self._pending_write:
            return

        # IMPORTANT: writer must not see a mutable view that changes later.
        safe = np.ascontiguousarray(arr)
        with self._pending_cv:          # the mark and the array together: see _drop_pending
            if swap_id in self._pending_write:
                return
            self._pending_write.add(swap_id)
            self._pending_data[swap_id] = safe
        self._ioq.put(("write", swap_id, None))

    def _drop_pending(self, swap_id: str):
        with self._pending_cv:
            self._pending_write.discard(swap_id)
            self._pending_data.pop(swap_id, None)
            self._pending_cv.notify_all()

    def _pending_bytes_locked(self) -> int:
        # list(): a document the GC collects inside the sum takes its states out of this dict
        return sum(self._arr_nbytes(a) for a in list(self._pending_data.values()))

    @staticmethod
    def _pending_limit() -> int:
        return max(PENDING_WRITE_BYTES, _free_ram() // 3)

    def writes_behind(self) -> bool:
        """True when wait_for_writes() would wait now."""
        with self._pending_cv:
            waiting = self._pending_bytes_locked()
        return waiting > PENDING_WRITE_BYTES and waiting > self._pending_limit()

    def wait_for_writes(self, max_bytes: int | None = None) -> None:
        """
        Block until the arrays waiting to be written hold at most max_bytes
        (None: PENDING_WRITE_BYTES, or a third of the free RAM if that is more).

        For callers that save many states in a row (opening a project): they
        read faster than the disk writes, and every state not yet written stays
        in RAM outside the cache budget. A failed write leaves the queue too,
        so this always ends. Do not call it from a user edit: it waits on disk.
        """
        if max_bytes is None:
            max_bytes = self._pending_limit()
        with self._pending_cv:
            while (self._pending_bytes_locked() > max_bytes
                   and not self._stop.is_set() and self._io_thread.is_alive()):
                self._pending_cv.wait(0.2)

    def _enqueue_delete(self, swap_id: str):
        if not swap_id:
            return
        self._ioq.put(("delete", swap_id, None))

    def _io_loop(self):
        while not self._stop.is_set():
            try:
                wait = max(0.0, self._retry_at - time.monotonic()) if self._failed else None
                kind, swap_id, _queued = self._ioq.get(timeout=wait)
            except queue.Empty:
                self._requeue_one_failed()
                continue
            payload = None
            try:
                if kind == "stop":
                    return

                if kind == "write":
                    written, error = False, None
                    try:
                        with self._pending_cv:
                            payload = self._pending_data.get(swap_id)
                        if payload is None or swap_id in self._tombstone:
                            continue                    # deleted before its turn
                        if not os.path.isdir(self.temp_dir):    # removed under us
                            os.makedirs(self.temp_dir, exist_ok=True)
                            _write_session_owner(self.temp_dir)
                        path = self.get_swap_path(swap_id)
                        try:
                            if _save_npy_interruptible(path, payload, self._stop):
                                self._on_disk.add(swap_id)
                                written = True
                        except Exception:
                            if self._low_ram:
                                self._keep_unwritten(swap_id, payload)
                            raise
                    except Exception as e:
                        error = e
                    finally:
                        n_bytes = self._arr_nbytes(payload)
                        payload = None                  # not held while waiting for the next job
                        self._drop_pending(swap_id)
                    # A failed one keeps its state in RAM and waits for its retry.
                    if written:
                        self._write_worked(swap_id)
                        with self._cache_lock:
                            self._unwritten.discard(swap_id)
                        self._trim_cache()
                    elif error is not None:
                        self._write_failed(swap_id, n_bytes, error)

                elif kind == "delete":
                    # even if a write races, tombstone prevents future loads
                    self._tombstone.add(swap_id)
                    self._pending_write.discard(swap_id)
                    self._on_disk.discard(swap_id)
                    path = self.get_swap_path(swap_id)
                    try:
                        if os.path.exists(path):
                            os.remove(path)
                    except Exception:
                        pass

            except Exception as e:
                # Keep it quiet in production; or print in debug builds.
                print(f"[SwapManager] I/O worker error ({kind} {swap_id}): {e}")
            finally:
                self._ioq.task_done()

    # ---------------- writes the disk refuses ----------------

    def set_trouble_listener(self, fn) -> None:
        """fn(info) when undo images cannot be written, and once more when they
        fill the RAM budget. It is called on the writer thread; info has
        count, bytes, over_limit, folder, free (bytes or None) and error."""
        self._listener = fn

    def retry_writes(self) -> None:
        """Try the refused writes now, and report it again if they still fail."""
        with self._cache_lock:
            self._told = 0
            self._retry_at = 0.0
        self._ioq.put(("retry", None, None))    # wakes the writer

    def _requeue_one_failed(self) -> None:
        # One is enough to learn whether the disk is back; _write_worked()
        # makes the others due.
        with self._cache_lock:
            for sid in list(self._failed):
                arr = self._cache.get(sid)
                if arr is None or sid in self._tombstone:
                    self._failed.pop(sid, None)
                    continue
                self._retry_at = time.monotonic() + _RETRY_AFTER_S[-1]
                self._enqueue_write(sid, arr)
                return

    def _write_worked(self, swap_id: str) -> None:
        with self._cache_lock:
            self._failed.pop(swap_id, None)
            self._fail_streak = 0
            self._retry_at = 0.0
            if self._told and not self._failed:
                self._told = 0
                print("[SwapManager] Undo images are written to disk again.")

    def _write_failed(self, swap_id: str, n_bytes: int, error: Exception) -> None:
        with self._cache_lock:
            if swap_id in self._tombstone or swap_id not in self._cache:
                return                          # deleted meanwhile
            self._failed[swap_id] = n_bytes
            self._retry_at = time.monotonic() + _RETRY_AFTER_S[
                min(self._fail_streak, len(_RETRY_AFTER_S) - 1)]
            self._fail_streak += 1
            count, total = len(self._failed), sum(self._failed.values())
            # A single failure can be a virus scanner; the second in a row is not.
            level = 2 if total > self._cache_bytes else 1 if self._fail_streak >= 2 else 0
            if level <= self._told:
                return
            self._told = level
        try:
            free = shutil.disk_usage(self.temp_dir).free
        except OSError:
            free = None
        print(f"[SwapManager] Undo images cannot be written to {self.temp_dir}: {error}. "
              f"{count} ({total / 2**30:.1f} GB) are kept in memory only.")
        listener = self._listener
        if listener is not None:
            try:
                listener({"count": count, "bytes": total, "over_limit": level == 2,
                          "folder": self.swap_root, "free": free, "error": str(error)})
            except Exception:
                pass                            # the window is gone

    # ---------------- public API ----------------

    def save_state(self, image: np.ndarray, *, latest: bool = True,
                   replacing: str | None = None) -> str | None:
        """
        replacing: a state the caller deletes right after this one is stored
        (undo swaps the two), so nothing else has to leave RAM for it.

        Fast path:
        - store in RAM cache immediately
        - enqueue write in background (non-blocking) unless configured otherwise

        latest=False: an older state being restored (opening a project). With
        low-RAM history it goes to disk only.
        """
        if image is None:
            return None
        swap_id = uuid.uuid4().hex
        self._tombstone.discard(swap_id)

        try:
            arr = np.asarray(image)
            # Make sure the cached version is contiguous & stable
            arr = np.ascontiguousarray(arr)

            # Schedule disk write (non-blocking). Before the cache: a full cache
            # evicts what is not waiting to be written, which was this state itself.
            # latest=False: an older state restored while a project opens; with
            # low-RAM history it goes to disk only.
            disk_only = self._low_ram and not latest
            if self._write_immediately or disk_only:
                self._enqueue_write(swap_id, arr)

            # In RAM at once, unless this older state is disk-only.
            if not disk_only:
                self._cache_put(swap_id, arr, replacing)

            return swap_id
        except Exception as e:
            print(f"[SwapManager] Failed to save state {swap_id}: {e}")
            return None

    def load_state(self, swap_id: str, *, cache: bool = True) -> np.ndarray | None:
        if not swap_id:
            return None
        if swap_id in self._tombstone:
            return None

        # 1) RAM hot
        hot = self._cache_get(swap_id)
        if hot is not None:
            return hot

        # 2) Still waiting to be written: the file is missing or incomplete.
        with self._pending_cv:
            pending = self._pending_data.get(swap_id)
        if pending is not None:
            return pending

        path = self.get_swap_path(swap_id)
        if not os.path.exists(path):
            return None

        try:
            # mmap read is fast; materialize to a writable copy only when caching.
            mm = np.load(path, mmap_mode="r", allow_pickle=False)
            if not cache:
                # Read-only view — caller must not mutate. Avoids a RAM copy
                # plus a 5GB-cache insert (critical for project save).
                return mm
            arr = np.array(mm, copy=True)
            if not self._low_ram:
                self._cache_put(swap_id, arr)
            return arr
        except Exception as e:
            print(f"[SwapManager] Failed to load state {swap_id}: {e}")
            return None

    def delete_state(self, swap_id: str):
        if not swap_id:
            return
        # Remove from RAM immediately
        with self._cache_lock:
            old = self._cache.pop(swap_id, None)
            if old is not None:
                self._cache_used -= self._arr_nbytes(old)
            self._failed.pop(swap_id, None)
            self._unwritten.discard(swap_id)

        # No need to write it any more
        self._drop_pending(swap_id)

        # Remove pin if any (best-effort)
        with self._pins_lock:
            self._pins.pop(swap_id, None)

        # Enqueue disk delete (non-blocking)
        self._enqueue_delete(swap_id)

    def cleanup_all(self):
        # Stop the writer and wait for it. Windows cannot delete a file that is
        # still open, so removing the folder under a running write used to leave
        # the whole image behind. Queued writes are skipped (the loop checks
        # _stop before taking the next one) and a running one stops at its next
        # slice, so this wait is short.
        try:
            self._stop.set()
            self._ioq.put(("stop", None, None))
        except Exception:
            pass
        try:
            t = getattr(self, "_io_thread", None)
            if t is not None and t.is_alive() and t is not threading.current_thread():
                t.join(timeout=10.0)
        except Exception:
            pass

        # clear RAM
        with self._pending_cv:
            self._pending_data.clear()
            self._pending_cv.notify_all()
        try:
            with self._cache_lock:
                self._cache.clear()
                self._cache_used = 0
        except Exception:
            pass

        try:
            self._remove_session_dir()
        except Exception as e:
            print(f"[SwapManager] Cleanup failed: {e}")

    def _remove_session_dir(self):
        """Delete this session's folder, owner file last: a folder that cannot
        be emptied keeps its owner, so the next start removes it straight away
        (an ownerless one waits _UNOWNED_MIN_IDLE_S)."""
        d = self.temp_dir
        if not d or not os.path.isdir(d):
            return
        stuck = False
        for name in os.listdir(d):
            if name == _OWNER_FILE:
                continue
            p = os.path.join(d, name)
            try:
                if os.path.isdir(p) and not os.path.islink(p):
                    shutil.rmtree(p)
                else:
                    os.remove(p)
            except OSError:
                stuck = True
        if stuck:
            print(f"[SwapManager] Could not empty {d}; the next start removes it.")
            return
        _remove_quietly(os.path.join(d, _OWNER_FILE))
        try:
            os.rmdir(d)
        except OSError:
            shutil.rmtree(d, ignore_errors=True)


# Global instance
_swap_mgr = SwapManager(
    cache_bytes=5_000_000_000,
    max_hot_states=5,
    write_immediately=True,
)

def get_swap_manager():
    return _swap_mgr
