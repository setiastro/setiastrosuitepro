# saspro/accel_workers.py
from __future__ import annotations
import logging
from PyQt6.QtCore import QObject, pyqtSignal, QThread
from setiastro.saspro.accel_installer import ensure_torch_installed

_LOG = logging.getLogger("saspro.accel")

class AccelInstallWorker(QObject):
    progress = pyqtSignal(str)
    finished = pyqtSignal(bool, str)

    def __init__(self, prefer_gpu: bool = True, preferred_backend: str = "auto"):
        super().__init__()
        self.prefer_gpu = bool(prefer_gpu)
        self.preferred_backend = (preferred_backend or "auto").lower()

    def _log(self, msg):
        # Into saspro.log as well as the UI: the progress label keeps only the
        # latest line, so the [RT] diagnostics were otherwise lost.
        _LOG.info("%s", msg)
        self.progress.emit(msg)

    def run(self):
        try:
            ok, msg = ensure_torch_installed(
                prefer_gpu=self.prefer_gpu,
                preferred_backend=self.preferred_backend,
                log_cb=self._log
            )
        except Exception as e:
            # Not necessarily a failure: a fresh install ends in "installed
            # successfully ... restart" through this route too.
            _LOG.info("Hardware Acceleration install result: %s", e)
            self.finished.emit(False, str(e) or "Installation failed.")
            return

        if QThread.currentThread().isInterruptionRequested():
            self.finished.emit(False, "Canceled.")
            return

        if ok:
            self.finished.emit(True, "PyTorch installed and ready.")
        else:
            _LOG.info("Hardware Acceleration install result: %s", msg)
            self.finished.emit(False, msg or "Installation failed.")


class RuntimeMoveWorker(QObject):
    """Copy step of moving the GPU runtime (Settings, Hardware Acceleration,
    Change Folder…): copies and checks; the old runtime stays in use until
    SASpro restarts, and is deleted on the start after that."""
    progress = pyqtSignal(str)
    finished = pyqtSignal(bool, str)

    def __init__(self, old_base: str, new_base: str):
        super().__init__()
        self.old_base = old_base
        self.new_base = new_base

    def _log(self, msg):
        _LOG.info("%s", msg)
        self.progress.emit(msg)

    def run(self):
        from setiastro.saspro.data_locations import copy_runtime
        try:
            nbytes = copy_runtime(
                self.old_base, self.new_base, progress_cb=self._log,
                should_cancel=lambda: QThread.currentThread().isInterruptionRequested(),
            )
        except Exception as e:
            _LOG.info("Runtime move from %s to %s failed: %s", self.old_base, self.new_base, e)
            self.finished.emit(False, str(e) or "The copy failed.")
            return
        _LOG.info("Runtime copied from %s to %s (%d bytes)", self.old_base, self.new_base, nbytes)
        self.finished.emit(True, "")
