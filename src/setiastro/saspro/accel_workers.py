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
