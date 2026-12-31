# src/setiastro/saspro/model_workers.py
from __future__ import annotations
from PyQt6.QtCore import QObject, pyqtSignal

import os
import tempfile
import zipfile

from setiastro.saspro.model_manager import (
    extract_drive_file_id,
    download_google_drive_file,
    download_http_file,
    install_models_zip,
    sha256_file,
)

# Where the models come from. FILE links or file IDs, not folder links.
# Order: Google Drive, backup, GitHub mirror.
MODEL_SOURCES = {
    "main": (
        "https://drive.google.com/file/d/1d0wQr8Oau9UH3IalMW5anC0_oddxBjh3/view?usp=drive_link",
        "https://drive.google.com/file/d/1XgqKNd8iBgV3LW8CfzGyS4jigxsxIf86/view?usp=drive_link",
        "https://github.com/setiastro/setiastrosuitepro/releases/download/benchmarkFIT/SASPro_Models_AI4.zip",
    ),
    "walking": (
        "https://drive.google.com/file/d/1yAn5gc6KVmkADvhKn-QKNNuDXSgAz1pY/view?usp=sharing",
        "https://drive.google.com/file/d/1IEB9xosEA0JPGc-L5gDfueJoFYYXN_67/view?usp=sharing",
        "https://github.com/setiastro/setiastrosuitepro/releases/download/benchmarkFIT/SASPro_Models_AI4_Walking.zip",
    ),
    "correct": (
        "https://drive.google.com/file/d/11Qb6C46OlJG7rmKM-zOPCkzN4xbRsvIc/view?usp=sharing",
        "https://drive.google.com/file/d/1XgqKNd8iBgV3LW8CfzGyS4jigxsxIf86/view?usp=sharing",
        "https://github.com/setiastro/setiastrosuitepro/releases/download/benchmarkFIT/SASPro_Models_AI4_Correct.zip",
    ),
    "correct_v2": (
        "https://drive.google.com/file/d/1HJYiYoH3r5EbFMgE6v1mRkz1_LnXuHOR/view?usp=sharing",
        "https://drive.google.com/file/d/1kquTombkmjxLPycbyYhDtap4U4IUt7Pl/view?usp=sharing",
        "https://github.com/setiastro/setiastrosuitepro/releases/download/benchmarkFIT/SASPro_Models_AI4_CorrectV2.zip",
    ),
}


def make_models_download_worker(should_cancel=None) -> "ModelsDownloadWorker":
    """The full model download (Preferences and the setup window)."""
    m, w, c, c2 = (MODEL_SOURCES[k] for k in ("main", "walking", "correct", "correct_v2"))
    return ModelsDownloadWorker(
        *m,
        expected_sha256=None,
        should_cancel=should_cancel,
        walking_zip_url=w[0], walking_zip_backup=w[1], walking_zip_tertiary=w[2],
        correct_zip_url=c[0], correct_zip_backup=c[1], correct_zip_tertiary=c[2],
        correct_v2_zip_url=c2[0], correct_v2_zip_backup=c2[1], correct_v2_zip_tertiary=c2[2],
    )


class ModelsInstallZipWorker(QObject):
    progress = pyqtSignal(str)
    finished = pyqtSignal(bool, str)

    def __init__(self, zip_path: str, should_cancel=None):
        super().__init__()
        self.zip_path = zip_path
        self.should_cancel = should_cancel

    def run(self):
        try:
            from setiastro.saspro.model_manager import install_models_zip_supplement, sha256_file

            if not self.zip_path or not os.path.exists(self.zip_path):
                raise RuntimeError("ZIP file not found.")

            self.progress.emit("Verifying ZIP…")
            zhash = sha256_file(self.zip_path)
            self.progress.emit(f"SHA256: {zhash[:16]}…")

            # Use supplement installer — overlays files without deleting existing models
            install_models_zip_supplement(
                self.zip_path,
                progress_cb=lambda s: self.progress.emit(s),
            )

            self.finished.emit(True, "Models installed successfully from ZIP.")
        except Exception as e:
            self.finished.emit(False, str(e))

class ModelsMoveWorker(QObject):
    """Copy step of moving the models to another folder (Settings, AI
    Models, Change Folder…). Only copies; the switch and the delete of the
    old files happen on the GUI thread once this reports success."""
    progress = pyqtSignal(str)
    finished = pyqtSignal(bool, str)

    def __init__(self, plan: dict):
        super().__init__()
        self.plan = plan

    def run(self):
        from PyQt6.QtCore import QThread
        from setiastro.saspro.model_manager import copy_planned_models
        try:
            copy_planned_models(
                self.plan,
                progress_cb=self.progress.emit,
                should_cancel=lambda: QThread.currentThread().isInterruptionRequested(),
            )
            self.finished.emit(True, "")
        except Exception as e:
            self.finished.emit(False, str(e))


class ModelsDownloadWorker(QObject):
    progress = pyqtSignal(str)
    finished = pyqtSignal(bool, str)

    def __init__(self, primary: str, backup: str, tertiary: str | None = None,
                 expected_sha256: str | None = None, should_cancel=None,
                 walking_zip_url: str | None = None,
                 walking_zip_backup: str | None = None,
                 walking_zip_tertiary: str | None = None,
                 correct_zip_url: str | None = None,
                 correct_zip_backup: str | None = None,
                 correct_zip_tertiary: str | None = None,
                 correct_v2_zip_url: str | None = None,
                 correct_v2_zip_backup: str | None = None,
                 correct_v2_zip_tertiary: str | None = None):
        super().__init__()
        self.primary = primary
        self.backup = backup
        self.tertiary = (tertiary or "").strip() or None
        self.expected_sha256 = (expected_sha256 or "").strip() or None
        self.should_cancel = should_cancel
        self.walking_zip_url      = (walking_zip_url      or "").strip() or None
        self.walking_zip_backup   = (walking_zip_backup   or "").strip() or None
        self.walking_zip_tertiary = (walking_zip_tertiary or "").strip() or None
        self.correct_zip_url      = (correct_zip_url      or "").strip() or None
        self.correct_zip_backup   = (correct_zip_backup   or "").strip() or None
        self.correct_zip_tertiary = (correct_zip_tertiary or "").strip() or None
        self.correct_v2_zip_url      = (correct_v2_zip_url      or "").strip() or None
        self.correct_v2_zip_backup   = (correct_v2_zip_backup   or "").strip() or None
        self.correct_v2_zip_tertiary = (correct_v2_zip_tertiary or "").strip() or None
        super().__init__()


    def run(self):
        try:
            import os, tempfile

            tmp_main    = os.path.join(tempfile.gettempdir(), "saspro_models_latest.zip")
            tmp_walking = os.path.join(tempfile.gettempdir(), "saspro_models_walking.zip")

            # ── Phase 1: main zip (Google Drive primary → backup → GitHub) ──
            sources_main = []

            fid_primary = extract_drive_file_id(self.primary)
            fid_backup  = extract_drive_file_id(self.backup)

            if fid_primary:
                sources_main.append(("google_drive", fid_primary, "primary (Google Drive)"))
            if fid_backup and fid_backup != fid_primary:
                sources_main.append(("google_drive", fid_backup,  "backup (Google Drive)"))
            if self.tertiary:
                sources_main.append(("http", self.tertiary, "tertiary (GitHub/HTTP mirror)"))

            if not sources_main:
                raise RuntimeError("No valid model download sources were provided.")

            used_source = None
            errors: list[str] = []

            for idx, (kind, value, label) in enumerate(sources_main, start=1):
                try:
                    if self.should_cancel and self.should_cancel():
                        raise RuntimeError("Download canceled.")
                    try:
                        if os.path.exists(tmp_main):
                            os.remove(tmp_main)
                    except Exception:
                        pass

                    if kind == "google_drive":
                        self.progress.emit(f"Trying {label}…")
                        download_google_drive_file(
                            value, tmp_main,
                            progress_cb=lambda s: self.progress.emit(s),
                            should_cancel=self.should_cancel,
                        )
                        used_source = ("google_drive", value)
                        break
                    elif kind == "http":
                        self.progress.emit(f"Trying {label}…")
                        download_http_file(
                            value, tmp_main,
                            progress_cb=lambda s: self.progress.emit(s),
                            should_cancel=self.should_cancel,
                        )
                        used_source = ("http", value)
                        break
                except Exception as e:
                    errors.append(f"{label}: {e}")
                    if idx < len(sources_main):
                        self.progress.emit(f"{label} failed. Trying next mirror…")

            if not used_source:
                msg = "All model download sources failed."
                if errors:
                    msg += "\n\n" + "\n".join(f"• {e}" for e in errors)
                raise RuntimeError(msg)

            # Checksum if provided
            actual_sha256 = sha256_file(tmp_main)
            if self.expected_sha256:
                self.progress.emit("Verifying checksum…")
                if actual_sha256.lower() != self.expected_sha256.lower():
                    raise RuntimeError(
                        f"SHA256 mismatch.\nExpected: {self.expected_sha256}\nGot: {actual_sha256}"
                    )

            # Install main zip
            src_kind, src_val = used_source
            manifest = {
                "source": src_kind,
                "source_ref": src_val,
                "sha256": self.expected_sha256 or actual_sha256,
            }
            install_models_zip(
                tmp_main,
                progress_cb=lambda s: self.progress.emit(s),
                manifest=manifest,
            )

            # ── Phase 2: walking noise supplement ──
            walking_sources = []

            fid_w1 = extract_drive_file_id(self.walking_zip_url or "")
            fid_w2 = extract_drive_file_id(self.walking_zip_backup or "")

            if fid_w1:
                walking_sources.append(("google_drive", fid_w1, "walking primary (Google Drive)"))
            if fid_w2 and fid_w2 != fid_w1:
                walking_sources.append(("google_drive", fid_w2, "walking backup (Google Drive)"))
            if self.walking_zip_tertiary:
                walking_sources.append(("http", self.walking_zip_tertiary, "walking tertiary (GitHub)"))

            if walking_sources:
                self.progress.emit("Downloading Walking Noise models (supplement)…")
                walking_ok = False
                for idx, (kind, value, label) in enumerate(walking_sources, start=1):
                    try:
                        if self.should_cancel and self.should_cancel():
                            raise RuntimeError("Download canceled.")
                        try:
                            if os.path.exists(tmp_walking):
                                os.remove(tmp_walking)
                        except Exception:
                            pass

                        if kind == "google_drive":
                            self.progress.emit(f"Trying {label}…")
                            download_google_drive_file(
                                value, tmp_walking,
                                progress_cb=lambda s: self.progress.emit(s),
                                should_cancel=self.should_cancel,
                            )
                        elif kind == "http":
                            self.progress.emit(f"Trying {label}…")
                            download_http_file(
                                value, tmp_walking,
                                progress_cb=lambda s: self.progress.emit(s),
                                should_cancel=self.should_cancel,
                            )

                        from setiastro.saspro.model_manager import install_models_zip_supplement
                        install_models_zip_supplement(
                            tmp_walking,
                            progress_cb=lambda s: self.progress.emit(s),
                        )
                        self.progress.emit("Walking Noise models installed.")
                        walking_ok = True
                        break

                    except Exception as e:
                        if idx < len(walking_sources):
                            self.progress.emit(f"{label} failed, trying next… ({e})")
                        else:
                            self.progress.emit(
                                f"Warning: Walking Noise supplement failed ({e}). "
                                "You can install it later from Settings → AI Models."
                            )

            # ── Phase 3: aberration correction supplement (optional, may not be released yet) ──
            correct_sources = []

            fid_c1 = extract_drive_file_id(self.correct_zip_url or "")
            fid_c2 = extract_drive_file_id(self.correct_zip_backup or "")

            if fid_c1:
                correct_sources.append(("google_drive", fid_c1, "correct primary (Google Drive)"))
            if fid_c2 and fid_c2 != fid_c1:
                correct_sources.append(("google_drive", fid_c2, "correct backup (Google Drive)"))
            if self.correct_zip_tertiary:
                correct_sources.append(("http", self.correct_zip_tertiary, "correct tertiary (GitHub)"))

            if correct_sources:
                tmp_correct = os.path.join(tempfile.gettempdir(), "saspro_models_correct.zip")
                self.progress.emit("Downloading Aberration Correction model (supplement)…")
                for idx, (kind, value, label) in enumerate(correct_sources, start=1):
                    try:
                        if self.should_cancel and self.should_cancel():
                            raise RuntimeError("Download canceled.")
                        try:
                            if os.path.exists(tmp_correct):
                                os.remove(tmp_correct)
                        except Exception:
                            pass

                        if kind == "google_drive":
                            self.progress.emit(f"Trying {label}…")
                            download_google_drive_file(
                                value, tmp_correct,
                                progress_cb=lambda s: self.progress.emit(s),
                                should_cancel=self.should_cancel,
                            )
                        elif kind == "http":
                            self.progress.emit(f"Trying {label}…")
                            download_http_file(
                                value, tmp_correct,
                                progress_cb=lambda s: self.progress.emit(s),
                                should_cancel=self.should_cancel,
                            )

                        from setiastro.saspro.model_manager import install_models_zip_supplement
                        install_models_zip_supplement(
                            tmp_correct,
                            progress_cb=lambda s: self.progress.emit(s),
                        )
                        self.progress.emit("Aberration Correction model installed.")
                        break

                    except Exception as e:
                        if idx < len(correct_sources):
                            self.progress.emit(f"{label} failed, trying next… ({e})")
                        else:
                            self.progress.emit(
                                f"Note: Aberration Correction model not yet available ({e}). "
                                "Check Settings → AI Models when it is released."
                            )
            # correct_sources empty = URLs all None = model not released yet, skip silently
            # ── Phase 4: aberration correction V2 supplement ──
            correct_v2_sources = []

            fid_cv2_1 = extract_drive_file_id(self.correct_v2_zip_url or "")
            fid_cv2_2 = extract_drive_file_id(self.correct_v2_zip_backup or "")

            if fid_cv2_1:
                correct_v2_sources.append(("google_drive", fid_cv2_1, "correct V2 primary (Google Drive)"))
            if fid_cv2_2 and fid_cv2_2 != fid_cv2_1:
                correct_v2_sources.append(("google_drive", fid_cv2_2, "correct V2 backup (Google Drive)"))
            if self.correct_v2_zip_tertiary:
                correct_v2_sources.append(("http", self.correct_v2_zip_tertiary, "correct V2 tertiary (GitHub)"))

            if correct_v2_sources:
                tmp_correct_v2 = os.path.join(tempfile.gettempdir(), "saspro_models_correct_v2.zip")
                self.progress.emit("Downloading Aberration Correction V2 model (supplement)…")
                for idx, (kind, value, label) in enumerate(correct_v2_sources, start=1):
                    try:
                        if self.should_cancel and self.should_cancel():
                            raise RuntimeError("Download canceled.")
                        try:
                            if os.path.exists(tmp_correct_v2):
                                os.remove(tmp_correct_v2)
                        except Exception:
                            pass

                        if kind == "google_drive":
                            self.progress.emit(f"Trying {label}…")
                            download_google_drive_file(
                                value, tmp_correct_v2,
                                progress_cb=lambda s: self.progress.emit(s),
                                should_cancel=self.should_cancel,
                            )
                        elif kind == "http":
                            self.progress.emit(f"Trying {label}…")
                            download_http_file(
                                value, tmp_correct_v2,
                                progress_cb=lambda s: self.progress.emit(s),
                                should_cancel=self.should_cancel,
                            )

                        from setiastro.saspro.model_manager import install_models_zip_supplement
                        install_models_zip_supplement(
                            tmp_correct_v2,
                            progress_cb=lambda s: self.progress.emit(s),
                        )
                        self.progress.emit("Aberration Correction V2 model installed.")
                        break

                    except Exception as e:
                        if idx < len(correct_v2_sources):
                            self.progress.emit(f"{label} failed, trying next… ({e})")
                        else:
                            self.progress.emit(
                                f"Note: Aberration Correction V2 model not yet available ({e}). "
                                "Check Settings → AI Models when it is released."
                            )
            # The galaxy list Dark Star protects galaxies with (small; Dark Star fetches it itself if this fails)
            from setiastro.saspro import galaxy_catalogue
            galaxy_catalogue.ensure(self.progress.emit, self.should_cancel)

            # Done
            if src_kind == "google_drive":
                self.finished.emit(True, "Models updated successfully (Google Drive).")
            else:
                self.finished.emit(True, "Models updated successfully (GitHub mirror).")

        except Exception as e:
            self.finished.emit(False, str(e))