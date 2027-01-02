#saspro/gui/mixins/update_mixin.py
"""
Update check mixin for AstroSuiteProMainWindow.

This mixin contains all functionality for checking for application updates,
downloading updates, and handling the update installation process.
"""
from __future__ import annotations
import json
import sys
import webbrowser
from typing import TYPE_CHECKING
import re
from PyQt6.QtCore import QUrl
from PyQt6.QtNetwork import QNetworkRequest, QNetworkReply
from PyQt6.QtWidgets import QMessageBox, QApplication

from PyQt6.QtNetwork import QSslSocket

if TYPE_CHECKING:
    pass


class UpdateMixin:
    """
    Mixin for application update functionality.
    
    Provides methods for checking for updates, downloading updates,
    and managing the update installation process.
    """

    # Default URL for update checks
    _updates_url = "https://raw.githubusercontent.com/user/repo/main/updates.json"

    @property
    def _current_version_str(self) -> str:
        """
        Return the current app version as a string.

        Prefer an attribute set on the main window (self._version),
        fall back to any module-level VERSION if present, then "0.0.0".
        """
        v = getattr(self, "_version", None)
        if not v:
            v = globals().get("VERSION", None)
        return str(v or "0.0.0")

    def _ensure_network_manager(self):
        from PyQt6.QtNetwork import QNetworkAccessManager
        if getattr(self, "_nam", None) is None:
            self._nam = QNetworkAccessManager(self)
            self._nam.finished.connect(self._on_update_reply)

    def _kick_update_check(self, *, interactive: bool):
        """
        Start an update check request.
        """
        self._ensure_network_manager()
        url_str = self.settings.value("updates/url", self._updates_url, type=str) or self._updates_url

        if url_str.lower().startswith("https://"):
            try:
                if not QSslSocket.supportsSsl():
                    if self.statusBar():
                        self.statusBar().showMessage(self.tr("Update check unavailable (TLS missing)."), 8000)
                    if interactive:
                        QMessageBox.information(
                            self, self.tr("Update Check"),
                            self.tr("Update check is unavailable because TLS is not available on this system.")
                        )
                    else:
                        print("[updates] TLS unavailable in Qt; skipping update check.")
                    return
            except Exception as e:
                print(f"[updates] TLS probe failed ({e}); skipping update check.")
                return

        req = QNetworkRequest(QUrl(url_str))
        req.setRawHeader(b"User-Agent", f"SASPro/{self._current_version_str}".encode("utf-8"))

        reply = self._nam.get(req)
        reply.setProperty("interactive", interactive)

    def check_for_updates_now(self):
        """Check for updates interactively (show result to user)."""
        if self.statusBar():
            self.statusBar().showMessage(self.tr("Checking for updates..."))
        self._start_data_update_check()
        self._kick_update_check(interactive=True)

    # ---- models and data (gui/data_updates.py) --------------------------------
    # An interactive check also looks at the AI models and data libraries,
    # side by side with the version request. The version reply waits for it
    # (_on_update_reply defers), so the result shows as one answer: the Up to
    # Date box says they are current too, or a list offers each download.
    def _start_data_update_check(self):
        if getattr(self, "_data_check_relay", None) is not None:
            return                                  # one already running
        self._data_check_result = None
        try:
            from setiastro.saspro.gui import data_updates
            self._data_check_relay = data_updates.start_check(self._on_data_check_done)
        except Exception as e:
            print(f"[updates] models and data check not started: {type(e).__name__}: {e}")
            self._data_check_relay = None

    def _on_data_check_done(self, result):
        self._data_check_relay = None
        self._data_check_result = result
        reply = getattr(self, "_deferred_update_reply", None)
        self._deferred_update_reply = None
        if reply is not None:
            self._on_update_reply(reply)

    def _show_data_updates(self, header: str = "") -> bool:
        """The list of AI models and data with something to download, if any;
        then start the one whose button was clicked. False when there is
        nothing to list (or no check result)."""
        result = getattr(self, "_data_check_result", None)
        if not result or not result.get("items"):
            note = ""
            try:
                from setiastro.saspro.gui.data_updates import unchecked_text
                note = unchecked_text(result) if not header else ""
            except Exception:
                pass
            if note and self.statusBar():
                self.statusBar().showMessage(note, 8000)
            return False
        from setiastro.saspro.gui.data_updates import DataUpdatesDialog
        from PyQt6.QtWidgets import QApplication as _QApp
        parent = _QApp.activeModalWidget() or self
        dlg = DataUpdatesDialog(result, header=header, parent=parent)
        dlg.exec()
        choice = dlg.choice
        dlg.deleteLater()
        if choice is not None:
            try:
                self._run_data_update(choice)
            except Exception as e:
                print(f"[updates] {choice.get('key')} download failed to start: {type(e).__name__}: {e}")
        return True

    def _preferences_for_update(self):
        """Preferences, for a download that runs in it: the one already open
        (the menu's copy is modal, so a second one would sit blocked behind
        it), else the AI Models one Help opens."""
        dlg = getattr(self, "_settings_dlg_cache", None)
        if dlg is not None and dlg.isVisible():
            return dlg
        self._open_preferences_models()
        return self._settings_dlg

    def _run_data_update(self, it: dict):
        key = it.get("key")
        if key == "ai4":
            dlg = self._preferences_for_update()
            dlg.start_models_update()
        elif key == "correct":
            if it.get("version") == 2:
                self._download_correct_v2_model_only()
            else:
                self._download_correct_model_only()
        elif key == "ai5":
            from PyQt6.QtCore import QTimer, Qt as _Qt
            from setiastro.saspro.ai5_license_dialog import AI5LicenceDialog
            dlg = AI5LicenceDialog(self)
            dlg.setAttribute(_Qt.WidgetAttribute.WA_DeleteOnClose, False)
            if dlg.ready():                         # an older release: get the new one
                QTimer.singleShot(0, dlg._start_download)
            dlg.exec()                              # (models missing: it starts by itself)
            dlg.deleteLater()
        elif key == "minorbody":
            dlg = self._preferences_for_update()
            dlg._download_minorbody_clicked(force=False)
        elif key == "gaia":
            from PyQt6.QtCore import QTimer
            from setiastro.saspro.gui.data_updates import gaia_point_text
            self._open_gaia_database()
            win = getattr(self, "_gaia_db_window", None)
            keys = it.get("group_keys") or [None]
            if win is not None and hasattr(win, "_point_at_install"):
                QTimer.singleShot(0, lambda: win._point_at_install(
                    it.get("kind"), keys[0], gaia_point_text(it)))
        elif key == "scripts":
            self._show_script_updates(it["updates"])

    def check_for_updates_startup(self):
        """Check for updates silently at startup."""
        self._kick_update_check(interactive=False)
        self._start_ai5_startup_check()
        self._start_script_startup_check()

    # ---- scripts from script repositories (ops/script_repos.py) ----------------
    # Asked at every start until the script is updated or that version is skipped
    # (Frank, 2027-01-01). Never two prompts at a time, and nothing downloads
    # without a click.
    def _start_script_startup_check(self):
        if getattr(self, "_script_check_relay", None) is not None:
            return                                  # one already running
        try:
            from setiastro.saspro.gui import data_updates
            self._script_check_relay = data_updates.start_script_check(self._on_script_startup_check)
        except Exception as e:
            print(f"[updates] script check not started: {type(e).__name__}: {e}")
            self._script_check_relay = None

    def _on_script_startup_check(self, updates):
        self._script_check_relay = None
        if not updates:
            return
        from setiastro.saspro.ops.script_repos_dialog import skipped_versions
        skipped = skipped_versions(self.settings)
        updates = [p for p in updates if skipped.get(p.id) != p.version]
        if updates:
            self._offer_script_updates(updates)

    def _offer_script_updates(self, updates, tries: int = 0):
        from PyQt6.QtCore import QTimer
        if QApplication.activeModalWidget() is not None:
            if tries < 60:                          # as _show_ai5_startup_notice does
                QTimer.singleShot(3000, lambda: self._offer_script_updates(updates, tries + 1))
            return
        try:
            self._show_script_updates(updates)
        except Exception as e:
            print(f"[updates] script updates could not be shown: {type(e).__name__}: {e}")

    def _show_script_updates(self, updates):
        from setiastro.saspro.ops.script_repos_dialog import ScriptUpdatesDialog
        dlg = ScriptUpdatesDialog(self.scriptman, updates, self)
        dlg.exec()
        dlg.deleteLater()

    # ---- Cosmic Clarity 5 models, at startup ----------------------------------
    # The startup check never looked at the AI5 models: a buyer learned of a new
    # release only from Help > Check for Updates or the licence window, and went
    # on running the old models (the Planetary mode even stays hidden until its
    # model is here). So on a computer that holds a licence the download list is
    # read at startup, and when it names files this computer lacks, the list
    # window of the interactive check opens with that one row. Once per release
    # (updates/ai5_notified_release): "not now" is not asked again until the
    # next release, and Help > Check for Updates still lists it. Nothing
    # downloads without a click.
    def _start_ai5_startup_check(self):
        if getattr(self, "_ai5_startup_relay", None) is not None:
            return                                  # one already running
        try:
            from setiastro.saspro.gui import data_updates
            self._ai5_startup_relay = data_updates.start_ai5_check(self._on_ai5_startup_check)
        except Exception as e:
            print(f"[updates] AI5 models check not started: {type(e).__name__}: {e}")
            self._ai5_startup_relay = None

    def _on_ai5_startup_check(self, it):
        self._ai5_startup_relay = None
        try:
            if not it or it.get("unchecked"):
                return
            mark = "%s|%s" % (it.get("release") or "", it.get("local") or "")
            if self.settings.value("updates/ai5_notified_release", "", type=str) == mark:
                return
            self._show_ai5_startup_notice(it, mark)
        except Exception as e:
            print(f"[updates] AI5 models notice failed: {type(e).__name__}: {e}")

    def _show_ai5_startup_notice(self, it: dict, mark: str, tries: int = 0):
        from PyQt6.QtCore import QTimer
        if QApplication.activeModalWidget() is not None:
            # another startup window is open (a new SASpro version, the tip of
            # the day): wait for it to close, so that two prompts never stack.
            # Still open after three minutes: say nothing now, the next start asks.
            if tries < 60:
                QTimer.singleShot(3000, lambda: self._show_ai5_startup_notice(it, mark, tries + 1))
            return
        from setiastro.saspro.gui.data_updates import DataUpdatesDialog
        self.settings.setValue("updates/ai5_notified_release", mark)
        dlg = DataUpdatesDialog({"items": [it], "unchecked": []}, parent=self)
        dlg.exec()
        choice = dlg.choice
        dlg.deleteLater()
        if choice is not None:
            try:
                self._run_data_update(choice)
            except Exception as e:
                print(f"[updates] ai5 download failed to start: {type(e).__name__}: {e}")

    def _parse_version_tuple(self, v: str):
        """
        Parse a version string into a tuple for comparison.
        
        Args:
            v: Version string like "1.2.3"
            
        Returns:
            Tuple of integers, or None if parsing fails
        """
        try:
            parts = str(v).strip().split(".")
            return tuple(int(p) for p in parts)
        except Exception:
            return None

    def _on_update_reply(self, reply: QNetworkReply):
        """Handle network reply from update check or download."""
        interactive = bool(reply.property("interactive"))

        # Was this the second request (the actual installer download)?
        if bool(reply.property("is_update_download")):
            self._on_windows_update_download_finished(reply)
            return

        if interactive and getattr(self, "_data_check_relay", None) is not None:
            # The models and data check is still out: answer once it is in.
            if getattr(self, "_deferred_update_reply", None) is not None:
                reply.deleteLater()                 # a second click meanwhile: one answer
                return
            self._deferred_update_reply = reply
            if self.statusBar():
                self.statusBar().showMessage(self.tr("Checking AI models and data libraries..."))
            return

        # The models and data list follows whatever the version check shows,
        # unless that was the up-to-date box (which carries it) or the user
        # chose to install the new SASpro.
        listed = not interactive

        try:
            if reply.error() != QNetworkReply.NetworkError.NoError:
                err = reply.errorString()
                if self.statusBar():
                    self.statusBar().showMessage(self.tr("Update check failed."), 5000)
                if interactive:
                    QMessageBox.warning(
                        self, self.tr("Update Check Failed"),
                        self.tr("Unable to check for updates.\n\n{0}").format(err)
                    )
                else:
                    print(f"[updates] check failed: {err}")
                return

            raw = bytes(reply.readAll())
            try:
                data = json.loads(raw.decode("utf-8"))
            except Exception as je:
                if self.statusBar():
                    self.statusBar().showMessage(self.tr("Update check failed (bad JSON)."), 5000)
                if interactive:
                    QMessageBox.warning(
                        self, self.tr("Update Check Failed"),
                        self.tr("Update JSON is invalid.\n\n{0}").format(str(je))
                    )
                else:
                    print(f"[updates] bad JSON: {je!r}")
                return

            latest_str = str(data.get("version", "")).strip()
            notes = str(data.get("notes", "") or "")
            downloads = data.get("downloads", {}) or {}

            if not latest_str:
                if self.statusBar():
                    self.statusBar().showMessage(self.tr("Update check failed (no version)."), 5000)
                if interactive:
                    QMessageBox.warning(
                        self, self.tr("Update Check Failed"),
                        self.tr("Update JSON missing the 'version' field.")
                    )
                else:
                    print("[updates] JSON missing 'version'")
                return

            # ---- PEP 440 version compare ----
            try:
                from packaging.version import Version
                cur_v = Version(str(self._current_version_str).strip())
                latest_v = Version(latest_str)
            except Exception as e:
                if self.statusBar():
                    self.statusBar().showMessage(self.tr("Update check failed (version parse)."), 5000)
                if interactive:
                    QMessageBox.warning(
                        self, self.tr("Update Check Failed"),
                        self.tr("Could not compare versions.\n\nCurrent: {0}\nLatest: {1}\n\n{2}")
                            .format(self._current_version_str, latest_str, str(e))
                    )
                else:
                    print(f"[updates] version parse failed: cur={self._current_version_str!r} latest={latest_str!r} err={e!r}")
                return

            available = latest_v > cur_v

            if available:
                if self.statusBar():
                    self.statusBar().showMessage(self.tr("Update available: {0}").format(latest_str), 5000)

                msg_box = QMessageBox(self)
                msg_box.setIcon(QMessageBox.Icon.Information)
                msg_box.setWindowTitle(self.tr("Update Available"))
                installed_norm = str(cur_v)
                reported_norm  = str(latest_v)

                msg_box.setText(
                    self.tr(
                        "An update is available!\n\n"
                        "Installed version: {0}\n"
                        "Available version: {1}"
                    ).format(installed_norm, reported_norm)
                )
                if notes:
                    msg_box.setInformativeText(self.tr("Release Notes:\n{0}").format(notes))
                msg_box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
                msg_box.setDefaultButton(QMessageBox.StandardButton.Yes)

                if downloads:
                    details = "\n".join([f"{k}: {v}" for k, v in downloads.items()])
                    msg_box.setDetailedText(details)

                if msg_box.exec() == QMessageBox.StandardButton.Yes:
                    listed = True                   # installing SASpro: models can wait
                    plat = sys.platform
                    
                    if plat.startswith("darwin"):
                        import platform
                        machine = platform.machine().lower()
                        if machine in ("arm64", "aarch64"):
                            key = "macOS_AppleSilicon"
                        else:
                            # Rosetta 2 reports x86_64 even on Apple Silicon —
                            # check sysctl as a fallback before assuming Intel
                            try:
                                import subprocess
                                result = subprocess.run(
                                    ["sysctl", "-n", "hw.optional.arm64"],
                                    capture_output=True, text=True, timeout=2
                                )
                                if result.stdout.strip() == "1":
                                    key = "macOS_AppleSilicon"
                                else:
                                    key = "macOS_Intel"
                            except Exception:
                                key = "macOS_Intel"
                    elif plat.startswith("win"):
                        key = "Windows"
                    elif plat.startswith("linux"):
                        key = "Linux"
                    else:
                        key = ""

                    link = downloads.get(key, "")
                    if not link:
                        QMessageBox.warning(self, self.tr("Download"),
                                            self.tr("No download link available for this platform."))
                        return

                    if plat.startswith("win"):
                        self._start_windows_update_download(link)
                    elif plat.startswith("linux"):
                        self._start_linux_update(latest_str)
                    else:
                        webbrowser.open(link)
            else:
                if self.statusBar():
                    self.statusBar().showMessage(self.tr("You're up to date."), 3000)

                if interactive:
                    # Use the same parsed versions you already computed
                    installed_str = str(self._current_version_str).strip()
                    reported_str  = str(latest_str).strip()

                    # If you have cur_v/latest_v (packaging.Version), use their string forms too
                    try:
                        installed_norm = str(cur_v)   # normalized PEP440 (e.g. 1.6.6.post3)
                        reported_norm  = str(latest_v)
                    except Exception:
                        installed_norm = installed_str
                        reported_norm  = reported_str

                    up_text = self.tr(
                        "You're already running the latest version.\n\n"
                        "Installed version: {0}\n"
                        "Update source reports: {1}"
                    ).format(installed_norm, reported_norm)
                    listed = True
                    # Something to download: one window says both. Else the
                    # usual box, adding that the models and data are current.
                    if not self._show_data_updates(header=up_text):
                        box = QMessageBox(QMessageBox.Icon.Information, self.tr("Up to Date"),
                                          up_text, QMessageBox.StandardButton.Ok, self)
                        try:
                            from setiastro.saspro.gui.data_updates import all_clear_text
                            extra = all_clear_text(getattr(self, "_data_check_result", None))
                        except Exception:
                            extra = ""
                        if extra:
                            box.setInformativeText(extra)
                        box.exec()
            # An interactive check lists these with everything else
            # (_show_data_updates); the startup check keeps its own prompts.
            if not interactive or getattr(self, "_data_check_result", None) is None:
                try:
                    self._maybe_warn_missing_ai4_models(interactive=interactive)
                except Exception as e:
                    print(f"[models] ai4 check failed: {type(e).__name__}: {e}")
                try:
                    self._maybe_notify_correct_model_available()
                except Exception as e:
                    print(f"[models] correct model check failed: {type(e).__name__}: {e}")  
                try:
                    self._maybe_notify_correct_v2_model_available()
                except Exception as e:
                    print(f"[models] correct v2 model check failed: {type(e).__name__}: {e}")                             
        finally:
            reply.deleteLater()
            if not listed:
                try:
                    self._show_data_updates()
                except Exception as e:
                    print(f"[updates] models and data list failed: {type(e).__name__}: {e}")

    def _maybe_notify_correct_v2_model_available(self):
        """
        Notify the user once if the Aberration Correction V2 model is now available
        on GitHub but not yet installed on disk.
        """
        from setiastro.saspro.model_manager import correct_v2_model_installed, check_correct_v2_model_available

        if correct_v2_model_installed():
            return

        if getattr(self, "_correct_v2_model_notified", False):
            return

        available = check_correct_v2_model_available()
        if not available:
            return

        self._correct_v2_model_notified = True

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle(self.tr("New Cosmic Clarity Model Available"))
        box.setText(self.tr(
            "Cosmic Clarity Aberration Correction V2 model is now available!\n\n"
            "V2 features updated weights with improved correction quality.\n\n"
            "Click 'Download Now' to install it alongside your existing models."
        ))
        dl_btn = box.addButton(self.tr("Download Now…"), QMessageBox.ButtonRole.AcceptRole)
        box.addButton(self.tr("Not Now"), QMessageBox.ButtonRole.RejectRole)
        box.exec()

        if box.clickedButton() == dl_btn:
            try:
                self._download_correct_v2_model_only()
            except Exception:
                pass

    def _download_correct_v2_model_only(self):
        """Download only the Aberration Correction V2 model supplement."""
        from PyQt6.QtWidgets import QProgressDialog
        from PyQt6.QtCore import Qt, QThread, QObject, pyqtSignal

        self._open_preferences_models()

        CORRECT_V2_PRIMARY  = "https://drive.google.com/file/d/1HJYiYoH3r5EbFMgE6v1mRkz1_LnXuHOR/view?usp=sharing"
        CORRECT_V2_BACKUP   = "https://drive.google.com/file/d/1kquTombkmjxLPycbyYhDtap4U4IUt7Pl/view?usp=sharing"
        CORRECT_V2_TERTIARY = "https://github.com/setiastro/setiastrosuitepro/releases/download/benchmarkFIT/SASPro_Models_AI4_CorrectV2.zip"

        pd = QProgressDialog(self.tr("Downloading Aberration Correction V2 model…"), self.tr("Cancel"), 0, 0, self)
        pd.setWindowTitle(self.tr("Cosmic Clarity — Aberration Correction V2 Model"))
        pd.setWindowModality(Qt.WindowModality.ApplicationModal)
        pd.setAutoClose(True)
        pd.setMinimumDuration(0)
        pd.show()

        class _CorrectV2Worker(QObject):
            progress = pyqtSignal(str)
            finished = pyqtSignal(bool, str)

            def __init__(self, primary, backup, tertiary):
                super().__init__()
                self._primary  = primary
                self._backup   = backup
                self._tertiary = tertiary
                self._cancel   = False

            def cancel(self): self._cancel = True

            def run(self):
                import os, tempfile
                from setiastro.saspro.model_manager import (
                    extract_drive_file_id, download_google_drive_file,
                    download_http_file, install_models_zip_supplement,
                )
                tmp = os.path.join(tempfile.gettempdir(), "saspro_models_correct_v2.zip")
                sources = []
                fid1 = extract_drive_file_id(self._primary or "")
                fid2 = extract_drive_file_id(self._backup or "")
                if fid1:
                    sources.append(("google_drive", fid1, self.tr("primary (Google Drive)")))
                if fid2 and fid2 != fid1:
                    sources.append(("google_drive", fid2, self.tr("backup (Google Drive)")))
                if self._tertiary:
                    sources.append(("http", self._tertiary, self.tr("GitHub mirror")))

                for idx, (kind, value, label) in enumerate(sources, start=1):
                    try:
                        if self._cancel:
                            self.finished.emit(False, self.tr("Canceled."))
                            return
                        try:
                            if os.path.exists(tmp): os.remove(tmp)
                        except Exception:
                            pass
                        self.progress.emit(self.tr("Trying {0}…").format(label))
                        if kind == "google_drive":
                            download_google_drive_file(
                                value, tmp,
                                progress_cb=lambda s: self.progress.emit(s),
                                should_cancel=lambda: self._cancel,
                            )
                        else:
                            download_http_file(
                                value, tmp,
                                progress_cb=lambda s: self.progress.emit(s),
                                should_cancel=lambda: self._cancel,
                            )
                        install_models_zip_supplement(
                            tmp, progress_cb=lambda s: self.progress.emit(s)
                        )
                        self.finished.emit(True, self.tr("Aberration Correction V2 model installed."))
                        return
                    except Exception as e:
                        if idx < len(sources):
                            self.progress.emit(self.tr("{0} failed, trying next… ({1})").format(label, e))
                        else:
                            self.finished.emit(False, str(e))

        self._correct_v2_thread = QThread(self)
        self._correct_v2_worker = _CorrectV2Worker(CORRECT_V2_PRIMARY, CORRECT_V2_BACKUP, CORRECT_V2_TERTIARY)
        self._correct_v2_worker.moveToThread(self._correct_v2_thread)
        self._correct_v2_thread.started.connect(self._correct_v2_worker.run, Qt.ConnectionType.QueuedConnection)
        self._correct_v2_worker.progress.connect(pd.setLabelText, Qt.ConnectionType.QueuedConnection)
        pd.canceled.connect(self._correct_v2_worker.cancel, Qt.ConnectionType.QueuedConnection)

        def _done(ok, msg):
            pd.reset(); pd.deleteLater()
            self._correct_v2_thread.quit(); self._correct_v2_thread.wait()
            if ok:
                QMessageBox.information(self, "Cosmic Clarity", f"✅ {msg}")
                try: self._settings_dlg._refresh_models_status()
                except Exception: pass
            else:
                QMessageBox.warning(self, "Cosmic Clarity", f"❌ {msg}")

        self._correct_v2_worker.finished.connect(_done, Qt.ConnectionType.QueuedConnection)
        self._correct_v2_thread.finished.connect(self._correct_v2_worker.deleteLater, Qt.ConnectionType.QueuedConnection)
        self._correct_v2_thread.finished.connect(self._correct_v2_thread.deleteLater, Qt.ConnectionType.QueuedConnection)
        self._correct_v2_thread.start()

    def _start_linux_update(self, latest_str: str):
        import os
        import subprocess
        from pathlib import Path
        from PyQt6.QtWidgets import QMessageBox

        update_script = Path.home() / ".local" / "share" / "SASpro" / "update-saspro.sh"

        if not update_script.exists():
            ok = QMessageBox.question(
                self,
                self.tr("Update Available"),
                self.tr(
                    "Version {0} is available.\n\n"
                    "To update, please download the new installer from the releases page.\n\n"
                    "Open the download page now?"
                ).format(latest_str),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            if ok == QMessageBox.StandardButton.Yes:
                webbrowser.open("https://github.com/setiastro/setiastrosuitepro/releases/latest")
            return

        ok = QMessageBox.question(
            self,
            self.tr("Update Available"),
            self.tr(
                "Version {0} is available.\n\n"
                "SASpro will close and the updater will run in a terminal.\n\n"
                "Proceed?"
            ).format(latest_str),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if ok != QMessageBox.StandardButton.Yes:
            return

        # Launch updater in a terminal and exit
        try:
            for terminal in ["gnome-terminal", "konsole", "xterm", "xfce4-terminal", "mate-terminal"]:
                if subprocess.run(["which", terminal], capture_output=True).returncode == 0:
                    subprocess.Popen([terminal, "--", "bash", str(update_script)])
                    break
            else:
                # No terminal found — run headless
                subprocess.Popen(["bash", str(update_script)])
        except Exception as e:
            QMessageBox.warning(self, self.tr("Update"), self.tr("Could not launch updater:\n{0}").format(e))
            return

        from PyQt6.QtWidgets import QApplication
        QApplication.instance().quit()

    def _is_windows(self) -> bool:
        """Check if running on Windows."""
        return sys.platform.startswith("win")

    def _start_windows_update_download(self, url: str):
        """
        Download the update file for Windows.
        
        Args:
            url: URL to download from
        """
        from PyQt6.QtCore import QStandardPaths
        from pathlib import Path
        import os

        self._ensure_network_manager()

        downloads_dir = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DownloadLocation)
        if not downloads_dir:
            import tempfile
            downloads_dir = tempfile.gettempdir()

        os.makedirs(downloads_dir, exist_ok=True)

        # filename from URL
        fname = url.split("/")[-1] or "setiastrosuitepro_windows.zip"
        target_path = Path(downloads_dir) / fname

        req = QNetworkRequest(QUrl(url))
        req.setRawHeader(
            b"User-Agent",
            f"SASPro/{self._current_version_str}".encode("utf-8")
        )

        reply = self._nam.get(req)
        # mark this reply as "this is the actual installer file, not updates.json"
        reply.setProperty("is_update_download", True)
        reply.setProperty("target_path", str(target_path))

        reply.downloadProgress.connect(
            lambda rec, tot: self.statusBar().showMessage(
                self.tr("Downloading update... {0:.1f} KB / {1:.1f} KB").format(rec / 1024, tot / 1024) if tot > 0 else self.tr("Downloading update...")
            )
        )

    def _on_windows_update_download_finished(self, reply: QNetworkReply):
        """Handle completion of Windows update download."""
        from pathlib import Path
        import os
        import zipfile
        import subprocess

        target_path = Path(reply.property("target_path"))

        if reply.error() != QNetworkReply.NetworkError.NoError:
            QMessageBox.warning(self, self.tr("Update Failed"),
                                self.tr("Could not download update:\n{0}").format(reply.errorString()))
            return

        # Write the .zip
        data = bytes(reply.readAll())
        try:
            with open(target_path, "wb") as f:
                f.write(data)
        except Exception as e:
            QMessageBox.warning(self, self.tr("Update Failed"),
                                self.tr("Could not save update to disk:\n{0}").format(e))
            return

        self.statusBar().showMessage(self.tr("Update downloaded to {0}").format(target_path), 5000)

        # Remove Zone.Identifier ADS from downloaded zip (Windows "blocked" flag)
        if sys.platform.startswith("win"):
            try:
                ads_path = str(target_path) + ":Zone.Identifier"
                if os.path.exists(ads_path):
                    os.remove(ads_path)
            except Exception:
                pass

        # Extract zip if needed
        if target_path.suffix.lower() == ".zip":
            # Extract alongside the zip in Downloads (not temp, which has stricter ACLs)
            extract_dir = target_path.parent / f"saspro-update-{target_path.stem}"
            os.makedirs(extract_dir, exist_ok=True)
            try:
                with zipfile.ZipFile(target_path, "r") as zf:
                    zf.extractall(extract_dir)
            except Exception as e:
                QMessageBox.warning(self, self.tr("Update Failed"),
                                    self.tr("Could not extract update zip:\n{0}").format(e))
                return

            # Look recursively for an .exe
            exe_cands = list(extract_dir.rglob("*.exe"))
            if not exe_cands:
                QMessageBox.warning(
                    self,
                    self.tr("Update Failed"),
                    self.tr("Downloaded ZIP did not contain an .exe installer.\nFolder: {0}").format(extract_dir)
                )
                return

            installer_path = exe_cands[0]
        else:
            installer_path = target_path

        # Ask to run
        ok = QMessageBox.question(
            self,
            self.tr("Run Installer"),
            self.tr("The update has been downloaded.\n\nRun the installer now? (SAS will close.)"),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if ok != QMessageBox.StandardButton.Yes:
            return

        # Launch installer with elevation (fixes WinError 5 on Windows)
        try:
            if sys.platform.startswith("win"):
                # Remove Zone.Identifier ADS so Windows doesn't block the exe
                try:
                    ads_path = str(installer_path) + ":Zone.Identifier"
                    if os.path.exists(ads_path):
                        os.remove(ads_path)
                except Exception:
                    pass  # Not fatal if ADS removal fails

                # Use ShellExecuteW with "runas" to request UAC elevation
                import ctypes
                ret = ctypes.windll.shell32.ShellExecuteW(
                    None, "runas", str(installer_path), None, None, 1
                )
                if ret <= 32:
                    raise OSError(f"ShellExecuteW failed with code {ret}")
            else:
                subprocess.Popen([str(installer_path)], shell=False)
        except Exception as e:
            QMessageBox.warning(self, self.tr("Update Failed"),
                                self.tr("Could not start installer:\n{0}").format(e))
            return

        # Close app so the installer can overwrite files
        QApplication.instance().quit()

    def _normalize_version_str(self, v: str) -> str:
        v = (v or "").strip()
        # common cases: "v1.2.3", "Version 1.2.3", "1.2.3 (build xyz)"
        v = re.sub(r'^[^\d]*', '', v)                # strip leading non-digits
        v = re.split(r'[\s\(\[]', v, 1)[0].strip()   # stop at whitespace/( or [
        return v

    def _parse_version(self, v: str):
        v = self._normalize_version_str(v)
        if not v:
            return None
        # Prefer packaging if present
        try:
            from packaging.version import Version
            return Version(v)
        except Exception:
            # Fallback: compare numeric dot parts only
            parts = re.findall(r'\d+', v)
            if not parts:
                return None
            # normalize length to 3+ (so 1.2 == 1.2.0)
            nums = [int(x) for x in parts[:6]]
            while len(nums) < 3:
                nums.append(0)
            return tuple(nums)

    def _is_update_available(self, latest_str: str) -> bool:
        cur = self._parse_version(self._current_version_str)
        latest = self._parse_version(latest_str)
        if cur is None or latest is None:
            # If we cannot compare, do NOT claim "up to date".
            # Treat as "unknown" and show a failure message in interactive mode.
            return False
        return latest > cur
    
    def _ai4_required_models(self) -> dict[str, list[str]]:
        # Group them so the dialog can be clearer
        from setiastro.saspro.model_manager import AI4_REQUIRED_MODELS
        return AI4_REQUIRED_MODELS

    def _maybe_notify_correct_model_available(self):
        """
        Notify the user once if the Aberration Correction model is now available
        on GitHub but not yet installed on disk.
        """
        from setiastro.saspro.model_manager import (
            correct_model_installed,
            correct_v2_model_installed,
            check_correct_model_available,
        )

        # If V2 is installed, it supersedes V1 — no need to nag for the older model
        if correct_v2_model_installed():
            return

        # Already installed — nothing to say
        installed = correct_model_installed()

        if installed:
            return

        # Only nag once per session
        if getattr(self, "_correct_model_notified", False):
            return

        # HEAD probe — skip silently if network is unavailable
        available = check_correct_model_available()

        if not available:
            return

        self._correct_model_notified = True

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle(self.tr("New Cosmic Clarity Model Available"))
        box.setText(self.tr(
            "New Cosmic Clarity Aberration Correction model is now available!\n\n"
            "This model corrects for common stellar aberration artifacts. \n\n"
            "Click 'Download Models' to install it alongside your existing models."
        ))
        dl_btn = box.addButton(self.tr("Download Models…"), QMessageBox.ButtonRole.AcceptRole)
        box.addButton(self.tr("Not Now"), QMessageBox.ButtonRole.RejectRole)
        box.exec()

        if box.clickedButton() == dl_btn:
            try:
                self._download_correct_model_only()
            except Exception:
                pass

    def _find_missing_ai4_models(self) -> dict[str, list[str]]:
        from setiastro.saspro.model_manager import model_path
        missing: dict[str, list[str]] = {}
        for group, files in self._ai4_required_models().items():
            m = [fn for fn in files if not model_path(fn).exists()]
            if m:
                missing[group] = m
        return missing

    def _maybe_warn_missing_ai4_models(self, *, interactive: bool):
        """
        Warn user if AI4 models are missing.
        If missing models exist, ALWAYS alert the user (no “warn once” suppression).
        """
        missing = self._find_missing_ai4_models()
        if not missing:
            return
        # Never installed at all: the setup window and its reminder cover a new
        # user. This warning is for files an update needs that are not there.
        if not interactive and missing == self._ai4_required_models():
            return

        from setiastro.saspro.model_manager import models_root, read_installed_manifest
        man = read_installed_manifest() or {}
        src = (man.get("source") or "").strip()
        sha = (man.get("sha256") or "").strip()

        lines = []
        for group, files in missing.items():
            lines.append(group + ":")
            for fn in files:
                lines.append(f"  - {fn}")

        msg = (
            self.tr("New Cosmic Clarity AI4 models are required, but they were not found.\n\n"
                    "Models folder:\n{0}\n\n"
                    "Missing files:\n").format(models_root()) + "\n".join(lines)
        )

        info_bits = []
        if src:
            info_bits.append(self.tr("Installed source: {0}").format(src))
        if sha:
            info_bits.append(self.tr("Manifest SHA256: {0}").format(sha))
        info = "\n".join(info_bits)

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(self.tr("Cosmic Clarity Models Missing"))
        box.setText(self.tr(msg))
        if info:
            box.setInformativeText(self.tr(info))

        dl_btn = box.addButton(self.tr("Download/Update Models…"), QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Ok)

        box.exec()

        if box.clickedButton() == dl_btn:
            try:
                self._download_models_now()
            except Exception:
                pass

    def _download_correct_model_only(self):
        """Download only the Aberration Correction model supplement, skipping main/walking."""
        from PyQt6.QtWidgets import QProgressDialog
        from PyQt6.QtCore import Qt, QThread
        from setiastro.saspro.model_workers import ModelsDownloadWorker

        # Open preferences so status updates are visible, but don't trigger full download
        self._open_preferences_models()

        CORRECT_PRIMARY  = "https://drive.google.com/file/d/11Qb6C46OlJG7rmKM-zOPCkzN4xbRsvIc/view?usp=sharing"
        CORRECT_BACKUP   = "https://drive.google.com/file/d/1XgqKNd8iBgV3LW8CfzGyS4jigxsxIf86/view?usp=sharing"
        CORRECT_TERTIARY = "https://github.com/setiastro/setiastrosuitepro/releases/download/benchmarkFIT/SASPro_Models_AI4_Correct.zip"

        # We need a dummy primary/backup for the worker's Phase 1, but we can
        # skip it entirely by passing no valid Drive IDs and no tertiary for main.
        # Easiest: just use the supplement-only path via a minimal worker wrapper.
        # We'll do it directly here using install_models_zip_supplement in a thread.

        pd = QProgressDialog(self.tr("Downloading Aberration Correction model…"), self.tr("Cancel"), 0, 0, self)
        pd.setWindowTitle(self.tr("Cosmic Clarity — Aberration Correction Model"))
        pd.setWindowModality(Qt.WindowModality.ApplicationModal)
        pd.setAutoClose(True)
        pd.setMinimumDuration(0)
        pd.show()

        from PyQt6.QtCore import QObject, pyqtSignal

        class _CorrectOnlyWorker(QObject):
            progress = pyqtSignal(str)
            finished = pyqtSignal(bool, str)

            def __init__(self, primary, backup, tertiary):
                super().__init__()
                self._primary  = primary
                self._backup   = backup
                self._tertiary = tertiary
                self._cancel   = False

            def cancel(self): self._cancel = True

            def run(self):
                import os, tempfile
                from setiastro.saspro.model_manager import (
                    extract_drive_file_id, download_google_drive_file,
                    download_http_file, install_models_zip_supplement,
                )
                tmp = os.path.join(tempfile.gettempdir(), "saspro_models_correct.zip")
                sources = []
                fid1 = extract_drive_file_id(self._primary or "")
                fid2 = extract_drive_file_id(self._backup or "")
                if fid1:
                    sources.append(("google_drive", fid1, self.tr("primary (Google Drive)")))
                if fid2 and fid2 != fid1:
                    sources.append(("google_drive", fid2, self.tr("backup (Google Drive)")))
                if self._tertiary:
                    sources.append(("http", self._tertiary, self.tr("GitHub mirror")))

                for idx, (kind, value, label) in enumerate(sources, start=1):
                    try:
                        if self._cancel:
                            self.finished.emit(False, self.tr("Canceled."))
                            return
                        try:
                            if os.path.exists(tmp): os.remove(tmp)
                        except Exception:
                            pass
                        self.progress.emit(self.tr("Trying {0}…").format(label))
                        if kind == "google_drive":
                            download_google_drive_file(
                                value, tmp,
                                progress_cb=lambda s: self.progress.emit(s),
                                should_cancel=lambda: self._cancel,
                            )
                        else:
                            download_http_file(
                                value, tmp,
                                progress_cb=lambda s: self.progress.emit(s),
                                should_cancel=lambda: self._cancel,
                            )
                        install_models_zip_supplement(
                            tmp, progress_cb=lambda s: self.progress.emit(s)
                        )
                        self.finished.emit(True, self.tr("Aberration Correction model installed."))
                        return
                    except Exception as e:
                        if idx < len(sources):
                            self.progress.emit(self.tr("{0} failed, trying next… ({1})").format(label, e))
                        else:
                            self.finished.emit(False, str(e))

        self._correct_thread = QThread(self)
        self._correct_worker = _CorrectOnlyWorker(CORRECT_PRIMARY, CORRECT_BACKUP, CORRECT_TERTIARY)
        self._correct_worker.moveToThread(self._correct_thread)
        self._correct_thread.started.connect(self._correct_worker.run, Qt.ConnectionType.QueuedConnection)
        self._correct_worker.progress.connect(pd.setLabelText, Qt.ConnectionType.QueuedConnection)
        pd.canceled.connect(self._correct_worker.cancel, Qt.ConnectionType.QueuedConnection)

        def _done(ok, msg):
            pd.reset(); pd.deleteLater()
            self._correct_thread.quit(); self._correct_thread.wait()
            from PyQt6.QtWidgets import QMessageBox
            if ok:
                QMessageBox.information(self, "Cosmic Clarity", f"✅ {msg}")
                try: self._settings_dlg._refresh_models_status()
                except Exception: pass
            else:
                QMessageBox.warning(self, "Cosmic Clarity", f"❌ {msg}")

        self._correct_worker.finished.connect(_done, Qt.ConnectionType.QueuedConnection)
        self._correct_thread.finished.connect(self._correct_worker.deleteLater, Qt.ConnectionType.QueuedConnection)
        self._correct_thread.finished.connect(self._correct_thread.deleteLater, Qt.ConnectionType.QueuedConnection)
        self._correct_thread.start()

    def _open_preferences_models(self):
        """Open Preferences and focus the AI Models section."""
        from setiastro.saspro.ops.settings import SettingsDialog

        # If you already cache settings dialog elsewhere, reuse it.
        if getattr(self, "_settings_dlg", None) is None:
            # 'self.settings' is your QSettings instance on the main window
            self._settings_dlg = SettingsDialog(self, self.settings)

        dlg = self._settings_dlg
        try:
            dlg.refresh_ui()
        except Exception:
            pass

        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

        # optional: visually cue the models button
        try:
            btn = dlg.btn_models_update
            btn.setStyleSheet("border:2px solid #f5c542;")  # gold
            from PyQt6.QtCore import QTimer
            QTimer.singleShot(2500, lambda: btn.setStyleSheet(""))
        except Exception:
            pass


    def _download_models_now(self):
        """Open Preferences and immediately start the models update workflow."""
        self._open_preferences_models()
        try:
            self._settings_dlg.start_models_update()
        except Exception:
            pass
