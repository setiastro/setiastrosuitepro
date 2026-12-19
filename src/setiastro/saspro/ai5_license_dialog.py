# src/setiastro/saspro/ai5_license_dialog.py
# SetiAstro Suite Pro - Copyright (c) Franklin Marek (www.setiastro.com)
"""
The Cosmic Clarity AI5 licence window: paste the key, SASpro checks it on this computer, downloads the
AI5 models and says "Licensed to ...". All of the work is in ai5_license.py; this is only the window.

    from setiastro.saspro.ai5_license_dialog import ensure_ai5_ready
    if not ensure_ai5_ready(self):
        return                      # no licence, or the user closed the window before the models arrived

ensure_ai5_ready() returns at once, without a window, when the licence and the models are already here.
"""
from __future__ import annotations

import time

from PyQt6.QtCore import Qt, QSettings, QThread, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices, QFontDatabase, QGuiApplication
from PyQt6.QtWidgets import (
    QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QPlainTextEdit, QProgressBar, QPushButton, QVBoxLayout,
    QWidget,
)

from setiastro.saspro import ai5_license as lic
from setiastro.saspro.widgets.action_prompt import Action, ask_action, style_action_button
from setiastro.saspro.widgets.theme_colors import soft_text

# Where a user buys AI5 and, as a member, gets the key.
AI5_PAGE_URL = "https://www.setiastro.com/cosmic-clarity-ai5"
AI5_TERMS_URL = "https://www.setiastro.com/cosmic-clarity-ai5-terms"

# AI4 or AI5: one choice for every Cosmic Clarity tool (Cosmic Clarity itself and Remove Stars' Dark Star).
AI_VERSION_KEY = "cc/ai_version"


def ai5_selected() -> bool:
    """The saved AI Model choice. AI4 (free, always there) until the user picks AI5."""
    try:
        return str(QSettings().value(AI_VERSION_KEY, "AI4")).strip().upper() == "AI5"
    except Exception:
        return False


def set_ai5_selected(on: bool) -> None:
    try:
        QSettings().setValue(AI_VERSION_KEY, "AI5" if on else "AI4")
    except Exception:
        pass

_STILL_RUNNING: list = []       # download threads of closed windows that have not ended yet


class _SyncWorker(QThread):
    """Runs ai5_license.sync_models off the GUI thread."""
    progressed = pyqtSignal(float, float, str)      # bytes done, bytes in all (floats: over 2 GB safe), text
    succeeded = pyqtSignal(dict)
    failed = pyqtSignal(str, str)                   # plain words, technical detail
    stopped = pyqtSignal()

    def __init__(self):
        super().__init__(None)                      # parent=None: the dialog keeps the reference
        self._stop = False
        self._last = 0.0

    def stop(self):
        self._stop = True

    def _progress(self, done, total, text):
        now = time.monotonic()
        if now - self._last >= 0.1 or (total and done >= total):
            self._last = now
            self.progressed.emit(float(done), float(total), text)

    def run(self):
        try:
            self.succeeded.emit(lic.sync_models(progress=self._progress, should_cancel=lambda: self._stop))
        except lic.DownloadCancelled:
            self.stopped.emit()
        except lic.Ai5Error as e:
            self.failed.emit(str(e), e.detail or "")
        except Exception as e:                      # never let a worker die silently
            self.failed.emit(self.tr("The AI5 models could not be downloaded."), repr(e))


class AI5LicenceDialog(QDialog):
    min_max_buttons = False

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Cosmic Clarity AI5"))
        self.setMinimumWidth(560)
        self._worker = None
        self._failure = None                        # (plain words, detail) of a download that just failed

        lay = QVBoxLayout(self)
        lay.setSpacing(10)

        self.lbl_state = QLabel()
        f = self.lbl_state.font()
        f.setPointSizeF(f.pointSizeF() * 1.25)
        f.setBold(True)
        self.lbl_state.setFont(f)
        lay.addWidget(self.lbl_state)

        self.lbl_sub = QLabel()
        self.lbl_sub.setWordWrap(True)
        lay.addWidget(self.lbl_sub)

        # ---- the key (shown until there is a licence)
        self.ed_key = QPlainTextEdit()
        self.ed_key.setPlaceholderText(self.tr("Paste your licence key here. It starts with SASPRO-AI5"))
        self.ed_key.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.ed_key.setTabChangesFocus(True)
        self.ed_key.setFixedHeight(self.ed_key.fontMetrics().lineSpacing() * 5 + 14)
        self.ed_key.textChanged.connect(self._key_changed)
        lay.addWidget(self.ed_key)

        self.lbl_key_msg = QLabel()
        self.lbl_key_msg.setWordWrap(True)
        self.lbl_key_msg.setVisible(False)
        lay.addWidget(self.lbl_key_msg)

        row = QHBoxLayout()
        self.b_paste = QPushButton(self.tr("Paste"))
        self.b_paste.setToolTip(self.tr("Paste the key you copied on the member page."))
        self.b_file = QPushButton(self.tr("Open Key File…"))
        self.b_file.setToolTip(self.tr("Use the key file saved from the member page."))
        self.b_unlock = QPushButton(self.tr("Unlock AI5"))
        style_action_button(self.b_unlock, "recommended")
        self.b_unlock.setDefault(True)
        self.b_paste.clicked.connect(self._paste)
        self.b_file.clicked.connect(self._open_file)
        self.b_unlock.clicked.connect(self._unlock)
        row.addWidget(self.b_paste)
        row.addWidget(self.b_file)
        row.addStretch(1)
        row.addWidget(self.b_unlock)
        self.row_key = row
        lay.addLayout(row)

        self.lbl_private = QLabel(self.tr(
            "The key is checked on this computer. Nothing about you, your key or your images is sent anywhere."))
        self.lbl_private.setWordWrap(True)
        soft_text(self.lbl_private)
        lay.addWidget(self.lbl_private)

        self.lbl_terms = QLabel(self.tr(
            'Cosmic Clarity 5 is used under its <a href="{url}">licence terms</a>: the key is yours alone, and '
            'the models may not be copied, shared, or used to train other AI models.').replace("{url}", AI5_TERMS_URL))
        self.lbl_terms.setWordWrap(True)
        self.lbl_terms.setOpenExternalLinks(True)
        self.lbl_terms.setToolTip(AI5_TERMS_URL)
        soft_text(self.lbl_terms)
        lay.addWidget(self.lbl_terms)

        # ---- the download
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setVisible(False)
        lay.addWidget(self.bar)
        self.lbl_progress = QLabel()
        self.lbl_progress.setWordWrap(True)
        self.lbl_progress.setVisible(False)
        soft_text(self.lbl_progress)
        lay.addWidget(self.lbl_progress)

        lay.addStretch(1)

        bottom = QHBoxLayout()
        self.b_get = QPushButton(self.tr("Get a Licence…"))
        self.b_get.setToolTip(self.tr("Opens the Cosmic Clarity AI5 page in your browser."))
        self.b_get.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(AI5_PAGE_URL)))
        self.b_remove = QPushButton(self.tr("Remove Licence…"))
        self.b_remove.setToolTip(self.tr("Forget the licence key on this computer. The downloaded models stay."))
        self.b_remove.clicked.connect(self._remove)
        self.b_download = QPushButton(self.tr("Download the AI5 Models"))
        style_action_button(self.b_download, "recommended")
        self.b_download.clicked.connect(self._start_download)
        self.b_check = QPushButton(self.tr("Check for New Models"))
        self.b_check.setToolTip(self.tr("Looks for a newer release of the AI5 models and downloads what changed."))
        self.b_check.clicked.connect(self._start_download)
        self.b_stop = QPushButton(self.tr("Stop"))
        self.b_stop.clicked.connect(self._stop_download)
        self.b_close = QPushButton(self.tr("Close"))
        self.b_close.clicked.connect(self.close)
        bottom.addWidget(self.b_get)
        bottom.addWidget(self.b_remove)
        bottom.addStretch(1)
        bottom.addWidget(self.b_download)
        bottom.addWidget(self.b_check)
        bottom.addWidget(self.b_stop)
        bottom.addWidget(self.b_close)
        lay.addLayout(bottom)

        self._refresh()
        if lic.load_licence() is not None and not lic.models_ready():
            self._start_download()                  # licensed, models missing: just get them

    # ------------------------------------------------------------------ state
    def ready(self) -> bool:
        return lic.load_licence() is not None and lic.models_ready()

    def _busy(self) -> bool:
        return self._worker is not None

    def _refresh(self):
        st = lic.status()
        licensed, ready, busy = st["licensed"], st["models_ready"], self._busy()
        if licensed:
            self.lbl_state.setText(self.tr("Licensed to {0}").format(st["name"]))
            if busy:
                sub = self.tr("Downloading the AI5 models. If you stop or close this window, what has arrived is "
                              "kept and the next download carries on from there.")
            elif ready:
                sub = self.tr("Cosmic Clarity AI5 is unlocked and ready to use.")
            else:
                sub = self.tr("Your key is good. The AI5 models still need to be downloaded.")
        else:
            self.lbl_state.setText(self.tr("Cosmic Clarity AI5 is locked"))
            sub = self.tr("Copy your licence key on the AI5 member page at setiastro.com, then paste it below.")
        self.lbl_sub.setText(sub)
        for w in (self.ed_key, self.b_paste, self.b_file, self.b_unlock, self.lbl_private, self.b_get):
            w.setVisible(not licensed)
        if licensed:
            self.lbl_key_msg.setVisible(False)
        self.b_remove.setVisible(licensed)
        self.b_remove.setEnabled(not busy)
        self.b_download.setVisible(licensed and not busy and not ready)
        self.b_check.setVisible(licensed and not busy and ready)
        self.b_stop.setVisible(busy)
        self.bar.setVisible(busy)
        self.lbl_progress.setVisible(busy or bool(self.lbl_progress.text()))
        self.b_unlock.setEnabled(bool(self.ed_key.toPlainText().strip()))
        self.adjustSize()

    def _say_key(self, text: str, ok: bool = False):
        self.lbl_key_msg.setText(text)
        self.lbl_key_msg.setStyleSheet("color: %s;" % ("#3ba55d" if ok else "#e0626f"))
        self.lbl_key_msg.setVisible(bool(text))

    # ------------------------------------------------------------------ the key
    def _key_changed(self):
        self.b_unlock.setEnabled(bool(self.ed_key.toPlainText().strip()))
        if self.lbl_key_msg.isVisible():
            self._say_key("")

    def _paste(self):
        text = QGuiApplication.clipboard().text()
        if not text.strip():
            self._say_key(self.tr("The clipboard is empty. Press Copy key on the member page first."))
            return
        self.ed_key.setPlainText(text.strip())
        self._unlock()

    def _open_file(self):
        fn, _ = QFileDialog.getOpenFileName(self, self.tr("Licence Key File"), "",
                                            self.tr("Text files (*.txt *.key);;All files (*)"))
        if not fn:
            return
        try:
            with open(fn, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read(20000)
        except OSError as e:
            self._say_key(self.tr("That file could not be read: {0}").format(e.strerror or str(e)))
            return
        self.ed_key.setPlainText(text.strip())
        self._unlock()

    def _unlock(self):
        try:
            info = lic.save_licence(self.ed_key.toPlainText())
        except lic.LicenceError as e:
            self._say_key(str(e))
            return
        self.ed_key.setPlainText("")
        self.lbl_progress.setText("")
        self._refresh()
        self.lbl_state.setText(self.tr("Licensed to {0}").format(info["name"]))
        if not lic.models_ready():
            self._start_download()

    def _remove(self):
        choice = ask_action(
            self, self.tr("Remove Licence"),
            self.tr("Remove the AI5 licence key from this computer? Cosmic Clarity AI5 will be locked here until "
                    "you enter the key again. You can get the same key again on the member page at any time."),
            [Action("remove", self.tr("Remove Licence"), "risky",
                    self.tr("The downloaded AI5 models stay on this computer."))],
            icon="question")
        if choice == "remove":
            lic.clear_licence()
            self.lbl_progress.setText("")
            self._refresh()

    # ------------------------------------------------------------------ the download
    def _start_download(self):
        if self._busy():
            return
        w = _SyncWorker()
        w.progressed.connect(self._on_progress)
        w.succeeded.connect(self._on_done)
        w.failed.connect(self._on_failed)
        w.stopped.connect(self._on_stopped)
        w.finished.connect(self._on_thread_finished)
        self._worker = w
        self.bar.setRange(0, 0)                      # busy until the first size is known
        self.lbl_progress.setText(self.tr("Checking for the AI5 models…"))
        self._refresh()
        w.start()

    def _stop_download(self):
        if self._worker is not None:
            self._worker.stop()
            self.b_stop.setEnabled(False)

    def _on_progress(self, done, total, text):
        if total > 0:
            self.bar.setRange(0, 1000)
            self.bar.setValue(int(1000 * done / total))
            mb = 1048576.0
            self.lbl_progress.setText(self.tr("{0}: {1} of {2} MB").format(text, "%.0f" % (done / mb), "%.0f" % (total / mb)))
        else:
            self.lbl_progress.setText(text)

    def _on_thread_finished(self):
        w, self._worker = self._worker, None
        if w is not None:
            w.deleteLater()
        self.b_stop.setEnabled(True)
        self._refresh()
        failure, self._failure = self._failure, None
        if failure:                                  # asked only now, so Try Again can start a new download
            QTimer.singleShot(0, lambda: self._offer_retry(*failure))

    def _on_done(self, out):
        if out.get("downloaded"):
            self.lbl_progress.setText(self.tr("The AI5 models are downloaded ({0} MB).").format(
                "%.0f" % (out["bytes"] / 1048576.0)))
        else:
            self.lbl_progress.setText(self.tr("You have the newest AI5 models."))

    def _on_stopped(self):
        self.lbl_progress.setText(self.tr("Download stopped. What arrived so far is kept; the next download "
                                          "carries on from there."))

    def _on_failed(self, msg, detail):
        self.lbl_progress.setText(msg)
        self._failure = (msg, detail)

    def _offer_retry(self, msg, detail):
        choice = ask_action(self, self.tr("AI5 Download Failed"), msg,
                            [Action("retry", self.tr("Try Again"), "recommended",
                                    self.tr("Carries on from what has already arrived."))],
                            details=detail)
        if choice == "retry":
            self._start_download()

    # ------------------------------------------------------------------ closing
    def closeEvent(self, ev):
        w, self._worker = self._worker, None
        if w is not None:
            w.stop()
            for sig in (w.progressed, w.succeeded, w.failed, w.stopped, w.finished):
                try:
                    sig.disconnect()
                except TypeError:
                    pass
            if w.wait(3000):
                w.deleteLater()
            else:
                # Stuck on a stalled connection (it gives up within a minute). A running QThread must not
                # be destroyed: keep it until it ends.
                _STILL_RUNNING.append(w)
                w.finished.connect(lambda w=w: (_STILL_RUNNING.remove(w) if w in _STILL_RUNNING else None,
                                                w.deleteLater()))
        super().closeEvent(ev)


def open_ai5_licence_dialog(parent=None) -> bool:
    """Show the licence window. Returns True when, on closing, AI5 is licensed and its models are here."""
    dlg = AI5LicenceDialog(parent)
    dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
    dlg.exec()
    ok = dlg.ready()
    dlg.deleteLater()
    return ok


def _ai5_have(need=()) -> bool:
    if lic.load_licence() is None or not lic.models_ready():
        return False
    if not need:
        return True
    have = set(lic.status().get("models") or ())
    return all(n in have for n in need)


def ensure_ai5_ready(parent=None, need=()) -> bool:
    """True when AI5 can run. Opens the licence window only when the key or the models are missing.
    need: the released model names this run loads (ai5_engine.needs). When the release on this computer is an
    older one without them, the window opens and looks for the new release by itself."""
    if _ai5_have(need):
        return True
    dlg = AI5LicenceDialog(parent)
    dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
    if dlg.ready():                                 # licensed, an older release: get the new one
        QTimer.singleShot(0, dlg._start_download)
    dlg.exec()
    dlg.deleteLater()
    return _ai5_have(need)


class AiModelPicker(QWidget):
    """'AI4 / AI5' and the AI5 licence button, for the tools that have both generations. The choice is one
    setting for all of them (AI_VERSION_KEY). load=False starts at AI4, the factory state, for a dialog that
    snapshots its controls before it loads settings (it then calls load()); save=False keeps a headless run
    from changing the saved choice."""
    changed = pyqtSignal(bool)                      # True = AI5

    def __init__(self, parent=None, load: bool = True, save: bool = True):
        super().__init__(parent)
        self._save = bool(save)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        self.cmb = QComboBox(self)
        self.cmb.addItem(self.tr("AI4"), "AI4")
        self.cmb.addItem(self.tr("AI5 (Cosmic Clarity 5)"), "AI5")
        self.cmb.setToolTip(self.tr(
            "AI4: the free Cosmic Clarity models. AI5: Cosmic Clarity 5, the next generation, unlocked with a "
            "licence key from setiastro.com. Both stay installed; choose per run."))
        self.btn = QPushButton(self)
        self.btn.clicked.connect(self._open_licence)
        row.addWidget(self.cmb, 0)
        row.addWidget(self.btn, 0)
        row.addStretch(1)
        if load:
            self.cmb.setCurrentIndex(1 if ai5_selected() else 0)
        self.cmb.currentIndexChanged.connect(self._on_changed)
        self.refresh()

    def load(self) -> None:
        """The saved choice, without saving or announcing it."""
        self.cmb.blockSignals(True)
        try:
            self.cmb.setCurrentIndex(1 if ai5_selected() else 0)
        finally:
            self.cmb.blockSignals(False)
        self.refresh()

    def is_ai5(self) -> bool:
        return self.cmb.currentData() == "AI5"

    def set_ai5(self, on: bool) -> None:
        self.cmb.setCurrentIndex(1 if on else 0)

    def set_saving(self, on: bool) -> None:
        self._save = bool(on)

    def refresh(self) -> None:
        """The button says what it does next: enter the key, download the models, or show the licence."""
        try:
            st = lic.status()
        except Exception:
            st = {"licensed": False, "models_ready": False, "name": None}
        if not st.get("licensed"):
            self.btn.setText(self.tr("Enter licence key…"))
            self.btn.setToolTip(self.tr("Cosmic Clarity 5 is locked on this computer. Paste the licence key from "
                                        "your member page at setiastro.com to unlock it."))
        elif not st.get("models_ready"):
            self.btn.setText(self.tr("Download AI5 models…"))
            self.btn.setToolTip(self.tr("Licensed to {0}. The AI5 models still need to be downloaded.")
                                .format(st.get("name") or ""))
        else:
            self.btn.setText(self.tr("AI5 licence…"))
            self.btn.setToolTip(self.tr("Licensed to {0}. Opens the licence window, where you can also check for "
                                        "new AI5 models.").format(st.get("name") or ""))
        self.btn.setVisible(self.is_ai5() or not st.get("licensed"))

    def _on_changed(self, *_):
        if self._save:
            set_ai5_selected(self.is_ai5())
        self.refresh()
        self.changed.emit(self.is_ai5())

    def _open_licence(self):
        open_ai5_licence_dialog(self.window())
        self.refresh()


class SatelliteAiPicker(QWidget):
    """The AI Model choice for the tools that use only Cosmic Clarity's satellite models and pick them by
    themselves (Blink, the Stacking Suite): AiModelPicker, the same one setting, and a line that says which
    models a run will really use, because these tools fall back to the other set instead of stopping
    (satellite_engine.satellite_engine_for_choice). save=False: nothing is saved until the caller's OK calls
    commit(). inline=True puts the line beside the choice instead of under it."""
    changed = pyqtSignal(bool)                      # True = AI5

    def __init__(self, parent=None, save: bool = True, inline: bool = False):
        super().__init__(parent)
        self._save = bool(save)
        box = QHBoxLayout(self) if inline else QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(10 if inline else 4)
        self.picker = AiModelPicker(self, load=True, save=save)
        # The licence button comes and goes with the choice: the choice's own text must not be cut for it.
        self.picker.cmb.setMinimumWidth(self.picker.cmb.sizeHint().width())
        self.note = QLabel("", self)
        soft_text(self.note, "font-size: 10px;")
        if inline:
            sp = self.picker.sizePolicy()
            sp.setHorizontalPolicy(sp.Policy.Maximum)
            self.picker.setSizePolicy(sp)
            box.addWidget(self.picker, 0)
            box.addWidget(self.note, 1)
        else:
            bp = self.picker.btn.sizePolicy()       # keep the button's room: no jump when it appears
            bp.setRetainSizeWhenHidden(True)
            self.picker.btn.setSizePolicy(bp)
            self.note.setWordWrap(True)
            self.note.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
            self.note.setMinimumHeight(28)          # two lines, so the window does not jump with the choice
            box.addWidget(self.picker)
            box.addWidget(self.note)
        self.picker.changed.connect(self._on_changed)
        self.picker.btn.clicked.connect(self.refresh)   # runs after the licence window (modal) has closed
        self.refresh()

    def is_ai5(self) -> bool:
        return self.picker.is_ai5()

    def commit(self) -> None:
        """Save the choice shown (for save=False, on the settings window's OK)."""
        set_ai5_selected(self.picker.is_ai5())

    def refresh(self, *_) -> None:
        want5 = self.picker.is_ai5()
        try:
            from setiastro.saspro.cosmicclarity_engines.satellite_engine import satellite_engine_for_choice
            runs5 = satellite_engine_for_choice(want5) == "AI5"
        except Exception:
            runs5 = want5
        if want5 and runs5:
            text = self.tr("Uses the Cosmic Clarity 5 satellite model.")
        elif want5:
            text = self.tr("The Cosmic Clarity 5 satellite model is not on this computer, so AI4 is used.")
        elif runs5:
            text = self.tr("AI4's satellite models are not installed, so Cosmic Clarity 5 is used.")
        else:
            text = self.tr("Uses the AI4 satellite models.")
        self.note.setText(text)

    def showEvent(self, e):
        # The choice is one setting for every Cosmic Clarity tool: show what another window saved meanwhile.
        if self._save:
            self.picker.load()
        self.refresh()
        super().showEvent(e)

    def _on_changed(self, on: bool):
        self.refresh()
        self.changed.emit(bool(on))
