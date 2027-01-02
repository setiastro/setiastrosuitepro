# src.setiastro.saspro.ops.settings.py
from PyQt6.QtWidgets import (
QLineEdit, QDialogButtonBox, QFileDialog, QDialog, QPushButton, QFormLayout,QApplication, QMenu, QScrollArea, QSizePolicy,
    QHBoxLayout, QVBoxLayout, QWidget, QCheckBox, QComboBox, QSpinBox, QDoubleSpinBox, QLabel, QColorDialog, QFontDialog, QSlider)
from PyQt6.QtCore import QSettings, Qt
from PyQt6.QtGui import QAction, QGuiApplication
from setiastro.saspro.accel_installer import current_backend
import sys, platform
from PyQt6.QtWidgets import QToolButton, QProgressDialog
from PyQt6.QtWidgets import QListWidget, QListWidgetItem, QAbstractItemView
from PyQt6.QtCore import QThread
# i18n support
from setiastro.saspro.i18n import get_available_languages, get_saved_language, save_language
from setiastro.saspro.icon_packs import (
    DEFAULT_PACK, available_icon_packs, get_saved_icon_pack, save_icon_pack, user_packs_dir,
)
from setiastro.saspro.color_space_manager import (
    COLOR_SPACES,
    DEFAULT_COLOR_SPACE,
    DEFAULT_VIEWPORT_MODE,
    VIEWPORT_MODE_UNMANAGED,
    get_color_space_options,
    get_profile_search_directories,
    get_viewport_color_mode_from_settings,
    get_working_color_space_from_settings,
    is_profile_available,
    set_viewport_color_mode_to_settings,
    set_working_color_space_to_settings,
)
import importlib.util
import importlib.metadata
import webbrowser
import shutil
import subprocess
import os
from pathlib import Path
from PyQt6.QtCore import QStandardPaths, pyqtSignal, QTimer
from setiastro.saspro.widgets.action_prompt import Action, ask_action


# QSettings keys for the minor-body catalog. Kept module-level and used
# verbatim so Settings, WIMI and the Supernova/Asteroid Hunter all point
# at the SAME database rather than each maintaining its own.
#
#   wimi/minorbody_db_path   — absolute path to the .sqlite (WIMI reads this)
#   wimi/minorbody_data_dir  — the folder it lives in (the Hunter reads THIS)
#
# WIMI historically only ever wrote the first key and computed the folder
# on the fly, while the Hunter only ever read the second. The result was
# that downloading in WIMI left the Hunter's key empty, so the Hunter fell
# back to a different folder (~/.saspro_minor_bodies) and silently
# re-downloaded its own 350 MB copy. Writing both keys here, to one
# canonical location, makes a single download serve every tool.
MINORBODY_DB_PATH_KEY = "wimi/minorbody_db_path"
MINORBODY_DATA_DIR_KEY = "wimi/minorbody_data_dir"

# The GPU runtime was moved this session (its new folder). The old one stays
# in use until SASpro restarts, so Install/Repair and a second move wait.
_RUNTIME_MOVED_TO: str | None = None


def minorbody_data_dir(settings: "QSettings | None" = None) -> Path:
    """
    Canonical per-user folder for the minor-body catalog.

    Uses QStandardPaths.AppDataLocation so it lands in the platform's
    normal place:
      Windows: %LOCALAPPDATA%/SetiAstroSuitePro/minor_bodies
      macOS:   ~/Library/Application Support/SetiAstroSuitePro/minor_bodies
      Linux:   ~/.local/share/SetiAstroSuitePro/minor_bodies

    When a QSettings is supplied the resolved path is written to
    MINORBODY_DATA_DIR_KEY, which is the key the Hunter reads. Computing
    it in one place and persisting it there is what keeps the tools in
    sync — this is the half WIMI never did.
    """
    base = QStandardPaths.writableLocation(
        QStandardPaths.StandardLocation.AppDataLocation
    )
    base_path = Path(base) if base else Path.home() / ".saspro"
    data_dir = base_path / "minor_bodies"
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    if settings is not None:
        try:
            settings.setValue(MINORBODY_DATA_DIR_KEY, str(data_dir))
        except Exception:
            pass
    return data_dir


class MinorBodyDownloadWorker(QThread):
    """
    Background download/update of the minor-body catalog.

    Emits finished_ok(db_path, version, asteroids, comets) on success and
    failed(error_message) otherwise. Ported out of WIMI so the updater can
    live in Settings without dragging the rest of the WIMI dialog along.
    """
    finished_ok = pyqtSignal(str, str, int, int)
    failed = pyqtSignal(str)

    def __init__(self, data_dir: Path, force_refresh: bool = False, parent=None):
        super().__init__(parent)
        self.data_dir = Path(data_dir)
        self.force_refresh = force_refresh

    def run(self):
        try:
            from setiastro.saspro import minorbodycatalog as mbc
            db_path, manifest = mbc.ensure_minor_body_db(
                data_dir=self.data_dir,
                manifest_url=mbc.MANIFEST_URL,
                force_refresh=self.force_refresh,
            )
            self.finished_ok.emit(
                str(db_path),
                str(manifest.version),
                int(manifest.counts_asteroids),
                int(manifest.counts_comets),
            )
        except Exception as e:
            self.failed.emit(str(e))


class MinorBodyUpdateCheckWorker(QThread):
    """
    Non-blocking "is there a newer catalog?" check.

    Fetches ONLY the small JSON manifest (not the 350 MB database) and
    compares its version to the local one. Emits
    result(update_available, remote_version, local_version). Any failure
    — offline, DNS, SSL, timeout — resolves to "no update, stay quiet":
    a version badge is a convenience, never worth an error dialog or a
    scary header when the user simply has no connection.

    The comparison is deliberately "versions differ", not "remote > local":
    that is exactly the condition ensure_minor_body_db() uses to decide
    whether clicking Update would actually fetch anything, so the badge
    can never promise an update the button won't perform.
    """
    result = pyqtSignal(bool, str, str)   # update_available, remote_ver, local_ver

    def __init__(self, data_dir: Path, parent=None):
        super().__init__(parent)
        self.data_dir = Path(data_dir)

    def run(self):
        try:
            local_ver, remote_ver = minorbody_versions(self.data_dir)
            avail = bool(local_ver) and bool(remote_ver) and (remote_ver != local_ver)
            self.result.emit(avail, remote_ver, local_ver)
        except Exception:
            self.result.emit(False, "", "")


def minorbody_versions(data_dir: Path) -> tuple[str, str]:
    """
    (installed version, published version) of the minor-body catalog in
    data_dir, "" for one that can't be read. The published one is fetched
    (the small manifest only) just when a catalog is installed: there is
    nothing to compare otherwise. Never raises. Used by the Preferences badge
    above and Help > Check for Updates (gui/data_updates.py).
    """
    try:
        from setiastro.saspro import minorbodycatalog as mbc
    except Exception:
        return "", ""
    local_ver = ""
    try:
        lm = mbc.load_local_manifest(Path(data_dir) / mbc.DEFAULT_MANIFEST_BASENAME)
        if lm is not None:
            local_ver = str(lm.version)
    except Exception:
        local_ver = ""
    if not local_ver:
        return "", ""
    remote_ver = ""
    try:
        remote_ver = str(mbc.fetch_remote_manifest(mbc.MANIFEST_URL).version)
    except Exception:
        remote_ver = ""
    return local_ver, remote_ver


class SettingsDialog(QDialog):
    """
    Simple settings UI for external executable paths + WIMS defaults.
    Values are persisted via the provided QSettings instance.
    """
    def __init__(self, parent, settings: QSettings):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Preferences"))
        self.settings = settings

        # Background minor-body update-check thread (lazily started on show).
        self._mb_check_thread = None

        # Ensure we don't delete on close, so we can cache it
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)

        # ---- Existing fields (paths, checkboxes, etc.) ----
        self.le_graxpert = QLineEdit()

        self.le_starnet  = QLineEdit()
        self.le_astap    = QLineEdit()

        self.chk_updates_startup = QCheckBox(self.tr("Check for updates on startup"))

        self.le_graxpert.setToolTip(self.tr(
            "Where the GraXpert program is installed. SASpro runs it when you use the GraXpert tool. "
            "Needed only if you use GraXpert."))
        self.le_starnet.setToolTip(self.tr(
            "Where the StarNet++ program is installed. Remove Stars uses it when you choose StarNet. "
            "Needed only if you use StarNet."))
        self.le_astap.setToolTip(self.tr(
            "Where the ASTAP plate solver is installed. The plate solver tries it when it is set; "
            "without it, the other solvers are used. Needed only if you want ASTAP."))

        self.chk_updates_startup.setToolTip(self.tr(
            "When SASpro starts, check online for a newer version and tell you if there is one."))

        self.le_updates_url = QLineEdit()
        self.le_updates_url.setPlaceholderText(self.tr("Raw JSON URL (advanced)"))
        self.le_updates_url.setToolTip(self.tr(
            "Where SASpro looks for update information. Leave the default unless you were asked to change it."))
        self.le_updates_url.setMinimumWidth(240)

        btn_reset_updates_url = QPushButton(self.tr("Reset"))
        btn_reset_updates_url.setToolTip(self.tr("Restore default updates URL"))
        btn_reset_updates_url.clicked.connect(
            lambda: self.le_updates_url.setText(
                "https://raw.githubusercontent.com/setiastro/setiastrosuitepro/main/updates.json"
            )
        )

        # Optional: “Check Now…” button
        self.btn_check_now = QPushButton(self.tr("Check Now…"))
        self.btn_check_now.setToolTip(self.tr("Run an update check immediately"))
        # the main window's Help > Check for Updates... (UpdateMixin). Only
        # hide here: setVisible(True) on this still parentless button would
        # flash it up as a window of its own.
        if not hasattr(parent, "check_for_updates_now"):
            self.btn_check_now.setVisible(False)
        self.btn_check_now.clicked.connect(self._check_updates_now_clicked)

        self.chk_start_panel = QCheckBox(self.tr("Show start panel on startup"))
        self.chk_start_panel.setToolTip(self.tr(
            "The panel of things to do that an empty workspace shows.\n"
            "Unchecked, it only comes up from View > Start Panel."
        ))

        self.chk_auto_expand_workspace = QCheckBox(self.tr("Auto Expandable Workspace"))
        self.chk_auto_expand_workspace.setToolTip(self.tr(
            "Checked, the workspace grows past the window when a view or a desktop\n"
            "shortcut is pushed toward an edge, and scrollbars, the wheel or a\n"
            "middle-button drag pan around it.\n"
            "Unchecked, the workspace is the window: it never grows or scrolls, and\n"
            "views and shortcuts are kept within reach inside it."
        ))

        # macOS only (the row is added only there): system menu bar vs menus
        # inside the window. Read once when the menus are built.
        self.chk_native_menu_bar = QCheckBox(self.tr("Show menus in the macOS menu bar"))
        self.chk_native_menu_bar.setToolTip(self.tr(
            "Checked, SASpro's menus sit in the macOS menu bar at the top of the\n"
            "screen, and Help gets the macOS search field.\n"
            "Unchecked, they sit inside the SASpro window, as on Windows and Linux.\n"
            "Uncheck this on a MacBook with a notch, where the macOS menu bar has\n"
            "no room for all of SASpro's menus and cuts their names short.\n\n"
            "Takes effect after a restart."
        ))
        self._initial_native_menu_bar = True

        self.chk_save_shortcuts = QCheckBox(self.tr("Save desktop shortcuts on exit"))
        self.chk_save_shortcuts.setToolTip(self.tr(
            "Save the tool shortcuts placed on the workspace when SASpro closes, so they are there "
            "next time. Leave on unless you want each session to start from the last saved set."))
        self.chk_confirm_exit = QCheckBox(self.tr("Always ask before exiting"))
        self.chk_confirm_exit.setToolTip(self.tr(
            "Checked, SASpro asks before it closes.\n"
            "Unchecked, it only asks when an image has unsaved edits or was\n"
            "never saved, or an install or download is still running."
        ))
        self.chk_open_all_hdus = QCheckBox(self.tr("Open All detected HDUs"))
        self.chk_open_all_hdus.setToolTip(self.tr(
            "When checked, opening a FITS or XISF file also opens extra HDUs "
            "(weights, rejection maps, other image layers, tables).\n"
            "Uncheck to open the Primary image only."
        ))
        self.chk_asdf_fill = QCheckBox(self.tr("Fill empty star cores in ASDF (Roman) images"))
        self.chk_asdf_fill.setToolTip(self.tr(
            "Roman Space Telescope mosaics have no data in the middle of saturated\n"
            "stars and at dead pixels, and each one shows as a black dot.\n\n"
            "When checked, opening an ASDF file fills every empty patch that is closed\n"
            "in by image data from the pixels around it (the PixelClip method). The\n"
            "empty area around the mosaic stays empty, and the header gets a HISTORY line.\n\n"
            "Stacking always reads the file as it is.\n"
            "Uncheck to open the file's pixels unchanged."
        ))

        self.chk_smart_view_naming = QCheckBox(self.tr("Smart view naming"))
        self.chk_smart_view_naming.setToolTip(self.tr(
            "When checked, newly loaded views are named from the FITS header,\n"
            "e.g. 'ngc660galaxy_G' from OBJECT=ngc660galaxy + FILTER=G, instead\n"
            "of using the raw filename like\n"
            "'MasterLight_ngc660galaxy_G_-_180s_G121_8307x5657_65stacked'.\n\n"
            "Uncheck to show the full filename as the view title (previous\n"
            "behaviour). Only affects new loads — existing open views keep\n"
            "their current titles.\n\n"
            "Customize chooses what goes into the name and in what order."
        ))
        # The naming choice is held here until Settings is accepted, like
        # every other field; refresh_ui loads it, _save_and_accept writes it.
        self._smart_naming_parts = None
        self._smart_naming_sep = None
        self.btn_smart_naming = QPushButton(self.tr("Customize..."))
        self.btn_smart_naming.setToolTip(self.tr(
            "Choose what goes into a view's name (object, filter, exposure,\n"
            "frames stacked, date, camera, ...), in what order, and the\n"
            "separator between them."
        ))
        self.btn_smart_naming.clicked.connect(self._open_smart_naming)
        self.chk_smart_view_naming.toggled.connect(self.btn_smart_naming.setEnabled)

        self.cb_theme = QComboBox()
        # Order: Dark, Gray, Light, System, Custom (save/load go by index).
        # The ui/theme key is the item data; only the shown text is translated.
        for _disp, _key in ((self.tr("Dark"), "dark"), (self.tr("Gray"), "gray"),
                            (self.tr("Light"), "light"), (self.tr("System"), "system"),
                            (self.tr("Custom"), "custom")):
            self.cb_theme.addItem(_disp, _key)
        self.cb_theme.setToolTip(self.tr(
            "Colors of the whole program, applied when you click OK. Custom uses the colors and "
            "font set with Customize…"))

        # "Customize…" button for custom theme
        self.btn_theme_custom = QPushButton(self.tr("Customize…"))
        self.btn_theme_custom.setToolTip(self.tr(
            "Edit the colors and font of the Custom theme. Choose Custom in the list to enable this button."))
        self.btn_theme_custom.clicked.connect(self._open_theme_editor)

        # Keep button enabled state in sync with combo
        self.cb_theme.currentIndexChanged.connect(self._on_theme_changed)

        # ---- Language selector ----
        self.cb_language = QComboBox()
        self._lang_codes = list(get_available_languages().keys())   # ["en", "it", "fr", "es"]
        self._lang_names = list(get_available_languages().values()) # ["English", "Italiano", ...]
        self.cb_language.addItems(self._lang_names)
        self.cb_language.setToolTip(self.tr("Language of SASpro's menus and windows. Takes effect after you restart SASpro."))
        self._initial_language = "en"  # placeholder, set in refresh_ui

        btn_grax  = QPushButton(self.tr("Browse…")); btn_grax.clicked.connect(lambda: self._browse_into(self.le_graxpert))
        btn_star  = QPushButton(self.tr("Browse…")); btn_star.clicked.connect(lambda: self._browse_into(self.le_starnet))
        btn_astap = QPushButton(self.tr("Browse…")); btn_astap.clicked.connect(lambda: self._browse_into(self.le_astap))

        # Undo/history swap workdir — must be on a real disk, not tmpfs /tmp
        from setiastro.saspro.swap_manager import (
            SWAP_WORKDIR_SETTINGS_KEY,
            default_swap_workdir,
        )
        self._swap_workdir_key = SWAP_WORKDIR_SETTINGS_KEY
        self._swap_workdir_default = default_swap_workdir()
        self.le_swap_workdir = QLineEdit()
        self.le_swap_workdir.setPlaceholderText(self._swap_workdir_default)
        self.le_swap_workdir.setToolTip(self.tr(
            "Folder used for undo/history swap files (.npy).\n"
            "Leave empty to keep the default ({default}).\n\n"
            "On Linux, /tmp is often a tmpfs (RAM). For large projects, "
            "override this to a real disk path (e.g. ~/Astro/saspro-swap).\n"
            "Changing this requires a restart to take effect."
        ).format(default=self._swap_workdir_default))
        btn_swap_browse = QPushButton(self.tr("Browse…"))
        btn_swap_browse.clicked.connect(lambda: self._browse_dir(self.le_swap_workdir))
        btn_swap_reset = QPushButton(self.tr("Default"))
        btn_swap_reset.setToolTip(self.tr("Clear the override and use the default location."))
        btn_swap_reset.clicked.connect(lambda: self.le_swap_workdir.clear())

        self.chk_low_ram_history = QCheckBox(self.tr("Keep only the last undo step in RAM"))
        self.chk_low_ram_history.setToolTip(self.tr(
            "For very large images. Normally up to 5 GB of undo history stays in RAM.\n"
            "When this is on, only the last step does; older steps are read from the\n"
            "undo / history swap folder, so undoing several steps in a row is slower.\n"
            "No undo step is lost. Takes effect at once."))

        # Path rows
        row_grax = QHBoxLayout()
        row_grax.setContentsMargins(0, 0, 0, 0)
        row_grax.addWidget(self.le_graxpert, 1)
        row_grax.addWidget(btn_grax)

        row_star = QHBoxLayout()
        row_star.setContentsMargins(0, 0, 0, 0)
        row_star.addWidget(self.le_starnet, 1)
        row_star.addWidget(btn_star)

        row_astap = QHBoxLayout()
        row_astap.setContentsMargins(0, 0, 0, 0)
        row_astap.addWidget(self.le_astap, 1)
        row_astap.addWidget(btn_astap)

        row_swap = QHBoxLayout()
        row_swap.setContentsMargins(0, 0, 0, 0)
        row_swap.addWidget(self.le_swap_workdir, 1)
        row_swap.addWidget(btn_swap_browse)
        row_swap.addWidget(btn_swap_reset)

        self.le_astrometry = QLineEdit()
        self.le_astrometry.setEchoMode(QLineEdit.EchoMode.Password)
        self.le_astrometry.setToolTip(self.tr(
            "Your API key from nova.astrometry.net (a free account), for plate solving through the "
            "online astrometry.net service. Leave empty if you solve offline."))

        self.chk_autostretch_24bit = QCheckBox(self.tr("High-quality autostretch (24-bit; slower)"))
        self.chk_autostretch_24bit.setToolTip(self.tr("Compute autostretch on a 24-bit histogram (smoother gradients)."))

        self.chk_follow_linear = QCheckBox(self.tr("Brighten the view of linear images when they open"))
        self.chk_follow_linear.setToolTip(self.tr(
            "A newly opened image or finished stack that is still linear (unstretched) opens with\n"
            "Display-Stretch on, so it isn't near-black. Only the view is brightened, never the pixels,\n"
            "and Display-Stretch turns itself off once the image is stretched."))

        self.chk_smooth_zoom_settle = QCheckBox(self.tr("Smooth zoom final redraw (higher quality when zoom stops)"))
        self.chk_smooth_zoom_settle.setToolTip(self.tr(
            "When enabled, zooming is fast while scrolling, then a single high-quality redraw occurs after you stop zooming.\n"
            "Disable if you prefer maximum responsiveness or older GPUs/CPUs."
        ))

        # Windows sends touchpad scrolling as a mouse wheel, so the row is
        # shown on macOS and Linux only (widgets/preview_gestures.py).
        self.cb_touchpad_scroll = QComboBox()
        self.cb_touchpad_scroll.addItem(self.tr("Zoom"), "zoom")
        self.cb_touchpad_scroll.addItem(self.tr("Pan (pinch to zoom)"), "pan")
        if sys.platform == "darwin":
            self._touchpad_scroll_label = self.tr("Trackpad / Magic Mouse scrolling:")
            self.cb_touchpad_scroll.setToolTip(self.tr(
                "What two-finger scrolling on a trackpad, or scrolling on a Magic Mouse, does\n"
                "in image windows and tool previews.\n"
                "Zoom: scrolling zooms. Drag the image to move it.\n"
                "Pan: scrolling moves the image. Pinch, or hold Cmd while scrolling, to zoom.\n"
                "A mouse wheel always zooms."))
        else:
            self._touchpad_scroll_label = self.tr("Touchpad scrolling:")
            self.cb_touchpad_scroll.setToolTip(self.tr(
                "What two-finger scrolling on a touchpad does in image windows and tool previews.\n"
                "Zoom: scrolling zooms. Drag the image to move it.\n"
                "Pan: scrolling moves the image. Pinch, or hold Ctrl while scrolling, to zoom.\n"
                "A mouse wheel always zooms."))

        # App-wide wheel rule for spin boxes, drop-downs and sliders
        # (widgets/wheel_guard.py).
        self.cb_wheel_edits = QComboBox()
        self.cb_wheel_edits.addItem(self.tr("After clicking the control"), "click")
        self.cb_wheel_edits.addItem(self.tr("Whenever the pointer is over it"), "hover")
        self.cb_wheel_edits.setToolTip(self.tr(
            "What the mouse wheel does over a number box, drop-down list or slider.\n"
            "After clicking the control: the wheel changes the value only once you have clicked\n"
            "the control (or reached it with Tab). Until then it scrolls the panel, so scrolling\n"
            "past a setting can't change it.\n"
            "Whenever the pointer is over it: the wheel changes any control under the pointer,\n"
            "as in earlier versions."))

        self.slider_bg_opacity = QSlider(Qt.Orientation.Horizontal)
        self.slider_bg_opacity.setRange(0, 100)
        self.slider_bg_opacity.setToolTip(self.tr(
            "How strongly the background picture shows on the empty workspace. 0% hides it. "
            "The workspace updates as you drag."))
        self._initial_bg_opacity = 50

        self.lbl_bg_opacity_val = QLabel("50%")
        self.lbl_bg_opacity_val.setFixedWidth(48)

        def _on_opacity_changed(val):
            self.lbl_bg_opacity_val.setText(f"{val}%")
            # Update in real time
            self.settings.setValue("display/bg_opacity", val)
            self.settings.sync()
            p = self.parent()
            if p and hasattr(p, "mdi") and hasattr(p.mdi, "viewport"):
                p.mdi.viewport().update()

        self.slider_bg_opacity.valueChanged.connect(_on_opacity_changed)

        row_bg_opacity = QHBoxLayout()
        row_bg_opacity.setContentsMargins(0, 0, 0, 0)
        row_bg_opacity.addWidget(self.slider_bg_opacity, 1)
        row_bg_opacity.addWidget(self.lbl_bg_opacity_val)
        w_bg_opacity = QWidget()
        w_bg_opacity.setLayout(row_bg_opacity)

        # ---- Built-in background (shown when no custom image is set) ----
        self.cb_builtin_bg = QComboBox()
        self.cb_builtin_bg.addItem(self.tr("SetiAstro signature"), "signature")
        self.cb_builtin_bg.addItem(self.tr("Galaxy (classic)"), "galaxy")
        self.cb_builtin_bg.setToolTip(self.tr(
            "The workspace background when no custom background image is set.\n"
            "Choosing one here clears the custom image."))
        self._initial_builtin_bg = "signature"

        def _on_builtin_bg_changed(_idx):
            key = self.cb_builtin_bg.currentData() or "signature"
            p = self.parent()
            if p is not None and hasattr(p, "_set_builtin_background"):
                p._set_builtin_background(key)          # live; reverted on Cancel
            else:
                self.settings.setValue("ui/builtin_background", key)
            if self.le_bg_path.text():
                self._clear_background_clicked()        # make the choice visible

        self.cb_builtin_bg.currentIndexChanged.connect(_on_builtin_bg_changed)

        # ---- Custom background: choose/clear preview ----
        self.le_bg_path = QLineEdit()
        self.le_bg_path.setReadOnly(True)
        self.le_bg_path.setToolTip(self.tr(
            "Your own picture for the empty workspace, chosen with Choose Background… "
            "Empty means the built-in background is used."))
        self.le_bg_path.setMinimumWidth(240)
        self._initial_bg_path = ""

        btn_choose_bg = QPushButton(self.tr("Choose Background…"))
        btn_choose_bg.setToolTip(self.tr("Pick a PNG or JPG to use as the application background"))
        btn_choose_bg.clicked.connect(self._choose_background_clicked)

        btn_clear_bg = QPushButton(self.tr("Clear"))
        btn_clear_bg.setToolTip(self.tr("Remove custom background and restore default"))
        btn_clear_bg.clicked.connect(self._clear_background_clicked)

        row_bg_image = QHBoxLayout()
        row_bg_image.setContentsMargins(0, 0, 0, 0)
        row_bg_image.addWidget(self.le_bg_path, 1)
        row_bg_image.addWidget(btn_choose_bg)
        row_bg_image.addWidget(btn_clear_bg)
        w_bg_image = QWidget()
        w_bg_image.setLayout(row_bg_image)

        # ─────────────────────────────────────────────────────────────────────
        # MAIN LAYOUT (SCROLLABLE + RESPONSIVE)
        # ─────────────────────────────────────────────────────────────────────
        root = QVBoxLayout(self)

        # Scroll area prevents clipping on smaller displays
        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        root.addWidget(self._scroll, 1)

        # Content widget inside scroll area
        self._scroll_content = QWidget()
        self._scroll.setWidget(self._scroll_content)

        self._scroll_root = QVBoxLayout(self._scroll_content)
        self._scroll_root.setContentsMargins(0, 0, 0, 0)
        self._scroll_root.setSpacing(0)

        # Row container that will hold either:
        # - two widgets side-by-side
        # - or a single stacked layout on narrow width
        self._cols_layout = QHBoxLayout()
        self._cols_layout.setContentsMargins(0, 0, 0, 0)
        self._cols_layout.setSpacing(0)
        self._scroll_root.addLayout(self._cols_layout)

        # Column wrapper widgets (so we can reflow them responsively)
        self._left_col_widget = QWidget()
        self._right_col_widget = QWidget()

        left_col = QFormLayout(self._left_col_widget)
        right_col = QFormLayout(self._right_col_widget)

        self.left_col = left_col
        self.right_col = right_col

        for f in (left_col, right_col):
            f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
            # Wrap long rows instead of clipping
            f.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            f.setFormAlignment(Qt.AlignmentFlag.AlignTop)
            f.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            f.setHorizontalSpacing(10)
            f.setVerticalSpacing(8)

        # ---- Left column: Paths & Integrations ----
        left_col.addRow(QLabel(self.tr("<b>Paths & Integrations</b>")))

        w = QWidget(); w.setLayout(row_grax)
        left_col.addRow(self.tr("GraXpert executable:"), w)
        left_col.labelForField(w).setToolTip(self.le_graxpert.toolTip())

        w = QWidget(); w.setLayout(row_star)
        left_col.addRow(self.tr("StarNet executable:"), w)
        left_col.labelForField(w).setToolTip(self.le_starnet.toolTip())

        w = QWidget(); w.setLayout(row_astap)
        left_col.addRow(self.tr("ASTAP executable:"), w)
        left_col.labelForField(w).setToolTip(self.le_astap.toolTip())

        w = QWidget(); w.setLayout(row_swap)
        left_col.addRow(self.tr("Undo / history swap folder:"), w)
        left_col.labelForField(w).setToolTip(self.le_swap_workdir.toolTip())
        left_col.addRow(self.chk_low_ram_history)

        left_col.addRow(self.tr("Astrometry.net API key:"), self.le_astrometry)
        left_col.addRow(self.chk_save_shortcuts)
        left_col.addRow(self.chk_confirm_exit)
        left_col.addRow(self.chk_open_all_hdus)
        left_col.addRow(self.chk_asdf_fill)
        row_naming = QHBoxLayout()
        row_naming.setContentsMargins(0, 0, 0, 0)
        row_naming.addWidget(self.chk_smart_view_naming)
        row_naming.addWidget(self.btn_smart_naming)
        row_naming.addStretch(1)
        w_naming = QWidget()
        w_naming.setLayout(row_naming)
        left_col.addRow(w_naming)

        row_theme = QHBoxLayout()
        row_theme.setContentsMargins(0, 0, 0, 0)
        row_theme.addWidget(self.cb_theme, 1)
        row_theme.addWidget(self.btn_theme_custom)
        w_theme = QWidget()
        w_theme.setLayout(row_theme)
        left_col.addRow(self.tr("Theme:"), w_theme)
        left_col.labelForField(w_theme).setToolTip(self.cb_theme.toolTip())

        left_col.addRow(self.tr("Language:"), self.cb_language)
        if sys.platform == "darwin":
            left_col.addRow(self.chk_native_menu_bar)
        left_col.addRow(self.tr("Mouse wheel changes values:"), self.cb_wheel_edits)
        left_col.labelForField(self.cb_wheel_edits).setToolTip(self.cb_wheel_edits.toolTip())

        # ---- Display ----
        left_col.addRow(QLabel(self.tr("<b>Display</b>")))
        left_col.addRow(self.chk_autostretch_24bit)
        left_col.addRow(
            "",
            QLabel(self.tr("• ON  = 24-bit (best gradient smoothness, slower)\n"
                        "• OFF = 12-bit (faster, still high quality)"))
        )
        left_col.addRow(self.chk_follow_linear)
        left_col.addRow(self.chk_smooth_zoom_settle)
        if sys.platform != "win32":
            left_col.addRow(self._touchpad_scroll_label, self.cb_touchpad_scroll)
            left_col.labelForField(self.cb_touchpad_scroll).setToolTip(
                self.cb_touchpad_scroll.toolTip())
        left_col.addRow(self.chk_start_panel)
        left_col.addRow(self.chk_auto_expand_workspace)
        left_col.addRow(self.tr("Background Opacity:"), w_bg_opacity)
        left_col.labelForField(w_bg_opacity).setToolTip(self.slider_bg_opacity.toolTip())
        left_col.addRow(self.tr("Built-in Background:"), self.cb_builtin_bg)
        left_col.addRow(self.tr("Background Image:"), w_bg_image)
        left_col.labelForField(w_bg_image).setToolTip(self.le_bg_path.toolTip())
        self.sp_icon_size = QSpinBox()
        self.sp_icon_size.setRange(16, 64)
        self.sp_icon_size.setSingleStep(4)
        self.sp_icon_size.setSuffix(" px")
        self.sp_icon_size.setToolTip(self.tr(
            "Size of the toolbar icons in pixels (default: 20). Larger icons are easier to see "
            "on a high-resolution screen."))
        left_col.addRow(self.tr("Toolbar Icon Size:"), self.sp_icon_size)

        self.cb_icon_pack = QComboBox()
        self.cb_icon_pack.setToolTip(self.tr(
            "Alternate artwork for the application's icons. "
            "Icons a pack doesn't include keep their default look. "
            "Takes effect after you restart SASpro."
        ))
        btn_icon_pack_folder = QPushButton(self.tr("Open Folder…"))
        btn_icon_pack_folder.setToolTip(self.tr("Add an icon pack by placing its folder here"))
        btn_icon_pack_folder.clicked.connect(self._open_icon_packs_folder)
        row_icon_pack = QHBoxLayout()
        row_icon_pack.setContentsMargins(0, 0, 0, 0)
        row_icon_pack.addWidget(self.cb_icon_pack, 1)
        row_icon_pack.addWidget(btn_icon_pack_folder)
        w_icon_pack = QWidget()
        w_icon_pack.setLayout(row_icon_pack)
        left_col.addRow(self.tr("Icon Pack:"), w_icon_pack)
        left_col.labelForField(w_icon_pack).setToolTip(self.cb_icon_pack.toolTip())

        self.cb_color_space = QComboBox()
        self._color_space_keys = []
        for info in get_color_space_options():
            self._color_space_keys.append(info.key)
            self.cb_color_space.addItem(self._color_space_label(info.key), info.key)
            idx = self.cb_color_space.count() - 1
            self.cb_color_space.setItemData(idx, self._color_space_description(info.key), Qt.ItemDataRole.ToolTipRole)
        self.cb_color_space.setToolTip(self.tr(
            "The color space SASpro assumes your images are in: views are tagged with it and the save "
            "options offer it by default. Change it only if you know your work needs another one."
        ))
        left_col.addRow(self.tr("Working Color Space:"), self.cb_color_space)

        self.cb_viewport_color_mode = QComboBox()
        viewport_mode_keys = [VIEWPORT_MODE_UNMANAGED]
        viewport_mode_keys.extend(info.key for info in get_color_space_options())
        for key in viewport_mode_keys:
            self.cb_viewport_color_mode.addItem(self._viewport_color_mode_label(key), key)
            idx = self.cb_viewport_color_mode.count() - 1
            self.cb_viewport_color_mode.setItemData(
                idx,
                self._viewport_color_mode_description(key),
                Qt.ItemDataRole.ToolTipRole,
            )
        self.cb_viewport_color_mode.setToolTip(self.tr(
            "How image windows convert colors for your screen. Unmanaged shows the values as they are. "
            "If colors look off on a wide-gamut monitor, pick the color space that matches it."
        ))
        left_col.addRow(self.tr("Viewport Color Management:"), self.cb_viewport_color_mode)

        # ---- Pixel Readout (Loupe) ----
        left_col.addRow(QLabel(self.tr("<b>Pixel Readout (Loupe)</b>")))

        self.chk_loupe_info = QCheckBox(self.tr("Show RGB / coordinates in zoom preview"))
        self.chk_loupe_info.setToolTip(self.tr(
            "Show the probed RGB (or K) value and, when a WCS is present,\n"
            "the celestial coordinates inside the Space+click zoom preview."))
        left_col.addRow(self.chk_loupe_info)

        self.sp_loupe_size = QSpinBox()
        self.sp_loupe_size.setRange(121, 601)
        self.sp_loupe_size.setSingleStep(20)
        self.sp_loupe_size.setSuffix(" px")
        self.sp_loupe_size.setToolTip(self.tr(
            "Size of the zoom preview window (default: 161).\n"
            "Bump this up on 4K / 8K displays. Rounded to an odd number."))
        left_col.addRow(self.tr("Zoom Preview Size:"), self.sp_loupe_size)

        self.sp_loupe_patch = QSpinBox()
        self.sp_loupe_patch.setRange(9, 41)
        self.sp_loupe_patch.setSingleStep(2)
        self.sp_loupe_patch.setSuffix(" px")
        self.sp_loupe_patch.setToolTip(self.tr(
            "How many source pixels the preview samples across (default: 17).\n"
            "Smaller = more magnified; larger = wider field. Odd numbers only."))
        left_col.addRow(self.tr("Zoom Sample Window:"), self.sp_loupe_patch)

        self.sp_loupe_font = QSpinBox()
        self.sp_loupe_font.setRange(7, 24)
        self.sp_loupe_font.setSingleStep(1)
        self.sp_loupe_font.setSuffix(" pt")
        self.sp_loupe_font.setToolTip(self.tr(
            "Maximum font size for the readout text (default: 10).\n"
            "Text auto-shrinks to fit the preview width."))
        left_col.addRow(self.tr("Readout Font Size:"), self.sp_loupe_font)

        left_col.addRow(
            "",
            QLabel(self.tr("Changes apply to image views opened afterward."))
        )

        # ---- Acceleration ----
        right_col.addRow(QLabel(self.tr("<b>Acceleration</b>")))

        # Backend/deps/pref/install split into multi-line compact box (much better on small widths)
        self.backend_label = QLabel(self.tr("Backend: {0}").format(current_backend()))

        self.accel_deps_label = QLabel()
        self.accel_deps_label.setTextFormat(Qt.TextFormat.RichText)
        self.accel_deps_label.setStyleSheet("color:#888;")
        self.accel_deps_label.setToolTip(self.tr("Installed acceleration-related Python packages"))
        self.accel_deps_label.setWordWrap(True)
        self.accel_deps_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        # preference combo
        self.cb_accel_pref = QComboBox()
        self._accel_items = [
            (self.tr("Auto (recommended)"), "auto"),
            (self.tr("CUDA (NVIDIA)"), "cuda"),
        ]
 
        # Linux AMD ROCm
        if platform.system() == "Linux":
            self._accel_items.append((self.tr("ROCm (AMD on Linux)"), "rocm"))
 
        # Intel XPU (Windows/Linux)
        if platform.system() in ("Windows", "Linux"):
            self._accel_items.append((self.tr("Intel XPU (Arc/Xe)"), "xpu"))
 
        # DirectML (Windows only)
        if platform.system() == "Windows":
            self._accel_items.append((self.tr("DirectML (Windows AMD/Intel)"), "directml"))
 
        # Apple MPS is handled automatically by runtime_torch for macOS arm64;
        # we surface it here as an explicit option so users can force it.
        if platform.system() == "Darwin" and (
            "arm64" in platform.machine().lower() or "aarch64" in platform.machine().lower()
        ):
            # "mps": accel_installer treats it as auto, which on macOS is what
            # "cuda" did (no NVIDIA there). Stored as "cuda", it reloaded as the
            # CUDA (NVIDIA) row.
            self._accel_items.append((self.tr("Apple Silicon GPU (MPS)"), "mps"))
 
        self._accel_items.append((self.tr("CPU only"), "cpu"))



        self.cb_accel_pref.clear()
        for label, _key in self._accel_items:
            self.cb_accel_pref.addItem(label)
        self.cb_accel_pref.currentIndexChanged.connect(self._accel_pref_changed)

        self.install_accel_btn = QPushButton(self.tr("Install/Repair Hardware Acceleration…"))
        self.install_accel_btn.setToolTip(self.tr(
            "Download and install the PyTorch package for the preference on the left, or repair a "
            "broken install. About 2.5 GB; restart SASpro afterward."))
        accel_pref_tip = self.tr(
            "Which graphics-card support Install/Repair sets up. Auto detects your hardware. Choose "
            "another only if Auto picked the wrong one, then click Install/Repair.")
        self.cb_accel_pref.setToolTip(accel_pref_tip)

        gpu_help_btn = QToolButton()
        gpu_help_btn.setText("?")
        gpu_help_btn.setToolTip(self.tr("If hardware acceleration is still not being used — click for fix steps"))
        gpu_help_btn.clicked.connect(self._show_gpu_accel_fix_help)

        accel_box = QVBoxLayout()
        accel_box.setContentsMargins(0, 0, 0, 0)
        accel_box.setSpacing(6)

        accel_row_top = QHBoxLayout()
        accel_row_top.setContentsMargins(0, 0, 0, 0)
        accel_row_top.addWidget(self.backend_label)
        accel_row_top.addStretch(1)
        accel_row_top.addWidget(gpu_help_btn)

        accel_row_pref = QHBoxLayout()
        accel_row_pref.setContentsMargins(0, 0, 0, 0)
        lbl_accel_pref = QLabel(self.tr("Preference:"))
        lbl_accel_pref.setToolTip(accel_pref_tip)
        accel_row_pref.addWidget(lbl_accel_pref)
        accel_row_pref.addWidget(self.cb_accel_pref, 1)
        accel_row_pref.addWidget(self.install_accel_btn)

        # Where the runtime lives (it is several GB: users short of space on
        # the system drive move it)
        self.lbl_runtime_location = QLabel()
        self.lbl_runtime_location.setStyleSheet("color:#888;")
        self.lbl_runtime_location.setWordWrap(True)
        self.lbl_runtime_location.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.btn_runtime_folder = QPushButton(self.tr("Change Folder…"))
        self.btn_runtime_folder.clicked.connect(self._runtime_change_folder_clicked)
        self.btn_runtime_default = QPushButton(self.tr("Use Default Folder"))
        self.btn_runtime_default.setToolTip(self.tr(
            "Move the hardware acceleration runtime back to SASpro's own data folder."))
        self.btn_runtime_default.clicked.connect(self._runtime_use_default_clicked)
        accel_row_loc = QHBoxLayout()
        accel_row_loc.setContentsMargins(0, 0, 0, 0)
        accel_row_loc.addWidget(self.btn_runtime_folder)
        accel_row_loc.addWidget(self.btn_runtime_default)
        accel_row_loc.addStretch(1)

        accel_box.addLayout(accel_row_top)
        accel_box.addWidget(self.accel_deps_label)
        accel_box.addLayout(accel_row_pref)
        accel_box.addWidget(self.lbl_runtime_location)
        accel_box.addLayout(accel_row_loc)
        self._refresh_runtime_location()

        w_accel = QWidget()
        w_accel.setLayout(accel_box)
        right_col.addRow(w_accel)

        # ---- Right column: AI Models ----
        right_col.addRow(QLabel(self.tr("<b>AI Models</b>")))

        self.lbl_models_status = QLabel(self.tr("Status: (unknown)"))
        self.lbl_models_status.setStyleSheet("color:#888;")
        self.lbl_models_status.setWordWrap(True)
        self.lbl_models_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        right_col.addRow(self.lbl_models_status)

        self.btn_models_update = QPushButton(self.tr("Download/Update Models…"))
        self.btn_models_update.setToolTip(self.tr(
            "Download the Cosmic Clarity AI models (about 2.8 GB), or update them to the latest set. "
            "Sharpening, denoise, Dark Star and other AI tools need them."))
        self.btn_models_update.clicked.connect(self._models_update_clicked)

        self.btn_models_install_zip = QPushButton(self.tr("Install from ZIP…"))
        self.btn_models_install_zip.setToolTip(self.tr(
            "Install the models from a .zip file you downloaded yourself, for example when the "
            "automatic download is blocked."))
        self.btn_models_install_zip.clicked.connect(self._models_install_from_zip_clicked)

        self.btn_models_open_drive = QPushButton(self.tr("Open Drive…"))
        self.btn_models_open_drive.setToolTip(self.tr(
            "Open a download page for the models zip in your web browser: Google Drive (primary or "
            "backup) or the GitHub release. Then use Install from ZIP…"))
        self.btn_models_open_drive.clicked.connect(self._models_open_drive_clicked)

        # Break wide model-buttons row into 2 rows
        models_box = QVBoxLayout()
        models_box.setContentsMargins(0, 0, 0, 0)
        models_box.setSpacing(6)

        # Top row: one big primary action
        row_models_top = QHBoxLayout()
        row_models_top.setContentsMargins(0, 0, 0, 0)
        row_models_top.addWidget(self.btn_models_update, 1)

        # Bottom row: secondary actions side-by-side
        row_models_bottom = QHBoxLayout()
        row_models_bottom.setContentsMargins(0, 0, 0, 0)
        row_models_bottom.addWidget(self.btn_models_open_drive)
        row_models_bottom.addWidget(self.btn_models_install_zip)
        row_models_bottom.addStretch(1)

        # Folder row: where the models live (e.g. a bigger drive, or a folder
        # that already holds them)
        self.btn_models_folder = QPushButton(self.tr("Change Folder…"))
        self.btn_models_folder.setToolTip(self.tr(
            "Keep the AI models in another folder, for example on a drive with more space, or use "
            "a folder that already holds them. Models already installed can move there too."))
        self.btn_models_folder.clicked.connect(self._models_change_folder_clicked)
        self.btn_models_default = QPushButton(self.tr("Use Default Folder"))
        self.btn_models_default.setToolTip(self.tr(
            "Go back to keeping the AI models in SASpro's own data folder."))
        self.btn_models_default.clicked.connect(self._models_use_default_clicked)
        row_models_folder = QHBoxLayout()
        row_models_folder.setContentsMargins(0, 0, 0, 0)
        row_models_folder.addWidget(self.btn_models_folder)
        row_models_folder.addWidget(self.btn_models_default)
        row_models_folder.addStretch(1)

        models_box.addLayout(row_models_top)
        models_box.addLayout(row_models_bottom)
        models_box.addLayout(row_models_folder)

        w_models = QWidget()
        w_models.setLayout(models_box)
        right_col.addRow(w_models)
        # ---- Gaia XP Spectral Library ----
        right_col.addRow(QLabel(self.tr("<b>Gaia XP Spectral Library</b>")))

        self.lbl_gaia_status = QLabel(self.tr("Status: (unknown)"))
        self.lbl_gaia_status.setStyleSheet("color:#888;")
        self.lbl_gaia_status.setWordWrap(True)
        self.lbl_gaia_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        right_col.addRow(self.lbl_gaia_status)

        self.btn_gaia_open = QPushButton(self.tr("Open Gaia Database…"))
        self.btn_gaia_open.setToolTip(self.tr("Manage installed Gaia XP spectral library groups"))
        self.btn_gaia_open.clicked.connect(self._open_gaia_database_clicked)
        right_col.addRow(self.btn_gaia_open)

        # ---- Minor-Body Catalog (asteroids + comets) ----
        # Header kept as an instance attribute so the background update
        # check can append an "Update available" badge to it.
        self.lbl_minorbody_header = QLabel(self.tr("<b>Minor-Body Catalog</b>"))
        self.lbl_minorbody_header.setTextFormat(Qt.TextFormat.RichText)
        right_col.addRow(self.lbl_minorbody_header)

        self.lbl_minorbody_status = QLabel(self.tr("Status: (unknown)"))
        self.lbl_minorbody_status.setStyleSheet("color:#888;")
        self.lbl_minorbody_status.setWordWrap(True)
        self.lbl_minorbody_status.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        right_col.addRow(self.lbl_minorbody_status)

        # Primary action: Download / Update. The MPC catalog refreshes
        # roughly monthly (its element epoch rolls over), so this is a
        # recurring action, not a one-time install — hence it lives in
        # Settings next to the other data-library managers rather than
        # buried in the hunting tool.
        self.btn_minorbody_update = QPushButton(self.tr("Download / Update Catalog"))
        self.btn_minorbody_update.setToolTip(self.tr(
            "Fetch the latest asteroid + comet orbital elements (~350 MB).\n"
            "Only downloads when the published version is newer than what\n"
            "you already have."))
        self.btn_minorbody_update.clicked.connect(
            lambda: self._download_minorbody_clicked(force=False))

        # Secondary actions live behind a ▾ menu so the common case stays
        # a single obvious button.
        self.btn_minorbody_menu = QToolButton()
        self.btn_minorbody_menu.setText("▾")
        self.btn_minorbody_menu.setToolTip(self.tr(
            "More catalog options: force a fresh download, install from a file you downloaded, "
            "or open the releases page or the catalog folder."))
        self.btn_minorbody_menu.setPopupMode(
            QToolButton.ToolButtonPopupMode.InstantPopup)
        _mb_menu = QMenu(self.btn_minorbody_menu)
        _act_force = _mb_menu.addAction(self.tr("Force Re-download…"))
        _act_force.triggered.connect(
            lambda: self._download_minorbody_clicked(force=True))
        _act_install = _mb_menu.addAction(self.tr("Install from Local File…"))
        _act_install.triggered.connect(self._install_minorbody_from_file)
        _mb_menu.addSeparator()
        _act_page = _mb_menu.addAction(self.tr("Open Releases Page…"))
        _act_page.triggered.connect(self._open_minorbody_releases)
        _act_folder = _mb_menu.addAction(self.tr("Open Catalog Folder…"))
        _act_folder.triggered.connect(self._open_minorbody_folder)
        self.btn_minorbody_menu.setMenu(_mb_menu)

        _row_mb = QHBoxLayout()
        _row_mb.setContentsMargins(0, 0, 0, 0)
        _row_mb.addWidget(self.btn_minorbody_update, 1)
        _row_mb.addWidget(self.btn_minorbody_menu)
        _w_mb = QWidget()
        _w_mb.setLayout(_row_mb)
        right_col.addRow(_w_mb)

        # ---- RA/Dec Overlay ----
        right_col.addRow(QLabel(self.tr("<b>WCS + Chart Overlay</b>")))
        self.chk_wcs_enabled = QCheckBox(self.tr("Show RA/Dec grid"))
        self.chk_wcs_enabled.setToolTip(self.tr(
            "Draw RA/Dec grid lines on a plate-solved image when its view's WCS button is on. "
            "Unchecked, the button shows only the chart layers chosen below."))
        right_col.addRow(self.chk_wcs_enabled)

        self.cb_wcs_mode = QComboBox(); self.cb_wcs_mode.addItems([self.tr("Auto"), self.tr("Fixed spacing")])
        self.cb_wcs_unit = QComboBox(); self.cb_wcs_unit.addItems(["deg", "arcmin"])
        wcs_mode_tip = self.tr(
            "Auto picks a round grid spacing that gives up to about 8 lines across the image. "
            "Fixed spacing uses the Step value instead.")
        self.cb_wcs_mode.setToolTip(wcs_mode_tip)
        wcs_step_tip = self.tr(
            "Spacing between grid lines in Fixed spacing mode, for both RA and Dec. "
            "For example 1° for a wide field, 10 arcmin for a small galaxy.")
        self.cb_wcs_unit.setToolTip(self.tr("Unit of the Step value: degrees or arcminutes."))

        self.sp_wcs_step = QDoubleSpinBox()
        self.sp_wcs_step.setDecimals(3)
        self.sp_wcs_step.setRange(0.001, 90.0)
        self.sp_wcs_step.setToolTip(wcs_step_tip)

        def _sync_suffix():
            self.sp_wcs_step.setSuffix(" °" if self.cb_wcs_unit.currentIndex() == 0 else " arcmin")
        _sync_suffix()

        self.cb_wcs_unit.currentIndexChanged.connect(_sync_suffix)
        self.cb_wcs_mode.currentIndexChanged.connect(lambda i: self.sp_wcs_step.setEnabled(i == 1))

        row_wcs = QHBoxLayout()
        row_wcs.setContentsMargins(0, 0, 0, 0)
        lbl_wcs_mode = QLabel(self.tr("Mode:"))
        lbl_wcs_mode.setToolTip(wcs_mode_tip)
        row_wcs.addWidget(lbl_wcs_mode)
        row_wcs.addWidget(self.cb_wcs_mode)
        row_wcs.addSpacing(8)
        lbl_wcs_step = QLabel(self.tr("Step:"))
        lbl_wcs_step.setToolTip(wcs_step_tip)
        row_wcs.addWidget(lbl_wcs_step)
        row_wcs.addWidget(self.sp_wcs_step, 1)
        row_wcs.addWidget(self.cb_wcs_unit)

        _w = QWidget()
        _w.setLayout(row_wcs)
        right_col.addRow(_w)

        # Chart layers drawn with the grid by each view's WCS button: picked
        # one by one in the sky chart's own layer dialog (Layers…), held here
        # until OK like every other setting on this page.
        self._wcs_chart_cfg = None
        self.lbl_wcs_layers = QLabel()
        self.lbl_wcs_layers.setWordWrap(True)
        self.lbl_wcs_layers.setStyleSheet("color: #9aa0aa;")
        self.btn_wcs_layers = QPushButton(self.tr("Layers…"))
        self.btn_wcs_layers.setToolTip(self.tr(
            "Choose the sky chart layers drawn with the RA/Dec grid when a view's\n"
            "WCS button is on: constellations, each deep-sky catalogue, star names,\n"
            "Bayer / Flamsteed, variable and double stars, the ecliptic and the\n"
            "galactic equator -- plus the faintest deep-sky object, label size and\n"
            "line weight."))
        self.btn_wcs_layers.clicked.connect(self._pick_wcs_chart_layers)
        row_layers = QHBoxLayout()
        row_layers.setContentsMargins(0, 0, 0, 0)
        row_layers.addWidget(QLabel(self.tr("Chart layers:")))
        row_layers.addWidget(self.lbl_wcs_layers, 1)
        row_layers.addWidget(self.btn_wcs_layers)
        _wl = QWidget()
        _wl.setLayout(row_layers)
        right_col.addRow(_wl)

        # ---- Updates ----
        right_col.addRow(QLabel(self.tr("<b>Updates</b>")))
        right_col.addRow(self.chk_updates_startup)

        # Split updates URL row into field + buttons rows (avoids giant horizontal line)
        updates_box = QVBoxLayout()
        updates_box.setContentsMargins(0, 0, 0, 0)
        updates_box.setSpacing(6)
        updates_box.addWidget(self.le_updates_url)

        row_updates_btns = QHBoxLayout()
        row_updates_btns.setContentsMargins(0, 0, 0, 0)
        row_updates_btns.addWidget(btn_reset_updates_url)
        row_updates_btns.addWidget(self.btn_check_now)
        row_updates_btns.addStretch(1)
        updates_box.addLayout(row_updates_btns)

        w_updates = QWidget()
        w_updates.setLayout(updates_box)
        right_col.addRow(self.tr("Updates JSON URL:"), w_updates)
        right_col.labelForField(w_updates).setToolTip(self.le_updates_url.toolTip())

        # A row's label explains the same as its control, so hovering either works.
        for form in (left_col, right_col):
            for r in range(form.rowCount()):
                lab = form.itemAt(r, QFormLayout.ItemRole.LabelRole)
                fld = form.itemAt(r, QFormLayout.ItemRole.FieldRole)
                lw = lab.widget() if lab is not None else None
                fw = fld.widget() if fld is not None else None
                if lw is not None and fw is not None and not lw.toolTip() and fw.toolTip():
                    lw.setToolTip(fw.toolTip())

        # ---- Put columns into responsive container (initially)
        self._cols_layout.addWidget(self._left_col_widget, 1)
        self._cols_layout.addSpacing(16)
        self._cols_layout.addWidget(self._right_col_widget, 1)

        # ---- Buttons (fixed at bottom, not inside scroll) ----
        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self
        )
        btns.accepted.connect(self._save_and_accept)
        btns.rejected.connect(self.reject)
        # Help page at the far right of the one bottom row (the Crop layout).
        row_btns = QHBoxLayout()
        row_btns.setContentsMargins(0, 0, 0, 0)
        row_btns.addWidget(btns, 1)
        try:
            from setiastro.saspro.help_support import make_help_button
            row_btns.addWidget(make_help_button("preferences", self), 0,
                               Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        except Exception:
            pass
        root.addLayout(row_btns)

        # Connect accel install button after widget exists
        self.install_accel_btn.clicked.connect(self._install_or_update_accel)

        # Reasonable initial size, clamped to available screen
        self.setSizeGripEnabled(True)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)

        screen = QGuiApplication.primaryScreen()
        if screen:
            avail = screen.availableGeometry()
            w = min(1200, max(900, int(avail.width() * 0.92)))
            h = min(680,  max(680, int(avail.height() * 0.88)))
            self.resize(w, h)
        else:
            self.resize(1200, 680)

        # Initial load
        self.refresh_ui()

        # Apply responsive layout once after widgets are built
        self._layout_mode = None
        self._update_responsive_layout()

    def _open_gaia_database_clicked(self):
        from setiastro.saspro.gaia_database import open_gaia_database_dialog
        dlg = open_gaia_database_dialog(parent=self)
        try:
            dlg.library_changed.connect(self._refresh_gaia_status)
        except Exception:
            pass

    def _refresh_gaia_status(self):
        try:
            from setiastro.saspro.gaia_database import GROUP_DEFS, get_library_dir
            lib_dir = get_library_dir()
            n_installed = sum(
                1 for g in GROUP_DEFS
                if all((lib_dir / f).exists() for f in g.filenames)
            )
            n_partial = sum(
                1 for g in GROUP_DEFS
                if any((lib_dir / f).exists() for f in g.filenames)
                and not all((lib_dir / f).exists() for f in g.filenames)
            )
            total_mb = sum(
                (lib_dir / f).stat().st_size / (1024 * 1024)
                for g in GROUP_DEFS for f in g.filenames
                if (lib_dir / f).exists()
            )
            size_str = f"{total_mb/1024:.1f} GB" if total_mb >= 1024 else f"{total_mb:.0f} MB"

            lines = [self.tr("{0}/{1} groups installed  ·  {2} on disk").format(
                n_installed, len(GROUP_DEFS), size_str)]
            if n_partial:
                lines.append(self.tr("{0} group(s) partially installed").format(n_partial))
            lines.append(self.tr("Location: {0}").format(str(lib_dir)))

            self.lbl_gaia_status.setText("\n".join(lines))
        except Exception as e:
            self.lbl_gaia_status.setText(self.tr("Status: error reading library ({0})").format(e))

    # ------------------------------------------------------------------
    # Minor-body catalog
    # ------------------------------------------------------------------

    def _minorbody_data_dir(self) -> Path:
        """Canonical folder, and persist it so WIMI + Hunter agree."""
        return minorbody_data_dir(self.settings)

    def _refresh_minorbody_status(self):
        """
        Show the installed catalog's version, counts and how stale its
        orbital elements are. The freshness line is the one that matters:
        two-body propagation drifts with the gap from the element epoch,
        so a catalog months old will visibly mis-mark fast movers, and a
        number on screen turns 'the markers are a bit off' into 'oh, it's
        140 days old'.
        """
        try:
            from setiastro.saspro import minorbodycatalog as mbc
        except Exception as e:
            self.lbl_minorbody_status.setText(
                self.tr("Status: catalog module unavailable ({0})").format(e))
            return

        path = self.settings.value(MINORBODY_DB_PATH_KEY, "", type=str)
        if not path:
            # Nothing cached: probe the canonical folder anyway, in case a
            # file is present from a prior version that never wrote the key.
            cand = self._minorbody_data_dir() / mbc.DEFAULT_DB_BASENAME
            path = str(cand) if cand.is_file() else ""

        if not path or not Path(path).is_file():
            self.lbl_minorbody_status.setText(
                self.tr("Not installed — click Download / Update Catalog."))
            return

        p = Path(path)
        lines = []
        manifest_path = p.parent / mbc.DEFAULT_MANIFEST_BASENAME
        manifest = mbc.load_local_manifest(manifest_path)
        if manifest is not None:
            lines.append(self.tr("Version {0} — {1:,} asteroids, {2:,} comets").format(
                manifest.version, manifest.counts_asteroids, manifest.counts_comets))
            # Manifest schema v2 carries epoch-freshness stats; show them
            # when present, without hard-depending on them.
            try:
                fresh = (manifest.raw or {}).get("epoch_freshness", {})
                ast = fresh.get("asteroids", {})
                med = ast.get("median_days")
                if med is not None:
                    age_txt = (self.tr("{0:.1f} yr").format(med / 365.25) if med >= 400
                               else self.tr("{0:.0f} days").format(med))
                    note = ""
                    if med > 180:
                        note = self.tr("  — consider updating")
                    lines.append(self.tr(
                        "Asteroid elements ~{0} old{1}").format(age_txt, note))
            except Exception:
                pass
        else:
            lines.append(self.tr("Installed: {0}").format(p.name))

        try:
            size_mb = p.stat().st_size / (1024 * 1024)
            lines.append(self.tr("{0:.0f} MB  ·  {1}").format(size_mb, str(p.parent)))
        except Exception:
            lines.append(str(p.parent))

        self.lbl_minorbody_status.setText("\n".join(lines))

    def _set_minorbody_db_path(self, db_path: str):
        """Persist the resolved DB path + folder for every tool to find."""
        self.settings.setValue(MINORBODY_DB_PATH_KEY, db_path)
        try:
            self.settings.setValue(MINORBODY_DATA_DIR_KEY, str(Path(db_path).parent))
        except Exception:
            pass
        self.settings.sync()

    def _download_minorbody_clicked(self, force: bool = False):
        from PyQt6.QtWidgets import QMessageBox
        from PyQt6.QtCore import QEventLoop

        data_dir = self._minorbody_data_dir()

        self.btn_minorbody_update.setEnabled(False)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)

        dlg = QProgressDialog(
            self.tr("Downloading minor-body catalog…\n"
                    "This may take a minute (~350 MB)."),
            "", 0, 0, self)
        dlg.setWindowTitle(self.tr("Minor-Body Catalog"))
        dlg.setWindowModality(Qt.WindowModality.ApplicationModal)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.setCancelButton(None)
        dlg.show()

        result = {"ok": False, "db_path": "", "version": "",
                  "ast": 0, "com": 0, "error": ""}
        loop = QEventLoop()

        def _on_ok(db_path, version, ast, com):
            result.update(ok=True, db_path=db_path, version=version,
                          ast=ast, com=com)
            loop.quit()

        def _on_fail(msg):
            result.update(ok=False, error=msg)
            loop.quit()

        worker = MinorBodyDownloadWorker(data_dir, force_refresh=force, parent=self)
        worker.finished_ok.connect(_on_ok)
        worker.failed.connect(_on_fail)
        worker.finished.connect(loop.quit)
        worker.start()
        loop.exec()

        dlg.close()
        QApplication.restoreOverrideCursor()
        self.btn_minorbody_update.setEnabled(True)

        if not result["ok"]:
            self._refresh_minorbody_status()
            from setiastro.saspro import minorbodycatalog as mbc
            choice = ask_action(
                self, self.tr("Minor-Body Catalog Error"),
                self.tr("Failed to download minor-body catalog:\n{0}").format(
                    result["error"] or self.tr("Unknown error.")), [
                    Action("retry", self.tr("Try Again"), "recommended",
                           self.tr("Downloads the catalog again.")),
                    Action("file", self.tr("Install from Local File…"), "advanced",
                           self.tr("Installs a .sqlite you already downloaded.")),
                    Action("page", self.tr("Open Releases Page"), "advanced",
                           self.tr("For an SSL error (common on macOS): download '{0}' in "
                                   "your browser, then choose Install from Local File."
                                   ).format(mbc.DEFAULT_DB_BASENAME)),
                ], icon="error")
            if choice == "retry":
                QTimer.singleShot(0, lambda: self._download_minorbody_clicked(force))
            elif choice == "file":
                QTimer.singleShot(0, self._install_minorbody_from_file)
            elif choice == "page":
                try:
                    webbrowser.open(mbc.RELEASES_PAGE_URL)
                except Exception:
                    pass
            return

        self._set_minorbody_db_path(result["db_path"])
        self._refresh_minorbody_status()
        QMessageBox.information(
            self, self.tr("Minor-Body Catalog"),
            self.tr("Catalog ready.\nVersion: {0}\nAsteroids: {1:,}\n"
                    "Comets: {2:,}").format(
                        result["version"], result["ast"], result["com"]))

    def _install_minorbody_from_file(self):
        from PyQt6.QtWidgets import QMessageBox, QFileDialog
        from setiastro.saspro import minorbodycatalog as mbc

        src_path, _ = QFileDialog.getOpenFileName(
            self, self.tr("Select minor-body SQLite file"), "",
            self.tr("SQLite databases (*.sqlite *.db);;All files (*)"))
        if not src_path:
            return

        data_dir = self._minorbody_data_dir()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            db_path, manifest = mbc.install_local_db_file(
                src_path=Path(src_path), data_dir=data_dir)
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            self._refresh_minorbody_status()
            if ask_action(
                    self, self.tr("Minor-Body Catalog Error"),
                    self.tr("Failed to install minor-body catalog:\n{0}").format(exc), [
                        Action("again", self.tr("Choose Another File…"), "recommended",
                               self.tr("Opens the file picker again.")),
                    ], icon="error") == "again":
                QTimer.singleShot(0, self._install_minorbody_from_file)
            return
        finally:
            QApplication.restoreOverrideCursor()

        self._set_minorbody_db_path(str(db_path))
        self._refresh_minorbody_status()
        QMessageBox.information(
            self, self.tr("Minor-Body Catalog"),
            self.tr("Catalog installed from local file.\nVersion: {0}\n"
                    "Asteroids: {1:,}\nComets: {2:,}").format(
                        manifest.version, manifest.counts_asteroids,
                        manifest.counts_comets))

    def _sync_wcs_layers_label(self):
        cfg = self._wcs_chart_cfg
        if cfg is None:
            self.lbl_wcs_layers.setText(self.tr("unavailable"))
            self.btn_wcs_layers.setEnabled(False)
            return
        from setiastro.saspro.skychart_engine import wcs_overlay_summary
        txt = wcs_overlay_summary(cfg)
        self.lbl_wcs_layers.setText(txt)
        self.lbl_wcs_layers.setToolTip(txt)

    def _pick_wcs_chart_layers(self):
        """The sky chart's layer dialog, for the image views' WCS overlay."""
        if self._wcs_chart_cfg is None:
            return
        from setiastro.saspro.skychart_engine import (
            WCS_OVERLAY_DEFAULTS, WCS_OVERLAY_OPTION_DEFAULTS)
        from setiastro.saspro.skychart_ui import OverlayLayersDialog
        cfg = self._wcs_chart_cfg
        dlg = OverlayLayersDialog(
            cfg["layers"], self,
            title=self.tr("WCS Overlay Chart Layers"),
            note=self.tr("Drawn with the RA/Dec grid when a view's WCS button is on. "
                         "The photograph already shows the stars, nebulae and Milky Way, "
                         "so those are labelled, never painted."),
            defaults=WCS_OVERLAY_DEFAULTS,
            options={k: cfg[k] for k in WCS_OVERLAY_OPTION_DEFAULTS},
            option_defaults=WCS_OVERLAY_OPTION_DEFAULTS)
        try:
            if dlg.exec() == QDialog.DialogCode.Accepted:
                cfg["layers"] = dlg.layers()
                cfg.update(dlg.options())
                self._sync_wcs_layers_label()
        finally:
            dlg.deleteLater()

    def _open_minorbody_releases(self):
        from PyQt6.QtWidgets import QMessageBox
        from setiastro.saspro import minorbodycatalog as mbc
        QMessageBox.information(
            self, self.tr("Manual Download"),
            self.tr("Your browser will open the SASpro minor-body releases page.\n\n"
                    "Download the '{0}' asset from the latest release, then use\n"
                    "▾ → Install from Local File.").format(mbc.DEFAULT_DB_BASENAME))
        try:
            webbrowser.open(mbc.RELEASES_PAGE_URL)
        except Exception:
            pass

    def _open_icon_packs_folder(self):
        folder = user_packs_dir()
        try:
            folder.mkdir(parents=True, exist_ok=True)
            if sys.platform.startswith("win"):
                os.startfile(str(folder))  # noqa: S606
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(folder)])
            else:
                subprocess.Popen(["xdg-open", str(folder)])
        except Exception:
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.information(self, self.tr("Icon Packs Folder"), str(folder))

    def _refresh_icon_packs(self):
        """List installed packs, keeping a selected pack even if it has been removed."""
        selected = get_saved_icon_pack()
        self.cb_icon_pack.clear()
        self.cb_icon_pack.addItem(self.tr("Default"), DEFAULT_PACK)
        names = list(available_icon_packs())
        if selected != DEFAULT_PACK and selected not in names:
            names.append(selected)
        for name in names:
            self.cb_icon_pack.addItem(name, name)
        self.cb_icon_pack.setCurrentIndex(self.cb_icon_pack.findData(selected))

    def _open_minorbody_folder(self):
        folder = self._minorbody_data_dir()
        try:
            if sys.platform.startswith("win"):
                os.startfile(str(folder))  # noqa: S606
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(folder)])
            else:
                subprocess.Popen(["xdg-open", str(folder)])
        except Exception:
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.information(
                self, self.tr("Catalog Folder"), str(folder))

    def _start_minorbody_update_check(self):
        """
        Kick off the background version check, unless one is already
        running or there is nothing installed to compare against (the
        status line already says "not installed" in that case, so a badge
        would be noise).
        """
        if getattr(self, "_mb_check_thread", None) is not None:
            if self._mb_check_thread.isRunning():
                return
        if not self.settings.value(MINORBODY_DB_PATH_KEY, "", type=str):
            cand = self._minorbody_data_dir()
            try:
                from setiastro.saspro import minorbodycatalog as mbc
                if not (cand / mbc.DEFAULT_DB_BASENAME).is_file():
                    return
            except Exception:
                return
        self._mb_check_thread = MinorBodyUpdateCheckWorker(
            self._minorbody_data_dir(), parent=self)
        self._mb_check_thread.result.connect(self._on_minorbody_update_check)
        self._mb_check_thread.finished.connect(self._mb_check_thread.deleteLater)

        def _clear():
            self._mb_check_thread = None
        self._mb_check_thread.finished.connect(_clear)
        self._mb_check_thread.start()

    def _on_minorbody_update_check(self, available: bool,
                                   remote_ver: str, local_ver: str):
        if available:
            self.lbl_minorbody_header.setText(self.tr(
                "<b>Minor-Body Catalog</b> "
                "<span style='color:#e0a030;'>— Update available ({0})</span>"
            ).format(remote_ver))
            self.lbl_minorbody_header.setToolTip(self.tr(
                "Installed: {0}   Available: {1}\n"
                "Click Download / Update Catalog to get it.").format(
                    local_ver or self.tr("unknown"), remote_ver))
            # A subtle nudge on the button itself, so someone who scrolled
            # past the header still sees there is something to do.
            self.btn_minorbody_update.setText(
                self.tr("Download / Update Catalog  ⬤"))
        else:
            self.lbl_minorbody_header.setText(self.tr("<b>Minor-Body Catalog</b>"))
            self.lbl_minorbody_header.setToolTip("")
            self.btn_minorbody_update.setText(self.tr("Download / Update Catalog"))

    def showEvent(self, event):
        super().showEvent(event)
        self._update_responsive_layout()
        # Fire-and-forget: check for a newer catalog whenever Settings
        # opens. Non-blocking, silent on failure — see the worker.
        try:
            self._start_minorbody_update_check()
        except Exception:
            pass


    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_responsive_layout()


    def _update_responsive_layout(self):
        """
        Reflow columns based on current dialog width:
        - wide: left + right columns side-by-side
        - narrow: stack right column under left column
        """
        # Tune threshold as needed; ~1180 works well for your control density
        narrow = self.width() < 1180
        mode = "stacked" if narrow else "two_col"

        if getattr(self, "_layout_mode", None) == mode:
            return
        self._layout_mode = mode

        # Clear current contents of _cols_layout without destroying widgets
        while self._cols_layout.count():
            item = self._cols_layout.takeAt(0)
            # intentionally no deleteLater; widgets/layouts are reused

        if narrow:
            stack = QVBoxLayout()
            stack.setContentsMargins(0, 0, 0, 0)
            stack.setSpacing(12)
            stack.addWidget(self._left_col_widget)
            stack.addWidget(self._right_col_widget)
            stack.addStretch(1)
            self._cols_layout.addLayout(stack, 1)
        else:
            self._cols_layout.addWidget(self._left_col_widget, 1)
            self._cols_layout.addSpacing(16)
            self._cols_layout.addWidget(self._right_col_widget, 1)

    def _color_space_label(self, key: str) -> str:
        if key == "DisplayP3":
            return self.tr("Display P3")
        if key == "AdobeRGB":
            return self.tr("Adobe RGB (1998)")
        if key == "ProPhotoRGB":
            return self.tr("ProPhoto RGB")
        if key == "sRGB":
            return self.tr("sRGB")
        return str(key)

    def _color_space_description(self, key: str) -> str:
        if key == "DisplayP3":
            return self.tr("Wide-gamut color space with D65 white point and P3 primaries.")
        if key == "AdobeRGB":
            return self.tr("Wide-gamut photography color space using Adobe RGB (1998) primaries.")
        if key == "ProPhotoRGB":
            return self.tr("Very wide-gamut color space for professional color workflows.")
        if key == "sRGB":
            return self.tr("Standard RGB color space for web sharing and broad compatibility.")
        return str(key)

    def _viewport_color_mode_label(self, key: str) -> str:
        if key == VIEWPORT_MODE_UNMANAGED:
            return self.tr("Unmanaged (Legacy)")
        if key in COLOR_SPACES:
            return self._color_space_label(key)
        return str(key)

    def _viewport_color_mode_description(self, key: str) -> str:
        if key == VIEWPORT_MODE_UNMANAGED:
            return self.tr("Legacy viewport rendering. RGB values are sent to Qt without color profile tagging or conversion.")
        if key in COLOR_SPACES:
            return self.tr(
                "Convert temporary viewport images from the working color space to {target} before display."
            ).format(target=self._color_space_label(key))
        return str(key)

    def _missing_profile_message(self, key: str) -> str:
        info = COLOR_SPACES.get(key)
        names = ", ".join(info.profile_names[:4]) if info is not None else str(key)
        dirs = "\n".join(f"- {path}" for path in get_profile_search_directories())
        return self.tr(
            "{profile} ICC profile was not found.\n\n"
            "Expected names include: {names}\n\n"
            "SASpro checks these locations:\n{dirs}\n\n"
            "Display and export tagging will fall back to sRGB until the profile is installed."
        ).format(profile=self._color_space_label(key), names=names, dirs=dirs)

    def _models_open_drive_clicked(self):
        PRIMARY_FOLDER = "https://drive.google.com/drive/folders/1-fktZb3I9l-mQimJX2fZAmJCBj_t0yAF?usp=drive_link"
        BACKUP_FOLDER  = "https://drive.google.com/drive/folders/1j46RV6touQtOmtxkhdFWGm_LQKwEpTl9?usp=drive_link"
        GITHUB_RELEASE = "https://github.com/setiastro/setiastrosuitepro/releases/tag/benchmarkFIT"

        menu = QMenu(self)
        act_primary = menu.addAction(self.tr("Primary (Google Drive)"))
        act_backup  = menu.addAction(self.tr("Backup (Google Drive)"))
        menu.addSeparator()
        act_gh      = menu.addAction(self.tr("GitHub Release Page (no quota limit)"))

        chosen = menu.exec(self.btn_models_open_drive.mapToGlobal(self.btn_models_open_drive.rect().bottomLeft()))
        if chosen == act_primary:
            webbrowser.open(PRIMARY_FOLDER)
        elif chosen == act_backup:
            webbrowser.open(BACKUP_FOLDER)
        elif chosen == act_gh:
            webbrowser.open(GITHUB_RELEASE)

    def start_models_update(self):
        self._models_update_clicked()

    def _models_install_from_zip_clicked(self):
        if self._setup_is_installing("models"):
            return
        from PyQt6.QtWidgets import QFileDialog, QMessageBox, QProgressDialog
        from PyQt6.QtCore import Qt, QThread
        import os

        zip_path, _ = QFileDialog.getOpenFileName(
            self,
            self.tr("Select models ZIP"),
            "",
            self.tr("ZIP files (*.zip);;All files (*)")
        )
        if not zip_path:
            return

        if not os.path.exists(zip_path):
            QMessageBox.warning(self, self.tr("Models"), self.tr("File not found."))
            return

        self.btn_models_update.setEnabled(False)
        self.btn_models_install_zip.setEnabled(False)

        pd = QProgressDialog(self.tr("Preparing…"), self.tr("Cancel"), 0, 0, self)
        pd.setWindowTitle(self.tr("Installing Models"))
        pd.setWindowModality(Qt.WindowModality.ApplicationModal)
        pd.setAutoClose(True)
        pd.setMinimumDuration(0)
        pd.show()

        from setiastro.saspro.model_workers import ModelsInstallZipWorker

        self._models_thread = QThread(self)
        self._models_worker = ModelsInstallZipWorker(zip_path)
        self._models_worker.moveToThread(self._models_thread)

        self._models_thread.started.connect(self._models_worker.run, Qt.ConnectionType.QueuedConnection)
        self._models_worker.progress.connect(pd.setLabelText, Qt.ConnectionType.QueuedConnection)

        def _cancel():
            if self._models_thread.isRunning():
                self._models_thread.requestInterruption()
        pd.canceled.connect(_cancel, Qt.ConnectionType.QueuedConnection)

        def _done(ok: bool, msg: str):
            pd.reset()
            pd.deleteLater()

            self._models_thread.quit()
            self._models_thread.wait()

            self.btn_models_update.setEnabled(True)
            self.btn_models_install_zip.setEnabled(True)
            self._refresh_models_status()

            if ok:
                QMessageBox.information(self, self.tr("Models"), self.tr("✅ {0}").format(msg))
            elif "cancel" in str(msg).lower():
                QMessageBox.warning(self, self.tr("Models"), self.tr("❌ {0}").format(msg))
            else:
                self._offer_models_fix(msg, from_zip=True)

        self._models_worker.finished.connect(_done, Qt.ConnectionType.QueuedConnection)
        self._models_thread.finished.connect(self._models_worker.deleteLater, Qt.ConnectionType.QueuedConnection)
        self._models_thread.finished.connect(self._models_thread.deleteLater, Qt.ConnectionType.QueuedConnection)

        self._models_thread.start()

    def _offer_models_fix(self, msg: str, *, from_zip: bool):
        """A models install failed: offer the other route, or the same again."""
        retry = (Action("zip", self.tr("Choose Another ZIP…"), "recommended",
                        self.tr("Installs the models from another ZIP file."))
                 if from_zip else
                 Action("download", self.tr("Try Again"), "recommended",
                        self.tr("Downloads the models again.")))
        other = (Action("download", self.tr("Download Instead"), "advanced",
                        self.tr("Downloads the models (about 2.8 GB)."))
                 if from_zip else
                 Action("zip", self.tr("Install from ZIP…"), "advanced",
                        self.tr("Installs a models ZIP you already downloaded.")))
        choice = ask_action(self, self.tr("Models"), self.tr("❌ {0}").format(msg),
                            [retry, other], icon="error")
        if choice == "download":
            QTimer.singleShot(0, self._models_update_clicked)
        elif choice == "zip":
            QTimer.singleShot(0, self._models_install_from_zip_clicked)

    def _models_update_clicked(self):
        from PyQt6.QtWidgets import QMessageBox, QProgressDialog
        from PyQt6.QtCore import Qt, QThread

        if self._setup_is_installing("models"):
            return
        self.btn_models_update.setEnabled(False)
        self.btn_models_install_zip.setEnabled(False)  # optional but nice consistency

        pd = QProgressDialog(self.tr("Preparing…"), self.tr("Cancel"), 0, 0, self)
        pd.setWindowTitle(self.tr("Updating Models"))
        pd.setWindowModality(Qt.WindowModality.ApplicationModal)
        pd.setAutoClose(True)
        pd.setMinimumDuration(0)
        pd.show()

        from setiastro.saspro.model_workers import make_models_download_worker

        self._models_thread = QThread(self)

        # Define callbacks BEFORE passing them into the worker
        def should_cancel():
            return self._models_thread.isInterruptionRequested()

        def _cancel():
            if self._models_thread.isRunning():
                self._models_thread.requestInterruption()

        self._models_worker = make_models_download_worker(should_cancel)
        self._models_worker.moveToThread(self._models_thread)

        self._models_thread.started.connect(self._models_worker.run, Qt.ConnectionType.QueuedConnection)
        self._models_worker.progress.connect(pd.setLabelText, Qt.ConnectionType.QueuedConnection)
        pd.canceled.connect(_cancel, Qt.ConnectionType.QueuedConnection)

        def _done(ok: bool, msg: str):
            pd.reset()
            pd.deleteLater()

            self._models_thread.quit()
            self._models_thread.wait()

            self.btn_models_update.setEnabled(True)
            self.btn_models_install_zip.setEnabled(True)
            self._refresh_models_status()

            if ok:
                QMessageBox.information(self, self.tr("Models"), self.tr("✅ {0}").format(msg))
            elif "cancel" in str(msg).lower():
                QMessageBox.warning(self, self.tr("Models"), self.tr("❌ {0}").format(msg))
            else:
                self._offer_models_fix(msg, from_zip=False)

        self._models_worker.finished.connect(_done, Qt.ConnectionType.QueuedConnection)
        self._models_thread.finished.connect(self._models_worker.deleteLater, Qt.ConnectionType.QueuedConnection)
        self._models_thread.finished.connect(self._models_thread.deleteLater, Qt.ConnectionType.QueuedConnection)

        self._models_thread.start()

    def _refresh_models_status(self):
        from setiastro.saspro.model_manager import (
            read_installed_manifest, models_root, models_root_is_custom, core_model_count,
        )
        import os

        m = read_installed_manifest()
        models_dir = models_root()
        custom = models_root_is_custom()
        btn_default = getattr(self, "btn_models_default", None)
        if btn_default is not None:
            btn_default.setVisible(custom)
        loc = (self.tr("Location: {0} (your folder)") if custom
               else self.tr("Location: {0}")).format(models_dir)

        if custom and not os.path.isdir(models_dir):
            self.lbl_models_status.setText("\n".join([
                self.tr("Status: folder not found (is its drive connected?)"), loc]))
            return

        have, need = core_model_count(models_dir)
        if have == 0:
            self.lbl_models_status.setText("\n".join([self.tr("Status: not installed"), loc]))
            return
        if have < need:
            self.lbl_models_status.setText("\n".join([
                self.tr("Status: incomplete ({0} of {1} core model files)").format(have, need), loc]))
            return

        src = (m.get("source") or "").strip()
        ref = (m.get("source_ref") or "").strip()
        sha = (m.get("sha256") or "").strip()

        if not src:
            src = "google_drive" if m.get("file_id") else (m.get("source") or "unknown")
        if not ref:
            ref = (m.get("file_id") or m.get("file") or "").strip()

        src_label = {
            "google_drive": "Google Drive",
            "http": "GitHub/HTTP",
            "manual_zip": "Manual ZIP",
        }.get(src, src or "Unknown")

        lines = [self.tr("Status: installed"), loc]

        if ref:
            lines.append(self.tr("Source: {0}").format(src_label))
            lines.append(self.tr("Ref: {0}").format(ref))

        if sha:
            lines.append(self.tr("SHA256: {0}").format(sha[:12] + "…"))

        # Check walking noise supplement separately (files on disk, not in manifest)
        walking_files = [
            "deep_denoise_mono_AI4_1w.pth",
            "deep_denoise_color_AI4_1w.pth",
        ]
        walking_present = all(
            os.path.exists(os.path.join(models_dir, f)) for f in walking_files
        )
        if walking_present:
            lines.append(self.tr("Walking Noise models: ✅ installed"))
        else:
            lines.append(self.tr("Walking Noise models: — not installed"))

        # Check aberration correction model
        from setiastro.saspro.model_manager import check_correct_model_available
        # Check V1 aberration correction model
        correct_v1_on_disk = os.path.exists(os.path.join(models_dir, "deep_correct_stellar_AI4.pth"))
        if correct_v1_on_disk:
            lines.append(self.tr("Aberration Correction V1 model: ✅ installed"))
        else:
            lines.append(self.tr("Aberration Correction V1 model: — not installed"))

        # Check V2 aberration correction model
        from setiastro.saspro.model_manager import check_correct_v2_model_available
        correct_v2_on_disk = os.path.exists(os.path.join(models_dir, "deep_correct_stellar_V2_AI4.pth"))
        if correct_v2_on_disk:
            lines.append(self.tr("Aberration Correction V2 model: ✅ installed"))
        else:
            correct_v2_available = check_correct_v2_model_available()
            if correct_v2_available:
                lines.append(self.tr("Aberration Correction V2 model: — not installed (available — click Download/Update Models)"))
            else:
                lines.append(self.tr("Aberration Correction V2 model: — not yet released"))

        self.lbl_models_status.setText("\n".join(lines))
        self.lbl_models_status.setStyleSheet("color:#888;")

    # ---- AI models folder: Change Folder… / Use Default Folder ----
    @staticmethod
    def _size_text(n: int | None) -> str:
        if n is None:
            return "?"
        x = float(n)
        for unit in ("B", "KB", "MB", "GB"):
            if x < 1024:
                return f"{x:.0f} {unit}" if unit in ("B", "KB") else f"{x:.1f} {unit}"
            x /= 1024
        return f"{x:.1f} TB"

    def _models_buttons_enabled(self, on: bool):
        for name in ("btn_models_update", "btn_models_install_zip",
                     "btn_models_folder", "btn_models_default"):
            b = getattr(self, name, None)
            if b is not None:
                b.setEnabled(on)

    def _models_change_folder_clicked(self):
        if self._setup_is_installing("models"):
            return
        from setiastro.saspro.model_manager import models_root, find_models_folder
        picked = QFileDialog.getExistingDirectory(
            self, self.tr("Choose a Folder for the AI Models"), models_root())
        if not picked:
            return
        self._models_switch_to(find_models_folder(picked), to_default=False)

    def _models_use_default_clicked(self):
        if self._setup_is_installing("models"):
            return
        from setiastro.saspro.model_manager import default_models_root
        self._models_switch_to(Path(default_models_root()), to_default=True)

    def _models_switched_message(self, new: Path) -> str:
        from setiastro.saspro.model_manager import core_model_count
        msg = self.tr("SASpro now keeps the AI models in {0}.").format(new)
        have, need = core_model_count(new)
        if have < need:
            msg += "\n\n" + self.tr(
                "That folder does not hold all the Cosmic Clarity models yet. Click "
                "Download/Update Models… to install them there.")
        return msg

    def _models_switch_to(self, new: Path, *, to_default: bool):
        """Point SASpro at another models folder, offering to move the models
        already installed. The move copies first, switches only once every
        file is across, then deletes the old copies."""
        from PyQt6.QtWidgets import QMessageBox
        from setiastro.saspro import model_manager as mm
        from setiastro.saspro.data_locations import (
            same_folder, same_or_nested, folder_is_writable, free_bytes,
        )
        title = self.tr("AI Models Folder")
        cur, new = Path(mm.models_root()), Path(new)
        target = None if to_default else new

        if same_folder(cur, new):
            QMessageBox.information(self, title, self.tr(
                "SASpro already keeps the AI models in this folder."))
            return
        if same_or_nested(cur, new):
            QMessageBox.warning(self, title, self.tr(
                "Choose a folder that is not inside the current models folder and does not "
                "contain it.\n\nCurrent folder: {0}").format(cur))
            return
        if not folder_is_writable(new):
            QMessageBox.warning(self, title, self.tr(
                "SASpro cannot write to {0}. Choose another folder, or check its "
                "permissions.").format(new))
            return

        plan = mm.plan_models_move(cur, new)
        n_old = len(plan["copy"]) + len(plan["dup"]) + len(plan["conflict"])
        if n_old == 0:
            # Nothing installed in the current folder: just switch.
            mm.set_models_root(target)
            self._refresh_models_status()
            QMessageBox.information(self, title, self._models_switched_message(new))
            return

        size = self._size_text(plan["copy_bytes"])
        free = free_bytes(new)
        room = free is None or free > plan["copy_bytes"] + 200 * 1024 * 1024
        details = [self.tr("From: {0}").format(cur), self.tr("To: {0}").format(new),
                   self.tr("Files to copy: {0} ({1})").format(len(plan["copy"]), size)]
        if plan["dup"]:
            details.append(self.tr("Files the new folder already has (they will be deleted from "
                                   "the old folder, not copied): {0}").format(len(plan["dup"])))
        if plan["conflict"]:
            details.append(self.tr("Files that differ from the copies in the new folder (the new "
                                   "folder's copies are used, the old ones stay where they "
                                   "are): {0}").format(len(plan["conflict"])))
        if not room:
            details.append(self.tr("Free space in the new folder: {0}, not enough to copy "
                                   "{1}").format(self._size_text(free), size))

        actions = []
        if room:
            actions.append(Action(
                "move", self.tr("Move the Models There"), "recommended",
                self.tr("Copies the models to the new folder, switches to it, then deletes them "
                        "from the old one. Nothing is deleted unless every file copies.")))
        actions.append(Action(
            "use", self.tr("Switch Without Moving"), "advanced",
            self.tr("Switches to the new folder without copying anything. The models in the "
                    "old folder stay where they are.")))
        choice = ask_action(
            self, title,
            self.tr("The models already installed can move to the new folder too, so "
                    "they are not kept twice."),
            actions, details="\n".join(details), icon="question")
        if choice == "use":
            mm.set_models_root(target)
            self._refresh_models_status()
            QMessageBox.information(self, title, self._models_switched_message(new))
        elif choice == "move":
            self._models_move_start(cur, new, plan, target)

    def _models_move_start(self, cur: Path, new: Path, plan: dict, target):
        from setiastro.saspro.model_workers import ModelsMoveWorker
        self._models_buttons_enabled(False)
        pd = QProgressDialog(self.tr("Preparing…"), self.tr("Cancel"), 0, 0, self)
        pd.setWindowTitle(self.tr("Moving AI Models"))
        pd.setWindowModality(Qt.WindowModality.ApplicationModal)
        pd.setAutoClose(False)
        pd.setAutoReset(False)
        pd.setMinimumDuration(0)
        pd.setMinimumWidth(480)
        pd.show()

        th = QThread()                     # parent=None, as SASpro's workers are
        wk = ModelsMoveWorker(plan)
        wk.moveToThread(th)
        self._models_move_thread, self._models_move_worker = th, wk
        th.started.connect(wk.run, Qt.ConnectionType.QueuedConnection)
        wk.progress.connect(pd.setLabelText, Qt.ConnectionType.QueuedConnection)
        pd.canceled.connect(lambda: th.requestInterruption())

        def _done(ok: bool, msg: str):
            pd.reset()
            pd.deleteLater()
            th.quit()
            th.wait()
            self._models_move_thread = self._models_move_worker = None
            self._models_buttons_enabled(True)
            self._models_move_finished(ok, msg, cur, new, plan, target)

        wk.finished.connect(_done, Qt.ConnectionType.QueuedConnection)
        th.finished.connect(wk.deleteLater)
        th.finished.connect(th.deleteLater)
        th.start()

    def _models_move_finished(self, ok: bool, msg: str, cur: Path, new: Path, plan: dict, target):
        from PyQt6.QtWidgets import QMessageBox
        from setiastro.saspro import model_manager as mm
        title = self.tr("AI Models Folder")
        if not ok:
            if "cancel" in msg.lower():
                QMessageBox.information(self, title, self.tr(
                    "Move cancelled. Nothing changed: the models are still in {0}.").format(cur))
            else:
                QMessageBox.warning(self, title, self.tr(
                    "The models could not be copied: {0}\n\nNothing changed: SASpro still "
                    "uses {1}.").format(msg, cur))
            return
        mm.set_models_root(target)
        n_paths = self._retarget_stored_model_paths(cur, new)
        failed = mm.delete_moved_models(plan, cur)
        print(f"[Models] moved to {new}: {len(plan['copy'])} copied, {len(plan['dup'])} "
              f"already there, {len(plan['conflict'])} left in {cur}; "
              f"{n_paths} saved paths updated; {len(failed)} could not be deleted")
        self._refresh_models_status()
        lines = [self.tr("Moved the AI models to {0}.").format(new)]
        if plan["conflict"]:
            lines.append(self.tr(
                "Files that differ from the copies already in the new folder: {0}. SASpro uses "
                "the new folder's copies; the old ones are still in {1}.").format(
                    len(plan["conflict"]), cur))
        if failed:
            lines.append(self.tr(
                "Files that could not be deleted from the old folder, perhaps because they are "
                "in use: {0}. You can delete them yourself from {1}.").format(len(failed), cur))
        QMessageBox.information(self, title, "\n\n".join(lines))

    def _retarget_stored_model_paths(self, old: Path, new: Path) -> int:
        """Saved settings that name a file in the old models folder (the
        discontinued SyQon installs did) now name the same file in the new one."""
        old_n = os.path.normcase(os.path.abspath(str(old))).rstrip("\\/") + os.sep
        n = 0
        for k in self.settings.allKeys():
            v = self.settings.value(k)
            if not isinstance(v, str) or not os.path.isabs(v):
                continue
            full = os.path.abspath(v)
            if os.path.normcase(full).startswith(old_n):
                self.settings.setValue(k, str(Path(new) / full[len(old_n):]))
                n += 1
        if n:
            self.settings.sync()
        return n

    # ---- GPU runtime folder: Change Folder… / Use Default Folder ----
    def _refresh_runtime_location(self):
        from setiastro.saspro.runtime_torch import _runtime_base_dir
        from setiastro.saspro.data_locations import get_location, RUNTIME
        env = (os.getenv("SASPRO_RUNTIME_DIR") or "").strip()
        custom = bool(get_location(RUNTIME))
        if _RUNTIME_MOVED_TO:
            text = self.tr("Runtime folder: {0} (moved: restart SASpro to use it)").format(
                _RUNTIME_MOVED_TO)
        elif env:
            text = self.tr("Runtime folder: {0} (set by SASPRO_RUNTIME_DIR)").format(
                _runtime_base_dir())
        elif custom:
            text = self.tr("Runtime folder: {0} (your folder)").format(_runtime_base_dir())
        else:
            text = self.tr("Runtime folder: {0}").format(_runtime_base_dir())
        self.lbl_runtime_location.setText(text)
        self.btn_runtime_folder.setEnabled(not env and not _RUNTIME_MOVED_TO)
        self.btn_runtime_default.setEnabled(not env and not _RUNTIME_MOVED_TO)
        self.btn_runtime_default.setVisible(custom and not env)
        if env:
            self.btn_runtime_folder.setToolTip(self.tr(
                "The SASPRO_RUNTIME_DIR environment variable sets the runtime folder. Remove it to "
                "choose a folder here."))
        elif _RUNTIME_MOVED_TO:
            self.btn_runtime_folder.setToolTip(self.tr(
                "The runtime was moved. Restart SASpro before moving it again."))
        else:
            self.btn_runtime_folder.setToolTip(self.tr(
                "Move the hardware acceleration runtime (PyTorch, several GB) to another folder, "
                "for example on a drive with more space. It is used from the next start."))
        if _RUNTIME_MOVED_TO:
            self.install_accel_btn.setEnabled(False)

    def _runtime_change_folder_clicked(self):
        if self._setup_is_installing("accel"):
            return
        from setiastro.saspro.runtime_torch import _runtime_base_dir
        picked = QFileDialog.getExistingDirectory(
            self, self.tr("Choose a Folder for the Hardware Acceleration Runtime"),
            str(_runtime_base_dir().parent))
        if not picked:
            return
        new = Path(picked)
        try:
            # SASpro's py3*/ folders need a folder of their own: in a folder
            # that holds other things, make one.
            if new.is_dir() and any(new.iterdir()) and not self._runtime_holds_runtime(new):
                new = new / "SASpro Runtime"
        except OSError:
            pass
        self._runtime_switch_to(new, to_default=False)

    def _runtime_use_default_clicked(self):
        if self._setup_is_installing("accel"):
            return
        from setiastro.saspro.data_locations import default_runtime_base
        self._runtime_switch_to(default_runtime_base(), to_default=True)

    @staticmethod
    def _runtime_holds_runtime(folder: Path) -> bool:
        from setiastro.saspro.data_locations import runtime_tags
        return bool(runtime_tags(folder))

    def _runtime_switch_to(self, new: Path, *, to_default: bool):
        """Copy the runtime to `new`, check it runs there, and use it from the
        next start. The copy in use is not touched; it is deleted on the
        start after the switch (data_locations.cleanup_pending_runtime)."""
        from PyQt6.QtWidgets import QMessageBox
        from setiastro.saspro.runtime_torch import _runtime_base_dir
        from setiastro.saspro.model_manager import models_root_is_custom
        from setiastro.saspro.data_locations import (
            same_folder, same_or_nested, folder_is_writable, free_bytes, runtime_tags, tree_size,
        )
        title = self.tr("Hardware Acceleration Runtime")
        if _RUNTIME_MOVED_TO or os.getenv("SASPRO_RUNTIME_DIR"):
            return
        old, new = _runtime_base_dir(), Path(new)
        if same_folder(old, new):
            QMessageBox.information(self, title, self.tr(
                "The runtime is already in this folder."))
            return
        if same_or_nested(old, new):
            QMessageBox.warning(self, title, self.tr(
                "Choose a folder that is not inside the current runtime folder and does not "
                "contain it.\n\nCurrent folder: {0}").format(old))
            return
        if runtime_tags(new):
            QMessageBox.warning(self, title, self.tr(
                "{0} already holds a SASpro runtime. Choose an empty folder, or delete the "
                "runtime there first.").format(new))
            return
        if not folder_is_writable(new):
            QMessageBox.warning(self, title, self.tr(
                "SASpro cannot write to {0}. Choose another folder, or check its "
                "permissions.").format(new))
            return

        tags = runtime_tags(old)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            files = nbytes = 0
            for t in tags:
                f, b = tree_size(t)
                files, nbytes = files + f, nbytes + b
        finally:
            QApplication.restoreOverrideCursor()
        if files == 0:
            # Nothing installed yet (at most empty folders): switch now, and
            # the next install goes to the new folder.
            from setiastro.saspro import runtime_torch
            from setiastro.saspro.data_locations import set_location, RUNTIME
            for t in tags:
                for dirpath, _d, _f in sorted(os.walk(t), key=lambda w: -len(w[0])):
                    try:
                        os.rmdir(dirpath)
                    except OSError:
                        pass
            set_location(RUNTIME, None if to_default else new)
            runtime_torch._RUNTIME_DIR_CACHED = None
            self._refresh_runtime_location()
            self._refresh_models_status()
            QMessageBox.information(self, title, self.tr(
                "Hardware acceleration will be installed in {0}.").format(new))
            return
        size = self._size_text(nbytes)
        free = free_bytes(new)
        if free is not None and free < nbytes + 500 * 1024 * 1024:
            QMessageBox.warning(self, title, self.tr(
                "There is not enough free space in {0}: the runtime needs {1}, and {2} is "
                "free.").format(new, size, self._size_text(free)))
            return

        details = [self.tr("From: {0}").format(old), self.tr("To: {0}").format(new),
                   self.tr("Files: {0} ({1})").format(f"{files:,}", size)]
        if not models_root_is_custom():
            details.append(self.tr("The AI models are kept in the runtime folder and move "
                                   "with it."))
        if ask_action(
                self, title,
                self.tr("Move the hardware acceleration runtime ({0}) to {1}?\n\nSASpro copies "
                        "it, checks that it runs from there, and uses it from the next start. "
                        "The old copy is deleted when SASpro next starts.").format(size, new), [
                    Action("move", self.tr("Move the Runtime"), "recommended",
                           self.tr("Copies and checks the runtime. If the copy fails or you "
                                   "cancel, nothing changes.")),
                ], details="\n".join(details), icon="question") != "move":
            return
        self._runtime_move_start(old, new, to_default)

    def _runtime_move_start(self, old: Path, new: Path, to_default: bool):
        from setiastro.saspro.accel_workers import RuntimeMoveWorker
        for b in (self.btn_runtime_folder, self.btn_runtime_default, self.install_accel_btn):
            b.setEnabled(False)
        pd = QProgressDialog(self.tr("Preparing…"), self.tr("Cancel"), 0, 0, self)
        pd.setWindowTitle(self.tr("Moving the Runtime"))
        pd.setWindowModality(Qt.WindowModality.ApplicationModal)
        pd.setAutoClose(False)
        pd.setAutoReset(False)
        pd.setMinimumDuration(0)
        pd.setMinimumWidth(520)
        pd.show()

        th = QThread()                     # parent=None, as SASpro's workers are
        wk = RuntimeMoveWorker(str(old), str(new))
        wk.moveToThread(th)
        self._runtime_move_thread, self._runtime_move_worker = th, wk
        th.started.connect(wk.run, Qt.ConnectionType.QueuedConnection)
        wk.progress.connect(pd.setLabelText, Qt.ConnectionType.QueuedConnection)
        pd.canceled.connect(lambda: th.requestInterruption())

        def _done(ok: bool, msg: str):
            pd.reset()
            pd.deleteLater()
            th.quit()
            th.wait()
            self._runtime_move_thread = self._runtime_move_worker = None
            self._runtime_move_finished(ok, msg, old, new, to_default)

        wk.finished.connect(_done, Qt.ConnectionType.QueuedConnection)
        th.finished.connect(wk.deleteLater)
        th.finished.connect(th.deleteLater)
        th.start()

    def _runtime_move_finished(self, ok: bool, msg: str, old: Path, new: Path, to_default: bool):
        global _RUNTIME_MOVED_TO
        from PyQt6.QtWidgets import QMessageBox
        from setiastro.saspro.data_locations import set_location, RUNTIME, PENDING_RUNTIME_DELETE
        title = self.tr("Hardware Acceleration Runtime")
        if not ok:
            self.install_accel_btn.setEnabled(True)
            self._refresh_runtime_location()
            if "cancel" in msg.lower():
                QMessageBox.information(self, title, self.tr(
                    "Move cancelled. Nothing changed: the runtime is still in {0}.").format(old))
            else:
                QMessageBox.warning(self, title, self.tr(
                    "The runtime could not be moved: {0}\n\nNothing changed: SASpro still uses "
                    "{1}.").format(msg, old))
            return
        set_location(RUNTIME, None if to_default else new)
        set_location(PENDING_RUNTIME_DELETE, old)
        _RUNTIME_MOVED_TO = str(new)
        print(f"[Runtime] moved from {old} to {new}; the old copy is deleted on the next start")
        self._refresh_runtime_location()
        main = self.parent()
        text = self.tr("The runtime is now in {0}. SASpro uses it from the next start, and "
                       "deletes the old copy then.").format(new)
        if main is None or not hasattr(main, "restart_app"):
            QMessageBox.information(self, title, text)
            return
        if ask_action(
                self, title, text, [
                    Action("restart", self.tr("Restart Now"), "recommended",
                           self.tr("Saves these settings, then restarts SASpro "
                                   "(it asks first if images are open).")),
                ], icon="info", cancel_label=self.tr("Later")) == "restart":
            self._save_and_accept(offer_restart=False)
            QTimer.singleShot(0, main.restart_app)

    def _accel_pref_changed(self, idx: int):
        key = "auto"
        if 0 <= idx < len(getattr(self, "_accel_items", [])):
            key = (self._accel_items[idx][1] or "auto").lower()
        self.settings.setValue("accel/preferred_backend", key)
        self.settings.sync()


    def _show_gpu_accel_fix_help(self):
        from PyQt6.QtWidgets import QMessageBox
        QMessageBox.information(
            self, self.tr("Hardware Acceleration Help"),
            self.tr(
                "If hardware acceleration is not being used:\n"
                " • Click Install/Repair Hardware Acceleration…\n"
                " • Restart SAS Pro\n"
                " • On NVIDIA systems, verify drivers and that 'nvidia-smi' works.\n"
                " • On macOS Apple Silicon, use Auto or Apple Silicon GPU (MPS path).\n"
                " • On Linux AMD systems, select ROCm and ensure ROCm-compatible drivers/runtime are installed.\n"
                " • On Intel Arc/Xe systems, select Intel XPU.\n"
                " • On Windows non-NVIDIA, DirectML may be used.\n"
            )
        )

    def _pkg_status(self, dist_name: str, import_name: str | None = None) -> tuple[bool, str]:
        """
        Returns (installed?, display_text). Does NOT import the module.
        dist_name  = pip distribution name used for version lookup (e.g., 'torchvision')
        import_name = python import name used for find_spec (e.g., 'torch_directml')
        """
        mod = import_name or dist_name.replace("-", "_")
        present = importlib.util.find_spec(mod) is not None

        ver = ""
        if present:
            try:
                ver = importlib.metadata.version(dist_name)
            except importlib.metadata.PackageNotFoundError:
                # Sometimes dist name differs; fall back to "installed" without version
                ver = ""
            except Exception:
                ver = ""

        if present:
            return True, (f"✅ {ver}" if ver else "✅ installed")
        return False, "— not installed"


    def _format_accel_deps_text(self) -> str:
        try:
            from setiastro.saspro.runtime_torch import add_runtime_to_sys_path
            add_runtime_to_sys_path(status_cb=lambda *_: None)
        except Exception:
            pass

        torch_ok, torch_txt = self._pkg_status("torch", "torch")
        dml_ok, dml_txt     = self._pkg_status("torch-directml", "torch_directml")
        tv_ok, tv_txt       = self._pkg_status("torchvision", "torchvision")
        ta_ok, ta_txt       = self._pkg_status("torchaudio", "torchaudio")

        lines = [
            f"Torch: <b>{torch_txt}</b>",
            f"TorchVision: <b>{tv_txt}</b>",
        ]

        # torchaudio is installed best-effort and required by no SASpro tool —
        # only surface it when actually present, so its absence never reads as a
        #sasproblem (mirrors the optional Torch-DirectML line below).
        if ta_ok:
            lines.append(f"TorchAudio: <b>{ta_txt}</b>")

        if dml_ok:
            lines.append(f"Torch-DirectML: <b>{dml_txt}</b>")

        return "<br>".join(lines)

    def _run_capture(self, cmd: list[str]) -> tuple[int, str]:
        """Run a command and return (returncode, combined_output)."""
        try:
            # Only used to probe candidate Pythons: a stray PYTHONHOME would
            # make every one of them fail and read as "not installed".
            from setiastro.saspro.runtime_torch import _clean_subprocess_env
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               env=_clean_subprocess_env())
            return r.returncode, (r.stdout or "")
        except Exception as e:
            return 999, str(e)

    def _probe_python_version(self, cmd: list[str]) -> tuple[bool, tuple[int, int] | None, str]:
        """
        Try to execute cmd and read sys.version_info.major/minor.
        Returns (ok, (maj,min) or None, display_string).
        """
        code = "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
        rc, out = self._run_capture(cmd + ["-c", code])
        if rc != 0:
            return False, None, (out.strip() or "failed")

        s = (out.strip().splitlines()[-1] if out.strip() else "")
        try:
            maj_s, min_s = s.split(".", 1)
            ver = (int(maj_s), int(min_s))
            return True, ver, s
        except Exception:
            return False, None, s or "unknown"

    def _find_python_cmd_for_minor(self, minor: int) -> tuple[list[str] | None, str]:
        """
        Find a runnable Python 3.minor on this system.
        Returns (cmd_list_or_None, info_string).
        Delegates to runtime_torch helper when available.
        """
        try:
            from setiastro.saspro.runtime_torch import _find_system_python_cmd_for_minor
            cmd = _find_system_python_cmd_for_minor(minor)
            if cmd:
                return cmd, f"Found: {' '.join(cmd)}"
            return None, f"python3.{minor} not found"
        except Exception as e:
            return None, f"probe error: {e}"


    def _find_python312_cmd(self) -> tuple[list[str] | None, str]:
        """
        Find a runnable Python 3.12 command on this system.
        Returns (cmd or None, info_text).
        """
        sysname = platform.system()

        # Windows: prefer py launcher
        if sysname == "Windows":
            candidates = [
                ["py", "-3.12"],
                ["python3.12"],
                ["python", "-3.12"],
            ]
            for cmd in candidates:
                ok, ver, disp = self._probe_python_version(cmd)
                if ok and ver == (3, 12):
                    return cmd, f"{' '.join(cmd)} -> {disp}"
            return None, "No runnable Python 3.12 found via 'py -3.12' or python3.12."

        # macOS: common Homebrew locations + PATH
        if sysname == "Darwin":
            candidates = [
                ["/opt/homebrew/bin/python3.12"],
                ["/usr/local/bin/python3.12"],
                ["/usr/bin/python3.12"],
                ["python3.12"],
            ]
            for cmd in candidates:
                exe = cmd[0]
                if exe.startswith("/") and not os.path.exists(exe):
                    continue
                ok, ver, disp = self._probe_python_version(cmd)
                if ok and ver == (3, 12):
                    return cmd, f"{' '.join(cmd)} -> {disp}"
            return None, "No runnable Python 3.12 found (Homebrew/PATH)."

        # Linux: exhaustive search across common install locations
        tried: list[str] = []

        # 1. Standard PATH name (apt, dnf, pacman, etc.)
        for cmd in [["python3.12"], ["python3"], ["python"]]:
            tried.append(" ".join(cmd))
            ok, ver, disp = self._probe_python_version(cmd)
            if ok and ver == (3, 12):
                return cmd, f"{' '.join(cmd)} -> {disp}"

        # 2. Common absolute paths (distro package managers)
        abs_candidates = [
            "/usr/bin/python3.12",
            "/usr/local/bin/python3.12",
            "/usr/lib/python3.12/bin/python3.12",
            "/opt/python3.12/bin/python3.12",
            "/opt/python/3.12/bin/python3.12",
        ]
        for exe in abs_candidates:
            tried.append(exe)
            if not os.path.isfile(exe):
                continue
            cmd = [exe]
            ok, ver, disp = self._probe_python_version(cmd)
            if ok and ver == (3, 12):
                return cmd, f"{exe} -> {disp}"

        # 3. pyenv shims / versions
        pyenv_root = os.environ.get("PYENV_ROOT", os.path.expanduser("~/.pyenv"))
        pyenv_shim = os.path.join(pyenv_root, "shims", "python3.12")
        if os.path.isfile(pyenv_shim):
            tried.append(pyenv_shim)
            ok, ver, disp = self._probe_python_version([pyenv_shim])
            if ok and ver == (3, 12):
                return [pyenv_shim], f"{pyenv_shim} -> {disp}"

        # Also scan pyenv versions/ directly (shim may not be set up)
        pyenv_versions = os.path.join(pyenv_root, "versions")
        if os.path.isdir(pyenv_versions):
            for entry in sorted(os.listdir(pyenv_versions)):
                if not entry.startswith("3.12"):
                    continue
                exe = os.path.join(pyenv_versions, entry, "bin", "python3.12")
                if not os.path.isfile(exe):
                    exe = os.path.join(pyenv_versions, entry, "bin", "python3")
                if not os.path.isfile(exe):
                    continue
                tried.append(exe)
                ok, ver, disp = self._probe_python_version([exe])
                if ok and ver == (3, 12):
                    return [exe], f"{exe} -> {disp}"

        # 4. conda / mamba environments
        for conda_root_var in ("CONDA_ROOT", "MAMBA_ROOT_PREFIX"):
            conda_root = os.environ.get(conda_root_var, "")
            if not conda_root:
                continue
            for env_dir in [conda_root, os.path.join(conda_root, "envs")]:
                if not os.path.isdir(env_dir):
                    continue
                for entry in sorted(os.listdir(env_dir)):
                    exe = os.path.join(env_dir, entry, "bin", "python3.12")
                    if not os.path.isfile(exe):
                        continue
                    tried.append(exe)
                    ok, ver, disp = self._probe_python_version([exe])
                    if ok and ver == (3, 12):
                        return [exe], f"{exe} -> {disp}"

        # Also check common fixed conda roots even without env vars
        for conda_root in [
            os.path.expanduser("~/miniconda3"),
            os.path.expanduser("~/anaconda3"),
            os.path.expanduser("~/mambaforge"),
            "/opt/conda",
            "/opt/miniconda3",
            "/opt/anaconda3",
        ]:
            for subpath in ["bin/python3.12", "envs"]:
                full = os.path.join(conda_root, subpath)
                if subpath == "bin/python3.12":
                    if not os.path.isfile(full):
                        continue
                    tried.append(full)
                    ok, ver, disp = self._probe_python_version([full])
                    if ok and ver == (3, 12):
                        return [full], f"{full} -> {disp}"
                elif os.path.isdir(full):
                    for entry in sorted(os.listdir(full)):
                        exe = os.path.join(full, entry, "bin", "python3.12")
                        if not os.path.isfile(exe):
                            continue
                        tried.append(exe)
                        ok, ver, disp = self._probe_python_version([exe])
                        if ok and ver == (3, 12):
                            return [exe], f"{exe} -> {disp}"

        tried_str = ", ".join(tried[:10]) + ("…" if len(tried) > 10 else "")
        return None, f"No runnable python3.12 found in PATH or common locations.\nTried: {tried_str}"

    def _gate_python_for_accel_install(self) -> bool:
        """
        Torch is imported in-process, so the runtime venv must be built with a
        Python whose major.minor matches THIS process. In a frozen build that is
        the embedded interpreter and cannot change, so a matching *system* Python
        is required to build the venv (the frozen exe can't).
        """
        from PyQt6.QtWidgets import QMessageBox
        from setiastro.saspro.runtime_torch import _SUPPORTED_PY_MINORS

        host = sys.version_info
        running = f"{host.major}.{host.minor}"
        frozen = bool(getattr(sys, "frozen", False))

        # Is the embedded/host minor one we ship wheels for at all?
        if host.major != 3 or host.minor not in _SUPPORTED_PY_MINORS:
            supported = ", ".join(f"3.{m}" for m in sorted(_SUPPORTED_PY_MINORS))
            QMessageBox.warning(
                self, self.tr("Unsupported Python Version"),
                self.tr(
                    "This build embeds Python {running}, which the GPU runtime does "
                    "not support. Supported: {supported}."
                ).format(running=running, supported=supported),
            )
            return False

        # Source run: the running interpreter builds AND imports the venv -> matches.
        if not frozen:
            return True

        # Frozen: need a SYSTEM Python 3.{host.minor} to build the venv. It must
        # match exactly — 3.13/3.14 wheels can never load into a 3.12 process.
        cmd, info = self._find_python_cmd_for_minor(host.minor)
        if cmd is not None:
            return True

        QMessageBox.warning(
            self,
            self.tr("Python {0} required for GPU acceleration").format(running),
            self.tr(
                "SAS Pro's bundled interpreter is Python {running}. The GPU runtime "
                "loads inside this same interpreter, so it must be built with a "
                "matching Python {running}. Packages built for other versions "
                "(3.13, 3.14, …) cannot load into a {running} process.\n\n"
                "No Python {running} was found on this system. Install it and relaunch:\n\n"
                "Windows:  py install {running}   (then check 'py -{running}' works)\n"
                "macOS:    brew install python@{running}\n"
                "Linux:    install python{running} from your package manager"
            ).format(running=running),
        )
        return False


    def _setup_is_installing(self, what: str) -> bool:
        """The setup window is already running this install ("accel" or
        "models"): say so instead of starting a second one over it."""
        from PyQt6.QtWidgets import QMessageBox
        main = self.parent()
        mgr = getattr(main, "_setup_manager", None)
        if mgr is None or not mgr.is_running(what):
            return False
        if not hasattr(main, "_open_setup_center"):
            QMessageBox.information(
                self, self.tr("Already Installing"),
                self.tr("This is already being installed by the setup window. "
                        "Help > Welcome and Setup shows its progress."))
            return True
        if ask_action(
                self, self.tr("Already Installing"),
                self.tr("This is already being installed by the setup window."), [
                    Action("show", self.tr("Show Progress"), "recommended",
                           self.tr("Saves these settings and closes this window (as OK does), "
                                   "then opens Welcome and Setup at this install.")),
                ], icon="info", cancel_label=self.tr("Close")) == "show":
            # Settings is modal: it has to close before the setup window can be used.
            # No restart offer: a restart now would cut the running install short.
            self._save_and_accept(offer_restart=False)
            QTimer.singleShot(0, lambda: main._open_setup_center(what))
        return True

    def _install_or_update_accel(self):
        if self._setup_is_installing("accel"):
            return
        if _RUNTIME_MOVED_TO:
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.information(
                self, self.tr("Install GPU Acceleration"),
                self.tr("The runtime was moved to {0}. Restart SASpro before installing or "
                        "repairing it.").format(_RUNTIME_MOVED_TO))
            return
        # Single hard-stop gate
        if not self._gate_python_for_accel_install():
            self.backend_label.setText(self.tr("Backend: CPU (Python 3.12/3.13/3.14 required)"))
            return

        from PyQt6.QtWidgets import QMessageBox

        warn = QMessageBox(self)
        warn.setIcon(QMessageBox.Icon.Warning)
        warn.setWindowTitle(self.tr("Install GPU Acceleration"))
        warn.setText(self.tr("This process may appear stalled for several minutes."))
        warn.setInformativeText(self.tr(
            "SAS Pro is downloading and installing very large PyTorch runtime packages "
            "(often around 2.5 GB total).\n\n"
            "Do NOT close SAS Pro.\n"
            "Do NOT cancel the install.\n"
            "Do NOT force-stop the process, even if it looks hung.\n\n"
            "Interrupting installation can corrupt the runtime environment and require "
            "a full reinstall of Hardware Acceleration."
        ))
        btn_install = warn.addButton(self.tr("I Understand — Install/Repair"), QMessageBox.ButtonRole.AcceptRole)
        warn.addButton(QMessageBox.StandardButton.Cancel)
        warn.setDefaultButton(btn_install)
        warn.exec()

        if warn.clickedButton() is not btn_install:
            return

        from PyQt6.QtWidgets import QMessageBox, QProgressDialog
        from PyQt6.QtCore import Qt, QThread
        from setiastro.saspro.accel_installer import current_backend
        from setiastro.saspro.accel_workers import AccelInstallWorker

        self.install_accel_btn.setEnabled(False)
        self.backend_label.setText(self.tr("Backend: installing…"))

        # Read preference using the dynamic accel list
        pref_key = "auto"
        try:
            idx = int(self.cb_accel_pref.currentIndex())
            if 0 <= idx < len(self._accel_items):
                pref_key = (self._accel_items[idx][1] or "auto").lower()
        except Exception:
            pref_key = (self.settings.value("accel/preferred_backend", "auto", type=str) or "auto").lower()

        self._accel_pd = QProgressDialog(self)
        self._accel_pd.setWindowTitle(self.tr("Installing Hardware Acceleration — Do Not Interrupt"))
        self._accel_pd.setWindowModality(Qt.WindowModality.ApplicationModal)
        self._accel_pd.setRange(0, 0)  # busy / indeterminate
        self._accel_pd.setCancelButton(None)  # <- no cancel button
        self._accel_pd.setAutoClose(False)
        self._accel_pd.setAutoReset(False)
        self._accel_pd.setMinimumDuration(0)
        self._accel_pd.setMinimumWidth(560)

        # remove close button too
        flags = self._accel_pd.windowFlags()
        flags &= ~Qt.WindowType.WindowCloseButtonHint
        self._accel_pd.setWindowFlags(flags)

        self._accel_warning_text = self.tr(
            "⚠️ IMPORTANT:\n"
            "Do NOT close SAS Pro or interrupt this process.\n"
            "Hardware Acceleration installs very large PyTorch runtime packages and may appear hung.\n"
            "This is normal.\n\n"
        )

        self._accel_pd.setLabelText(self._accel_warning_text + self.tr("Preparing runtime…"))
        self._accel_pd.show()

        self._accel_thread = QThread(self)
        self._accel_worker = AccelInstallWorker(prefer_gpu=True, preferred_backend=pref_key)
        self._accel_worker.moveToThread(self._accel_thread)

        self._accel_thread.started.connect(self._accel_worker.run, Qt.ConnectionType.QueuedConnection)
        def _set_accel_progress(msg: str):
            if getattr(self, "_accel_pd", None):
                self._accel_pd.setLabelText(self._accel_warning_text + str(msg))

        self._accel_worker.progress.connect(_set_accel_progress, Qt.ConnectionType.QueuedConnection)

        def _done(ok: bool, msg: str):
            if getattr(self, "_accel_pd", None):
                self._accel_pd.reset()
                self._accel_pd.deleteLater()
                self._accel_pd = None

            self._accel_thread.quit()
            self._accel_thread.wait()

            self.install_accel_btn.setEnabled(True)
            self.backend_label.setText(self.tr("Backend: {0}").format(current_backend()))
            try:
                self.accel_deps_label.setText(self._format_accel_deps_text())
            except Exception:
                pass

            # A CPU build that has to become a GPU build is swapped as SASpro
            # restarts (runtime_torch.request_torch_swap).
            swap = False
            if ok:
                try:
                    from setiastro.saspro.runtime_torch import torch_swap_pending
                    swap = torch_swap_pending()
                except Exception:
                    swap = False
            swap_text = self.tr(
                "SASpro has the CPU version of PyTorch, which can't use your graphics card. "
                "It is replaced when SASpro restarts: the CPU version is removed as SASpro "
                "starts, then the GPU version (about 2.5 GB) installs in the background. "
                "Restart SASpro once more when that finishes.")
            if ok and not swap:
                QMessageBox.information(self, self.tr("Acceleration"), self.tr("✅ {0}").format(msg))
            elif swap or "Hardware Acceleration installed successfully" in msg:
                # Fresh install succeeded but in-process import was skipped —
                # this is expected on some Python 3.14 builds. Show as success.
                main = self.parent()
                if main is None or not hasattr(main, "restart_app"):
                    QMessageBox.information(
                        self,
                        self.tr("Acceleration"),
                        swap_text if swap else
                        self.tr("✅ Hardware Acceleration installed successfully.\n\n"
                                "Please restart SASpro to activate GPU acceleration.")
                    )
                    return
                if ask_action(
                        self, self.tr("Acceleration"),
                        swap_text if swap else
                        self.tr("✅ Hardware Acceleration installed successfully. It is "
                                "used once SASpro restarts."), [
                            Action("restart", self.tr("Restart Now"), "recommended",
                                   self.tr("Saves these settings, then restarts SASpro "
                                           "(it asks first if images are open).")),
                        ], icon="info", cancel_label=self.tr("Later")) == "restart":
                    self._save_and_accept(offer_restart=False)
                    QTimer.singleShot(0, main.restart_app)
            else:
                choice = ask_action(
                    self, self.tr("Acceleration"), self.tr("❌ {0}").format(msg), [
                        Action("retry", self.tr("Try Again"), "recommended",
                               self.tr("Installing again often fixes this. If it doesn't, "
                                       "update your graphics driver first.")),
                        Action("help", self.tr("Hardware Acceleration Help"), "neutral",
                               self.tr("What to check when the GPU isn't used.")),
                    ], icon="error")
                if choice == "retry":
                    QTimer.singleShot(0, self._install_or_update_accel)
                elif choice == "help":
                    self._show_gpu_accel_fix_help()

        self._accel_worker.finished.connect(_done, Qt.ConnectionType.QueuedConnection)
        self._accel_thread.finished.connect(self._accel_worker.deleteLater, Qt.ConnectionType.QueuedConnection)
        self._accel_thread.finished.connect(self._accel_thread.deleteLater, Qt.ConnectionType.QueuedConnection)

        self._accel_thread.start()


    # ---- Smart view naming -------------------------------------------------
    def _active_image_naming_sample(self):
        """(header, path) of the active image for the naming preview, or None."""
        try:
            mw = self.parent()
            while mw is not None and not (hasattr(mw, "docman") or hasattr(mw, "doc_manager")):
                mw = mw.parent()
            if mw is None:
                return None
            docman = getattr(mw, "docman", None) or getattr(mw, "doc_manager", None)
            doc = docman.get_active_document() if docman is not None else None
            meta = getattr(doc, "metadata", None)
            if not isinstance(meta, dict):
                return None
            hdr = meta.get("fits_header") or meta.get("original_header")
            if hdr is None:
                return None
            return hdr, meta.get("file_path")
        except Exception:
            return None

    def _open_smart_naming(self):
        parts, sep = self._smart_naming_parts, self._smart_naming_sep
        if not parts:
            from setiastro.saspro.doc_manager import smart_naming_config
            parts, sep = smart_naming_config(self.settings)
        dlg = SmartNamingDialog(self, parts, sep, sample=self._active_image_naming_sample())
        try:
            if dlg.exec() == QDialog.DialogCode.Accepted:
                self._smart_naming_parts, self._smart_naming_sep = dlg.chosen()
        finally:
            dlg.deleteLater()

    def refresh_ui(self):
        """
        Reloads all settings from self.settings and updates the UI widgets.
        Call this before showing the cached dialog to ensure it matches current state.
        """
        # Updates
        self.chk_updates_startup.setChecked(
            self.settings.value("updates/check_on_startup", True, type=bool)
        )
        self.le_updates_url.setText(
            self.settings.value(
                "updates/url",
                "https://raw.githubusercontent.com/setiastro/setiastrosuitepro/main/updates.json",
                type=str
            )
        )
        
        # Shortcuts
        # Always re-enable model buttons on refresh — guards against stuck state
        # from a previous download that crashed before its _done callback fired
        self.btn_models_update.setEnabled(True)
        self.btn_models_install_zip.setEnabled(True)

        # Shortcuts
        self.chk_save_shortcuts.setChecked(
            self.settings.value("shortcuts/save_on_exit", True, type=bool)
        )
        self.chk_confirm_exit.setChecked(
            self.settings.value("ui/confirm_exit", True, type=bool)
        )
        self.chk_open_all_hdus.setChecked(
            self.settings.value("files/open_auxiliary_images", True, type=bool)
        )
        self.chk_asdf_fill.setChecked(
            self.settings.value("files/asdf_fill_nodata", True, type=bool)
        )
        # Default True — the smart name is almost always what the user wants.
        # Uncheck to fall back to the raw filename as the view title.
        self.chk_smart_view_naming.setChecked(
            self.settings.value("files/smart_view_naming", True, type=bool)
        )
        try:
            from setiastro.saspro.doc_manager import smart_naming_config
            self._smart_naming_parts, self._smart_naming_sep = smart_naming_config(self.settings)
        except Exception:
            self._smart_naming_parts, self._smart_naming_sep = None, None
        self.btn_smart_naming.setEnabled(self.chk_smart_view_naming.isChecked())
        
        # Theme
        theme_val = (self.settings.value("ui/theme", "system", type=str) or "system").lower()
        index_map = {"dark": 0, "gray": 1, "light": 2, "system": 3, "custom": 4}
        self.cb_theme.setCurrentIndex(index_map.get(theme_val, 2))
        self.btn_theme_custom.setEnabled(theme_val == "custom")
        
        # Language
        current_lang = get_saved_language()
        try:
            lang_idx = self._lang_codes.index(current_lang)
        except ValueError:
            lang_idx = 0
            # fallback to whatever is first or default
            if "en" in self._lang_codes:
                lang_idx = self._lang_codes.index("en")
        
        self.cb_language.blockSignals(True)
        self.cb_language.setCurrentIndex(lang_idx)
        self.cb_language.blockSignals(False)
        self._initial_language = current_lang  # Track for restart notification

        from setiastro.saspro.gui.macos_help import use_native_menu_bar
        self._initial_native_menu_bar = use_native_menu_bar(self.settings)
        self.chk_native_menu_bar.setChecked(self._initial_native_menu_bar)

        # Path fields
        self.le_graxpert.setText(self.settings.value("paths/graxpert", "", type=str))

        self.le_starnet.setText(self.settings.value("paths/starnet", "", type=str))
        self.le_astap.setText(self.settings.value("paths/astap", "", type=str))
        self.le_astrometry.setText(self.settings.value("api/astrometry_key", "", type=str))
        self.le_swap_workdir.setText(
            self.settings.value(self._swap_workdir_key, "", type=str) or ""
        )
        self.le_swap_workdir.setPlaceholderText(self._swap_workdir_default)
        self._initial_swap_workdir = self.le_swap_workdir.text().strip()
        from setiastro.saspro.swap_manager import LOW_RAM_HISTORY_SETTINGS_KEY
        self.chk_low_ram_history.setChecked(
            self.settings.value(LOW_RAM_HISTORY_SETTINGS_KEY, False, type=bool))

        # Display
        self._initial_start_panel = self.settings.value("ui/start_panel", True, type=bool)
        self.chk_auto_expand_workspace.setChecked(
            self.settings.value("ui/auto_expand_workspace", True, type=bool))
        self.chk_start_panel.setChecked(self._initial_start_panel)
        self.chk_autostretch_24bit.setChecked(
            self.settings.value("display/autostretch_24bit", True, type=bool)
        )
        self.chk_smooth_zoom_settle.setChecked(
            self.settings.value("display/smooth_zoom_settle", False, type=bool)
        )
        _scroll = str(self.settings.value("view/touchpad_scroll", "zoom", type=str) or "")
        self.cb_touchpad_scroll.setCurrentIndex(1 if _scroll.strip().lower() == "pan" else 0)
        _wheel = str(self.settings.value("ui/wheel_edits_values", "click", type=str) or "")
        self.cb_wheel_edits.setCurrentIndex(1 if _wheel.strip().lower() == "hover" else 0)
        self.chk_follow_linear.setChecked(
            self.settings.value("display/follow_linear", True, type=bool)
        )
        current_opacity = self.settings.value("display/bg_opacity", 50, type=int)
        self.slider_bg_opacity.blockSignals(True)
        self.slider_bg_opacity.setValue(current_opacity)
        self.slider_bg_opacity.blockSignals(False)
        self.lbl_bg_opacity_val.setText(f"{current_opacity}%")
        self._initial_bg_opacity = int(current_opacity) # For cancel/revert

        self.sp_icon_size.setValue(self.settings.value("toolbar/icon_size", 20, type=int))
        self._refresh_icon_packs()

        current_color_space = get_working_color_space_from_settings(self.settings)
        cs_idx = self.cb_color_space.findData(current_color_space)
        if cs_idx < 0:
            cs_idx = self.cb_color_space.findData(DEFAULT_COLOR_SPACE)
        if cs_idx >= 0:
            self.cb_color_space.setCurrentIndex(cs_idx)

        current_viewport_mode = get_viewport_color_mode_from_settings(self.settings)
        viewport_idx = self.cb_viewport_color_mode.findData(current_viewport_mode)
        if viewport_idx < 0:
            viewport_idx = self.cb_viewport_color_mode.findData(DEFAULT_VIEWPORT_MODE)
        if viewport_idx >= 0:
            self.cb_viewport_color_mode.setCurrentIndex(viewport_idx)

        # Pixel readout (loupe)
        self.chk_loupe_info.setChecked(self.settings.value("loupe/show_info", True, type=bool))
        self.sp_loupe_size.setValue(int(self.settings.value("loupe/size", 161, type=int)))
        self.sp_loupe_patch.setValue(int(self.settings.value("loupe/patch", 17, type=int)))
        self.sp_loupe_font.setValue(int(self.settings.value("loupe/info_font_pt", 10, type=int)))
        
        # Built-in background
        self._initial_builtin_bg = self.settings.value("ui/builtin_background", "signature", type=str) or "signature"
        bi = self.cb_builtin_bg.findData(self._initial_builtin_bg)
        self.cb_builtin_bg.blockSignals(True)
        self.cb_builtin_bg.setCurrentIndex(bi if bi >= 0 else 0)
        self.cb_builtin_bg.blockSignals(False)

        # Custom background
        self._initial_bg_path = self.settings.value("ui/custom_background", "", type=str) or ""
        self.le_bg_path.setText(self._initial_bg_path)
        
        # RA/Dec Overlay
        self.chk_wcs_enabled.setChecked(self.settings.value("wcs_grid/enabled", True, type=bool))
        
        self.cb_wcs_mode.blockSignals(True)
        self.cb_wcs_mode.setCurrentIndex(
            0 if (self.settings.value("wcs_grid/mode", "auto", type=str) == "auto") else 1
        )
        self.cb_wcs_mode.blockSignals(False)
        
        self.cb_wcs_unit.blockSignals(True)
        self.cb_wcs_unit.setCurrentIndex(
            0 if (self.settings.value("wcs_grid/step_unit", "deg", type=str) == "deg") else 1
        )
        self.cb_wcs_unit.blockSignals(False)
        
        self.sp_wcs_step.setValue(self.settings.value("wcs_grid/step_value", 1.0, type=float))
        try:
            from setiastro.saspro.skychart_engine import wcs_overlay_config
            self._wcs_chart_cfg = wcs_overlay_config(self.settings)
        except Exception as e:
            print(f"[Settings] chart layers unavailable: {e}")
            self._wcs_chart_cfg = None
        self._sync_wcs_layers_label()
        self.sp_wcs_step.setEnabled(self.cb_wcs_mode.currentIndex() == 1)
        self.sp_wcs_step.setSuffix(" °" if self.cb_wcs_unit.currentIndex() == 0 else " arcmin")

        pref = (self.settings.value("accel/preferred_backend", "auto", type=str) or "auto").lower()
        keys = [key for _lbl, key in self._accel_items]
        if pref == "cuda" and "mps" in keys:
            pref = "mps"     # saved by the MPS row before it had its own value
        idx = next((i for i, key in enumerate(keys) if key == pref), 0)
        self.cb_accel_pref.setCurrentIndex(idx)

        from setiastro.saspro.accel_installer import current_backend
        self.backend_label.setText(self.tr("Backend: {0}").format(current_backend()))
        try:
            self.accel_deps_label.setText(self._format_accel_deps_text())
        except Exception:
            self.accel_deps_label.setText(self.tr("Torch: — unknown"))
        try:
            self._refresh_models_status()
        except Exception:
            pass
        try:
            self._refresh_runtime_location()
        except Exception:
            pass
        try:
            self._refresh_gaia_status()
        except Exception:
            pass
        try:
            self._refresh_minorbody_status()
        except Exception:
            pass
        
    def reject(self):
        """User cancelled: restore the original background opacity (revert live changes)."""
        try:
            # Restore saved original value
            self.settings.setValue("display/bg_opacity", int(self._initial_bg_opacity))
            self.settings.sync()
            # Ask parent to redraw with restored value
            parent = self.parent()
            if parent:
                # restore the original built-in background
                try:
                    if hasattr(parent, "_set_builtin_background"):
                        parent._set_builtin_background(self._initial_builtin_bg)
                    else:
                        self.settings.setValue("ui/builtin_background", self._initial_builtin_bg)
                except Exception:
                    pass
                # restore original custom background (may be empty)
                try:
                    # If there was an initial custom background, restore it; otherwise clear.
                    if self._initial_bg_path:
                        if hasattr(parent, "_apply_custom_background"):
                            parent._apply_custom_background(self._initial_bg_path)
                    else:
                        # Avoid calling _apply_custom_background("") which shows a warning
                        if hasattr(parent, "_clear_custom_background"):
                            parent._clear_custom_background()
                        elif hasattr(parent, "_apply_custom_background"):
                            parent._apply_custom_background("")
                except Exception:
                    pass
                # update MDI viewport/redraw
                try:
                    if hasattr(parent, "mdi") and hasattr(parent.mdi, "viewport"):
                        parent.mdi.viewport().update()
                except Exception:
                    pass
        except Exception:
            pass
        super().reject()


    # ----------------- helpers -----------------
    def _browse_into(self, lineedit: QLineEdit):
        path, _ = QFileDialog.getOpenFileName(self, self.tr("Select Executable"), "", "Executables (*)")
        if path:
            lineedit.setText(path)

    def _browse_dir(self, lineedit: QLineEdit):
        path = QFileDialog.getExistingDirectory(self, self.tr("Select Folder"), "")
        if path:
            lineedit.setText(path)

    def _check_updates_now_clicked(self):
        """Persist update settings, then ask the main window to run an interactive check (if available)."""
        self.settings.setValue("updates/check_on_startup", self.chk_updates_startup.isChecked())
        self.settings.setValue("updates/url", self.le_updates_url.text().strip())
        self.settings.sync()

        parent = self.parent()
        if parent and hasattr(parent, "check_for_updates_now"):
            try:
                parent.check_for_updates_now()     # reads updates/url, saved above
            except Exception as e:
                print(f"[Settings] update check failed to start: {e}")

    def _choose_background_clicked(self):
        """Open a file picker and apply a custom background image for the app."""
        path, _ = QFileDialog.getOpenFileName(self, self.tr("Select background image"), "", "Images (*.png *.jpg *.jpeg)")
        if not path:
            return
        try:
            # Do NOT persist yet — just update UI and preview via parent.
            self.le_bg_path.setText(path)
            parent = self.parent()
            if parent and hasattr(parent, "_apply_custom_background"):
                try:
                    parent._apply_custom_background(path)
                except Exception:
                    pass
        except Exception:
            pass

    def _clear_background_clicked(self):
        """Clear persisted custom background and ask main window to restore defaults."""
        try:
            # Do NOT modify settings yet — clear preview and let Save apply
            self.le_bg_path.setText("")
            parent = self.parent()
            if parent:
                # request parent to clear preview/background for now
                try:
                    if hasattr(parent, "_clear_custom_background"):
                        parent._clear_custom_background()
                    elif hasattr(parent, "_apply_custom_background"):
                        parent._apply_custom_background("")
                except Exception:
                    pass
        except Exception:
            pass

    def _on_theme_changed(self, idx: int):
        # Enable the "Customize…" button only when Custom is selected
        self.btn_theme_custom.setEnabled(self.cb_theme.currentData() == "custom")

    def _open_theme_editor(self):
        from PyQt6.QtWidgets import QDialog
        dlg = ThemeEditorDialog(self, self.settings)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            # If user saved a custom theme, make sure "Custom" is selected
            self.cb_theme.setCurrentIndex(4)  # Custom


    def _save_and_accept(self, *, offer_restart: bool = True):
        # Paths / Integrations. Without the quotes Explorer's "Copy as path"
        # puts round a pasted path (with them, the program is never found).
        def _path_text(le):
            return le.text().strip().strip('"').strip()
        self.settings.setValue("paths/graxpert", _path_text(self.le_graxpert))

        # StarNet also has an older key, starnet/exe_path (Remove Stars' picker
        # wrote it, and SASpro before 2.1.4 read it first): keep the two the
        # same, so an old pick can never run instead of what is set here.
        starnet = _path_text(self.le_starnet)
        self.settings.setValue("paths/starnet", starnet)
        if starnet:
            self.settings.setValue("starnet/exe_path", starnet)
        else:
            self.settings.remove("starnet/exe_path")
        self.settings.setValue("paths/astap", _path_text(self.le_astap))
        new_swap = self.le_swap_workdir.text().strip()
        if new_swap:
            self.settings.setValue(self._swap_workdir_key, new_swap)
        else:
            try:
                self.settings.remove(self._swap_workdir_key)
            except Exception:
                self.settings.setValue(self._swap_workdir_key, "")
        from setiastro.saspro.swap_manager import LOW_RAM_HISTORY_SETTINGS_KEY, get_swap_manager
        self.settings.setValue(LOW_RAM_HISTORY_SETTINGS_KEY, self.chk_low_ram_history.isChecked())
        get_swap_manager().set_low_ram(self.chk_low_ram_history.isChecked())   # at once, no restart
        self.settings.setValue("shortcuts/save_on_exit", self.chk_save_shortcuts.isChecked())
        self.settings.setValue("ui/confirm_exit", self.chk_confirm_exit.isChecked())
        self.settings.setValue("files/open_auxiliary_images", self.chk_open_all_hdus.isChecked())
        self.settings.setValue("files/asdf_fill_nodata", self.chk_asdf_fill.isChecked())
        self.settings.setValue("files/smart_view_naming", self.chk_smart_view_naming.isChecked())
        if self._smart_naming_parts:
            self.settings.setValue("files/smart_naming_parts", ",".join(self._smart_naming_parts))
            self.settings.setValue("files/smart_naming_separator", self._smart_naming_sep or "_")
        self.settings.setValue("api/astrometry_key", self.le_astrometry.text().strip())

        # Changes that only take effect on the next start: one restart offer
        # at the end, after everything is saved (_offer_restart).
        restart_reasons: list[str] = []
        if new_swap != getattr(self, "_initial_swap_workdir", ""):
            import tempfile as _tf
            _tmp = os.path.abspath(_tf.gettempdir())
            _chosen = os.path.abspath(os.path.expanduser(new_swap)) if new_swap else ""
            if _chosen == _tmp or _chosen.startswith(_tmp + os.sep):
                choice = ask_action(
                    self,
                    self.tr("Swap folder on /tmp"),
                    self.tr(
                        "The chosen undo/history folder is under the system temp "
                        "directory ({tmp}).\n\n"
                        "On many Linux systems /tmp is a tmpfs (RAM). Large projects "
                        "will then consume RAM for undo history instead of disk."
                    ).format(tmp=_tmp), [
                        Action("choose", self.tr("Choose Another Folder…"), "recommended",
                               self.tr("Pick a folder on a real disk for undo history.")),
                        Action("keep", self.tr("Keep This Folder"), "advanced",
                               self.tr("Fine while memory holds out; undo history then "
                                       "lives in RAM.")),
                    ])
                if choice == "choose":
                    picked = QFileDialog.getExistingDirectory(
                        self, self.tr("Undo/History Swap Folder"), os.path.expanduser("~"))
                    if picked:
                        new_swap = picked
                        self.le_swap_workdir.setText(new_swap)
                        self.settings.setValue(self._swap_workdir_key, new_swap)
            restart_reasons.append(self.tr(
                "Undo/history swap folder changed: new sessions use the new location."))

        # RA/Dec Overlay
        self.settings.setValue("wcs_grid/enabled", self.chk_wcs_enabled.isChecked())
        self.settings.setValue("wcs_grid/mode", "auto" if self.cb_wcs_mode.currentIndex() == 0 else "fixed")
        self.settings.setValue("wcs_grid/step_unit", "deg" if self.cb_wcs_unit.currentIndex() == 0 else "arcmin")
        self.settings.setValue("wcs_grid/step_value", float(self.sp_wcs_step.value()))
        if self._wcs_chart_cfg is not None:
            try:
                from setiastro.saspro.skychart_engine import save_wcs_overlay_config
                save_wcs_overlay_config(self.settings, self._wcs_chart_cfg)
            except Exception as e:
                print(f"[Settings] chart layers not saved: {e}")


        # Updates + Display
        self.settings.setValue("updates/check_on_startup", self.chk_updates_startup.isChecked())
        self.settings.setValue("updates/url", self.le_updates_url.text().strip())
        self.settings.setValue("display/autostretch_24bit", self.chk_autostretch_24bit.isChecked())
        self.settings.setValue("display/smooth_zoom_settle", self.chk_smooth_zoom_settle.isChecked())
        self.settings.setValue("view/touchpad_scroll", self.cb_touchpad_scroll.currentData() or "zoom")
        self.settings.setValue("ui/wheel_edits_values", self.cb_wheel_edits.currentData() or "click")
        try:
            from setiastro.saspro.widgets import wheel_guard
            wheel_guard.refresh()   # applies at once, no restart
        except Exception:
            pass
        self.settings.setValue("display/follow_linear", self.chk_follow_linear.isChecked())
        self.settings.setValue("ui/auto_expand_workspace", self.chk_auto_expand_workspace.isChecked())

        # Pixel readout (loupe) — force odd size/patch for a symmetric crosshair
        self.settings.setValue("loupe/show_info", self.chk_loupe_info.isChecked())
        _lsz = int(self.sp_loupe_size.value())
        if _lsz % 2 == 0:
            _lsz += 1
        self.settings.setValue("loupe/size", _lsz)
        _lpatch = int(self.sp_loupe_patch.value())
        if _lpatch % 2 == 0:
            _lpatch += 1
        self.settings.setValue("loupe/patch", _lpatch)
        self.settings.setValue("loupe/info_font_pt", int(self.sp_loupe_font.value()))

        # accel preference (dynamic)
        pref_idx = int(self.cb_accel_pref.currentIndex())
        pref_key = "auto"
        if 0 <= pref_idx < len(getattr(self, "_accel_items", [])):
            pref_key = (self._accel_items[pref_idx][1] or "auto").lower()
        self.settings.setValue("accel/preferred_backend", pref_key)

        # Custom background: persist the chosen path (empty -> remove)
        bg_path = (self.le_bg_path.text() or "").strip()
        if bg_path:
            self.settings.setValue("ui/custom_background", bg_path)
        else:
            try:
                self.settings.remove("ui/custom_background")
            except Exception:
                self.settings.setValue("ui/custom_background", "")

        # bg_opacity is already saved in real-time by _on_opacity_changed()

        old_color_space = get_working_color_space_from_settings(self.settings)
        new_color_space = self.cb_color_space.currentData() or DEFAULT_COLOR_SPACE
        set_working_color_space_to_settings(new_color_space, self.settings)
        old_viewport_mode = get_viewport_color_mode_from_settings(self.settings)
        new_viewport_mode = self.cb_viewport_color_mode.currentData() or DEFAULT_VIEWPORT_MODE
        set_viewport_color_mode_to_settings(new_viewport_mode, self.settings)
        color_space_changed = new_color_space != old_color_space or new_viewport_mode != old_viewport_mode
        if new_color_space != "sRGB" and not is_profile_available(new_color_space):
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.warning(
                self,
                self.tr("Color profile not found"),
                self._missing_profile_message(new_color_space),
            )

        # Theme
        idx = max(0, self.cb_theme.currentIndex())
        if idx == 0:
            theme_val = "dark"
        elif idx == 1:
            theme_val = "gray"
        elif idx == 2:
            theme_val = "light"
        elif idx == 3:
            theme_val = "system"
        else:
            theme_val = "custom"
        self.settings.setValue("ui/theme", theme_val)

        # Language
        lang_idx = self.cb_language.currentIndex()
        new_lang = self._lang_codes[lang_idx] if 0 <= lang_idx < len(self._lang_codes) else "en"
        save_language(new_lang)
        
        # Apply language change immediately if changed
        if new_lang != self._initial_language:
            restart_reasons.append(self.tr("Language changed."))

        # macOS menu bar vs in-window menus: the menus are built once.
        if sys.platform == "darwin":
            native_menus = self.chk_native_menu_bar.isChecked()
            if native_menus != self._initial_native_menu_bar:
                from setiastro.saspro.gui.macos_help import NATIVE_MENU_BAR_KEY
                self.settings.setValue(NATIVE_MENU_BAR_KEY, native_menus)
                restart_reasons.append(self.tr("The menus move when SASpro restarts."))

        self.settings.sync()

        # Apply now if the parent knows how
        p = self.parent()
        if p and hasattr(p, "apply_theme_from_settings"):
            try:
                p.apply_theme_from_settings()
            except Exception:
                pass
        
        if hasattr(p, "mdi") and hasattr(p.mdi, "viewport"):
                p.mdi.viewport().update()
        if p and hasattr(p, "apply_display_settings_to_open_views"):
            try:
                p.apply_display_settings_to_open_views(force_rebuild=color_space_changed)
            except Exception:
                pass
        try:
            self.settings.remove("paths/cosmic_clarity")
        except Exception:
            pass

        self.settings.setValue("toolbar/icon_size", int(self.sp_icon_size.value()))

        new_icon_pack = self.cb_icon_pack.currentData()
        if new_icon_pack != get_saved_icon_pack():
            save_icon_pack(new_icon_pack)
            restart_reasons.append(self.tr("Icon pack changed."))

        # Apply live
        p = self.parent()
        # Only when changed here: the panel has the same box.
        start_panel = self.chk_start_panel.isChecked()
        if start_panel != self._initial_start_panel:
            if hasattr(p, "_set_start_panel_on_startup"):
                p._set_start_panel_on_startup(start_panel)
            else:
                self.settings.setValue("ui/start_panel", start_panel)
        if p and hasattr(p, "_apply_toolbar_icon_size"):
            try:
                p._apply_toolbar_icon_size()
            except Exception:
                pass
        canvas = getattr(p, "canvas", None) if p else None
        if canvas is not None and hasattr(canvas, "set_auto_expand"):
            try:
                canvas.set_auto_expand(self.chk_auto_expand_workspace.isChecked())
            except Exception:
                pass

        if restart_reasons and offer_restart:
            self._offer_restart(p, restart_reasons)
        self.accept()

    def _offer_restart(self, main, reasons: list[str]):
        """Swap folder, language, icon pack and the macOS menus are set up
        once at startup: offer to restart now, once, after all is saved."""
        from PyQt6.QtWidgets import QMessageBox
        self.settings.sync()
        text = "\n".join(reasons)
        if main is None or not hasattr(main, "restart_app"):
            QMessageBox.information(
                self,
                self.tr("Restart required"),
                text + "\n\n" + self.tr("Please restart SASpro to apply it."),
            )
            return
        if ask_action(
                self, self.tr("Restart required"),
                text + "\n\n" + self.tr("This takes effect when SASpro restarts."), [
                    Action("restart", self.tr("Restart Now"), "recommended",
                           self.tr("Restarts SASpro (it asks first if images are open).")),
                ], icon="question", cancel_label=self.tr("Later")) == "restart":
            # After this dialog has closed; the main window asks first
            # when images are open.
            QTimer.singleShot(0, main.restart_app)

from PyQt6.QtGui import QColor, QFont


class ThemeEditorDialog(QDialog):
    """
    Simple "Custom Theme" editor: lets the user pick main colors and a UI font.
    Colors are stored in QSettings as hex strings (e.g. '#404040').
    """
    def __init__(self, parent, settings: QSettings):
        super().__init__(parent)
        self.settings = settings
        self.setWindowTitle(self.tr("Custom Theme"))
        self.colors: dict[str, QColor] = {}
        self.font_str: str = self.settings.value("ui/custom/font", "", type=str) or ""

        form = QFormLayout(self)

        # Helper: add color pickers for key roles
        self._add_color_picker(form, self.tr("Window / Panels:"),    "ui/custom/window",   QColor(40, 40, 40))
        self._add_color_picker(form, self.tr("Base (Editors):"),     "ui/custom/base",     QColor(24, 24, 24))
        self._add_color_picker(form, self.tr("Alternate Base:"),     "ui/custom/altbase",  QColor(32, 32, 32))
        self._add_color_picker(form, self.tr("Text:"),               "ui/custom/text",     QColor(230, 230, 230))
        self._add_color_picker(form, self.tr("Buttons:"),            "ui/custom/button",   QColor(40, 40, 40))
        self._add_color_picker(form, self.tr("Highlight / Accent:"), "ui/custom/highlight",QColor(30, 144, 255))
        self._add_color_picker(form, self.tr("Link:"),               "ui/custom/link",     QColor(120, 170, 255))
        self._add_color_picker(form, self.tr("Visited Link:"),       "ui/custom/link_visited", QColor(180, 150, 255))

        # Font picker
        self.btn_font = QPushButton(self.tr("Choose…"))
        self.btn_font.setToolTip(self.tr("Pick the font for SASpro's menus and windows in the Custom theme."))
        self.btn_font.clicked.connect(self._pick_font)
        form.addRow(self.tr("UI Font:"), self.btn_font)

        # Buttons
        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self
        )
        btns.accepted.connect(self._save_and_accept)
        btns.rejected.connect(self.reject)
        form.addRow(btns)

    # ---------- helpers ----------

    def _add_color_picker(self, form: QFormLayout, label_text: str,
                          key: str, default: QColor):
        # Load from settings or default
        stored = self.settings.value(key, default.name(), type=str)
        color = QColor(stored) if stored else default
        self.colors[key] = color

        btn = QPushButton(color.name())
        btn.setMinimumWidth(90)
        btn.setStyleSheet(f"background-color: {color.name()}; color: #ffffff;")
        btn.setToolTip(self.tr("Click to choose this color. It is used when the theme is set to Custom."))
        btn.clicked.connect(lambda _=False, k=key, b=btn: self._pick_color(k, b))

        form.addRow(label_text, btn)    # label_text is translated, colon included

    def _pick_color(self, key: str, button: QPushButton):
        initial = self.colors.get(key, QColor("#404040"))
        col = QColorDialog.getColor(initial, self, self.tr("Select Color"))
        if col.isValid():
            self.colors[key] = col
            button.setText(col.name())
            button.setStyleSheet(f"background-color: {col.name()}; color: #ffffff;")

    from PyQt6.QtGui import QFont
    from PyQt6.QtWidgets import QFontDialog

    def _pick_font(self):
        # Load previous font if we have one
        base_str = self.settings.value("ui/custom_font", "", type=str)
        base_font = QFont()
        if base_str:
            try:
                base_font.fromString(base_str)
            except Exception:
                pass

        # ✅ NOTE: (font, ok) — NOT (ok, font)
        font, ok = QFontDialog.getFont(base_font, self, self.tr("Select UI Font"))
        if not ok:
            return  # user cancelled

        # Store and update preview
        self.font_str = font.toString()
        self.settings.setValue("ui/custom_font", self.font_str)
        self.settings.sync()

        # If you have a label/button to show the chosen font:
        try:
            self.font_button.setText(f"{font.family()}, {font.pointSize()} pt")
        except Exception:
            pass

        # Re-apply theme so the new font takes effect
        parent = self.parent()
        if parent and hasattr(parent, "apply_theme_from_settings"):
            try:
                parent.apply_theme_from_settings()
            except Exception:
                pass

    def _save_and_accept(self):
        # Persist colors
        for key, col in self.colors.items():
            self.settings.setValue(key, col.name())

        # Persist font if chosen
        if self.font_str:
            self.settings.setValue("ui/custom/font", self.font_str)

        self.settings.sync()
        self.accept()


class SmartNamingDialog(QDialog):
    """
    Settings > Smart view naming > Customize: which parts make up a view's
    name, in what order, and what goes between them.

    The naming itself lives in doc_manager (SMART_NAME_PARTS and
    _derive_display_name_from_header); this dialog only edits the choice.
    The Settings dialog holds it and saves it when Settings is accepted.
    """

    # A made-up light master, so the example always has every part to show.
    _EXAMPLE_HEADER = {
        "OBJECT": "M31", "FILTER": "Ha", "EXPTIME": 180.0, "NCOMBINE": 65,
        "DATE-OBS": "2025-12-01T06:37:17", "TELESCOP": "RedCat 51",
        "INSTRUME": "ZWO ASI2600MM Pro", "GAIN": 100, "CCD-TEMP": -10.0,
        "XBINNING": 1, "YBINNING": 1,
    }
    _EXAMPLE_PATH = "MasterLight_M31_Ha_starless.fit"

    # Header cards each part reads (card names, so never translated).
    _CARDS = {
        "object": "OBJECT", "filter": "FILTER", "exposure": "EXPTIME",
        "frames": "NCOMBINE", "integration": "LIVETIME, NCOMBINE x EXPTIME",
        "date": "DATE-OBS", "telescope": "TELESCOP", "camera": "INSTRUME",
        "gain": "GAIN", "temp": "CCD-TEMP", "binning": "XBINNING, YBINNING",
    }

    def __init__(self, parent, parts, sep, sample=None):
        super().__init__(parent)
        from setiastro.saspro import doc_manager as _dm
        self._dm = _dm
        self._sample = sample
        self.setWindowTitle(self.tr("Smart View Naming"))
        self.setMinimumWidth(480)

        self._labels = {
            "object": self.tr("Object"),
            "filter": self.tr("Filter"),
            "exposure": self.tr("Exposure"),
            "frames": self.tr("Frames stacked"),
            "integration": self.tr("Total integration"),
            "date": self.tr("Date"),
            "telescope": self.tr("Telescope"),
            "camera": self.tr("Camera"),
            "gain": self.tr("Gain"),
            "temp": self.tr("Sensor temperature"),
            "binning": self.tr("Binning"),
            "processing": self.tr("Processing tags from the file name"),
        }
        self._examples = {
            "object": "M31", "filter": "Ha", "exposure": "180s", "frames": "65x",
            "integration": "3h15m", "date": "2025-12-01", "telescope": "RedCat_51",
            "camera": "ZWO_ASI2600MM_Pro", "gain": "gain100", "temp": "-10C",
            "binning": "bin2", "processing": "starless, crop",
        }

        intro = QLabel(self.tr(
            "Tick the parts to put in a view's name. Drag them, or use Move Up "
            "and Move Down, to set the order. A part the image's header doesn't "
            "have is left out."))
        intro.setWordWrap(True)

        self.list = QListWidget()
        self.list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.list.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._fill(parts)
        # Wide enough for its longest row, so long translations don't scroll sideways,
        # and tall enough to show every part without scrolling.
        self.list.setMinimumWidth(self.list.sizeHintForColumn(0) + 2 * self.list.frameWidth()
                                  + self.list.verticalScrollBar().sizeHint().width())
        self.list.setMinimumHeight(sum(self.list.sizeHintForRow(i) for i in range(self.list.count()))
                                   + 2 * self.list.frameWidth() + 4)

        self.btn_up = QPushButton(self.tr("Move Up"))
        self.btn_down = QPushButton(self.tr("Move Down"))
        self.btn_up.clicked.connect(lambda: self._move(-1))
        self.btn_down.clicked.connect(lambda: self._move(+1))
        col_btns = QVBoxLayout()
        col_btns.addWidget(self.btn_up)
        col_btns.addWidget(self.btn_down)
        col_btns.addStretch(1)
        row_list = QHBoxLayout()
        row_list.addWidget(self.list, 1)
        row_list.addLayout(col_btns)

        self.cb_sep = QComboBox()
        for text, value in ((self.tr("Underscore ( _ )"), "_"),
                            (self.tr("Hyphen ( - )"), "-"),
                            (self.tr("Space"), " ")):
            self.cb_sep.addItem(text, value)
        idx = self.cb_sep.findData(sep if sep in ("_", "-", " ") else "_")
        self.cb_sep.setCurrentIndex(max(0, idx))

        self.lbl_example = QLabel()
        self.lbl_active = QLabel()
        for lbl in (self.lbl_example, self.lbl_active):
            lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form = QFormLayout()
        form.addRow(self.tr("Separator:"), self.cb_sep)
        form.addRow(self.tr("Example:"), self.lbl_example)
        if self._sample is not None:
            form.addRow(self.tr("Active image:"), self.lbl_active)

        note = QLabel(self.tr(
            "If Object is ticked and an image has no object name, its view "
            "keeps the file name. Names change for images opened from now on; "
            "open views keep theirs."))
        note.setWordWrap(True)
        self.lbl_warn = QLabel(self.tr(
            "Tick at least one part besides the processing tags."))
        self.lbl_warn.setStyleSheet("color: #d9534f;")

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
            | QDialogButtonBox.StandardButton.RestoreDefaults)
        # SASpro loads no qtbase .qm, so Qt's own button texts stay English.
        for which, text in ((QDialogButtonBox.StandardButton.Ok, self.tr("OK")),
                            (QDialogButtonBox.StandardButton.Cancel, self.tr("Cancel")),
                            (QDialogButtonBox.StandardButton.RestoreDefaults,
                             self.tr("Restore Defaults"))):
            self.buttons.button(which).setText(text)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(
            self._restore_defaults)

        lay = QVBoxLayout(self)
        lay.addWidget(intro)
        lay.addLayout(row_list, 1)
        lay.addLayout(form)
        lay.addWidget(note)
        lay.addWidget(self.lbl_warn)
        lay.addWidget(self.buttons)

        self.list.itemChanged.connect(self._schedule_update)
        self.list.model().rowsMoved.connect(self._schedule_update)
        self.list.model().rowsInserted.connect(self._schedule_update)
        self.list.currentRowChanged.connect(self._update_move_buttons)
        self.cb_sep.currentIndexChanged.connect(self._schedule_update)
        self._update_preview()
        self._update_move_buttons()

    # ---- list ----------------------------------------------------------
    def _fill(self, parts):
        chosen = self._dm.clean_smart_name_parts(parts) or list(self._dm.SMART_NAME_DEFAULT_PARTS)
        order = chosen + [k for k in self._dm.SMART_NAME_PARTS if k not in chosen]
        self.list.blockSignals(True)
        self.list.clear()
        for key in order:
            item = QListWidgetItem(f"{self._labels[key]}    ({self._examples[key]})")
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                          | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsDragEnabled)
            item.setCheckState(Qt.CheckState.Checked if key in chosen
                               else Qt.CheckState.Unchecked)
            if key == "processing":
                item.setToolTip(self.tr(
                    "Words such as starless, crop, drizzle or mask found in the "
                    "file name, so a starless copy doesn't get its master's name."))
            else:
                item.setToolTip(self.tr("From the {0} header card.").format(self._CARDS[key]))
            self.list.addItem(item)
        self.list.blockSignals(False)

    def _move(self, step: int):
        row = self.list.currentRow()
        dest = row + step
        if row < 0 or not (0 <= dest < self.list.count()):
            return
        item = self.list.takeItem(row)
        self.list.insertItem(dest, item)
        self.list.setCurrentRow(dest)
        self._schedule_update()

    def _update_move_buttons(self, *_):
        row = self.list.currentRow()
        self.btn_up.setEnabled(row > 0)
        self.btn_down.setEnabled(0 <= row < self.list.count() - 1)

    def _restore_defaults(self):
        self._fill(self._dm.SMART_NAME_DEFAULT_PARTS)
        self.cb_sep.setCurrentIndex(max(0, self.cb_sep.findData(
            self._dm.SMART_NAME_DEFAULT_SEPARATOR)))
        self._update_preview()

    # ---- result + preview ------------------------------------------------
    def chosen(self) -> tuple[list[str], str]:
        parts = []
        for i in range(self.list.count()):
            item = self.list.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                parts.append(item.data(Qt.ItemDataRole.UserRole))
        return parts, (self.cb_sep.currentData() or "_")

    def _schedule_update(self, *_):
        # A drag-and-drop move is still under way when rowsInserted fires.
        QTimer.singleShot(0, self._update_preview)

    def _update_preview(self):
        parts, sep = self.chosen()
        ok = any(p != "processing" for p in parts)
        self.lbl_warn.setVisible(not ok)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(ok)
        self._update_move_buttons()
        if not ok:
            self.lbl_example.setText("—")
            self.lbl_active.setText("—")
            return
        derive = self._dm._derive_display_name_from_header
        ex = derive(self._EXAMPLE_HEADER, None, path=self._EXAMPLE_PATH, parts=parts, sep=sep)
        self.lbl_example.setText(f"<b>{_html_escape(ex or '')}</b>")
        if self._sample is not None:
            hdr, path = self._sample
            try:
                name = derive(hdr, None, path=path, parts=parts, sep=sep)
            except Exception:
                name = None
            if name:
                self.lbl_active.setText(f"<b>{_html_escape(name)}</b>")
            else:
                self.lbl_active.setText(self.tr("(not enough in its header: keeps its file name)"))


def _html_escape(s: str) -> str:
    import html
    return html.escape(str(s))
