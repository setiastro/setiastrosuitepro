#saspro/widgets/action_prompt.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
A message that offers its fixes as buttons.

When a tool has to stop and the fix is something SASpro can do itself (plate
solve the image, open Settings at the right page, install a model, run the
missing step), don't describe the fix in the text: offer it as a button that
does it, then carry on. Each button has a role, shown by its color, in the
same three colors in every theme (Frank, 2026-12-03, from Stuart Mair's
feedback):

    recommended  green  the best choice, or the only sensible one
    advanced     amber  works, but needs more care or know-how
    risky        red    may give bad data or can't be undone
    neutral      plain  anything else

    from setiastro.saspro.widgets.action_prompt import Action, ask_action

    choice = ask_action(
        self, self.tr("Image Not Plate-Solved"),
        self.tr("Only 28 of 1390 catalog stars match this image: its WCS doesn't "
                "fit the pixels (cropped or resized after it was solved)."),
        [Action("solve", self.tr("Plate Solve and Retry"), "recommended",
                self.tr("Solves this image, then fetches the stars again.")),
         Action("go", self.tr("Continue Anyway"), "risky",
                self.tr("Uses the 28 matches; the zero point may be off."))],
        details=self.tr("Catalog stars: 1390\\nMatched: 28"))
    if choice == "solve":
        ...

ask_action() returns the chosen Action's key, or None for Cancel / Esc /
closing the window. An Action may carry `run`, a callable run after the
dialog closes. Put the recommended action first; it is the default button.
The text says what happened and why, in plain words; the buttons say what
each fix does.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from PyQt6.QtCore import QCoreApplication, Qt
from PyQt6.QtWidgets import (
    QDialog, QGridLayout, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton,
    QSizePolicy, QStyle, QToolButton, QVBoxLayout, QWidget,
)

from setiastro.saspro.widgets.theme_colors import CONTROL_RADIUS, soft_text


def _tr(text: str) -> str:
    return QCoreApplication.translate("ActionPrompt", text)


# Fixed on purpose: the role must read the same in Gray, Dark, Light and Custom.
# Each pair is (background, text); hover lightens the background.
ROLE_COLORS = {
    "recommended": ("#2E7D32", "#FFFFFF"),   # green
    "advanced":    ("#C98A00", "#1A1A1A"),   # amber
    "risky":       ("#C62828", "#FFFFFF"),   # red
}
_HOVER = {
    "recommended": "#388E3C",
    "advanced":    "#E0A000",
    "risky":       "#D32F2F",
}


def _role_tip(role: str) -> str:
    return {
        "recommended": _tr("Green: recommended."),
        "advanced": _tr("Amber: works, but needs more care or know-how."),
        "risky": _tr("Red: may give bad data or can't be undone."),
    }.get(role, "")


@dataclass
class Action:
    key: str
    label: str
    role: str = "neutral"          # recommended | advanced | risky | neutral
    detail: str = ""               # one line under/next to the button: what it does
    run: Optional[Callable[[], object]] = None


def style_action_button(btn: QPushButton, role: str) -> None:
    """Color any QPushButton by role (also usable outside ask_action, e.g. a
    tool's own one-click button)."""
    if role not in ROLE_COLORS:
        return
    bg, fg = ROLE_COLORS[role]
    btn.setObjectName(f"ActionRole_{role}")
    btn.setStyleSheet(
        "QPushButton { background: %s; color: %s; border: 1px solid %s; "
        "border-radius: %dpx; padding: 5px 14px; font-weight: 600; }"
        "QPushButton:hover { background: %s; }"
        "QPushButton:focus { border: 2px solid palette(highlight); }"
        "QPushButton:disabled { background: palette(button); color: palette(mid); }"
        % (bg, fg, bg, CONTROL_RADIUS, _HOVER.get(role, bg), ))


class ActionPrompt(QDialog):
    min_max_buttons = False   # a message box: close only (widgets/window_buttons.py)

    def __init__(self, parent: Optional[QWidget], title: str, text: str,
                 actions: Sequence[Action], *, details: str = "",
                 icon: str = "warning", cancel_label: Optional[str] = None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.choice: Optional[str] = None
        self._actions = list(actions)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 12)
        root.setSpacing(10)

        top = QHBoxLayout()
        top.setSpacing(12)
        std = {
            "warning": QStyle.StandardPixmap.SP_MessageBoxWarning,
            "error": QStyle.StandardPixmap.SP_MessageBoxCritical,
            "info": QStyle.StandardPixmap.SP_MessageBoxInformation,
            "question": QStyle.StandardPixmap.SP_MessageBoxQuestion,
        }.get(icon)
        if std is not None:
            ic = QLabel(self)
            ic.setPixmap(self.style().standardIcon(std).pixmap(36, 36))
            ic.setAlignment(Qt.AlignmentFlag.AlignTop)
            top.addWidget(ic, 0, Qt.AlignmentFlag.AlignTop)
        msg = QLabel(text, self)
        msg.setTextFormat(Qt.TextFormat.PlainText)
        msg.setWordWrap(True)
        msg.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        msg.setMinimumWidth(380)
        msg.setMaximumWidth(560)
        top.addWidget(msg, 1)
        root.addLayout(top)

        if details:
            box = QPlainTextEdit(self)
            box.setPlainText(details)
            box.setReadOnly(True)
            box.setMaximumHeight(140)
            box.setVisible(False)
            tog = QToolButton(self)
            tog.setText(_tr("Show details"))
            tog.setCheckable(True)
            tog.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)

            def _flip(on: bool):
                box.setVisible(on)
                tog.setText(_tr("Hide details") if on else _tr("Show details"))
                self.adjustSize()
            tog.toggled.connect(_flip)
            root.addWidget(tog, 0, Qt.AlignmentFlag.AlignLeft)
            root.addWidget(box)

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        default_set = False
        for row, act in enumerate(self._actions):
            btn = QPushButton(act.label, self)
            btn.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            btn.setAutoDefault(False)
            style_action_button(btn, act.role)
            tip = " ".join(t for t in (act.detail, _role_tip(act.role)) if t)
            if tip:
                btn.setToolTip(tip)
            btn.clicked.connect(lambda _=False, k=act.key: self._pick(k))
            if not default_set and act.role == "recommended":
                btn.setDefault(True)
                btn.setFocus()
                default_set = True
            grid.addWidget(btn, row, 0)
            if act.detail:
                lab = QLabel(act.detail, self)
                lab.setWordWrap(True)
                soft_text(lab)
                grid.addWidget(lab, row, 1)
        grid.setColumnStretch(1, 1)
        root.addLayout(grid)

        bottom = QHBoxLayout()
        bottom.addStretch(1)
        cancel = QPushButton(cancel_label or _tr("Cancel"), self)
        cancel.setAutoDefault(False)
        cancel.clicked.connect(self.reject)
        bottom.addWidget(cancel)
        root.addLayout(bottom)

    def showEvent(self, event):
        super().showEvent(event)
        if getattr(self, "_fitted", False):
            return
        self._fitted = True
        # Qt caps a new window at 2/3 of the screen, and a long wrapped message
        # (German Download Failed on a 1366x768 laptop) lost its last lines
        # under the buttons. Grow to what the text needs, up to the screen.
        try:
            need = self.layout().totalHeightForWidth(self.width())
            avail = self.screen().availableGeometry()
            if need > self.height():
                h = min(need, avail.height() - 40)
                self.resize(self.width(), h)
                if self.frameGeometry().bottom() > avail.bottom():
                    self.move(self.x(), max(avail.top(), avail.bottom() - self.frameGeometry().height()))
        except Exception:
            pass

    def _pick(self, key: str):
        self.choice = key
        self.accept()


def offer_open_image(parent: Optional[QWidget], title: str = "") -> bool:
    """No image to work on: the main window's Open Image… prompt (green
    Open Image… -> File > Open). True when an image is active afterwards, so
    the caller can carry on; False on Cancel or when nothing was opened."""
    from PyQt6.QtWidgets import QApplication
    main, w = None, parent
    while w is not None:
        if hasattr(w, "_prompt_open_image"):
            main = w
            break
        w = w.parent() if hasattr(w, "parent") else None
    if main is None:
        main = next((t for t in QApplication.topLevelWidgets()
                     if hasattr(t, "_prompt_open_image")), None)
    if main is None:
        return False
    try:
        # retrigger=False: the caller (a tool) carries on itself
        return bool(main._prompt_open_image(title, retrigger=False))
    except Exception:
        return False


def ask_action(parent: Optional[QWidget], title: str, text: str,
               actions: Sequence[Action], *, details: str = "",
               icon: str = "warning", cancel_label: Optional[str] = None) -> Optional[str]:
    """Show the prompt; return the chosen action's key (None = cancelled).
    The chosen action's `run`, if any, is called after the dialog closes."""
    dlg = ActionPrompt(parent, title, text, actions, details=details,
                       icon=icon, cancel_label=cancel_label)
    dlg.exec()
    key = dlg.choice
    dlg.deleteLater()
    if key is None:
        return None
    for act in actions:
        if act.key == key and act.run is not None:
            act.run()
            break
    return key
