#src/setiastro/saspro/gaia_quad_tab.py
#!/usr/bin/env python3
# ======================================================
#  gaia_quad_tab.py  —  "Blind Solve Index" tab for the Gaia Local Library
#
#  Builds the quad-hash layers LOCALLY from the Gaia catalogs already on disk.
#  Nothing is downloaded here. If the user has the Bright (G < 17) astrometric
#  tier — the one marked Recommended — every layer that matters is buildable,
#  because layers 2-7 need nothing fainter than G ~ 13.6 and that all lives in
#  gaia_astro_lt15.sqlite.
#
#  Written by Franklin Marek
#  www.setiastro.com
# ======================================================

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PyQt6.QtCore import Qt, QThread, pyqtSignal as _Signal
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
    QMessageBox, QProgressBar, QPushButton, QScrollArea, QSpinBox, QVBoxLayout,
    QWidget,
)

from setiastro.saspro.gaia_quad_builder import default_workers as _default_workers
from setiastro.saspro.gaia_quad_index import (
    QUAD_LAYER_DEFS, QuadLayerDef, fmt_size, pending_layer_path, read_saq_header,
    get_quad_library_dir, set_quad_library_dir, refresh_quad_library,
    close_quad_library,
)


# ─────────────────────────────────────────────────────────────────────────────
#  Worker
# ─────────────────────────────────────────────────────────────────────────────

class QuadBuildWorker(QThread):
    layer_progress = _Signal(int, float, str)      # layer index, 0..1, message
    layer_done = _Signal(int, bool, str)           # layer index, ok, message
    all_done = _Signal(int, int)                   # built, failed
    cancelled = _Signal()

    def __init__(self, layers: List[QuadLayerDef], out_dir: Path,
                 astro_dir: Optional[Path], xp_dir: Optional[Path],
                 workers: int = 1, parent=None):
        super().__init__(parent)
        self._layers = list(layers)
        self._out = Path(out_dir)
        self._astro = astro_dir
        self._xp = xp_dir
        self._workers = max(1, int(workers))
        self._cancel = False
        self._current = -1

    def cancel(self):
        self._cancel = True

    def run(self):
        from setiastro.saspro.gaia_quad_builder import build_layer, open_source

        source, info = open_source(self._astro, self._xp)
        if source is None:
            self.all_done.emit(0, len(self._layers))
            for d in self._layers:
                self.layer_done.emit(d.index, False, self.tr("No Gaia catalogue installed."))
            return

        built = failed = 0
        try:
            for d in self._layers:
                if self._cancel:
                    self.cancelled.emit()
                    return
                self._current = d.index
                if source.depth() + 1e-6 < d.gmag_limit:
                    failed += 1
                    self.layer_done.emit(
                        d.index, False,
                        self.tr("Needs stars to G ≤ {0:.1f}; the installed catalogue only reaches G ≤ {1:.1f}.").format(d.gmag_limit, source.depth()))
                    continue
                try:
                    stats = build_layer(
                        d, self._out / d.filename, source,
                        progress=lambda f, m, i=d.index: self.layer_progress.emit(i, f, m),
                        cancel=lambda: self._cancel,
                        workers=self._workers)
                    built += 1
                    self.layer_done.emit(
                        d.index, True,
                        f"{stats['n_quads']:,} quads · "
                        f"{fmt_size(stats['bytes'])} · {stats['seconds']:.0f}s")
                except RuntimeError as e:
                    if "cancelled" in str(e):
                        self.cancelled.emit()
                        return
                    failed += 1
                    self.layer_done.emit(d.index, False, str(e))
                except Exception as e:
                    failed += 1
                    self.layer_done.emit(d.index, False, f"{type(e).__name__}: {e}")
        finally:
            try:
                source.close()
            except Exception:
                pass
        self.all_done.emit(built, failed)


# ─────────────────────────────────────────────────────────────────────────────
#  Row
# ─────────────────────────────────────────────────────────────────────────────

class _QuadRowWidget(QFrame):
    build_requested = _Signal(int)
    remove_requested = _Signal(int)

    def __init__(self, d: QuadLayerDef, parent=None):
        super().__init__(parent)
        self._d = d
        self.setFrameStyle(QFrame.Shape.StyledPanel)
        self.setStyleSheet("QFrame { border:1px solid #2a2a3e; border-radius:6px; "
                           "background:#12121f; }")

        outer = QHBoxLayout(self)
        outer.setContentsMargins(12, 10, 12, 10)
        outer.setSpacing(12)

        self._dot = QLabel("●")
        self._dot.setFixedWidth(16)
        self._dot.setAlignment(Qt.AlignmentFlag.AlignCenter)
        outer.addWidget(self._dot)

        self._chk = QCheckBox()
        self._chk.setChecked(d.recommended)
        self._chk.setToolTip(self.tr("Include this layer when you press "
                             "“Build Selected”."))
        # Qt draws an unstyled indicator through the stylesheet engine as soon
        # as any ancestor carries a stylesheet -- and this row sets one. On a
        # dark background that indicator comes out invisible, so the box has
        # to be drawn explicitly.
        self._chk.setStyleSheet("""
            QCheckBox { background: transparent; border: none; spacing: 0px; }
            QCheckBox::indicator {
                width: 15px; height: 15px;
                border: 1px solid #5b6680; border-radius: 3px;
                background: #0a0a18;
            }
            QCheckBox::indicator:hover { border-color: #8b97b5; }
            QCheckBox::indicator:checked {
                background: #4a7cf0; border: 1px solid #6f9bff;
            }
            QCheckBox::indicator:checked:hover { background: #5d8bf7; }
            QCheckBox::indicator:disabled {
                border-color: #2f3442; background: #14141f;
            }
            QCheckBox::indicator:checked:disabled { background: #2b3a5c; }
        """)
        outer.addWidget(self._chk)

        info = QVBoxLayout()
        info.setSpacing(3)

        trow = QHBoxLayout()
        t = QLabel(d.label)
        t.setStyleSheet("font-weight:bold; font-size:13px; color:#e0e0ff; border:none;")
        trow.addWidget(t)
        if d.recommended:
            b = QLabel(self.tr("Recommended"))
            b.setStyleSheet("font-size:10px; color:#44cc88; font-weight:bold; "
                            "border:1px solid #44cc88; border-radius:3px; padding:1px 5px;")
            trow.addWidget(b)
        trow.addStretch()
        info.addLayout(trow)

        desc = QLabel(self.tr("Solves {0}  ·  needs stars to G ≤ "
                              "{1:.1f}  ·  about {2:,} quads, "
                              "{3}").format(d.field_label, d.gmag_limit, d.est_quads,
                                            fmt_size(d.est_bytes))
                      + (self.tr("  ·  builds in {0}").format(d.build_note) if d.build_note else ""))
        desc.setStyleSheet("font-size:11px; color:#888; border:none;")
        desc.setWordWrap(True)
        info.addWidget(desc)

        self._warn = QLabel(f"⚠  {d.warning}")
        self._warn.setStyleSheet("font-size:11px; color:#ddaa44; border:none;")
        self._warn.setWordWrap(True)
        self._warn.setVisible(bool(d.warning))
        info.addWidget(self._warn)

        # Built from an older Gaia release than the catalog now installed.
        self._stale = QLabel("")
        self._stale.setStyleSheet("font-size:11px; color:#ddaa44; border:none;")
        self._stale.setWordWrap(True)
        self._stale.setVisible(False)
        info.addWidget(self._stale)

        self._stats = QLabel("")
        self._stats.setStyleSheet("font-size:11px; color:#6688aa; border:none;")
        self._stats.setWordWrap(True)
        info.addWidget(self._stats)
        outer.addLayout(info, stretch=1)

        self._prog = QProgressBar()
        self._prog.setFixedWidth(200)
        self._prog.setVisible(False)
        self._prog.setTextVisible(True)
        self._prog.setStyleSheet("""
            QProgressBar { border:1px solid #333; border-radius:3px;
                background:#0a0a18; color:#aaa; text-align:center; font-size:9px; }
            QProgressBar::chunk { background:#4466cc; border-radius:2px; }
        """)
        outer.addWidget(self._prog)

        br = QHBoxLayout()
        br.setSpacing(6)
        self._btn_build = QPushButton(self.tr("Build"))
        self._btn_build.setFixedWidth(80)
        self._btn_build.setStyleSheet(self._style("#224488", "#3366cc"))
        self._btn_build.clicked.connect(lambda: self.build_requested.emit(d.index))
        self._btn_build.setToolTip(self.tr(
            "Build (or rebuild) just this layer now, from the Gaia catalog "
            "already on this computer. Nothing is downloaded."))
        self._btn_remove = QPushButton(self.tr("Remove"))
        self._btn_remove.setFixedWidth(80)
        self._btn_remove.setStyleSheet(self._style("#442222", "#883333"))
        self._btn_remove.setToolTip(self.tr(
            "Delete this layer's file to free disk space. You can rebuild it "
            "at any time."))
        self._btn_remove.clicked.connect(lambda: self.remove_requested.emit(d.index))
        br.addWidget(self._btn_build)
        br.addWidget(self._btn_remove)
        outer.addLayout(br)

    @staticmethod
    def _style(bg, hover):
        return (f"QPushButton {{ background:{bg}; color:#ddd; border:1px solid #444; "
                f"border-radius:4px; padding:4px 8px; font-size:11px; }}"
                f"QPushButton:hover {{ background:{hover}; }}"
                f"QPushButton:disabled {{ color:#555; background:#1a1a2e; }}")

    @property
    def selected(self) -> bool:
        return self._chk.isChecked()

    def set_state(self, built: bool, buildable: bool, detail: str, size: int = 0,
                  hdr: Optional[dict] = None,
                  stale: Optional[Tuple[str, str]] = None,
                  pending: bool = False):
        stale = stale if built else None
        pending = pending and built
        self._stale.setVisible(bool(stale) or pending)
        if pending:
            self._stale.setText(self.tr(
                "⚠  Rebuilt, but the old layer file is still in use, so blind solves "
                "keep using it for now. Close any other SASpro window, or restart "
                "SASpro, to switch to the new one."))
        elif stale:
            self._stale.setText(self.tr(
                "⚠  Built from Gaia {0}; the installed catalog is now Gaia {1}. "
                "Rebuild this layer to use it.").format(*stale))
        if built:
            self._dot.setStyleSheet("color:#ddaa44; font-size:14px;" if stale or pending else
                                    "color:#44cc66; font-size:14px;")
            # Once a layer exists, report what it actually holds rather than
            # the estimate above it -- the estimate is a projection, the
            # header is the truth.
            if hdr:
                self._stats.setText(
                    self.tr("Built  ·  {0:,} quads from {1:,} stars  ·  {2} on disk  ·  epoch {3:.1f}").format(hdr['n_quads'], hdr['n_stars'], fmt_size(size), hdr['epoch'])
                    + (f"  ·  Gaia {hdr['release']}" if hdr.get("release") else ""))
            else:
                self._stats.setText(self.tr("Built  ·  {0} on disk").format(fmt_size(size))
                                    if size else self.tr("Built"))
            self._btn_build.setText(self.tr("Rebuild"))
            self._btn_build.setEnabled(buildable)
            self._btn_remove.setVisible(True)
        else:
            self._btn_remove.setVisible(False)
            self._btn_build.setText(self.tr("Build"))
            self._btn_build.setEnabled(buildable)
            if buildable:
                self._dot.setStyleSheet("color:#555; font-size:14px;")
                self._stats.setText(self.tr("Not built"))
            else:
                self._dot.setStyleSheet("color:#aa4444; font-size:14px;")
                self._stats.setText(detail)
        self._chk.setEnabled(buildable)

    def set_busy(self, busy: bool):
        self._btn_build.setEnabled(not busy)
        self._btn_remove.setEnabled(not busy)
        self._chk.setEnabled(not busy)
        self._prog.setVisible(busy)
        if not busy:
            self._prog.setValue(0)

    def set_progress(self, frac: float, msg: str):
        self._prog.setVisible(True)
        self._prog.setMaximum(1000)
        self._prog.setValue(int(frac * 1000))
        self._prog.setFormat(f"{frac*100:.0f}%")
        self._stats.setText(msg)


# ─────────────────────────────────────────────────────────────────────────────
#  Tab
# ─────────────────────────────────────────────────────────────────────────────

class BlindSolveIndexTab(QWidget):
    library_changed = _Signal()
    stale_changed = _Signal(int)        # layers built from an older Gaia release

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rows: Dict[int, _QuadRowWidget] = {}
        self._worker: Optional[QuadBuildWorker] = None
        self._stale: Dict[int, Tuple[str, str]] = {}
        self._build_ui()
        self.refresh()

    # ── ui ───────────────────────────────────────────────────────────────

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(8)

        info = QLabel(
            self.tr("Blind solving finds the field from the star pattern alone — no RA/Dec, "
            "no field of view, no hints. These index layers are <b>built locally "
            "from the Gaia data you already downloaded</b>; nothing extra comes off "
            "the wire.<br><br>"
            "A layer is tied to one angular scale and solves fields from about 2.5× "
            "to 8× its quad size, so the layers overlap. Build the Recommended set "
            "and you cover roughly 20′ to 25° fields — everything most imaging rigs "
            "produce — from the Bright (G&nbsp;&lt;&nbsp;17) astrometric tier alone.")
        )
        info.setWordWrap(True)
        info.setStyleSheet("color:#778; font-size:11px; margin-bottom:4px;")
        root.addWidget(info)

        self._src_lbl = QLabel("")
        self._src_lbl.setWordWrap(True)
        self._src_lbl.setStyleSheet("font-size:11px; color:#6688aa;")
        root.addWidget(self._src_lbl)

        # Shown when built layers come from an older Gaia release than the
        # catalog now installed (the user updated DR3 -> DR4 after building).
        self._stale_box = QWidget()
        srow = QHBoxLayout(self._stale_box)
        srow.setContentsMargins(0, 0, 0, 0)
        self._stale_lbl = QLabel("")
        self._stale_lbl.setWordWrap(True)
        self._stale_lbl.setStyleSheet("font-size:11px; color:#ddaa44;")
        srow.addWidget(self._stale_lbl, stretch=1)
        b_stale = QPushButton(self.tr("Rebuild These"))
        b_stale.setToolTip(self.tr(
            "Rebuilds the layers marked ⚠ from the Gaia catalog already on this "
            "computer. Nothing is downloaded."))
        b_stale.clicked.connect(self.rebuild_stale)
        srow.addWidget(b_stale)
        self._stale_box.setVisible(False)
        root.addWidget(self._stale_box)

        drow = QHBoxLayout()
        drow.addWidget(QLabel(self.tr("Index folder:")))
        self._dir_lbl = QLabel("")
        self._dir_lbl.setStyleSheet("color:#6688aa; font-size:11px; font-family:monospace;")
        self._dir_lbl.setWordWrap(True)
        drow.addWidget(self._dir_lbl, stretch=1)
        b_change = QPushButton(self.tr("Change Location…"))
        b_change.setFixedWidth(130)
        b_change.setToolTip(self.tr(
            "Pick another folder for the index files, for example a drive with "
            "more free space. You are asked whether to move built layers there."))
        b_change.clicked.connect(self._change_location)
        drow.addWidget(b_change)
        b_open = QPushButton(self.tr("Open Folder"))
        b_open.setFixedWidth(100)
        b_open.clicked.connect(self._open_folder)
        drow.addWidget(b_open)
        root.addLayout(drow)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border:none; background:transparent; }")
        cont = QWidget()
        cont.setStyleSheet("background:transparent;")
        self._list = QVBoxLayout(cont)
        self._list.setSpacing(8)
        for d in QUAD_LAYER_DEFS:
            row = _QuadRowWidget(d)
            row.build_requested.connect(lambda i: self._start([i]))
            row.remove_requested.connect(self._remove)
            self._list.addWidget(row)
            self._rows[d.index] = row
        self._list.addStretch()
        scroll.setWidget(cont)
        root.addWidget(scroll, stretch=1)

        brow = QHBoxLayout()
        workers_label = QLabel(self.tr("Reader processes:"))
        brow.addWidget(workers_label)
        self._spin_workers = QSpinBox()
        self._spin_workers.setRange(1, 16)
        self._spin_workers.setValue(_default_workers())
        tip = self.tr(
            "How many processes read the Gaia catalog at once during a build. "
            "Higher = faster on a fast drive with many CPU cores, at little "
            "memory cost. Set 1 if the catalog is on a slow drive.")
        workers_label.setToolTip(tip)
        self._spin_workers.setToolTip(tip)
        self._spin_workers.valueChanged.connect(self._save_workers)
        brow.addWidget(self._spin_workers)
        brow.addSpacing(12)
        self._status = QLabel("")
        self._status.setStyleSheet("color:#668; font-size:11px;")
        self._status.setWordWrap(True)
        brow.addWidget(self._status, stretch=1)
        self._btn_all = QPushButton(self.tr("Build Selected"))
        self._btn_all.setFixedWidth(130)
        self._btn_all.setToolTip(self.tr(
            "Build every ticked layer in turn, from the Gaia catalog already on "
            "this computer. Layers already finished stay usable if you cancel."))
        self._btn_all.clicked.connect(self._build_selected)
        brow.addWidget(self._btn_all)
        self._btn_cancel = QPushButton(self.tr("Cancel"))
        self._btn_cancel.setFixedWidth(90)
        self._btn_cancel.setVisible(False)
        self._btn_cancel.clicked.connect(self._cancel)
        brow.addWidget(self._btn_cancel)
        root.addLayout(brow)

    # ── state ────────────────────────────────────────────────────────────

    def _source_dirs(self):
        from setiastro.saspro.gaia_database import (
            get_astro_library_dir, get_library_dir)
        try:
            a = get_astro_library_dir()
        except Exception:
            a = None
        try:
            x = get_library_dir()
        except Exception:
            x = None
        return a, x

    def refresh(self):
        from setiastro.saspro.gaia_quad_builder import layer_staleness, open_source

        d = get_quad_library_dir()
        self._dir_lbl.setText(str(d))

        astro, xp = self._source_dirs()
        source, info = open_source(astro, xp)
        stale: Dict[int, Tuple[str, str]] = {}
        try:
            for x in QUAD_LAYER_DEFS:
                p = self._effective_path(d / x.filename)
                if p.exists():
                    s = layer_staleness(x, p, source)
                    if s:
                        stale[x.index] = s
        except Exception as e:
            print(f"[BlindSolveIndexTab] release check failed: {e}")
        finally:
            if source is not None:
                source.close()

        depth = info.depth
        if depth <= 0:
            self._src_lbl.setText(
                self.tr("<span style='color:#cc8844;'>No Gaia catalogue installed. "
                "Install the <b>Bright (G &lt; 17)</b> tier on the Astrometry tab "
                "— that single tier covers every Recommended layer here.</span>"))
        else:
            n_ok = sum(1 for x in QUAD_LAYER_DEFS if depth >= x.gmag_limit - 1e-6)
            self._src_lbl.setText(
                self.tr("Source: {0}  ·  {1} of {2} layers buildable").format(info.detail, n_ok, len(QUAD_LAYER_DEFS)))

        built = 0
        tot_quads = tot_stars = tot_bytes = 0
        for x in QUAD_LAYER_DEFS:
            p = self._effective_path(d / x.filename)
            pending = p.name.endswith(".new")
            is_built = p.exists()
            built += is_built
            can = depth >= x.gmag_limit - 1e-6
            detail = (self.tr("Needs stars to G ≤ {0:.1f} — install a deeper "
                              "tier (have G ≤ {1:.1f})").format(x.gmag_limit, depth) if depth > 0 else
                      self.tr("No Gaia catalogue installed"))
            size = p.stat().st_size if is_built else 0
            # The header read here is the one the row already needs, so the
            # totals cost nothing extra.
            hdr = read_saq_header(p) if is_built else None
            if is_built:
                tot_bytes += size
                if hdr:
                    tot_quads += int(hdr.get("n_quads", 0) or 0)
                    tot_stars += int(hdr.get("n_stars", 0) or 0)
            self._rows[x.index].set_state(is_built, can, detail, size, hdr,
                                          stale.get(x.index), pending)

        self._stale = stale
        summary = self.stale_summary()
        if summary:
            self._stale_lbl.setText(self.tr(
                "⚠  {0} built layer(s) come from Gaia {1}, but the installed catalog "
                "is now Gaia {2}. Rebuild them so blind solves use it.").format(*summary))
        self._stale_box.setVisible(bool(summary))
        self.stale_changed.emit(len(stale))

        if built:
            self._status.setText(
                self.tr("{0}/{1} layers built  ·  {2:,} quads from {3:,} index stars  ·  {4} on disk  ·  blind solving is active").format(built, len(QUAD_LAYER_DEFS), tot_quads, tot_stars, fmt_size(tot_bytes)))
        else:
            self._status.setText(
                self.tr("0/{0} layers built  ·  blind solving is unavailable until at least one layer is built").format(len(QUAD_LAYER_DEFS)))

    @staticmethod
    def _effective_path(p: Path) -> Path:
        """The file a layer will be once the library next opens: a rebuild
        still waiting for its old file to be released (.saq.new), else the
        layer itself."""
        new = pending_layer_path(p)
        return new if new.exists() else p

    def stale_summary(self) -> Optional[Tuple[int, str, str]]:
        """(layers, built-from release(s), installed release(s)) for the layers
        built from an older Gaia release than the catalog now installed."""
        if not self._stale:
            return None
        olds = sorted({s[0] for s in self._stale.values()})
        news = sorted({s[1] for s in self._stale.values()})
        return len(self._stale), "/".join(olds), "/".join(news)

    def rebuild_stale(self):
        if self._stale:
            self._start(sorted(self._stale))

    # ── build ────────────────────────────────────────────────────────────

    def _build_selected(self):
        want = [d for d in QUAD_LAYER_DEFS if self._rows[d.index].selected]
        if not want:
            from setiastro.saspro.widgets.guide_hint import point_at
            first = next((self._rows[d.index]._chk for d in QUAD_LAYER_DEFS
                          if self._rows[d.index]._chk.isEnabled()), None)
            if first is not None:
                point_at(first, self.tr(
                    "Tick the box at the left of each layer you want, then "
                    "click Build Selected."))
            else:
                point_at(self._src_lbl, self.tr(
                    "No layer can be built yet: install a Gaia catalog tier "
                    "on the Astrometry tab first."))
            return
        self._start([d.index for d in want])

    def _start(self, indices: List[int]):
        if self._worker is not None and self._worker.isRunning():
            from setiastro.saspro.widgets.guide_hint import point_at
            point_at(self._btn_cancel, self.tr(
                "A build is already running. Wait for it to finish, or click "
                "Cancel to stop it."))
            return
        defs = [d for d in QUAD_LAYER_DEFS if d.index in set(indices)]
        heavy = [d for d in defs if d.warning]
        if heavy:
            from setiastro.saspro.widgets.action_prompt import Action, ask_action
            names = "\n".join(f"  • {d.label}: {d.warning}" for d in heavy)
            light = [d for d in defs if not d.warning]
            actions = []
            if light:
                actions.append(Action(
                    "light", self.tr("Build Only the Other {0}").format(len(light)),
                    "recommended",
                    self.tr("Builds the selected layers that are quick, and leaves "
                            "these out.")))
            actions.append(Action(
                "all", self.tr("Build Them Too") if light else self.tr("Build"),
                "advanced",
                self.tr("Builds every selected layer. Leave SASpro to it, and close "
                        "other programs that use a lot of memory.")))
            choice = ask_action(
                self, self.tr("Long build"),
                self.tr("These layers take a long time and a lot of memory:\n"
                        "\n"
                        "{0}").format(names),
                actions)
            if choice == "light":
                defs = light
            elif choice != "all":
                return

        astro, xp = self._source_dirs()
        out = get_quad_library_dir()
        nw = int(self._spin_workers.value())
        # Unmap the layers first: Windows will not replace a mapped file, and
        # every Rebuild ends by replacing one. Anything that still holds it
        # (another SASpro window, a solve during the build) makes the new
        # layer wait as .saq.new, swapped in by _finish's refresh or later.
        close_quad_library()
        for d in defs:
            self._rows[d.index].set_busy(True)
        self._btn_all.setEnabled(False)
        self._btn_cancel.setVisible(True)
        self._status.setText(self.tr("Building {0} layer(s)…").format(len(defs)))

        self._worker = QuadBuildWorker(defs, out, astro, xp,
                                       workers=nw, parent=None)
        self._worker.layer_progress.connect(self._on_progress)
        self._worker.layer_done.connect(self._on_layer_done)
        self._worker.all_done.connect(self._on_all_done)
        self._worker.cancelled.connect(self._on_cancelled)
        self._worker.start()

    def _on_progress(self, index: int, frac: float, msg: str):
        row = self._rows.get(index)
        if row is not None:
            row.set_progress(frac, msg)

    def _on_layer_done(self, index: int, ok: bool, msg: str):
        row = self._rows.get(index)
        if row is not None:
            row.set_busy(False)
        if not ok:
            self._status.setText(self.tr("Layer {0} failed: {1}").format(index, msg))

    def _finish(self):
        for r in self._rows.values():
            r.set_busy(False)
        self._btn_all.setEnabled(True)
        self._btn_cancel.setVisible(False)
        if self._worker is not None:
            self._worker.wait(3000)
        self._worker = None
        refresh_quad_library()
        self.refresh()
        self.library_changed.emit()

    def _on_all_done(self, built: int, failed: int):
        self._finish()
        if failed:
            self._status.setText(
                self.tr("Built {0} layer(s), {1} failed.  Blind solving will now be tried "
                        "automatically when an image has no usable RA/Dec.").format(built, failed))
        else:
            self._status.setText(
                self.tr("Built {0} layer(s).  Blind solving will now be tried "
                        "automatically when an image has no usable RA/Dec.").format(built))

    def _on_cancelled(self):
        self._finish()
        self._status.setText(self.tr("Build cancelled. Layers already finished are usable."))

    def _cancel(self):
        if self._worker is not None:
            self._worker.cancel()
            self._status.setText(self.tr("Cancelling…"))

    # ── housekeeping ─────────────────────────────────────────────────────

    def _remove(self, index: int):
        from setiastro.saspro.gaia_quad_index import LAYER_BY_INDEX
        d = LAYER_BY_INDEX[index]
        p = get_quad_library_dir() / d.filename
        new = pending_layer_path(p)
        files = [f for f in (p, new) if f.exists()]
        if not files:
            return
        from setiastro.saspro.widgets.action_prompt import Action, ask_action
        if ask_action(
                self, self.tr("Remove Layer"),
                self.tr("Delete {0}?\n"
                        "\n"
                        "{1} will be freed. You can rebuild it at any time from the Gaia data you already have.").format(d.label, fmt_size(sum(f.stat().st_size for f in files))),
                [Action("delete", self.tr("Delete Layer"), "risky",
                        self.tr("Deletes the layer file. Blind solves stop using it "
                                "until it is built again."))],
                icon="question", cancel_label=self.tr("Keep It")) != "delete":
            return
        # close, not refresh: refresh() closes the library and immediately
        # reopens it, which re-maps the very file we are about to delete.
        close_quad_library()
        # The waiting rebuild goes first, or the next open would swap it in.
        for f in sorted(files, key=lambda f: f != new):
            try:
                f.unlink()
            except Exception as e:
                QMessageBox.critical(self, self.tr("Error"), self.tr("Could not delete {0}:\n{1}").format(f.name, e))
                break
        refresh_quad_library()
        self.refresh()
        self.library_changed.emit()

    def _change_location(self):
        if self._worker is not None and self._worker.isRunning():
            from setiastro.saspro.widgets.guide_hint import point_at
            point_at(self._btn_cancel, self.tr(
                "A build is running. Wait for it to finish, or click Cancel, "
                "before changing the folder."))
            return
        cur = get_quad_library_dir()
        chosen = QFileDialog.getExistingDirectory(
            self, self.tr("Choose Blind Solve Index Folder"), str(cur))
        if not chosen:
            return
        dest = Path(chosen)
        if dest == cur:
            return
        present = [fn for d in QUAD_LAYER_DEFS
                   for fn in (d.filename, pending_layer_path(Path(d.filename)).name)
                   if (cur / fn).exists()]
        move = False
        if present:
            from setiastro.saspro.widgets.action_prompt import Action, ask_action
            choice = ask_action(
                self, self.tr("Move Existing Layers"),
                self.tr("Move {0} built layer(s) to the new folder?").format(len(present)),
                [Action("move", self.tr("Move the Layers"), "recommended",
                        self.tr("Moves the built layers into the new folder, so blind "
                                "solving keeps working.")),
                 Action("leave", self.tr("Leave Them Where They Are"), "advanced",
                        self.tr("Points SASpro at the new folder and leaves the files in "
                                "the old one, unused. Blind solving needs layers built "
                                "in the new folder."))],
                icon="question")
            if choice is None:
                return
            move = choice == "move"

        # Same reason as Remove: a mapped file cannot be moved on Windows,
        # and refresh() would re-map these from the old folder right before
        # shutil.move touches them.
        close_quad_library()
        set_quad_library_dir(dest)
        if move:
            dest.mkdir(parents=True, exist_ok=True)
            for fn in present:
                self._status.setText(self.tr("Moving {0}…").format(fn))
                QApplication.processEvents()
                try:
                    shutil.move(str(cur / fn), str(dest / fn))
                except Exception as e:
                    QMessageBox.warning(self, self.tr("Move Failed"), f"{fn}:\n{e}")
                    break
        refresh_quad_library()
        self.refresh()
        self.library_changed.emit()

    def _open_folder(self):
        import subprocess
        d = str(get_quad_library_dir())
        if sys.platform == "win32":
            os.startfile(d)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", d])
        else:
            subprocess.Popen(["xdg-open", d])

    def _save_workers(self, v: int):
        try:
            from PyQt6.QtCore import QSettings
            QSettings().setValue("gaia_quad_library/workers", int(v))
        except Exception:
            pass

    def shutdown(self):
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(5000)
        self._worker = None