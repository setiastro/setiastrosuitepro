#saspro/histogram.py
from __future__ import annotations
import numpy as np

from PyQt6.QtCore import Qt, QSettings, QTimer, QEvent, pyqtSignal
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QSlider, QPushButton, QScrollArea,QWidget,
    QTableWidget, QTableWidgetItem, QMessageBox, QToolButton, QInputDialog, QSplitter, QSizePolicy, QHeaderView, QApplication
)
from PyQt6.QtGui import QPixmap, QPainter, QPen, QColor, QFont, QPalette

# Shared utilities
from setiastro.saspro.widgets.image_utils import to_float01 as _to_float01
from setiastro.saspro.widgets.themed_buttons import themed_toolbtn
from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.widgets.factory_reset import (
    make_reset_button, snapshot_controls, restore_controls)

# ---------------------------------------------------------------------------
# The numbers of the dialog, in small blocks on a few threads. Every edit of a
# 24 MP colour image used to hold the window for 5 s (SASPRO_HISTOGRAM_BLOCKS_V1).
# The counts, minimum, maximum, median and MAD are exactly numpy's.
# ---------------------------------------------------------------------------
def _channel_planes(img: np.ndarray) -> list[np.ndarray]:
    """2-D views of the channels the dialog shows: R, G, B, or the one plane."""
    if img.ndim == 3 and img.shape[2] == 3:
        return [img[..., i] for i in range(3)]
    if img.ndim == 3:
        return [img[..., 0]]
    return [np.atleast_2d(img)]


def _each_block(planes, fn) -> list[list]:
    """fn(channel number, contiguous 1-D copy of one block of its rows) for every
    block; per channel the results in order. fn may change its copy."""
    import os
    from concurrent.futures import ThreadPoolExecutor
    jobs = []
    for c, p in enumerate(planes):
        rows = max(1, (1 << 17) // max(1, p.shape[1]))
        jobs += [(c, r) for r in range(0, p.shape[0], rows)]

    def _one(job):
        c, r = job
        p = planes[c]
        rows = max(1, (1 << 17) // max(1, p.shape[1]))
        return c, fn(c, np.array(p[r:r + rows], order="C", copy=True).ravel())

    out: list[list] = [[] for _ in planes]
    workers = max(1, min(8, os.cpu_count() or 1))
    if len(jobs) < 4 or workers == 1:
        done = map(_one, jobs)
        for c, v in done:
            out[c].append(v)
        return out
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for c, v in ex.map(_one, jobs):
            out[c].append(v)
    return out


def _histograms(planes, edge_sets) -> list[list[np.ndarray]]:
    """np.histogram(plane, bins=edges)[0] for every edge set and plane: one sort
    of each block serves all edge sets."""
    def _cum(_c, x):
        x.sort()                                        # NaN goes last, past every edge
        return [np.concatenate((x.searchsorted(e[:-1], "left"), x.searchsorted(e[-1:], "right")))
                for e in edge_sets]

    parts = _each_block(planes, _cum)
    return [[np.diff(sum(p[k] for p in ch)) for ch in parts] for k in range(len(edge_sets))]


def _smallest_positive(planes) -> float | None:
    """The smallest value above 0, or None."""
    def _one(_c, x):
        x = x[x > 0]
        return float(x.min()) if x.size else None

    v = [m for ch in _each_block(planes, _one) for m in ch if m is not None]
    return min(v) if v else None


def _medians(planes, around=None) -> list:
    """np.median of every plane; with `around` (one value per plane), of the
    distances from it. A sample brackets the middle, and only the values inside the
    bracket are sorted; if the sample was misleading, numpy does the whole plane."""
    def _values(c, x):
        return x if around is None else np.abs(x - around[c])

    brackets = []
    for c, p in enumerate(planes):
        step = max(1, int((p.size / 65536.0) ** 0.5))
        s = np.sort(_values(c, np.array(p[::step, ::step], order="C", copy=True).ravel()))
        d = int(3.0 * s.size ** 0.5) + 1                # 6 sigma of the middle's rank in the sample
        m = s.size // 2
        brackets.append((s[max(0, m - d)], s[min(s.size - 1, m + d)]))

    def _one(c, x):
        x = _values(c, x)
        lo, hi = brackets[c]
        return int(np.count_nonzero(x < lo)), x[(x >= lo) & (x <= hi)], bool(np.isnan(x).any())

    out = []
    for c, ch in enumerate(_each_block(planes, _one)):
        n = planes[c].size
        below = sum(b for b, _, _ in ch)
        mid = np.concatenate([v for _, v, _ in ch])
        a, b = (n - 1) // 2 - below, n // 2 - below
        if any(bad for _, _, bad in ch):
            out.append(np.float32(np.nan))
        elif a < 0 or b >= mid.size:
            out.append(np.median(_values(c, np.array(planes[c], order="C", copy=True).ravel())))
        else:
            mid.partition((a, b))
            out.append(np.mean(mid[[a, b]]))
    return out


def _channel_stats(planes, high_threshold: float, eps: float) -> list[dict]:
    """min, max, median, std, mad and the two clipping counts of every plane."""
    def _one(_c, x):
        d = x.astype(np.float64)
        return (x.min(), x.max(), d.sum(), np.square(d).sum(),
                int(np.count_nonzero(x <= eps)), int(np.count_nonzero(x >= high_threshold)))

    med = _medians(planes)
    mad = _medians(planes, around=med)
    out = []
    for c, ch in enumerate(_each_block(planes, _one)):
        n = max(1, planes[c].size)
        mean = sum(v[2] for v in ch) / n
        out.append(dict(
            n=n, min=float(np.min([v[0] for v in ch])), max=float(np.max([v[1] for v in ch])),
            median=float(med[c]), mad=float(mad[c]),
            std=float(np.sqrt(np.maximum(sum(v[3] for v in ch) / n - mean * mean, 0.0))),
            low=sum(v[4] for v in ch), high=sum(v[5] for v in ch)))
    return out


def _to_float_preserve(img):
    if img is None: return None
    a = np.asarray(img)
    return a.astype(np.float32, copy=False) if a.dtype != np.float32 else a



class HistogramDialog(QDialog):
    """
    Per-document histogram (non-modal).
    - Connects to ImageDocument.changed and repaints automatically.
    - Multiple dialogs can be open at once (each bound to one doc).
    """
    pivotPicked = pyqtSignal(float)  # normalized [0..1] x position for GHS pivot
    def __init__(self, parent, document):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Histogram"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)  
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        try:
            self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        except Exception:
            pass  # older PyQt6 versions        
        self.doc = document
        self.image = _to_float_preserve(document.image)

        self.zoom_factor = 1.0   # 1.0 = 100%
        self.log_scale   = False # log X
        self.log_y       = False # log Y
        #self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self._eps_log         = 1e-6      # first log bin edge (for labels)

        # for mapping clicks → normalized x
        self._click_mapping = None  # dict or None
        self.settings = QSettings()
        self.sensor_max01 = 1.0
        self.sensor_native_max = None     # user ADU max (e.g., 65532)
        self.native_theoretical_max = None
        self.sensor_max01_generic = None  # float / unknown depth: user max in 0..1

        # histogram cache
        self._bin_count       = 512
        self._bin_edges_lin   = None      # np.ndarray | None
        self._bin_edges_log   = None      # np.ndarray | None
        self._counts_lin      = None      # list[np.ndarray] | None
        self._counts_log      = None      # list[np.ndarray] | None
        self._is_color        = False
        self._eps_log         = 1e-6      # first log bin edge (for labels)

        self._load_sensor_max_setting()
        self._build_ui()

        # debounce timer for resize / splitter moves
        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.setInterval(80)  # ms; tweak if you want snappier/slower
        self._resize_timer.timeout.connect(self._draw_histogram)

        # prime histogram & stats from initial image
        self._recompute_hist_cache()
        self._update_stats()

        # wire up to this specific document
        self.doc.changed.connect(self._on_doc_changed)
        # If the doc object goes away, close this dialog
        self.doc.destroyed.connect(self.deleteLater)

        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self._doc_conn = False
        if getattr(self, "doc", None) is not None:
            try:
                self.doc.destroyed.connect(self._on_doc_destroyed)
                self._doc_conn = True
            except Exception:
                pass

        # Do the first draw once the widget has a real size
        QTimer.singleShot(0, self._draw_histogram)



    # ---------- UI ----------
    def _build_ui(self):
        # Make it start at a sensible size
        self.setMinimumSize(800, 400)
        self.resize(900, 500)

        main_layout = QVBoxLayout(self)

        # --- top area: splitter with histogram + stats ---
        splitter = QSplitter(Qt.Orientation.Horizontal, self)

        # left: scroll area + label for the pixmap
        self.scroll_area = QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

        self.hist_label = QLabel(self)
        self.hist_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scroll_area.setWidget(self.hist_label)
        self.hist_label.installEventFilter(self)
        self.hist_label.setToolTip(self._hist_label_tip())
        self.scroll_area.viewport().installEventFilter(self)

        splitter.addWidget(self.scroll_area)

        # right: stats panel (table + button under it)
        stats_panel = QWidget(self)
        stats_v = QVBoxLayout(stats_panel)
        stats_v.setContentsMargins(0, 0, 0, 0)
        stats_v.setSpacing(6)

        self.stats_table = QTableWidget(self)
        self.stats_table.setRowCount(7)
        self.stats_table.setColumnCount(1)
        self.stats_table.setVerticalHeaderLabels([
            self.tr("Min"), self.tr("Max"), self.tr("Median"), self.tr("StdDev"),
            self.tr("MAD"), self.tr("Low Clipped"), self.tr("High Clipped")
        ])

        # Let it grow/shrink with the splitter
        self.stats_table.setMinimumWidth(320)
        self.stats_table.setSizePolicy(
            QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.Expanding,
        )

        hdr = self.stats_table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

        stats_v.addWidget(self.stats_table, 1)

        # NEW: button directly under the table
        self.stats_table.setToolTip(self.tr(
            "Per-channel statistics on 0–1 values. Low Clipped counts pixels at 0; High Clipped counts "
            "pixels at or above the saturation level set with the ? button. Red cells flag clipping."
        ))

        self.btn_more_stats = QPushButton(self.tr("More Stats…"), self)
        self.btn_more_stats.setToolTip(self.tr(
            "Opens a table with mean, variance, percentiles and clipping per channel, with Copy as Text."
        ))
        self.btn_more_stats.clicked.connect(self._show_more_stats)
        stats_v.addWidget(self.btn_more_stats, 0)

        splitter.addWidget(stats_panel)

        # Give more space to histogram side by default
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        # Explicit initial sizes so it doesn't start with a tiny histogram
        splitter.setSizes([650, 250])

        QTimer.singleShot(0, self._adjust_stats_width)

        main_layout.addWidget(splitter)

        # --- controls row (unchanged except for being below splitter) ---
        ctl = QHBoxLayout()
        self.zoom_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.zoom_slider.setRange(50, 1000)
        self.zoom_slider.setValue(100)
        self.zoom_slider.setTickInterval(10)
        self.zoom_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.zoom_slider.valueChanged.connect(self._on_zoom_changed)
        zoom_tip = self.tr(
            "Histogram width, 50–1000%. Above 100% it shows more detail; move along it with the scroll bar under it."
        )
        self.zoom_slider.setToolTip(zoom_tip)
        lbl_zoom = QLabel(self.tr("Zoom:"))
        lbl_zoom.setToolTip(zoom_tip)

        ctl.addWidget(lbl_zoom)
        ctl.addWidget(self.zoom_slider)

        self.btn_logx = QPushButton(self.tr("Toggle Log X-Axis"), self)
        self.btn_logx.setCheckable(True)
        self.btn_logx.setToolTip(self.tr(
            "Spaces the horizontal axis logarithmically, which spreads out the dark end where "
            "unstretched (linear) data sits."
        ))
        self.btn_logx.toggled.connect(self._toggle_log_x)
        ctl.addWidget(self.btn_logx)

        self.btn_logy = QPushButton(self.tr("Toggle Log Y-Axis"), self)
        self.btn_logy.setCheckable(True)
        self.btn_logy.setToolTip(self.tr(
            "Draws the counts on a log scale so small peaks and faint tails show next to the main peak."
        ))
        self.btn_logy.toggled.connect(self._toggle_log_y)
        ctl.addWidget(self.btn_logy)

        self.btn_sensor_max = QToolButton(self)
        self.btn_sensor_max.setText("?")
        self.btn_sensor_max.setToolTip(self.tr(
            "Set your camera's true saturation level for clipping warnings.\n"
            "Tip: take an overexposed frame and see its max ADU."
        ))
        self.btn_sensor_max.clicked.connect(self._prompt_sensor_max)
        ctl.addWidget(self.btn_sensor_max)


        main_layout.addLayout(ctl)

        btn_close = QPushButton(self.tr("Close"), self)
        btn_close.clicked.connect(self.accept)
        btn_reset = make_reset_button(self)
        btn_reset.clicked.connect(self._reset_to_factory)
        close_row = QHBoxLayout()
        close_row.addWidget(btn_reset)
        close_row.addWidget(btn_close, 1)
        main_layout.addLayout(close_row)
        # Grip + help: their own row at the bottom
        from setiastro.saspro.shortcuts import ShortcutGrip
        self.btn_help = make_help_button("histogram", self)
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addWidget(ShortcutGrip("histogram", self))
        grip_row.addStretch(1)
        grip_row.addWidget(self.btn_help)
        main_layout.addLayout(grip_row)

        self.setLayout(main_layout)
        # Factory display options (zoom, log X/Y). The sensor true-max is a
        # measured camera value, not a display option, so Reset keeps it.
        self._factory = snapshot_controls(self)



    # ---------- slots ----------
    def _on_doc_changed(self):
        self.image = _to_float_preserve(self.doc.image)
        self._recompute_hist_cache()
        self._update_stats()
        self._draw_histogram()

    def _on_zoom_changed(self, v: int):
        self.zoom_factor = v / 100.0
        self._draw_histogram()

    def _toggle_log_x(self, on: bool):
        self.log_scale = bool(on)
        self._draw_histogram()

    def _toggle_log_y(self, on: bool):
        self.log_y = bool(on)
        self._draw_histogram()

    def _reset_to_factory(self):
        restore_controls(self._factory)

    # ---------- drawing ----------
    # ---------- drawing ----------
    def _draw_histogram(self):
        # nothing to draw yet
        if self.image is None or self._bin_edges_lin is None:
            self.hist_label.clear()
            return

        # use available size in the scroll area's viewport
        if self.scroll_area is not None:
            vp = self.scroll_area.viewport()
            avail_w = max(200, vp.width())
            avail_h = max(200, vp.height())
        else:
            avail_w = 512
            avail_h = 300

        base_width = avail_w
        height = avail_h
        width = int(base_width * self.zoom_factor)

        # layout margins
        left_margin    = 32   # room for Y labels
        top_margin     = 12   # room so top ticks/text aren't clipped
        bottom_margin  = 24   # room for X labels
        axis_y         = height - bottom_margin
        usable_h       = max(1, axis_y - top_margin)
        plot_width     = max(1, width - left_margin)

        # choose edges + raw counts from cache
        if self.log_scale:
            bin_edges   = self._bin_edges_log
            counts_list = self._counts_log
        else:
            bin_edges   = self._bin_edges_lin
            counts_list = self._counts_lin

        if bin_edges is None or counts_list is None:
            self.hist_label.clear()
            return

        bin_count = len(bin_edges) - 1

        # precompute log range if needed
        if self.log_scale:
            # guard: avoid log10(<=0)
            be0 = float(bin_edges[0])
            if be0 <= 0:
                be0 = self._eps_log
            log_min = np.log10(be0)
            log_max = 0.0
        else:
            log_min = None
            log_max = None

        # map X-domain edge → pixel X
        def x_pos(edge: float) -> int:
            if self.log_scale:
                if edge <= 0:
                    edge = self._eps_log
                if abs(log_max - log_min) < 1e-12:
                    return left_margin
                return left_margin + int(
                    (np.log10(edge) - log_min) / (log_max - log_min) * plot_width
                )
            else:
                return left_margin + int(edge * plot_width)

        # --- convert counts → display values (linear or log Y) ---
        vals_list: list[np.ndarray] = []
        max_val = 0.0
        for counts in counts_list:
            if self.log_y:
                vals = np.log10(counts + 1.0)
            else:
                vals = counts.astype(np.float32)
            if vals.size:
                max_val = max(max_val, float(vals.max()))
            vals_list.append(vals)

        if max_val <= 0:
            max_val = 1.0

        # theme colors
        pal = self.window().palette() if self.window() else self.palette()
        bg_color   = pal.color(QPalette.ColorRole.Window)
        text_color = pal.color(QPalette.ColorRole.Text)

        if bg_color.lightness() < 128:
            axis_color  = QColor(210, 210, 210)
            label_color = QColor(245, 245, 245)
        else:
            axis_color  = QColor(40, 40, 40)
            label_color = text_color

        grid_color = QColor(axis_color)
        grid_color.setAlpha(60)
        grid_pen = QPen(grid_color)
        grid_pen.setWidth(1)

        pm = QPixmap(width, height)
        pm.fill(bg_color)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        # helper: map normalized [0,1] → Y pixel (0 at bottom, 1 at top)
        def y_pos(norm: float) -> int:
            # norm in [0,1], map 0→axis_y, 1→top_margin
            return int(top_margin + (1.0 - norm) * usable_h)

        # ----- draw bars -----
        if self._is_color:
            colors = [
                QColor(255, 0, 0, 140),
                QColor(0, 180, 0, 140),
                QColor(0, 0, 255, 140),
            ]
            for ch_idx, vals in enumerate(vals_list):
                hn = vals / max_val
                p.setPen(QPen(colors[ch_idx]))
                for i in range(bin_count):
                    x0 = x_pos(float(bin_edges[i]))
                    x1 = x_pos(float(bin_edges[i + 1]))
                    w  = max(1, x1 - x0)
                    h  = int(hn[i] * usable_h)
                    y0 = axis_y - h
                    p.drawRect(x0, y0, w, h)
        else:
            vals = vals_list[0]
            hn = vals / max_val
            p.setPen(QPen(axis_color))
            for i in range(bin_count):
                x0 = x_pos(float(bin_edges[i]))
                x1 = x_pos(float(bin_edges[i + 1]))
                w  = max(1, x1 - x0)
                h  = int(hn[i] * usable_h)
                y0 = axis_y - h
                p.drawRect(x0, y0, w, h)

        # ----- axes -----
        p.setPen(QPen(axis_color, 2))
        # X axis at axis_y, Y axis from top_margin down to axis_y
        p.drawLine(left_margin, axis_y, width - 1, axis_y)
        p.drawLine(left_margin, top_margin, left_margin, axis_y)

        p.setFont(QFont("Arial", 10))

        # ----- X ticks + grid -----
        if self.log_scale:
            ticks = np.logspace(np.log10(bin_edges[0]), 0.0, 11)
            for t in ticks:
                x = x_pos(float(t))
                if left_margin < x < width - 1:
                    p.setPen(grid_pen)
                    p.drawLine(x, top_margin, x, axis_y)
                p.setPen(axis_color)
                p.drawLine(x, axis_y, x, axis_y - 5)
                p.setPen(label_color)
                p.drawText(x - 18, axis_y + bottom_margin - 8, f"{t:.3f}")
        else:
            ticks = np.linspace(0.0, 1.0, 11)
            for t in ticks:
                x = x_pos(float(t))
                if left_margin < x < width - 1:
                    p.setPen(grid_pen)
                    p.drawLine(x, top_margin, x, axis_y)
                p.setPen(axis_color)
                p.drawLine(x, axis_y, x, axis_y - 5)
                p.setPen(label_color)
                p.drawText(x - 10, axis_y + bottom_margin - 8, f"{t:.1f}")

        # ----- Y ticks + grid -----
        n_yticks = 6
        if self.log_y:
            exps = np.linspace(0.0, max_val, n_yticks)
            norms = exps / max_val
            labels = [f"{10**e:.0f}" for e in exps]
        else:
            vals_for_ticks = np.linspace(0.0, max_val, n_yticks)
            norms = vals_for_ticks / max_val
            labels = [f"{v:.0f}" for v in vals_for_ticks]

        for i, (yn, lab) in enumerate(zip(norms, labels)):
            y = y_pos(float(yn))
            if 0 < i < n_yticks - 1:
                p.setPen(grid_pen)
                p.drawLine(left_margin, y, width - 1, y)
            p.setPen(axis_color)
            p.drawLine(left_margin - 5, y, left_margin, y)
            p.setPen(label_color)
            p.drawText(2, y + 4, lab)

        # --- draw effective-max marker if user set one ---
        if self.sensor_max01 < 0.9999:
            x = x_pos(self.sensor_max01)
            p.setPen(QPen(QColor(220, 0, 0), 2, Qt.PenStyle.DashLine))
            p.drawLine(x, top_margin, x, axis_y)
            p.drawText(min(x + 4, width - 80), top_margin + 12,
                       self.tr("True Max {0:.4f}").format(self.sensor_max01))
        # store mapping info for Ctrl+click → normalized x
        try:
            self._click_mapping = {
                "left_margin": left_margin,
                "plot_width": plot_width,
                "axis_y": axis_y,
                "top_margin": top_margin,
                "height": height,
                "log_scale": bool(self.log_scale),
                "log_min": log_min,
                "log_max": log_max,
            }
        except Exception:
            self._click_mapping = None
        p.end()
        self.hist_label.setPixmap(pm)
        self.hist_label.resize(pm.size())

    def _x_pix_to_u(self, x_pix: int) -> float | None:
        """
        Map a horizontal pixel coordinate (in the label) to a normalized
        intensity in [0..1], respecting linear / log X modes.
        """
        m = self._click_mapping
        if not m:
            return None

        left = m["left_margin"]
        width = max(1, m["plot_width"])
        if x_pix < left or x_pix > left + width:
            return None

        t = (x_pix - left) / float(width)
        t = max(0.0, min(1.0, t))

        if not m["log_scale"]:
            # linear: domain is already [0..1]
            return float(t)

        # log X: t in [0..1] corresponds to [10^log_min .. 10^log_max] (log_max ~ 0)
        log_min = m.get("log_min", None)
        log_max = m.get("log_max", None)
        if log_min is None or log_max is None or abs(log_max - log_min) < 1e-12:
            return float(t)

        log_v = log_min + t * (log_max - log_min)
        v = 10.0 ** log_v
        # v is in (eps .. 1]; clamp to [0..1]
        return float(max(0.0, min(1.0, v)))


    def _recompute_hist_cache(self):
        """Compute histograms once for the current image.

        This is called when the document image changes. Resizing / zooming
        will only redraw using this cached data.
        """
        img = self.image
        self._bin_edges_lin = None
        self._bin_edges_log = None
        self._counts_lin    = None
        self._counts_log    = None
        self._is_color      = False
        self._eps_log       = 1e-6

        if img is None:
            return

        if img.size == 0:
            return
        planes = _channel_planes(img)
        self._is_color = len(planes) == 3

        bin_count = self._bin_count

        # --- linear X bins ---
        bin_edges_lin = np.linspace(0.0, 1.0, bin_count + 1).astype(np.float32)

        # --- log X bins ---
        pos_min = _smallest_positive(planes)
        eps = max(1e-6, pos_min) if pos_min is not None else 1e-6
        log_min, log_max = np.log10(eps), 0.0
        if abs(log_max - log_min) < 1e-12:
            bin_edges_log = np.linspace(eps, 1.0, bin_count + 1).astype(np.float32)
        else:
            bin_edges_log = np.logspace(log_min, log_max, bin_count + 1).astype(np.float32)

        counts_lin, counts_log = (
            [n.astype(np.float32) for n in per_channel]
            for per_channel in _histograms(planes, (bin_edges_lin, bin_edges_log)))

        self._bin_edges_lin = bin_edges_lin
        self._bin_edges_log = bin_edges_log
        self._counts_lin    = counts_lin
        self._counts_log    = counts_log
        self._eps_log       = float(eps)


    def _schedule_redraw(self):
        # Only bother if visible; restart timer each time
        if self.isVisible():
            self._resize_timer.start()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._schedule_redraw()

    def _hist_label_tip(self) -> str:
        """The histogram's tooltip. The Ctrl+click pivot only does something
        when a tool listens to pivotPicked (Hyperbolic Stretch's Histogram
        button), so it is mentioned only then, not when opened from the menu."""
        tip = self.tr("Pixel values from black (left) to white (right).")
        try:
            listening = self.receivers(self.pivotPicked) > 0
        except Exception:
            listening = False
        if listening:
            tip += " " + self.tr(
                "Ctrl+click (Cmd+click on a Mac) here to set Hyperbolic Stretch's pivot (SP).")
        return tip

    def eventFilter(self, obj, event):
        # The pivot hint depends on who listens, which is known only after
        # construction: refresh the tooltip just before it shows.
        if obj is self.hist_label and event.type() == QEvent.Type.ToolTip:
            self.hist_label.setToolTip(self._hist_label_tip())

        # Ctrl+click on the histogram pixmap → emit pivotPicked(u)
        if obj is self.hist_label and event.type() == QEvent.Type.MouseButtonPress:
            if (event.button() == Qt.MouseButton.LeftButton and
                    (event.modifiers() & Qt.KeyboardModifier.ControlModifier)):
                pos = event.position().toPoint()
                u = self._x_pix_to_u(pos.x())
                if u is not None:
                    # emit normalized pivot in [0..1]
                    self.pivotPicked.emit(u)
                    event.accept()
                    return True

        # When the splitter moves, the scroll_area viewport gets a Resize event
        if self.scroll_area is not None and obj is self.scroll_area.viewport():
            if event.type() == QEvent.Type.Resize:
                self._schedule_redraw()

        return super().eventFilter(obj, event)

    def _update_stats(self):
        if self.image is None:
            return

        img = self.image
        if img.size == 0:
            return
        # determine channels
        planes = _channel_planes(img)
        if len(planes) == 3:
            self.stats_table.setColumnCount(3)
            self.stats_table.setHorizontalHeaderLabels(["R", "G", "B"])
        else:
            self.stats_table.setColumnCount(1)
            self.stats_table.setHorizontalHeaderLabels([self.tr("Gray")])

        eps = 1e-6  # tolerance for "exactly 0/1" after float ops
        stats = _channel_stats(planes, max(eps, self.sensor_max01 - eps), eps)

        def _clip_fmt(s, key):
            return f"{s[key]} ({100.0 * s[key] / s['n']:.3f}%)"

        row_defs = [
            (self.tr("Min"),          lambda s: s["min"],                "{:.4f}"),
            (self.tr("Max"),          lambda s: s["max"],                "{:.4f}"),
            (self.tr("Median"),       lambda s: s["median"],             "{:.4f}"),
            (self.tr("StdDev"),       lambda s: s["std"],                "{:.4f}"),
            (self.tr("MAD"),          lambda s: s["mad"],                "{:.4f}"),
            (self.tr("Low Clipped"),  lambda s: _clip_fmt(s, "low"),     "{}"),
            (self.tr("High Clipped"), lambda s: _clip_fmt(s, "high"),    "{}"),
        ]

        # apply labels + sizes
        self.stats_table.setRowCount(len(row_defs))
        self.stats_table.setVerticalHeaderLabels([lab for lab, _, _ in row_defs])

        # fill cells
        for r, (lab, fn, fmt) in enumerate(row_defs):
            for c_idx, c_stats in enumerate(stats):
                val = fn(c_stats)
                text = fmt.format(val)
                it = QTableWidgetItem(text)
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

                # --- visual pop for non-trivial clipping ---
                if lab in (self.tr("Low Clipped"), self.tr("High Clipped")):
                    # text looks like: "123 (0.456%)"
                    try:
                        pct_str = text.split("(")[1].split("%")[0]
                        pct = float(pct_str)
                    except Exception:
                        pct = 0.0

                    # thresholds you can tweak
                    # <0.01%: ignore
                    # 0.01–0.1%: mild warning
                    # 0.1–1%: clear warning
                    # >1%: strong warning
                    if pct >= 1.0:
                        it.setBackground(QColor(100, 30, 30))  # strong red tint
                    elif pct >= 0.1:
                        it.setBackground(QColor(70, 30, 30))  # medium red tint
                    elif pct >= 0.01:
                        it.setBackground(QColor(40, 30, 30))  # mild red tint

                self.stats_table.setItem(r, c_idx, it)

        self._adjust_stats_width()        

    def _show_more_stats(self):
        if self.image is None:
            return

        dlg = QDialog(self)
        dlg.setWindowTitle(self.tr("Image Statistics"))
        dlg.setWindowModality(Qt.WindowModality.NonModal)
        dlg.setModal(False)

        root = QVBoxLayout(dlg)

        info = QLabel(self.tr(
            "Detailed robust statistics and percentiles.\n"
            "Computed on normalized float image values in [0,1]."
        ))
        info.setWordWrap(True)
        root.addWidget(info)

        tbl = QTableWidget(dlg)
        tbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        root.addWidget(tbl, 1)

        btn_row = QHBoxLayout()
        btn_copy = QPushButton(self.tr("Copy as Text"), dlg)
        btn_close = QPushButton(self.tr("Close"), dlg)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_copy)
        btn_row.addWidget(btn_close)
        root.addLayout(btn_row)

        btn_close.clicked.connect(dlg.accept)

        # ---- compute stats ----
        img = self.image
        if img.ndim == 3 and img.shape[2] == 3:
            chans = [img[..., 0], img[..., 1], img[..., 2]]
            col_names = ["R", "G", "B"]
        else:
            chan = img if img.ndim == 2 else img[..., 0]
            chans = [chan]
            col_names = [self.tr("Gray")]

        row_defs = [
            (self.tr("Min"), "min"),
            (self.tr("Max"), "max"),
            (self.tr("Mean"), "mean"),
            (self.tr("Median"), "median"),
            (self.tr("StdDev"), "std"),
            (self.tr("Variance"), "var"),
            (self.tr("MAD"), "mad"),
            (self.tr("IQR (p75-p25)"), "iqr"),
            ("p0.1", "p0.1"),
            ("p1", "p1"),
            ("p5", "p5"),
            ("p25", "p25"),
            ("p50", "p50"),
            ("p75", "p75"),
            ("p95", "p95"),
            ("p99", "p99"),
            ("p99.9", "p99.9"),
            (self.tr("Low Clipped (<=0)"), "lowclip"),
            (self.tr("High Clipped (>=TrueMax)"), "highclip"),
        ]

        tbl.setRowCount(len(row_defs))
        tbl.setColumnCount(len(chans))
        tbl.setHorizontalHeaderLabels(col_names)
        tbl.setVerticalHeaderLabels([r[0] for r in row_defs])

        # Precompute thresholds for clipping
        eps = 1e-6
        hi_thr = max(eps, float(self.sensor_max01) - eps)

        def _fmt(x):
            return f"{float(x):.6f}"

        def _fmt_clip(k, n):
            pct = 100.0 * float(k) / float(max(1, n))
            return f"{int(k)} ({pct:.3f}%)"

        # Percentiles we want
        pct_list = [0.1, 1, 5, 25, 50, 75, 95, 99, 99.9]

        # Fill table
        for c_idx, c_arr in enumerate(chans):
            flat = np.asarray(c_arr, dtype=np.float32).ravel()
            if flat.size > 20_000_000:
                idx = np.random.default_rng(0).choice(flat.size, size=5_000_000, replace=False)
                flat = flat[idx]

            n = int(flat.size) if flat.size else 1

            # basic moments
            cmin = float(np.min(flat))
            cmax = float(np.max(flat))
            cmean = float(np.mean(flat))
            cmed = float(np.median(flat))
            cstd = float(np.std(flat))
            cvar = float(np.var(flat))

            # robust
            mad = float(np.median(np.abs(flat - cmed)))
            pcts = np.percentile(flat, pct_list) if flat.size else np.zeros(len(pct_list), dtype=np.float32)
            p25, p75 = float(pcts[3]), float(pcts[5])
            iqr = float(p75 - p25)

            # clipping
            low_k = int(np.count_nonzero(flat <= eps))
            high_k = int(np.count_nonzero(flat >= hi_thr))

            values = {
                "min": cmin,
                "max": cmax,
                "mean": cmean,
                "median": cmed,
                "std": cstd,
                "var": cvar,
                "mad": mad,
                "iqr": iqr,
                "p0.1": float(pcts[0]),
                "p1": float(pcts[1]),
                "p5": float(pcts[2]),
                "p25": float(pcts[3]),
                "p50": float(pcts[4]),
                "p75": float(pcts[5]),
                "p95": float(pcts[6]),
                "p99": float(pcts[7]),
                "p99.9": float(pcts[8]),
                "lowclip": _fmt_clip(low_k, n),
                "highclip": _fmt_clip(high_k, n),
            }

            for r, (_, key) in enumerate(row_defs):
                v = values[key]
                text = v if isinstance(v, str) else _fmt(v)
                it = QTableWidgetItem(text)
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                tbl.setItem(r, c_idx, it)

        hdr = tbl.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

        def _copy_as_text():
            # TSV with rows
            lines = []
            lines.append("\t" + "\t".join(col_names))
            for r, (lab, _) in enumerate(row_defs):
                row = [lab]
                for c in range(len(col_names)):
                    item = tbl.item(r, c)
                    row.append(item.text() if item else "")
                lines.append("\t".join(row))
            QApplication.clipboard().setText("\n".join(lines))
            QMessageBox.information(dlg, self.tr("Copied"), self.tr("Statistics copied to clipboard."))

        btn_copy.clicked.connect(_copy_as_text)

        dlg.resize(720, 520)
        dlg.show()


    def _theoretical_native_max_from_meta(self):
        meta = getattr(self.doc, "metadata", None) or {}
        bd = str(meta.get("bit_depth", "")).lower()

        if "16-bit" in bd:
            return 65535
        if "8-bit" in bd:
            return 255
        if "32-bit unsigned" in bd:
            return 4294967295
        return None

    def _settings_key_for_native_max(self, native_theoretical_max):
        if native_theoretical_max == 65535:
            return "histogram/sensor_max_native_16"
        if native_theoretical_max == 255:
            return "histogram/sensor_max_native_8"
        if native_theoretical_max == 4294967295:
            return "histogram/sensor_max_native_32u"
        return "histogram/sensor_max_native_generic"

    def _load_sensor_max_setting(self):
        self.native_theoretical_max = self._theoretical_native_max_from_meta()
        if self.native_theoretical_max:
            key = self._settings_key_for_native_max(self.native_theoretical_max)
            val = self.settings.value(key, None)
            if val is not None:
                try:
                    self.sensor_native_max = float(val)
                except Exception:
                    self.sensor_native_max = None
        else:
            # float / unknown depth: the normalized max saved by _prompt_sensor_max
            val = self.settings.value("histogram/sensor_max01_generic", None)
            if val is not None:
                try:
                    self.sensor_max01_generic = float(val)
                except Exception:
                    self.sensor_max01_generic = None

        self._recompute_effective_max01()

    def _recompute_effective_max01(self):
        if self.native_theoretical_max and self.sensor_native_max:
            self.sensor_max01 = float(self.sensor_native_max) / float(self.native_theoretical_max)
            self.sensor_max01 = float(np.clip(self.sensor_max01, 1e-6, 1.0))
        elif not self.native_theoretical_max and self.sensor_max01_generic:
            self.sensor_max01 = float(np.clip(self.sensor_max01_generic, 1e-6, 1.0))
        else:
            self.sensor_max01 = 1.0

    def _prompt_sensor_max(self):
        self.native_theoretical_max = self._theoretical_native_max_from_meta()

        if self.native_theoretical_max:
            key = self._settings_key_for_native_max(self.native_theoretical_max)
            current = self.sensor_native_max or self.native_theoretical_max

            val, ok = QInputDialog.getInt(
                self,
                self.tr("Sensor True Max (ADU)"),
                self.tr("Enter your sensor's true saturation value in native ADU.\n"
                "(Typical max for this file type is {0})\n\n"
                "You can measure this by taking a deliberately overexposed frame\n"
                "and reading its maximum pixel value.").format(self.native_theoretical_max),
                int(current),
                1,
                int(self.native_theoretical_max)
            )
            if ok:
                self.sensor_native_max = float(val)
                self.settings.setValue(key, float(val))
        else:
            # float images / unknown depth: allow normalized max
            val, ok = QInputDialog.getDouble(
                self,
                self.tr("Histogram Effective Max"),
                self.tr("Enter effective maximum for clipping (normalized units)."),
                float(self.sensor_max01),
                1e-6,
                1.0,
                6
            )
            if ok:
                self.sensor_max01_generic = float(val)     # applied by the recompute below
                self.settings.setValue("histogram/sensor_max01_generic", float(val))

        self._recompute_effective_max01()
        self._update_stats()      # High Clipped row depends on sensor_max01
        self._draw_histogram()

    def _adjust_stats_width(self):
        """Resize stats table so all columns are visible without a scrollbar."""
        if not self.stats_table:
            return

        # Let Qt compute natural column widths
        self.stats_table.resizeColumnsToContents()
        self.stats_table.resizeRowsToContents()

        vh = self.stats_table.verticalHeader()
        frame = self.stats_table.frameWidth()

        total_w = vh.width() + 2 * frame

        for col in range(self.stats_table.columnCount()):
            total_w += self.stats_table.columnWidth(col)

        # Room for a possible vertical scrollbar
        vbar = self.stats_table.verticalScrollBar()
        if vbar is not None:
            total_w += vbar.sizeHint().width()

        # A tiny padding so text isn't tight
        total_w += 6

        self.stats_table.setMinimumWidth(total_w)


    def _on_doc_destroyed(self, *args):
        # Called when the owner/document goes away.
        try:
            # Avoid re-entrancy; schedule deletion safely.
            self.deleteLater()
        except RuntimeError:
            pass

    def closeEvent(self, event):
        # Cleanly disconnect to avoid stray callbacks.
        if getattr(self, "_doc_conn", False) and getattr(self, "doc", None) is not None:
            try:
                self.doc.destroyed.disconnect(self._on_doc_destroyed)
            except (TypeError, RuntimeError):
                pass
            self._doc_conn = False

        super().closeEvent(event)