# src/setiastro/saspro/help_support.py
"""
In-tool documentation support for SASpro.

Goal: put a small "document" button inside each tool dialog that opens a short,
task-focused HTML help page *in the app* -- so users who never visit the wiki
still get guidance right where they are.

Usage (one line per tool):

    from setiastro.saspro.help_support import make_help_button
    ...
    btn_row.addStretch(1)
    btn_row.addWidget(make_help_button("crop", self))

All help pages live in a single folder: ``src/setiastro/saspro/docs``. Add a
matching ``docs/<doc_id>.html`` and it's picked up automatically. (For frozen
builds, ship that folder as ``docs`` -- the resolver also checks
``<_MEIPASS>/docs``.)
"""
from __future__ import annotations

import os
import sys

from PyQt6.QtCore import Qt, QSize, QUrl, QCoreApplication, QT_TRANSLATE_NOOP
from PyQt6.QtGui import QIcon, QPixmap, QPainter, QPen, QColor, QPalette, QImage
from PyQt6.QtWidgets import (
    QToolButton, QDialog, QVBoxLayout, QHBoxLayout, QTextBrowser,
    QPushButton, QWidget,
)


def _tr(text: str) -> str:
    return QCoreApplication.translate("HelpSupport", text)

# doc_id -> display title. Unknown ids fall back to a title-cased id.
_DOC_TITLES: dict[str, str] = {
    "crop": QT_TRANSLATE_NOOP("HelpSupport", "Crop Tool"),
    "histogram": QT_TRANSLATE_NOOP("HelpSupport", "Histogram Viewer"),
    "pedestal": QT_TRANSLATE_NOOP("HelpSupport", "Remove Pedestal"),
    "linear_fit": QT_TRANSLATE_NOOP("HelpSupport", "Linear Fit"),
    "stat_stretch": QT_TRANSLATE_NOOP("HelpSupport", "Statistical Stretch"),
    "star_stretch": QT_TRANSLATE_NOOP("HelpSupport", "Star Stretch"),
    "levels": QT_TRANSLATE_NOOP("HelpSupport", "Levels (Histogram Transform)"),
    "curves": QT_TRANSLATE_NOOP("HelpSupport", "Curves Editor"),
    "ghs": QT_TRANSLATE_NOOP("HelpSupport", "Hyperbolic Stretch"),
    "satchroma": QT_TRANSLATE_NOOP("HelpSupport", "Saturation / Chroma"),
    "abe": QT_TRANSLATE_NOOP("HelpSupport", "Automatic Background Extraction (ADBE)"),
    "srgc": QT_TRANSLATE_NOOP("HelpSupport", "Survey Reference Gradient Correction (SRGC)"),
    "graxpert": "GraXpert",
    "cosmetic_correction": QT_TRANSLATE_NOOP("HelpSupport", "Cosmetic Correction"),
    "remove_stars": QT_TRANSLATE_NOOP("HelpSupport", "Remove Stars"),
    "add_stars": QT_TRANSLATE_NOOP("HelpSupport", "Add Stars"),
    "background_neutral": QT_TRANSLATE_NOOP("HelpSupport", "Background Neutralization"),
    "white_balance": QT_TRANSLATE_NOOP("HelpSupport", "White Balance"),
    "sfcc": QT_TRANSLATE_NOOP("HelpSupport", "Spectral Flux Color Calibration (SFCC)"),
    "sssc": QT_TRANSLATE_NOOP("HelpSupport", "Spectrophotometric Standard Star Calibration (SSSC)"),
    "curve_manager": QT_TRANSLATE_NOOP("HelpSupport", "Filter / Sensor Curve Manager"),
    "remove_green": QT_TRANSLATE_NOOP("HelpSupport", "Remove Green (SCNR)"),
    "convo": QT_TRANSLATE_NOOP("HelpSupport", "Convolution / Deconvolution"),
    "luminance_recombine": QT_TRANSLATE_NOOP("HelpSupport", "Recombine Luminance"),
    "rgb_combination": QT_TRANSLATE_NOOP("HelpSupport", "RGB Combination"),
    "blemish_blaster": QT_TRANSLATE_NOOP("HelpSupport", "Blemish Blaster"),
    "banding_blaster": QT_TRANSLATE_NOOP("HelpSupport", "Banding Blaster"),
    "clone_stamp": QT_TRANSLATE_NOOP("HelpSupport", "Clone Stamp"),
    "wavescale_hdr": QT_TRANSLATE_NOOP("HelpSupport", "WaveScale HDR"),
    "wavescale_dark_enhance": QT_TRANSLATE_NOOP("HelpSupport", "WaveScale Dark Enhancer"),
    "clahe": "CLAHE",
    "nbextract": QT_TRANSLATE_NOOP("HelpSupport", "Narrowband Channel Extractor (NBExtract)"),
    "texture_clarity": QT_TRANSLATE_NOOP("HelpSupport", "Texture and Clarity"),
    "fx": QT_TRANSLATE_NOOP("HelpSupport", "FX Module"),
    "morphology": QT_TRANSLATE_NOOP("HelpSupport", "Morphological Operations"),
    "pixel_math": QT_TRANSLATE_NOOP("HelpSupport", "Pixel Math"),
    "signature_insert": QT_TRANSLATE_NOOP("HelpSupport", "Signature / Insert"),
    "halo_b_gon": "Halo-B-Gon",
    "blink": QT_TRANSLATE_NOOP("HelpSupport", "Blink Comparator"),
    "image_compare": QT_TRANSLATE_NOOP("HelpSupport", "Image Compare"),
    "perfect_palette_picker": QT_TRANSLATE_NOOP("HelpSupport", "Perfect Palette Picker"),
    "nb_rgb_stars": QT_TRANSLATE_NOOP("HelpSupport", "NB→RGB Stars"),
    "nb_normalization": QT_TRANSLATE_NOOP("HelpSupport", "Narrowband Normalization"),
    "selective_color": QT_TRANSLATE_NOOP("HelpSupport", "Selective Color Correction"),
    "selective_luma": QT_TRANSLATE_NOOP("HelpSupport", "Selective Luminance Correction"),
    "frequency_separation": QT_TRANSLATE_NOOP("HelpSupport", "Frequency Separation"),
    "multiscale_decomp": QT_TRANSLATE_NOOP("HelpSupport", "Multiscale Decomposition"),
    "stacking_suite": QT_TRANSLATE_NOOP("HelpSupport", "Stacking Suite"),
    "magnitude_tool": QT_TRANSLATE_NOOP("HelpSupport", "Magnitude / Surface Brightness Tool"),
    "continuum_subtract": QT_TRANSLATE_NOOP("HelpSupport", "Continuum Subtraction"),
    "narrowband_integration": QT_TRANSLATE_NOOP("HelpSupport", "Narrowband Integration"),
    "snr_tool": QT_TRANSLATE_NOOP("HelpSupport", "Object SNR Tool"),
    "image_peeker": QT_TRANSLATE_NOOP("HelpSupport", "Image Peeker"),
    "image_combine": QT_TRANSLATE_NOOP("HelpSupport", "Image Combine"),
    "hdr_composition": QT_TRANSLATE_NOOP("HelpSupport", "HDR Composition"),
    "dither_analysis": QT_TRANSLATE_NOOP("HelpSupport", "Dither Analysis"),
    "live_stacking": QT_TRANSLATE_NOOP("HelpSupport", "Live Stacking"),
    "quick_stack": QT_TRANSLATE_NOOP("HelpSupport", "Quick Stack"),
    "stacking_suite_cli": QT_TRANSLATE_NOOP("HelpSupport", "Stacking Suite from the Command Line"),
    "psf_viewer": QT_TRANSLATE_NOOP("HelpSupport", "PSF Viewer"),
    "planet_projection": QT_TRANSLATE_NOOP("HelpSupport", "3D Projection"),
    "planetary_stacker": QT_TRANSLATE_NOOP("HelpSupport", "Planetary Stacker"),
    "planetary_batch": QT_TRANSLATE_NOOP("HelpSupport", "Batch Planetary Stacker"),
    "flythrough": QT_TRANSLATE_NOOP("HelpSupport", "Nebula Flythrough"),
    "unwarp": QT_TRANSLATE_NOOP("HelpSupport", "Astrometric Unwarp"),
    "plate_solver": QT_TRANSLATE_NOOP("HelpSupport", "Plate Solver"),
    "lunar_solver": QT_TRANSLATE_NOOP("HelpSupport", "Lunar Solver"),
    "planet_maps": QT_TRANSLATE_NOOP("HelpSupport", "Planetary Ephemeris and Maps"),
    "star_alignment": QT_TRANSLATE_NOOP("HelpSupport", "Stellar Alignment"),
    "star_registration": QT_TRANSLATE_NOOP("HelpSupport", "Star Registration"),
    "mosaic_master": QT_TRANSLATE_NOOP("HelpSupport", "Mosaic Master"),
    "mosaic_master_cli": QT_TRANSLATE_NOOP("HelpSupport", "Mosaic Master from the Command Line"),
    "rgb_align": QT_TRANSLATE_NOOP("HelpSupport", "RGB Align"),
    "surface_mosaic": QT_TRANSLATE_NOOP("HelpSupport", "Surface Mosaic"),
    "exoplanet": QT_TRANSLATE_NOOP("HelpSupport", "Variable Stars & Exoplanets"),
    "supernova_asteroid_hunter": QT_TRANSLATE_NOOP("HelpSupport", "Supernova / Asteroid Hunter"),
    "glimr": QT_TRANSLATE_NOOP("HelpSupport", "GLIMR — Galaxy Isophote Modeler"),
    "star_spikes": QT_TRANSLATE_NOOP("HelpSupport", "Diffraction Spikes"),
    "finder_chart": QT_TRANSLATE_NOOP("HelpSupport", "Finder Chart"),
    "gaia_database": QT_TRANSLATE_NOOP("HelpSupport", "Gaia Local Library"),
    "whats_in_my_sky": QT_TRANSLATE_NOOP("HelpSupport", "What's In My Sky"),
    "mask_creation": QT_TRANSLATE_NOOP("HelpSupport", "Mask Creation"),
    "function_bundles": QT_TRANSLATE_NOOP("HelpSupport", "Function Bundles"),
    "view_bundles": QT_TRANSLATE_NOOP("HelpSupport", "View Bundles"),
    "whats_in_my_image": QT_TRANSLATE_NOOP("HelpSupport", "What's In My Image"),
    "workflow_assistant": QT_TRANSLATE_NOOP("HelpSupport", "Workflow Assistant"),
    "scripting": QT_TRANSLATE_NOOP("HelpSupport", "Scripting"),
    "scripting_api": QT_TRANSLATE_NOOP("HelpSupport", "Script API Reference"),
    "scripting_cookbook": QT_TRANSLATE_NOOP("HelpSupport", "Script Cookbook"),
    "script_repositories": QT_TRANSLATE_NOOP("HelpSupport", "Script Repositories"),
    "script_publishing": QT_TRANSLATE_NOOP("HelpSupport", "Publishing Scripts (.sri Files)"),
    "layers": QT_TRANSLATE_NOOP("HelpSupport", "Layers Dock"),
    "debayer": QT_TRANSLATE_NOOP("HelpSupport", "Debayer"),
    "aberration_ai": QT_TRANSLATE_NOOP("HelpSupport", "R.A.'s Aberration Correction (AI)"),
    "cosmic_clarity": "Cosmic Clarity",
    "cosmic_clarity_satellite": QT_TRANSLATE_NOOP("HelpSupport", "Cosmic Clarity — Satellite Removal"),
    "image_view": QT_TRANSLATE_NOOP("HelpSupport", "The Image View"),
    "preferences": QT_TRANSLATE_NOOP("HelpSupport", "Preferences"),
}


def _doc_title(doc_id: str) -> str:
    if doc_id in _DOC_TITLES:
        return _tr(_DOC_TITLES[doc_id])
    nice = doc_id.replace("_", " ").replace("-", " ").strip().title()
    return nice or doc_id


# ---------------------------------------------------------------------------
# doc file resolution -- one canonical folder: saspro/docs (plus _MEIPASS/docs)
# ---------------------------------------------------------------------------
def _docs_dirs() -> list[str]:
    dirs = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")]
    mp = getattr(sys, "_MEIPASS", None)
    if mp:
        dirs.append(os.path.join(mp, "docs"))
    out, seen = [], set()
    for d in dirs:
        if d and d not in seen:
            seen.add(d)
            out.append(d)
    return out


def find_doc_html(doc_id: str) -> "str | None":
    for d in _docs_dirs():
        p = os.path.join(d, f"{doc_id}.html")
        if os.path.isfile(p):
            return p
    return None


# ---------------------------------------------------------------------------
# LaTeX math -> inline images (QTextBrowser can't run MathJax, so we pre-render
# each equation to a transparent PNG via matplotlib's mathtext and inline it).
# Authoring: block  <div class="matheq">LaTeX</div>  /  <div class="matheq-hero">…</div>
#            inline  \( LaTeX \)
# matplotlib mathtext is a LaTeX *subset*: use \leq/\geq (not \le/\ge), \frac
# (not \tfrac), no \big, no array/matrix. Matrices stay as monospace .eq blocks.
# ---------------------------------------------------------------------------
_MATH_DPI = 200          # render DPI (then shown at 1/_MATH_SS for crisp supersampling)
_MATH_FS_BLOCK = 15      # mathtext font size (pt) for block equations
_MATH_FS_INLINE = 12     # …and inline ones
_MATH_SS = 2             # supersample factor: display at natural_px / _MATH_SS
_MATH_COLOR = "#e6e6e6"  # doc backgrounds are fixed-dark, so math is always light
_MATH_CACHE: dict = {}
_MATH_DIR = None
_MATH_DIR_NAME = "saspro_doc_math"       # one shared folder under the temp dir
_MATH_OLD_PREFIX = "sas_doc_math_"       # the per-session folders used before (never deleted)
_MATH_STALE_S = 24 * 3600                # leave anything written in the last day alone


def _math_cache_dir() -> str:
    """Where equation PNGs live: ONE fixed folder in the temp dir, shared by
    every session and every install. The file names hash everything that
    shapes the image, so a file found there is always the right one, and a
    page renders its equations once, not once per session. (Each session used
    to mkdtemp its own folder and never delete it.)"""
    global _MATH_DIR
    if _MATH_DIR is None:
        import tempfile
        root = tempfile.gettempdir()
        d = os.path.join(root, _MATH_DIR_NAME)
        try:
            os.makedirs(d, exist_ok=True)
        except Exception:
            import atexit
            import shutil
            d = tempfile.mkdtemp(prefix=_MATH_OLD_PREFIX)
            atexit.register(shutil.rmtree, d, True)
        _MATH_DIR = d
        import threading
        threading.Thread(target=_sweep_old_math_files, args=(root, d),
                         name="doc-math-sweep", daemon=True).start()
    return _MATH_DIR


def _sweep_old_math_files(root: str, current: str) -> None:
    """Delete the old per-session folders, and half-written renders a crash left
    in the shared one. Anything written in the last day is skipped: an older
    SASpro that is still open may be using its folder."""
    import shutil
    import time
    cutoff = time.time() - _MATH_STALE_S
    try:
        for name in os.listdir(root):
            p = os.path.join(root, name)
            if name.startswith(_MATH_OLD_PREFIX) and p != current:
                try:
                    if os.path.isdir(p) and os.path.getmtime(p) < cutoff:
                        shutil.rmtree(p, ignore_errors=True)
                except Exception:
                    pass
        for name in os.listdir(current):
            p = os.path.join(current, name)
            if name.endswith(".part"):
                try:
                    if os.path.getmtime(p) < cutoff:
                        os.remove(p)
                except Exception:
                    pass
    except Exception:
        pass


def _render_latex_png(latex: str, color: str, fontsize: int) -> "str | None":
    """Render one LaTeX expression to a transparent PNG; return its path (cached)."""
    latex = (latex or "").strip()
    if not latex:
        return None
    key = (latex, color, _MATH_DPI, fontsize)
    cached = _MATH_CACHE.get(key)
    if cached and os.path.exists(cached):     # the OS may clean the temp dir mid-session
        return cached
    try:
        import hashlib
        import logging as _logging
        import matplotlib
        # mathtext narrates every glyph it substitutes at INFO ("Substituting
        # symbol M from STIXNonUnicode"), so one docs page with a handful of
        # equations floods the console with lines nobody can act on. Quiet it
        # here, at the only place SASpro renders math, so it holds whichever
        # entry point opened the docs.
        for _n in ("matplotlib.mathtext", "matplotlib.font_manager"):
            try:
                _logging.getLogger(_n).setLevel(_logging.WARNING)
            except Exception:
                pass
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        # the folder is shared across installs: the matplotlib version is part
        # of the name, so a different renderer never reuses another's image
        h = hashlib.md5(repr(key + (matplotlib.__version__,)).encode("utf-8")).hexdigest()[:16]
        path = os.path.join(_math_cache_dir(), f"eq_{h}.png")
        if not os.path.exists(path):
            # render to a private name, then move it into place, so another
            # SASpro window never reads a half-written PNG
            import threading
            tmp = f"{path[:-4]}.{os.getpid()}.{threading.get_ident()}.part"
            fig = plt.figure(figsize=(0.01, 0.01))
            try:
                fig.text(0, 0, f"${latex}$", color=color, fontsize=fontsize)
                fig.savefig(tmp, format="png", dpi=_MATH_DPI, transparent=True,
                            bbox_inches="tight", pad_inches=0.06)
            finally:
                plt.close(fig)
            try:
                os.replace(tmp, path)
            except OSError:
                # another window put it there first (and may be reading it)
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                if not os.path.exists(path):
                    raise
        _MATH_CACHE[key] = path
        return path
    except Exception:
        return None


def _mathify_html(html: str, color: str = _MATH_COLOR) -> str:
    """Replace math markers in `html` with <img> tags pointing at rendered PNGs.
    Unrenderable expressions fall back to their raw LaTeX in a <code> span."""
    import re

    def _img(latex: str, inline: bool) -> str:
        fontsize = _MATH_FS_INLINE if inline else _MATH_FS_BLOCK
        path = _render_latex_png(latex, color, fontsize)
        if not path:
            esc = (latex or "").strip().replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            return f"<code>{esc}</code>"
        w = h = 0
        try:
            im = QImage(path)
            w = max(1, im.width() // _MATH_SS)
            h = max(1, im.height() // _MATH_SS)
        except Exception:
            pass
        dim = f' width="{w}" height="{h}"' if w and h else ""
        fn = os.path.basename(path)
        if inline:
            return f'<img src="{fn}"{dim} style="vertical-align:middle;">'
        return f'<div class="eqimg"><img src="{fn}"{dim}></div>'

    # block: <div class="matheq">…</div> and <div class="matheq-hero">…</div>
    def _block(m):
        kind = m.group(1) or ""
        latex = m.group(2)
        inner = _img(latex, inline=False)
        cls = "hero" if "hero" in kind else "eq"
        return f'<div class="{cls}">{inner}</div>'

    html = re.sub(r'<div class="matheq(-hero)?">(.*?)</div>', _block, html, flags=re.S)
    # inline: \( … \)
    html = re.sub(r'\\\((.*?)\\\)', lambda m: _img(m.group(1), inline=True), html, flags=re.S)
    return html


# ---------------------------------------------------------------------------
# the document button
# ---------------------------------------------------------------------------
def _page_glyph_icon(widget, px: int = 18) -> QIcon:
    """A small 'document' glyph painted in the current palette text color, so it
    reads correctly in any theme and stays crisp on HiDPI. No art assets needed."""
    try:
        dpr = float(widget.devicePixelRatioF()) if widget is not None else 1.0
    except Exception:
        dpr = 1.0
    pm = QPixmap(int(px * dpr), int(px * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)

    col = QColor(140, 140, 140)
    if widget is not None:
        try:
            col = widget.palette().color(QPalette.ColorRole.WindowText)
        except Exception:
            pass

    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(col)
    pen.setWidthF(max(1.2, px * 0.08))
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(pen)

    x0, y0 = px * 0.24, px * 0.14
    x1, y1 = px * 0.76, px * 0.86
    fold = px * 0.18
    pts = [(x0, y0), (x1 - fold, y0), (x1, y0 + fold),
           (x1, y1), (x0, y1), (x0, y0)]
    for i in range(len(pts) - 1):
        p.drawLine(int(pts[i][0]), int(pts[i][1]),
                   int(pts[i + 1][0]), int(pts[i + 1][1]))
    p.drawLine(int(x1 - fold), int(y0), int(x1 - fold), int(y0 + fold))
    p.drawLine(int(x1 - fold), int(y0 + fold), int(x1), int(y0 + fold))
    for fy in (0.40, 0.55, 0.70):
        p.drawLine(int(px * 0.34), int(px * fy), int(px * 0.66), int(px * fy))
    p.end()
    return QIcon(pm)


def make_help_button(doc_id: str, parent=None, size: int = 18) -> QToolButton:
    """A small, flat document button that opens this tool's help page.

    Tries a themed resource icon first (``help`` / ``documentation`` / ``doc``),
    otherwise paints a page glyph. Clicking shows the in-app viewer."""
    btn = QToolButton(parent)
    btn.setAutoRaise(True)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
    btn.setIconSize(QSize(size, size))

    icon = None
    try:
        from setiastro.saspro.resources import get_icon_path
        for key in ("help", "documentation", "doc", "question"):
            try:
                p = get_icon_path(key)
            except Exception:
                p = None
            if p and os.path.exists(p):
                ic = QIcon(p)
                if not ic.isNull():
                    icon = ic
                    break
    except Exception:
        pass
    if icon is None:
        icon = _page_glyph_icon(parent, size)
    btn.setIcon(icon)

    btn.setToolTip(_tr("Open documentation for {0}").format(_doc_title(doc_id)))
    btn.clicked.connect(lambda _=False: show_tool_doc(doc_id, parent))
    return btn


# ---------------------------------------------------------------------------
# the viewer
# ---------------------------------------------------------------------------
def load_doc_into(browser: QTextBrowser, doc_id: str, html_path) -> bool:
    """Render a help page into `browser`: LaTeX pre-rendered to images, and the
    equation PNGs resolvable by bare file name. Shows a placeholder when the
    page is missing. Shared by DocViewerDialog and the documentation explorer
    (docs_explorer.py). True when the page itself was shown."""
    if html_path and os.path.isfile(html_path):
        try:
            with open(html_path, "r", encoding="utf-8") as fh:
                raw = fh.read()
            html = _mathify_html(raw, _MATH_COLOR)
            # make the rendered-equation PNGs resolvable by bare filename
            try:
                paths = list(browser.searchPaths())
                md = _math_cache_dir()
                if md not in paths:
                    paths.append(md)
                    browser.setSearchPaths(paths)
            except Exception:
                pass
            browser.setHtml(html)
            return True
        except Exception:
            try:
                browser.setSource(QUrl.fromLocalFile(html_path))
                return True
            except Exception:
                pass
    title = _doc_title(doc_id)
    browser.setHtml(
        f"<h2>{title}</h2>"
        + _tr("<p>Documentation for this tool isn't available yet.</p>")
    )
    return False


class DocViewerDialog(QDialog):
    """Lightweight in-app HTML help viewer (QTextBrowser-based).

    QTextBrowser renders Qt rich text (a practical subset of HTML/CSS) -- enough
    for headings, lists, tables, inline images and links, with no heavy
    WebEngine dependency."""

    def __init__(self, parent, doc_id: str, html_path):
        super().__init__(parent)
        self._doc_id = doc_id
        title = _doc_title(doc_id)
        self.setWindowTitle(self.tr("Documentation - {0}").format(title))
        self.setWindowFlag(Qt.WindowType.Window, True)
        self.setModal(False)
        try:
            self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        except Exception:
            pass
        self.resize(780, 640)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.browser = QTextBrowser(self)
        self.browser.setOpenExternalLinks(True)
        search = [d for d in _docs_dirs() if os.path.isdir(d)]
        if search:
            self.browser.setSearchPaths(search)  # lets pages use relative <img>
        root.addWidget(self.browser, 1)

        bar = QHBoxLayout()
        bar.setContentsMargins(10, 8, 10, 10)
        # Every other page, in the documentation explorer, opened at this one.
        self.btn_all_docs = QPushButton(self.tr("All Documentation..."))
        self.btn_all_docs.setToolTip(self.tr("Browse and search every SASpro help page"))
        self.btn_all_docs.clicked.connect(self._open_explorer)
        bar.addWidget(self.btn_all_docs)
        bar.addStretch(1)
        self.btn_close = QPushButton(self.tr("Close"))
        self.btn_close.clicked.connect(self.close)
        bar.addWidget(self.btn_close)
        root.addLayout(bar)

        self._load(html_path)

    def _load(self, html_path):
        load_doc_into(self.browser, self._doc_id, html_path)

    def _open_explorer(self):
        try:
            from setiastro.saspro.docs_explorer import open_docs_explorer
            open_docs_explorer(self, self._doc_id)
        except Exception as e:
            print(f"[docs] explorer failed to open: {e}")


def show_tool_doc(doc_id: str, parent=None) -> DocViewerDialog:
    """Open (or re-raise) the help viewer for a tool. Reuses one viewer per
    parent so repeated clicks don't stack windows."""
    host = parent
    existing = getattr(host, "_sas_doc_viewers", None) if host is not None else None
    if isinstance(existing, dict):
        dlg = existing.get(doc_id)
        if dlg is not None:
            try:
                if dlg.isVisible():
                    dlg.raise_()
                    dlg.activateWindow()
                    return dlg
            except RuntimeError:
                existing.pop(doc_id, None)  # C++ side gone

    dlg = DocViewerDialog(parent, doc_id, find_doc_html(doc_id))
    if host is not None:
        try:
            if not isinstance(getattr(host, "_sas_doc_viewers", None), dict):
                host._sas_doc_viewers = {}
            host._sas_doc_viewers[doc_id] = dlg
            dlg.destroyed.connect(
                lambda *_: host._sas_doc_viewers.pop(doc_id, None)
                if isinstance(getattr(host, "_sas_doc_viewers", None), dict) else None
            )
        except Exception:
            pass
    dlg.show()
    dlg.raise_()
    dlg.activateWindow()
    return dlg