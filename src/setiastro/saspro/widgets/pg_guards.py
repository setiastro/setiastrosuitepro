# src/setiastro/saspro/widgets/pg_guards.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""Keep pyqtgraph's right-click menu from raising on SASpro's graphs.

pyqtgraph's "Plot Options" menu (FFT, Downsample, Average, Alpha, Max Traces)
calls line settings on every item it counts as data. SASpro's graphs also
hold dots (ScatterPlotItem), bars (BarGraphItem) and bare curves
(PlotCurveItem), which lack them, so ticking an option put up the crash box:
KeyError 'stepMode' from Average (a user report, 2026-12-14), and
AttributeErrors from FFT, Downsample, Alpha and Max Traces + Forget hidden.
Two more fail on plain lines: FFT with dy/dx, and Average with Max Traces +
Forget hidden. Both also broke the tool's own later updates of the graph.

Export > SVG failed on every graph: Qt 6.11 and later close SVG paths with a
bare "Z", and pyqtgraph 0.14 reads every path step as "x,y".

install_pg_guards() fixes all of these, once per process. Call it right after
importing pyqtgraph in any module that makes a 2D graph, before any graph is
made: the FFT / dy/dx guard wraps menu slots that a graph binds when it is
built. A method pyqtgraph already has is never replaced on the item classes,
so a pyqtgraph that fixes this itself wins there.
"""
from __future__ import annotations

import importlib
import logging

_installed = False

# What Plot Options calls on every item it counts as data (PlotItem.curves).
_CURVE_METHODS = ("setFftMode", "setDownsampling", "setClipToView", "setAlpha", "clear")


def _not_for_this_item(self, *args, **kwargs):
    """A Plot Options setting with no meaning for this item: leave it as it is.
    (Alpha too: WIMS sets its dots' opacity itself.)"""
    return None


def _guard_items(pg) -> None:
    for cls in (pg.ScatterPlotItem, pg.BarGraphItem, pg.PlotCurveItem):
        for name in _CURVE_METHODS:
            if not hasattr(cls, name):
                setattr(cls, name, _not_for_this_item)


def _guard_average(PlotItem) -> None:
    orig = PlotItem.addAvgCurve
    if getattr(orig, "_saspro_guard", False):
        return

    def addAvgCurve(self, curve):
        # Average adds lines together; only lines carry a stepMode.
        if "stepMode" not in (getattr(curve, "opts", None) or {}):
            return None
        try:
            return orig(self, curve)
        except Exception:
            # With Max Traces + Forget hidden on too, pyqtgraph's own average
            # line counts as a trace and wipes the line being averaged. Average
            # is display only and reached from the menu or a new series arriving:
            # skip the line rather than break the tool that added it.
            logging.getLogger(__name__).debug("pyqtgraph Average skipped a line", exc_info=True)
            return None

    addAvgCurve._saspro_guard = True
    PlotItem.addAvgCurve = addAvgCurve


def _guard_fft_derivative(PlotItem) -> None:
    """FFT and dy/dx exclude each other. pyqtgraph 0.14 takes dy/dx of the raw
    data even when FFT is on, so x and y come out different lengths and every
    later update of the line raises, the tool's own updates included."""
    spectrum, derivative = PlotItem.updateSpectrumMode, PlotItem.updateDerivativeMode
    if getattr(spectrum, "_saspro_guard", False):
        return

    def updateSpectrumMode(self, b=None):
        on = self.ctrl.fftCheck.isChecked() if b is None else b
        if on and self.ctrl.derivativeCheck.isChecked():
            self.ctrl.derivativeCheck.setChecked(False)
        return spectrum(self, b)

    def updateDerivativeMode(self, *args):
        if self.ctrl.derivativeCheck.isChecked() and self.ctrl.fftCheck.isChecked():
            self.ctrl.fftCheck.setChecked(False)
        return derivative(self)

    updateSpectrumMode._saspro_guard = True
    PlotItem.updateSpectrumMode = updateSpectrumMode
    PlotItem.updateDerivativeMode = updateDerivativeMode


def _guard_svg_close(svg_module) -> None:
    orig = svg_module.correctCoordinates
    if getattr(orig, "_saspro_guard", False):
        return

    def correctCoordinates(node, defs, item, options):
        # Take each path's close steps out, let pyqtgraph move the points,
        # then put each close back after the same point.
        closes = []
        for path in node.getElementsByTagName("path"):
            steps = path.getAttribute("d").split()
            if not any(s in ("Z", "z") for s in steps):
                continue
            points, after = [], []
            for s in steps:
                if s in ("Z", "z"):
                    after.append((len(points) - 1, s))
                else:
                    points.append(s)
            path.setAttribute("d", " ".join(points))
            closes.append((path, len(points), after))
        try:
            return orig(node, defs, item, options)
        finally:
            for path, n, after in closes:
                steps = path.getAttribute("d").split()
                if len(steps) != n:                 # changed some other way: close at the end
                    steps.append(after[-1][1])
                else:
                    for i, z in reversed(after):
                        steps.insert(i + 1, z)
                path.setAttribute("d", " ".join(steps))

    correctCoordinates._saspro_guard = True
    svg_module.correctCoordinates = correctCoordinates


def install_pg_guards() -> None:
    """Patch pyqtgraph once. Safe to call from every module that uses it."""
    global _installed
    if _installed:
        return
    _installed = True
    try:
        import pyqtgraph as pg
        from pyqtgraph.graphicsItems.PlotItem import PlotItem
    except Exception:
        return                                      # no pyqtgraph: nothing to guard
    # the module, not the class pyqtgraph.exporters exports under the same name
    svg = "pyqtgraph.exporters.SVGExporter"
    for name, step in (("plot items", lambda: _guard_items(pg)),
                       ("Average", lambda: _guard_average(PlotItem)),
                       ("FFT and dy/dx", lambda: _guard_fft_derivative(PlotItem)),
                       ("SVG export", lambda: _guard_svg_close(importlib.import_module(svg)))):
        try:
            step()
        except Exception:                           # a pyqtgraph that moved things: skip that guard
            logging.getLogger(__name__).warning("pyqtgraph guard for %s not installed", name,
                                                exc_info=True)
