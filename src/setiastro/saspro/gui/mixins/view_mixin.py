# saspro/gui/mixins/view_mixin.py
"""
View management mixin for AstroSuiteProMainWindow.

This mixin contains all view-related functionality: tiling, cascading,
zooming, autostretch, and view layout management.
"""
from __future__ import annotations
import math
from typing import TYPE_CHECKING

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QIcon

if TYPE_CHECKING:
    pass


class ViewMixin:
    """
    Mixin for view management.
    
    Provides methods for arranging, zooming, and managing MDI subwindows.
    """

    def _auto_fit_all_subwindows(self):
        """Apply auto-fit to every visible subwindow when the mode is enabled."""
        if not getattr(self, "_auto_fit_on_resize", False):
            return

        subs = self._visible_subwindows()
        if not subs:
            return

        # Remember current active so we can restore it
        prev_active = self.mdi.activeSubWindow()

        for sw in subs:
            # Make this subwindow active so _zoom_active_fit() works on it
            self.mdi.setActiveSubWindow(sw)
            self._zoom_active_fit()

        # Restore previously active subwindow if still around
        if prev_active and prev_active in subs:
            self.mdi.setActiveSubWindow(prev_active)

    def _visible_subwindows(self):
        """Return list of visible, non-minimized subwindows."""
        subs = [sw for sw in self.mdi.subWindowList()
                if sw.isVisible() and not (sw.windowState() & Qt.WindowState.WindowMinimized)]
        return subs


    def _tile_views(self):
        """Tile all subwindows."""
        self._canvas_home()
        self.mdi.tileSubWindows()
        self._auto_fit_all_subwindows()
        self._collapse_canvas()

    def _canvas_home(self):
        """Pan the workspace back to its origin before a tidy-up.

        Tile and Cascade lay windows out from the viewport's top-left,
        which is the canvas origin only while the canvas is unpanned.
        Going home first moves views and chips together, so nothing
        shifts relative to anything else, and the layout that follows
        lands at the origin where the canvas can then collapse around it.
        """
        c = getattr(self, "canvas", None)
        if c is not None:
            try:
                c.pan_to(0, 0)
            except Exception:
                pass

    def _collapse_canvas(self):
        """Shrink the workspace back around what is left on it.

        The canvas only grows by itself, deliberately -- one that
        collapsed whenever you tidied up would make the scrollbars jump
        while you worked. Tiling IS tidying up, and it repositions every
        view, so together with Cascade it is also the way back from a
        view dragged off into the dark: these are the few places the
        canvas is allowed to come back in.
        """
        c = getattr(self, "canvas", None)
        if c is not None:
            try:
                c.reset_bounds()
            except Exception:
                pass

    def _tile_views_direction(self, direction: str):
        """
        Tile views in a specific direction.
        
        Args:
            direction: 'v' for vertical columns, 'h' for horizontal rows
        """
        subs = self._visible_subwindows()
        if not subs:
            return
        area = self.mdi.viewport().rect()
        # account for MDI viewport origin in global coords
        off = self.mdi.viewport().mapTo(self.mdi, area.topLeft())
        origin_x, origin_y = off.x(), off.y()

        n = len(subs)
        if direction == "v":  # columns
            col_w = max(1, area.width() // n)
            for i, sw in enumerate(subs):
                sw.setGeometry(origin_x + i*col_w, origin_y, col_w, area.height())
        else:  # rows
            row_h = max(1, area.height() // n)
            for i, sw in enumerate(subs):
                sw.setGeometry(origin_x, origin_y + i*row_h, area.width(), row_h)

        self._auto_fit_all_subwindows()

    def _order_subwindows_for_tiling(self, subs):
        """Order subwindows to match the Explorer's current top-to-bottom order.

        subWindowList() returns them in creation (open) order, which rarely
        matches the alphabetically-sorted Explorer and so looks random. Rank by
        the Explorer's displayed order; anything not in the Explorer (tables,
        filtered-out or doc-less views) sorts after, by title — so the result is
        always deterministic rather than creation-order.
        """
        explorer = getattr(self, "explorer", None)

        def _base_for(sw):
            try:
                w = sw.widget()
                doc = getattr(w, "document", None) or getattr(sw, "document", None)
            except Exception:
                doc = None
            if doc is None:
                return None
            norm = getattr(self, "_normalize_base_doc", None)
            try:
                return norm(doc) if callable(norm) else doc
            except Exception:
                return doc

        order_index = {}
        if explorer is not None:
            try:
                rank = 0
                for i in range(explorer.topLevelItemCount()):
                    it = explorer.topLevelItem(i)
                    d = it.data(0, Qt.ItemDataRole.UserRole)
                    if d is not None and id(d) not in order_index:
                        order_index[id(d)] = rank
                        rank += 1
            except Exception:
                order_index = {}

        def sort_key(sw):
            base = _base_for(sw)
            title = (sw.windowTitle() or "").lower()
            if base is not None and id(base) in order_index:
                return (0, order_index[id(base)], title)
            return (1, 0, title)

        return sorted(subs, key=sort_key)

    def _tile_views_grid(self):
        """Arrange subwindows in a near-square grid across the MDI area."""
        subs = self._visible_subwindows()
        if not subs:
            return
        subs = self._order_subwindows_for_tiling(subs)
        area = self.mdi.viewport().rect()
        off = self.mdi.viewport().mapTo(self.mdi, area.topLeft())
        origin_x, origin_y = off.x(), off.y()

        n = len(subs)
        # rows x cols ~ square
        cols = int(max(1, math.ceil(math.sqrt(n))))
        rows = int(max(1, math.ceil(n / cols)))

        cell_w = max(1, area.width() // cols)
        cell_h = max(1, area.height() // rows)

        for idx, sw in enumerate(subs):
            r = idx // cols
            c = idx % cols
            sw.setGeometry(origin_x + c*cell_w, origin_y + r*cell_h, cell_w, cell_h)

        self._auto_fit_all_subwindows()

    def _zoom_step_active(self, direction: int):
        """
        Zoom the active view in or out by a fixed factor.
        
        Args:
            direction: > 0 for zoom in, < 0 for zoom out
        """
        sw = self.mdi.activeSubWindow()
        if not sw:
            return

        view = sw.widget()
        try:
            cur_scale = float(getattr(view, "scale", 1.0))
        except Exception:
            cur_scale = 1.0

        # Reasonable step factor
        step = 1.25
        factor = step if direction > 0 else 1.0 / step

        new_scale = cur_scale * factor
        # Clamp to sane bounds
        new_scale = max(1e-4, min(32.0, new_scale))

        # Manual zoom -> we are no longer in a "perfect fit" state
        try:
            self.act_zoom_fit.setChecked(False)
        except Exception:
            pass

        # Prefer anchor-based zoom so we keep the current scroll-center stable
        if hasattr(view, "_zoom_at_anchor") and callable(view._zoom_at_anchor):
            try:
                rel = float(new_scale) / max(cur_scale, 1e-12)
                view._zoom_at_anchor(rel)
                return
            except Exception:
                pass

        # Fallback: absolute set_scale without forcing recentering
        if hasattr(view, "set_scale") and callable(view.set_scale):
            try:
                view.set_scale(float(new_scale))
                return
            except Exception:
                pass

    def _zoom_active_1_1(self):
        """Zoom active view to 100% (1:1), keeping the current viewport centre stable."""
        sw = self.mdi.activeSubWindow()
        if not sw:
            return
        view = sw.widget()

        # Manual zoom -> we are no longer in a "perfect fit" state
        try:
            self.act_zoom_fit.setChecked(False)
        except Exception:
            pass

        # Prefer centre-anchored absolute zoom so Cmd/Ctrl+1 does not jump to top-left
        if hasattr(view, "_zoom_to_scale") and callable(view._zoom_to_scale):
            try:
                view._zoom_to_scale(1.0)  # defaults to viewport centre
                return
            except Exception:
                pass

        # Fallback: relative zoom at centre via the interactive zoom path
        if hasattr(view, "_zoom_at_anchor") and callable(view._zoom_at_anchor):
            try:
                cur = float(getattr(view, "scale", 1.0))
                if abs(cur - 1.0) >= 1e-9:
                    view._zoom_at_anchor(1.0 / max(cur, 1e-12))
                return
            except Exception:
                pass

        if hasattr(view, "set_scale") and callable(view.set_scale):
            try:
                view.set_scale(1.0)
            except Exception:
                pass

    def _zoom_active_fit(self):
        """Fit the active view's image to its viewport."""
        sw = self.mdi.activeSubWindow()
        if not sw:
            return
        self._zoom_fit_view(sw.widget())

    def _zoom_fit_views_of_docs(self, docs):
        """Fit every visible view showing one of `docs`, active or not (e.g.
        after a batch crop). Works on each view directly: making each one
        active in turn would fire every tool's active-view hook."""
        def _base(d):   # views hold a _DocProxy; compare the documents behind them
            return getattr(d, "_base_doc", None) or d

        bases = [_base(d) for d in (docs or []) if d is not None]
        if not bases:
            return
        for sw in self._visible_subwindows():
            view = sw.widget()
            doc = getattr(view, "document", None)
            if doc is not None and any(_base(doc) is b for b in bases):
                try:
                    self._zoom_fit_view(view)
                except Exception:
                    pass

    def _zoom_fit_view(self, view):
        """Fit one view's image to its viewport."""
        if view is None:
            return

        # No 1:1 prelude. This used to call view.set_scale(1.0) first, purely so
        # that _infer_image_size -- which read the label pixmap -- would see the
        # image at native size. _infer_image_size now asks the canvas, the
        # current display source and the document for the real dimensions, so
        # the prelude bought nothing and cost a full render of the whole image
        # at 100% on every fit (two full presents, since the fit scale follows
        # immediately).
        img_w, img_h = self._infer_image_size(view)
        if not img_w or not img_h:
            return

        vp = self._viewport_widget(view)
        vw, vh = max(1, vp.width()), max(1, vp.height())

        # Compute uniform scale (minus a hair to avoid scrollbars fighting)
        scale = min((vw - 2) / img_w, (vh - 2) / img_h)
        # Clamp to sane bounds
        scale = max(1e-4, min(32.0, scale))
        self._sync_fit_auto_visual()
        
        # Apply using view API if available
        if hasattr(view, "set_scale") and callable(view.set_scale):
            try:
                view.set_scale(float(scale))
                self._ensure_smooth_resample(view)
                self._center_view(view)
                return
            except Exception:
                pass

        # Fallback: relative zoom using _zoom_at_anchor
        try:
            cur = float(getattr(view, "scale", 1.0))
            factor = scale / max(cur, 1e-12)
            if hasattr(view, "_zoom_at_anchor") and callable(view._zoom_at_anchor):
                view._zoom_at_anchor(float(factor))
                self._center_view(view)
                return
        except Exception:
            pass

    def _ensure_smooth_resample(self, view):
        """
        Make sure the view is using smooth interpolation for the current scale.
        Different view widgets in SASpro may implement this differently, so we
        try a few known hooks safely.
        """
        # 1) Best case: explicit API
        for name in ("set_smooth_scaling", "set_interpolation", "set_smooth", "enable_smooth_scaling"):
            fn = getattr(view, name, None)
            if callable(fn):
                try:
                    fn(True)
                    return
                except Exception:
                    pass

        # 2) Some views store a mode flag
        for attr in ("smooth_scaling", "_smooth_scaling", "_use_smooth_scaling", "use_smooth_scaling"):
            if hasattr(view, attr):
                try:
                    setattr(view, attr, True)
                    # kick a repaint/update if available
                    try:
                        view.update()
                    except Exception:
                        pass
                    return
                except Exception:
                    pass

        # 3) QLabel pixmap scaling: if you have a custom "rebuild pixmap" method, call it
        for name in ("_rebuild_pixmap", "_update_pixmap", "_render_scaled", "rebuild_pixmap"):
            fn = getattr(view, name, None)
            if callable(fn):
                try:
                    fn()
                    return
                except Exception:
                    pass


    def _infer_image_size(self, view):
        """Return (img_w, img_h) in device-independent pixels (ints), best-effort.

        Order matters. This used to read view.label.pixmap() FIRST, because for
        a plain QLabel presenting at 1:1 the pixmap's size is the image's size.
        That stopped being true when the tiled canvas became the default display
        path: its pixmap() hands back a whole-image PROXY, downscaled to
        PROXY_MAX on the long edge (and sized from whatever _pm_src currently
        is, so the error factor moves with the zoom). Fit-to-window then
        computed its scale from the thumbnail's dimensions and came out 4x too
        large, leaving the image hanging out of the viewport.

        So: ask the things that actually know the source dimensions first, and
        keep the pixmap only as a last resort for view types that have nothing
        better.
        """
        # Preferred: the tiled/viewport canvas records the exact dimensions of
        # the source it is displaying.
        try:
            lbl = getattr(view, "label", None)
            sw = int(getattr(lbl, "_src_w", 0) or 0)
            sh = int(getattr(lbl, "_src_h", 0) or 0)
            if sw > 0 and sh > 0:
                return sw, sh
        except Exception:
            pass

        # Next: whatever the view says it is currently displaying. An active
        # preview or display override can differ from document.image, and the
        # fit has to match what is on screen.
        try:
            getter = getattr(view, "_current_display_source", None)
            if callable(getter):
                import numpy as np
                a = getter()
                if a is not None:
                    arr = np.asarray(a)
                    if arr.ndim >= 2:
                        h, w = arr.shape[:2]
                        if w > 0 and h > 0:
                            return int(w), int(h)
        except Exception:
            pass

        # Next: from the document image
        try:
            doc = getattr(view, "document", None)
            if doc and getattr(doc, "image", None) is not None:
                import numpy as np
                h, w = np.asarray(doc.image).shape[:2]
                return int(w), int(h)
        except Exception:
            pass

        # Last resort: the label's pixmap. Only meaningful for a view that
        # presents the whole image at 1:1 (which is why _zoom_active_fit sets
        # scale 1.0 before asking).
        try:
            pm = getattr(view, "label", None).pixmap() if hasattr(view, "label") else None
            if pm and not pm.isNull():
                dpr = max(1.0, float(pm.devicePixelRatio()))
                return int(round(pm.width() / dpr)), int(round(pm.height() / dpr))
        except Exception:
            pass

        # Fallback: from attributes some views keep
        for w_key, h_key in (("image_width", "image_height"), ("_img_w", "_img_h")):
            w = getattr(view, w_key, None)
            h = getattr(view, h_key, None)
            if isinstance(w, (int, float)) and isinstance(h, (int, float)) and w > 0 and h > 0:
                return int(w), int(h)

        return None, None

    def _viewport_widget(self, view):
        """Return the viewport widget used to display the image."""
        try:
            if hasattr(view, "scroll") and hasattr(view.scroll, "viewport"):
                return view.scroll.viewport()
            # Some views are QGraphicsView/QAbstractScrollArea-like
            if hasattr(view, "viewport"):
                return view.viewport()
        except Exception:
            pass
        # Worst case: the view itself
        return view

    def _center_view(self, view):
        """Center the content after a zoom change, if possible."""
        try:
            vp = self._viewport_widget(view)
            hbar = view.scroll.horizontalScrollBar() if hasattr(view, "scroll") else None
            vbar = view.scroll.verticalScrollBar() if hasattr(view, "scroll") else None
            lbl = getattr(view, "label", None)
            if vp and hbar and vbar and lbl:
                cx = max(0, lbl.width() // 2 - vp.width() // 2)
                cy = max(0, lbl.height() // 2 - vp.height() // 2)
                hbar.setValue(min(hbar.maximum(), cx))
                vbar.setValue(min(vbar.maximum(), cy))
        except Exception:
            pass

    def _sync_fit_auto_visual(self):
        """Sync the Fit button's checked state with auto-fit mode."""
        on = bool(getattr(self, "_auto_fit_on_resize", False))
        if hasattr(self, "act_zoom_fit"):
            self.act_zoom_fit.blockSignals(True)
            try:
                self.act_zoom_fit.setChecked(on)
            finally:
                self.act_zoom_fit.blockSignals(False)

    def _toggle_auto_fit_on_resize(self, checked: bool):
        """Toggle auto-fit on resize mode."""
        self._auto_fit_on_resize = bool(checked)
        self.settings.setValue("view/auto_fit_on_resize", self._auto_fit_on_resize)
        self._sync_fit_auto_visual()
        if checked:
            self._zoom_active_fit()

    def _on_view_resized(self):
        """Called whenever an ImageSubWindow emits resized(). Debounced."""
        if not getattr(self, "_auto_fit_on_resize", False):
            return
        if hasattr(self, "_auto_fit_timer") and self._auto_fit_timer is not None:
            if self._auto_fit_timer.isActive():
                self._auto_fit_timer.stop()
            self._auto_fit_timer.start()

    def _apply_auto_fit_resize(self):
        """Run the actual Fit after the resize settles."""
        if not getattr(self, "_auto_fit_on_resize", False):
            return
        self._zoom_active_fit()

    def _set_autostretch_continuous_from_action(self, checked: bool):
        self.settings.setValue("display/autostretch_continuous", bool(checked))
        sw = self.mdi.activeSubWindow()
        if not sw:
            return
        view = sw.widget()
        if hasattr(view, "set_autostretch_continuous"):
            view.set_autostretch_continuous(bool(checked))
        self._log(
            f"Display-Stretch update mode -> {'Continuous' if checked else 'Static'} ({sw.windowTitle()})"
        )

    def _toggle_autostretch(self, on: bool):
        """Toggle autostretch for the active view."""
        sw = self.mdi.activeSubWindow()
        if sw:
            sw.widget().set_autostretch(on)
            self._log(f"Display-Stretch {'ON' if on else 'OFF'} -> {sw.windowTitle()}")

    def _set_no_black_clip_from_action(self, checked: bool):
        self.settings.setValue("display/no_black_clip", bool(checked))
        sw = self.mdi.activeSubWindow()
        if not sw:
            return
        view = sw.widget()
        if hasattr(view, "set_no_black_clip"):
            # re-stretches the view itself when the stretch is on; the kick
            # below only rendered the same frame a second time
            view.set_no_black_clip(bool(checked))
        # Kick a stretch recalculation if autostretch is active
        elif getattr(view, "autostretch_enabled", False):
            if hasattr(view, "_refresh_autostretch"):
                view._refresh_autostretch()
            elif hasattr(view, "set_autostretch"):
                view.set_autostretch(True)
        self._log(f"Display-Stretch no-black-clip -> {'ON' if checked else 'OFF'}")

    def _set_hard_autostretch_from_action(self, checked: bool):
        """Set hard autostretch profile from toolbar action."""
        from PyQt6.QtCore import QSignalBlocker
        
        sw = self.mdi.activeSubWindow()
        if not sw:
            return
        view = sw.widget()

        # mirror the action's check to the view profile
        if hasattr(view, "set_autostretch_profile"):
            view.set_autostretch_profile("hard" if checked else "normal")

        # ensure it's visible
        if not getattr(view, "autostretch_enabled", False):
            view.set_autostretch(True)
            self._sync_autostretch_action(True)

        self._log(f"Display-Stretch profile -> {'HARD' if checked else 'NORMAL'}  ({sw.windowTitle()})")

    def _toggle_hard_autostretch(self):
        """Toggle between hard and normal autostretch profiles."""
        from PyQt6.QtCore import QSignalBlocker
        
        sw = self.mdi.activeSubWindow()
        if not sw:
            return
        view = sw.widget()
        
        # flip profile
        new_profile = "hard" if not getattr(view, "is_hard_autostretch", lambda: False)() else "normal"
        if hasattr(view, "set_autostretch_profile"):
            view.set_autostretch_profile(new_profile)
            
        # ensure autostretch is ON so the change is visible immediately
        if not getattr(view, "autostretch_enabled", False):
            view.set_autostretch(True)
            self._sync_autostretch_action(True)

        # reflect in toolbar button
        with QSignalBlocker(self.act_hardstretch):
            self.act_hardstretch.setChecked(new_profile == "hard")

        self._log(f"Display-Stretch profile -> {new_profile.upper()}  ({sw.windowTitle()})")

    def _sync_autostretch_action(self, on: bool):
        """Sync the autostretch action's checked state."""
        from PyQt6.QtCore import QSignalBlocker
        
        if hasattr(self, "act_autostretch"):
            block = QSignalBlocker(self.act_autostretch)
            self.act_autostretch.setChecked(bool(on))

    def _sync_display_stretch_actions(self, view):
        """Show the view's own Hard / No Black Clip / Continuous choices.

        Each view keeps its own, so the Display-Stretch menu has to follow the
        active view; otherwise a tick left over from the last view has to be
        toggled twice to reach this one. With no image view, the menu shows
        the defaults a newly opened view starts with.
        """
        from PyQt6.QtCore import QSignalBlocker

        if view is not None and hasattr(view, "autostretch_profile"):
            hard = getattr(view, "autostretch_profile", "normal") == "hard"
            no_clip = bool(getattr(view, "_no_black_clip", False))
            continuous = bool(getattr(view, "_autostretch_continuous", True))
        else:
            hard = False
            no_clip = self.settings.value("display/no_black_clip", False, type=bool)
            continuous = self.settings.value("display/autostretch_continuous", True, type=bool)
        for name, on in (("act_hardstretch", hard),
                         ("act_no_black_clip", no_clip),
                         ("act_autostretch_continuous", continuous)):
            act = getattr(self, name, None)
            if act is not None:
                with QSignalBlocker(act):
                    act.setChecked(bool(on))

    def _active_stretch_value(self, attr: str, key: str, default: float) -> float:
        """The active view's target or sigma, else the default for new views."""
        sw = self.mdi.activeSubWindow()
        view = sw.widget() if sw else None
        try:
            return float(getattr(view, attr))
        except Exception:
            return float(self.settings.value(key, default, type=float))

    def _edit_display_target(self):
        """Open dialog to edit display stretch target median."""
        from PyQt6.QtWidgets import QInputDialog
        
        cur = self._active_stretch_value("autostretch_target", "display/target", 0.30)
        val, ok = QInputDialog.getDouble(
            self, self.tr("Target Median"), self.tr("Target (0.01 - 0.90):"), cur, 0.01, 0.90, 3
        )
        if not ok:
            return
        self.settings.setValue("display/target", float(val))
        sw = self.mdi.activeSubWindow()
        if not sw:
            return
        view = sw.widget()
        if hasattr(view, "set_autostretch_target"):
            view.set_autostretch_target(float(val))
        if not getattr(view, "autostretch_enabled", False):
            if hasattr(view, "set_autostretch"):
                view.set_autostretch(True)
            self._sync_autostretch_action(True)

    def _edit_display_sigma(self):
        """Open dialog to edit display stretch sigma."""
        from PyQt6.QtWidgets import QInputDialog
        
        cur = self._active_stretch_value("autostretch_sigma", "display/sigma", 5.0)
        val, ok = QInputDialog.getDouble(
            self, self.tr("Sigma"), self.tr("Sigma (0.5 - 20.0):"), cur, 0.5, 20.0, 2
        )
        if not ok:
            return
        self.settings.setValue("display/sigma", float(val))
        sw = self.mdi.activeSubWindow()
        if not sw:
            return
        view = sw.widget()
        if hasattr(view, "set_autostretch_sigma"):
            view.set_autostretch_sigma(float(val))
        if not getattr(view, "autostretch_enabled", False):
            if hasattr(view, "set_autostretch"):
                view.set_autostretch(True)
            self._sync_autostretch_action(True)
