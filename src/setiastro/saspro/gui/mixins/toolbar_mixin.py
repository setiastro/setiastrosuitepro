#saspro/gui/mixins/toolbar_mixin.py
"""
Toolbar and action management mixin for AstroSuiteProMainWindow.
"""
from __future__ import annotations
import json
from typing import TYPE_CHECKING

from PyQt6.QtCore import Qt, QTimer, QCoreApplication, QT_TRANSLATE_NOOP
from PyQt6.QtGui import QAction, QActionGroup, QIcon, QKeySequence
from PyQt6.QtWidgets import QMenu, QMessageBox, QToolButton, QToolBar

from PyQt6.QtCore import QElapsedTimer

import sys
import os
import re

if TYPE_CHECKING:
    pass

# Import icon paths - these are needed at runtime
from setiastro.saspro.resources import (
    icon_path, green_path, neutral_path, whitebalance_path, texture_clarity_path,
    morpho_path, clahe_path, starnet_path, staradd_path, LExtract_path,
    LInsert_path, rgbcombo_path, rgbextract_path, graxperticon_path,
    cropicon_path, openfile_path, abeicon_path, srgc_path, undoicon_path,
    redoicon_path,
    blastericon_path, hdr_path, invert_path, fliphorizontal_path,
    flipvertical_path, rotateclockwise_path, rotatecounterclockwise_path,rotatearbitrary_path,
    rotate180_path, maskcreate_path, maskapply_path, maskremove_path, histogram_transform_path,
    pixelmath_path, histogram_path, mosaic_path, rescale_path, staralign_path,
    platesolve_path, psf_path, supernova_path, starregistration_path, csv_icon_path, collage_path,
    stacking_path, pedestal_icon_path, starspike_path, astrospike_path, dithericon_path,gaia_path,surfacemosaic_path,
    lunarsolver_path, planetmaps_path,
    signature_icon_path, livestacking_path, quickstack_path, convoicon_path, spcc_icon_path, atlas_path,flythrough_path, unwarp_path,
    exoicon_path, peeker_icon, dse_icon_path, isophote_path, statstretch_path,resizecanvas_path,nbextract_icon,
    starstretch_path, curves_path, disk_path, uhs_path, blink_path, imagecompare_path, ppp_path, narrowbandnormalization_path,
    nbtorgb_path, freqsep_path, multiscale_decomp_path, contsub_path, halo_path, cosmic_path, nbi_path, slap_path,satchroma_path, fx_path,
    satellite_path, imagecombine_path, hdrcomposition_path, wims_path, wimi_path, linearfit_path, snr_path,
    debayer_path, aberration_path, functionbundles_path, viewbundles_path, planetarystacker_path,syqon_path,rcastro_path,sssc_path,
    workflowassistant_path, runworkflow_path, icontable_path,
    selectivecolor_path, selectivelum_path, rgbalign_path, planetprojection_path, clonestampicon_path, finderchart_path,magnitude_path, cosmeticcorrection_path,
    bandingblaster_path,
)

# Import shortcuts module
from setiastro.saspro.shortcuts import (DraggableToolBar, EssentialsToolBar, ShortcutManager,
                                        ToolbarItemGrip, TOOLBAR_TOKEN_PROP, DIVIDER_SLOT,
                                        toolbar_slot)


class ToolbarMixin:
    """
    Mixin for toolbar and action management.
    
    Provides methods for creating and managing toolbars and actions.
    """
    
    # Placeholder methods for tool openers (implemented in main window)
    
    
    def _sync_link_action_state(self):
        """Synchronize the link views action state."""
        if not hasattr(self, "_link_views_enabled"):
            return
        
        if hasattr(self, "action_link_views"):
            self.action_link_views.setChecked(self._link_views_enabled)
    
    def _find_action_by_cid(self, command_id: str) -> QAction | None:
        """
        Find an action by its command ID.
        
        Args:
            command_id: The command identifier string
            
        Returns:
            The QAction if found, None otherwise
        """
        for action in self.findChildren(QAction):
            if getattr(action, "command_id", None) == command_id:
                return action
        return None

    def _init_toolbar(self):
        # View toolbar (Undo / Redo / Display-Stretch)
        tb = DraggableToolBar(self.tr("View"), self)
        tb.setObjectName("View")
        tb.setSettingsKey("Toolbar/View")
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb)

        tb.addAction(self.act_open)
        tb.addAction(self.act_save)
        btn_save = tb.widgetForAction(self.act_save)
        if isinstance(btn_save, QToolButton):
            save_menu = QMenu(btn_save)
            save_menu.addAction(self.act_save_fits)
            save_menu.addAction(self.act_save_xisf)
            #save_menu.addAction(self.act_save_syq)
            save_menu.addAction(self.act_save_tiff)
            save_menu.addAction(self.act_save_png)
            save_menu.addAction(self.act_save_jpeg)
            save_menu.addAction(self.act_save_webp)
            save_menu.addAction(self.act_save_jxl)
            save_menu.addAction(self.act_save_psb)
            btn_save.setMenu(save_menu)
            btn_save.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)        
        # Unified Save: main click = instant Checkpoint, dropdown = full dialog
        tb.addAction(self.act_checkpoint_now)
        btn_ckpt = tb.widgetForAction(self.act_checkpoint_now)
        if isinstance(btn_ckpt, QToolButton):
            ckpt_menu = QMenu(btn_ckpt)
            ckpt_menu.addAction(self.act_export_fits)
            btn_ckpt.setMenu(ckpt_menu)
            btn_ckpt.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        tb.addSeparator()
        tb.addAction(self.act_undo)
        tb.addAction(self.act_redo)
        tb.addSeparator()

        # Put Display-Stretch on the bar first so we can attach a menu to its button
        tb.addAction(self.act_autostretch)
        tb.addAction(self.act_zoom_out)
        tb.addAction(self.act_zoom_in)
        tb.addAction(self.act_zoom_1_1)
        tb.addAction(self.act_zoom_fit)

        # Style the autostretch button + add menu
        btn = tb.widgetForAction(self.act_autostretch)
        if isinstance(btn, QToolButton):
            menu = QMenu(btn)
            menu.addAction(self.act_autostretch_continuous)
            menu.addAction(self.act_stretch_linked)
            menu.addAction(self.act_hardstretch)

            # NEW: advanced controls + presets
            menu.addSeparator()
            menu.addAction(self.act_display_target)
            menu.addAction(self.act_display_sigma)
            menu.addAction(self.act_no_black_clip)

            presets = QMenu(self.tr("Presets"), menu)
            a_norm = presets.addAction(self.tr("Normal (target 0.30, σ 5)"))
            a_midy = presets.addAction(self.tr("Mid (target 0.40, σ 3)"))
            a_hard = presets.addAction(self.tr("Hard (target 0.50, σ 2)"))
            menu.addMenu(presets)
            menu.addSeparator()
            menu.addAction(self.act_bake_display_stretch)

            # push numbers to the active view and (optionally) turn on autostretch
            def _apply_preset(t, s, also_enable=True):
                self.settings.setValue("display/target", float(t))
                self.settings.setValue("display/sigma", float(s))
                sw = self.mdi.activeSubWindow()
                if not sw:
                    return
                view = sw.widget()
                if hasattr(view, "set_autostretch_target"):
                    view.set_autostretch_target(float(t))
                if hasattr(view, "set_autostretch_sigma"):
                    view.set_autostretch_sigma(float(s))
                if also_enable and not getattr(view, "autostretch_enabled", False):
                    if hasattr(view, "set_autostretch"):
                        view.set_autostretch(True)
                    self._sync_autostretch_action(True)

            a_norm.triggered.connect(lambda: _apply_preset(0.30, 5.0))
            a_midy.triggered.connect(lambda: _apply_preset(0.40, 3.0))
            a_hard.triggered.connect(lambda: _apply_preset(0.50, 2.0))

            btn.setMenu(menu)
            btn.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)

            btn.setStyleSheet("""
                QToolButton { color: #dcdcdc; }
                QToolButton:checked { color: #DAA520; font-weight: 600; }
            """)

        btn_fit = tb.widgetForAction(self.act_zoom_fit)
        if isinstance(btn_fit, QToolButton):
            fit_menu = QMenu(btn_fit)

            # Use the existing action created in _create_actions()
            fit_menu.addAction(self.act_auto_fit_resize)

            # (Optional) make sure it reflects current flag at startup
            self.act_auto_fit_resize.blockSignals(True)
            try:
                self.act_auto_fit_resize.setChecked(bool(self._auto_fit_on_resize))
            finally:
                self.act_auto_fit_resize.blockSignals(False)

            btn_fit.setMenu(fit_menu)
            btn_fit.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)

            btn_fit.setStyleSheet("""
                QToolButton { color: #dcdcdc; }
                QToolButton:checked { color: #DAA520; font-weight: 600; }
            """)


        # Make sure the visual state matches the flag at startup
        self._restore_toolbar_order(tb, "Toolbar/View")
        self._restore_toolbar_memberships()   # (or keep your existing placement, but the bind must be AFTER it)
        self._bind_view_toolbar_menus(tb)
        self._sync_fit_auto_visual()
        # Apply hidden state immediately after order restore (prevents flash)
        try:
            tb.apply_hidden_state()
        except Exception:
            pass

        # Functions toolbar
        tb_fn = DraggableToolBar(self.tr("Functions"), self)
        tb_fn.setObjectName("Functions")
        tb_fn.setSettingsKey("Toolbar/Functions")
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb_fn)

        tb_fn.addAction(self.act_crop)
        tb_fn.addAction(self.act_histogram)
        tb_fn.addAction(self.act_pedestal)
        tb_fn.addAction(self.act_linear_fit)
        tb_fn.addAction(self.act_stat_stretch)
        tb_fn.addAction(self.act_star_stretch)
        tb_fn.addAction(self.act_hist_transform)
        tb_fn.addAction(self.act_curves)
        tb_fn.addAction(self.act_ghs)
        tb_fn.addAction(self.act_satchroma)
        tb_fn.addAction(self.act_abe)
        tb_fn.addAction(self.act_srgc)
        tb_fn.addAction(self.act_graxpert)
        tb_fn.addAction(self.act_cosmetic_correction)
        tb_fn.addAction(self.act_remove_stars)
        tb_fn.addAction(self.act_add_stars)
        tb_fn.addAction(self.act_background_neutral)
        tb_fn.addAction(self.act_white_balance)
        tb_fn.addAction(self.act_nbextract)
        tb_fn.addAction(self.act_sfcc)
        tb_fn.addAction(self.act_sssc)
        tb_fn.addAction(self.act_remove_green)
        tb_fn.addAction(self.act_convo)
        tb_fn.addAction(self.act_extract_luma)
        tb_fn.addAction(self.act_recombine_luma)
        tb_fn.addAction(self.act_rgb_extract)
        tb_fn.addAction(self.act_rgb_combine)
        tb_fn.addAction(self.act_blemish)
        tb_fn.addAction(self.act_banding_blaster)
        tb_fn.addAction(self.act_clone_stamp) 
        tb_fn.addAction(self.act_wavescale_hdr)
        tb_fn.addAction(self.act_wavescale_de)
        tb_fn.addAction(self.act_clahe)
        tb_fn.addAction(self.act_texture_clarity)
        tb_fn.addAction(self.act_fx)
        tb_fn.addAction(self.act_morphology)
        tb_fn.addAction(self.act_pixelmath)
        tb_fn.addAction(self.act_signature)
        tb_fn.addAction(self.act_halobgon)
        tb_fn.addAction(self.act_star_spikes)      # on Star Stuff until 1.24.8
        tb_fn.addAction(self.act_astrospike)

        self._restore_toolbar_order(tb_fn, "Toolbar/Functions")
        try:
            tb_fn.apply_hidden_state()
        except Exception:
            pass

        tbCosmic = DraggableToolBar(self.tr("Smart Tools"), self)
        tbCosmic.setObjectName("Smart Tools")
        tbCosmic.setSettingsKey("Toolbar/Cosmic")
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tbCosmic)

        tbCosmic.addAction(self.actAberrationAI)
        tbCosmic.addAction(self.actCosmicUI)
        tbCosmic.addAction(self.actCosmicSat)
        tbCosmic.addAction(self.actSyQonTools)
        tbCosmic.addAction(self.act_rcastro)

        self._restore_toolbar_order(tbCosmic, "Toolbar/Cosmic")
        try:
            tbCosmic.apply_hidden_state()
        except Exception:
            pass

        tb_tl = DraggableToolBar(self.tr("Tools"), self)
        tb_tl.setObjectName("Tools")
        tb_tl.setSettingsKey("Toolbar/Tools")
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb_tl)

        tb_tl.addAction(self.act_ppp)    # Perfect Palette Picker
        tb_tl.addAction(self.act_nbtorgb)
        
        tb_tl.addAction(self.act_narrowband_normalization)
        
        tb_tl.addAction(self.act_selective_color)
        tb_tl.addAction(self.act_selective_lum) 
        tb_tl.addAction(self.act_freqsep)
        tb_tl.addAction(self.act_multiscale_decomp)
        tb_tl.addAction(self.act_contsub)
        tb_tl.addAction(self.act_narrowband_integration)
        tb_tl.addAction(self.act_image_combine)
        tb_tl.addAction(self.act_hdr_composition)
        tb_tl.addAction(self.act_slap_toolkit)
        tb_tl.addAction(self.act_planet_projection)   # on Star Stuff until 1.24.8
        tb_tl.addAction(self.act_flythrough)

        self._restore_toolbar_order(tb_tl, "Toolbar/Tools")
        try:
            tb_tl.apply_hidden_state()
        except Exception:
            pass

        tb_geom = DraggableToolBar(self.tr("Geometry"), self)
        tb_geom.setObjectName("Geometry")
        tb_geom.setSettingsKey("Toolbar/Geometry")
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb_geom)

        tb_geom.addAction(self.act_geom_invert)
        tb_geom.addAction(self.act_geom_flip_h)
        tb_geom.addAction(self.act_geom_flip_v)
        tb_geom.addAction(self.act_geom_rot_cw)
        tb_geom.addAction(self.act_geom_rot_ccw)
        tb_geom.addAction(self.act_geom_rot_180)
        tb_geom.addAction(self.act_geom_rot_any)
        tb_geom.addAction(self.act_geom_rescale)
        tb_geom.addAction(self.act_geom_resize_canvas)
        tb_geom.addAction(self.act_debayer)

        self._restore_toolbar_order(tb_geom, "Toolbar/Geometry")
        try:
            tb_geom.apply_hidden_state()
        except Exception:
            pass

        # Stacking, split out of Star Stuff in 1.24.8.
        tb_stack = DraggableToolBar(self.tr("Stacking"), self)
        tb_stack.setObjectName("Stacking")
        tb_stack.setSettingsKey("Toolbar/Stacking")
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb_stack)

        tb_stack.addAction(self.act_stacking_suite)
        tb_stack.addAction(self.act_quick_stack)
        tb_stack.addAction(self.act_live_stacking)
        tb_stack.addAction(self.act_planetary_stacker)
        tb_stack.addAction(self.act_star_align)
        tb_stack.addAction(self.act_star_register)
        tb_stack.addAction(self.act_rgb_align)
        tb_stack.addAction(self.act_mosaic_master)
        tb_stack.addAction(self.act_surface_mosaic)

        self._restore_toolbar_order(tb_stack, "Toolbar/Stacking")
        try:
            tb_stack.apply_hidden_state()
        except Exception:
            pass

        # Analysis: what stayed of Star Stuff. The object name and settings key
        # are still Star Stuff's, so the toolbar keeps its saved position,
        # visibility, icon order and hidden icons.
        tb_star = DraggableToolBar(self.tr("Analysis"), self)
        tb_star.setObjectName("Star Stuff")
        tb_star.setSettingsKey("Toolbar/StarStuff")
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb_star)

        tb_star.addAction(self.act_blink)          # on Tools until 2.0, as are
        tb_star.addAction(self.act_image_compare)
        tb_star.addAction(self.act_image_peeker)   # Magnitude and SNR below
        tb_star.addAction(self.act_psf_viewer)
        tb_star.addAction(self.act_dither_analysis)
        tb_star.addAction(self.act_plate_solve)
        tb_star.addAction(self.act_unwarp)
        tb_star.addAction(self.act_lunar_solver)
        tb_star.addAction(self.act_planet_maps)
        tb_star.addAction(self.act_supernova_hunter)
        tb_star.addAction(self.act_exo_detector)
        tb_star.addAction(self.act_isophote)
        tb_star.addAction(self.act_magnitude)
        tb_star.addAction(self.act_snr)
        tb_star.addAction(self.act_gaia_database)

        self._restore_toolbar_order(tb_star, "Toolbar/StarStuff")
        try:
            tb_star.apply_hidden_state()
        except Exception:
            pass

        tb_msk = DraggableToolBar(self.tr("Masks"), self)
        tb_msk.setObjectName("Masks")
        tb_msk.setSettingsKey("Toolbar/Masks")
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb_msk)

        tb_msk.addAction(self.act_create_mask)
        tb_msk.addAction(self.act_apply_mask)
        tb_msk.addAction(self.act_remove_mask)

        self._restore_toolbar_order(tb_msk, "Toolbar/Masks")
        try:
            tb_msk.apply_hidden_state()
        except Exception:
            pass

        tb_wim = DraggableToolBar(self.tr("What's In My..."), self)
        tb_wim.setObjectName("What's In My...")
        tb_wim.setSettingsKey("Toolbar/WhatsInMy")
        tb_wim.addAction(self.act_finder_chart)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb_wim)

        tb_wim.addAction(self.act_whats_in_my_sky)
        tb_wim.addAction(self.act_wimi)
        tb_wim.addAction(self.act_atlas)

        self._restore_toolbar_order(tb_wim, "Toolbar/WhatsInMy")
        try:
            tb_wim.apply_hidden_state()
        except Exception:
            pass

        tb_bundle = DraggableToolBar(self.tr("Bundles"), self)
        tb_bundle.setObjectName("Bundles")
        tb_bundle.setSettingsKey("Toolbar/Bundles")
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb_bundle)

        tb_bundle.addAction(self.act_view_bundles)
        tb_bundle.addAction(self.act_function_bundles)
        tb_bundle.addAction(self.act_icon_table)
        # The workflow tools, so All Tools has every tool Essentials can reach
        # (Workflow Assistant was only in the menu and the Start Panel). A
        # saved Bundles order without them puts them at the end.
        tb_bundle.addAction(self.act_workflows)
        tb_bundle.addAction(self.act_mini_workflows)
        # Start Panel too, which Essentials has at its end.
        tb_bundle.addAction(self._ensure_start_panel_tool())

        self._restore_toolbar_order(tb_bundle, "Toolbar/Bundles")
        try:
            tb_bundle.apply_hidden_state()
        except Exception:
            pass


        tb_hidden = DraggableToolBar(self.tr("Hidden"), self)
        tb_hidden.setObjectName("Hidden")
        tb_hidden.setSettingsKey("Toolbar/Hidden")
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb_hidden)
        #tb_hidden.addAction(self.act_narrowband_normalization)
        tb_hidden.setVisible(False)  # <- always hidden

        self._build_essentials_toolbars()
        self._build_toolbar_mode_bar()

        self._arrange_toolbar_rows()

        # Before memberships: drop drags that would pin a moved tool to the
        # toolbar it left.
        self._migrate_star_stuff_split()
        self._migrate_analysis_move()

        # This can move actions between toolbars, so do it after each toolbar has its base order restored.
        self._restore_toolbar_memberships()

        # Migrate legacy per-toolbar Hidden lists into the new Hidden toolbar
        self._migrate_old_hidden_sets_to_hidden_toolbar()

        # (Optional) Re-apply per-toolbar order after migration (since we removed actions)
        for _tb in self.findChildren(DraggableToolBar):
            key = getattr(_tb, "_settings_key", None)
            if key:
                self._restore_toolbar_order(_tb, str(key))

        # Re-apply hidden state AFTER memberships (actions may have moved toolbars).
        # This also guarantees correctness even if any toolbar was rebuilt/adjusted internally.
        for _tb in self.findChildren(DraggableToolBar):
            try:
                _tb.apply_hidden_state()
            except Exception:
                pass

        # Rebind ALL dropdowns after reorder/membership moves
        self._rebind_view_dropdowns()
        self._rebind_extract_luma_dropdown()
        self._apply_toolbar_icon_size()
        self._apply_toolbar_mode()

    # Default toolbar rows, by object name ("Star Stuff" is Analysis). One row
    # showed 41 of the 108 buttons at 1920 px wide, with eight toolbars down to
    # a single icon. When a row doesn't fit, its last toolbars shrink first.
    # The Essentials bars share the rows: only one set shows at a time.
    _TOOLBAR_ROWS = (
        ("ToolbarMode", "View", "EssentialsLinear",
         "Stacking", "Tools", "Star Stuff", "What's In My..."),
        ("EssentialsFinish",
         "Functions", "Smart Tools", "Masks", "Bundles", "Geometry", "Hidden"),
    )

    # ── Essentials / All Tools ───────────────────────────────────────────────
    # Essentials: the tools of the beginner workflows (workflows.py, the canned
    # OSC / Mono RGB / Mono Narrowband flows), in the order they use them, plus
    # the AI tools people come to SASpro for (Cosmic Clarity, SyQon, RC-Astro).
    # Row 1 is the linear work, row 2 the stretch and finish. Each tool keeps
    # its own icon and action; the label is a short name for under the icon
    # (the tooltip still gives the full one).
    _ESSENTIALS = (
        ("EssentialsLinear", "Toolbar/EssentialsLinear",
         QT_TRANSLATE_NOOP("Essentials", "Essentials: Linear"), (
             ("act_crop", QT_TRANSLATE_NOOP("Essentials", "Crop")),
             ("act_rgb_combine", QT_TRANSLATE_NOOP("Essentials", "LRGB Combine")),
             ("act_abe", QT_TRANSLATE_NOOP("Essentials", "ADBE")),
             ("act_background_neutral", QT_TRANSLATE_NOOP("Essentials", "BG Neutral")),
             ("act_white_balance", QT_TRANSLATE_NOOP("Essentials", "White Balance")),
             ("actCosmicUI", QT_TRANSLATE_NOOP("Essentials", "Cosmic Clarity")),
             ("actSyQonTools", QT_TRANSLATE_NOOP("Essentials", "SyQon")),
             ("act_rcastro", QT_TRANSLATE_NOOP("Essentials", "RC-Astro")),
             ("act_remove_stars", QT_TRANSLATE_NOOP("Essentials", "Remove Stars")),
         )),
        ("EssentialsFinish", "Toolbar/EssentialsFinish",
         QT_TRANSLATE_NOOP("Essentials", "Essentials: Non-Linear"), (
             ("act_stat_stretch", QT_TRANSLATE_NOOP("Essentials", "Stretch")),
             ("act_ppp", QT_TRANSLATE_NOOP("Essentials", "Palette Picker")),
             ("act_curves", QT_TRANSLATE_NOOP("Essentials", "Curves")),
             ("act_selective_color", QT_TRANSLATE_NOOP("Essentials", "Selective Color")),
             ("act_texture_clarity", QT_TRANSLATE_NOOP("Essentials", "Texture")),
             ("act_star_stretch", QT_TRANSLATE_NOOP("Essentials", "Star Stretch")),
             ("act_nbtorgb", QT_TRANSLATE_NOOP("Essentials", "NB→RGB Stars")),
             ("act_add_stars", QT_TRANSLATE_NOOP("Essentials", "Add Stars")),
         )),
    )
    _TOOLBAR_MODE_KEY = "Toolbar/Mode"              # "essentials" | "full"
    _FULL_VISIBLE_KEY = "Toolbar/FullVisible"       # full toolbars shown on leaving All Tools
    _ESSENTIALS_LABELS_KEY = "Toolbar/EssentialsLabels"

    def _full_toolbars(self):
        """Every DraggableToolBar but the Essentials ones: the set that
        memberships, Hidden and drags between toolbars work on."""
        return [tb for tb in self.findChildren(DraggableToolBar) if not tb.is_essentials]

    def _all_tools_bars(self):
        """The toolbars All Tools adds: the full ones but View (shown in both
        modes) and Hidden (never shown)."""
        return [tb for tb in self._full_toolbars() if tb.objectName() not in ("View", "Hidden")]

    def _ensure_toolbar_mode_actions(self):
        """The Essentials / All Tools pair (toolbar switch, View > Toolbar and
        toolbar right-click) and Show Labels. Made once; menus rebuild around them."""
        if getattr(self, "_toolbar_mode_actions", None):
            return self._toolbar_mode_actions
        grp = QActionGroup(self)
        grp.setExclusive(True)
        ess = QAction(self.tr("Essentials"), self)
        ess.setToolTip(self.tr(
            "Essentials: the tools of the beginner workflows, with their names.\n"
            "Every tool is still in the menus and in Search Commands (Ctrl+/)."))
        full = QAction(self.tr("All Tools"), self)
        full.setToolTip(self.tr("All Tools: every toolbar and tool"))
        for a, mode in ((ess, "essentials"), (full, "full")):
            a.setCheckable(True)
            a.setStatusTip(a.toolTip().split("\n")[0])
            grp.addAction(a)
            a.triggered.connect(lambda _=False, m=mode: self._set_toolbar_mode(m))
        self._toolbar_mode_group = grp
        self._toolbar_mode_actions = (ess, full)

        lab = QAction(self.tr("Show Names Under Essentials Icons"), self)
        lab.setCheckable(True)
        lab.setChecked(self.settings.value(self._ESSENTIALS_LABELS_KEY, True, type=bool))
        lab.toggled.connect(self._set_essentials_labels)
        self._act_essentials_labels = lab
        return self._toolbar_mode_actions

    def _build_essentials_toolbars(self):
        placed = set()
        bars = []
        for name, key, title, items in self._ESSENTIALS:
            tb = EssentialsToolBar(QCoreApplication.translate("Essentials", title), self)
            tb.setObjectName(name)
            tb.setSettingsKey(key)
            self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb)
            for act in self._essentials_content(key, items, placed):
                tb.addAction(act)
            self._restore_toolbar_order(tb, key)
            bars.append((name, key, tb))
        # The search box and Start Panel end Non-Linear, unless one was dragged
        # to the other bar: then that bar's saved order names its token (the
        # second order pass, after memberships, puts it in place).
        finish = next((tb for name, _k, tb in bars if name == "EssentialsFinish"), None)

        def _home(token):
            for _name, key, tb in bars:
                order = self.settings.value(key, None)
                if isinstance(order, str):
                    order = [order]
                try:
                    if token in [str(x) for x in (order or [])]:
                        return tb
                except TypeError:
                    pass
            return finish

        tb = _home("@search")
        if tb is not None:
            self._add_essentials_search(tb)
        tb = _home("@start_panel")
        if tb is not None:
            tb.addAction(self._ensure_start_panel_button())
        self._apply_essentials_labels()

    # ── Essentials, made your own ────────────────────────────────────────────
    # Each Essentials bar starts as its _ESSENTIALS list. A tool dropped on it
    # (a tool window's grip, a desktop shortcut, a History step) or added from
    # a full toolbar's right-click menu is kept under <key>/Added, and a
    # default taken off under <key>/Removed, both JSON lists of command ids.
    # They are changes to the defaults, so a tool a later version adds to
    # Essentials still shows up. Under the bar's own key, so Reset to Factory
    # Layout (which removes that key) clears them too.

    def _essentials_bars(self):
        """(toolbar, settings key, default items) for each Essentials bar."""
        out = []
        for _name, key, _title, items in self._ESSENTIALS:
            tb = self._toolbar_by_settings_key(key)
            if tb is not None:
                out.append((tb, key, items))
        return out

    def _essentials_list(self, key: str) -> list:
        try:
            raw = self.settings.value(key, "", type=str) or ""
            val = json.loads(raw) if raw else []
        except Exception:
            val = []
        return [str(x) for x in val if x] if isinstance(val, list) else []

    def _essentials_candidate(self, cid):
        """The tool for a command id, when it can go on Essentials: anything
        with a desktop-shortcut id but the View toolbar's buttons, which show
        in both modes."""
        act = self._toolbar_candidate(cid)
        if act is None or act is getattr(self, "act_start_panel_tool", None):
            return None                          # Essentials has its own Start Panel
        view = self._toolbar_by_settings_key("Toolbar/View")
        if view is not None and act in view.actions():
            return None
        return act

    def _toolbar_candidate(self, cid):
        """The tool for a command id dropped on a full toolbar (a desktop
        shortcut, a pinned script, a tool window's grip): any registered one."""
        reg = getattr(getattr(self, "shortcuts", None), "registry", None) or {}
        return reg.get(str(cid)) if cid else None

    def _add_to_toolbar(self, act, tb, before=None):
        """A tool dropped on full toolbar tb, before `before` (else at the end):
        moved there from the full toolbar it was on (Hidden included), or added
        (a script). Kept like a drag between toolbars: Toolbar/Assignments."""
        hidden = self._hidden_toolbar()
        came_from = [t for t in self._full_toolbars() if act in t.actions()]
        for t in came_from:
            t.removeAction(act)
        if before is None or before not in tb.actions():
            tb.addAction(act)
        else:
            tb.insertAction(before, act)
        act.setVisible(True)
        cid = self._action_cid(act)
        if hidden is not None and hidden in came_from and cid:
            try:
                raw = self.settings.value("Toolbar/HiddenPrev", "", type=str) or ""
                prev = json.loads(raw) if raw else {}
            except Exception:
                prev = {}
            if isinstance(prev, dict) and prev.pop(cid, None) is not None:
                self.settings.setValue("Toolbar/HiddenPrev", json.dumps(prev))
        tb._update_assignment_for_action(act)
        tb._persist_order()
        for t in came_from:
            t._persist_order()
        self._after_toolbar_edit()

    def _after_toolbar_edit(self):
        """Moving a tool rebuilds its button, and with it the dropdown menu
        that Save, Checkpoint, Display-Stretch, Fit and Extract Luminance
        carry: put back any that went (startup does it after restoring)."""
        acts = [getattr(self, n, None) for n in (
            "act_save", "act_checkpoint_now", "act_autostretch", "act_zoom_fit")]
        lost = False
        for a in acts:
            tb = self._toolbar_containing_action(a) if a is not None else None
            btn = tb.widgetForAction(a) if tb is not None else None
            if isinstance(btn, QToolButton) and btn.menu() is None:
                lost = True
        try:
            if lost:
                self._rebind_view_dropdowns()
            luma = getattr(self, "act_extract_luma", None)
            tb = self._toolbar_containing_action(luma) if luma is not None else None
            btn = tb.widgetForAction(luma) if tb is not None else None
            if isinstance(btn, QToolButton) and btn.menu() is None:
                self._rebind_extract_luma_dropdown()
        except Exception as e:
            print(f"[toolbar] rebinding dropdown menus: {e!r}")

    @staticmethod
    def _essentials_label(act):
        """A tool added to Essentials shows its menu name under the icon.
        Qt drops a trailing "..." from it by itself; not a trailing "…"."""
        t = act.iconText()
        if t.endswith("…"):
            act.setIconText(t[:-1].rstrip())

    def _essentials_content(self, key, items, placed, *, defaults_only=False):
        """The tools one bar holds, in default order: its defaults less the
        ones taken off, then the ones added. placed: command ids already on
        a bar, so no tool is on both."""
        removed = set() if defaults_only else set(self._essentials_list(f"{key}/Removed"))
        added = [] if defaults_only else self._essentials_list(f"{key}/Added")
        out = []
        for attr, label in items:
            act = getattr(self, attr, None)
            if act is None:
                continue
            # Shown only by a toolbar that shows text, and the full ones
            # are icon-only; menus and the tooltip use text().
            act.setIconText(QCoreApplication.translate("Essentials", label))
            cid = self._action_cid(act)
            if cid in removed or cid in placed:
                continue
            placed.add(cid)
            out.append(act)
        for cid in added:
            act = self._essentials_candidate(cid)
            if act is None or cid in placed:
                continue
            placed.add(cid)
            self._essentials_label(act)
            out.append(act)
        return out

    def _save_essentials(self):
        for tb, key, items in self._essentials_bars():
            defaults = [self._action_cid(getattr(self, attr)) for attr, _ in items
                        if getattr(self, attr, None) is not None]
            ids = [c for c in (self._action_cid(a) for a in tb.actions()) if c]
            self.settings.setValue(f"{key}/Added", json.dumps([c for c in ids if c not in defaults]))
            self.settings.setValue(f"{key}/Removed", json.dumps([c for c in defaults if c not in ids]))
            tb._persist_order()

    @staticmethod
    def _essentials_tail(tb):
        """Where a tool added to an Essentials bar goes: ahead of the items
        that end the bar and are no tools (no command id) -- the search box,
        Start Panel, a divider before them. Both can be moved now (their
        tokens keep the place), so it is the run at the end, not the first
        such item. None when the bar ends with a tool."""
        acts = tb.actions()
        i = len(acts)
        while i > 0 and not (acts[i - 1].property("command_id") or acts[i - 1].objectName()):
            i -= 1
        return acts[i] if i < len(acts) else None

    def _add_to_essentials(self, act, tb, before=None):
        """Put a tool on Essentials bar tb, before `before` (else at the end,
        ahead of the search box). Taken off the other bar if it is there."""
        if before is act:
            return
        for other, _key, _items in self._essentials_bars():
            if other is not tb and act in other.actions():
                other.removeAction(act)
        if act in tb.actions():
            tb.removeAction(act)
        if before is None or before not in tb.actions():
            before = self._essentials_tail(tb)
        if before is None:
            tb.addAction(act)
        else:
            tb.insertAction(before, act)
        self._essentials_label(act)
        self._save_essentials()

    def _remove_from_essentials(self, act):
        for tb, _key, _items in self._essentials_bars():
            if act in tb.actions():
                tb.removeAction(act)
        self._save_essentials()

    def _essentials_removed_defaults(self):
        """(tool, its bar) for each default tool that is on no Essentials bar."""
        bars = self._essentials_bars()
        on = {a for tb, _k, _i in bars for a in tb.actions()}
        out = []
        for tb, _key, items in bars:
            for attr, _label in items:
                act = getattr(self, attr, None)
                if act is not None and act not in on:
                    out.append((act, tb))
        return out

    def _put_back_on_essentials(self, act, tb):
        """A default taken off goes back where it was: before the next of
        that bar's defaults still on it."""
        items = next((i for t, _k, i in self._essentials_bars() if t is tb), ())
        acts = [getattr(self, attr, None) for attr, _ in items]
        i = acts.index(act) + 1 if act in acts else len(acts)
        before = next((a for a in acts[i:] if a is not None and a in tb.actions()), None)
        self._add_to_essentials(act, tb, before)

    def _reset_essentials(self):
        """Reset Essentials... (Essentials right-click): the default tools in
        the default order. Nothing else about the toolbars changes."""
        from setiastro.saspro.widgets.action_prompt import Action, ask_action
        choice = ask_action(
            self, self.tr("Reset Essentials"),
            self.tr("Put the default tools back on Essentials?\n\n"
                    "Tools you added are taken off, the ones you removed come back, "
                    "and the order is the default one."),
            [Action("reset", self.tr("Reset Essentials"), "risky",
                    self.tr("Your changes to Essentials are not kept."))],
            icon="question")
        if choice != "reset":
            return
        placed = set()
        token_rank = {"@search": 0, "@start_panel": 1}
        bars = self._essentials_bars()
        finish = self._toolbar_by_settings_key("Toolbar/EssentialsFinish")
        tokens = []
        for tb, key, items in bars:
            self.settings.remove(key)            # the order, Added and Removed
            for a in [a for a in tb.actions() if self._action_cid(a) or a.isSeparator()]:
                tb.removeAction(a)
                if a.isSeparator():              # a divider of the user's
                    a.deleteLater()
            for a in tb.actions():
                if a.property(TOOLBAR_TOKEN_PROP):
                    tokens.append((tb, a))
        # The search box and Start Panel back at the end of Non-Linear (either
        # may have been dragged to the other bar), in that order.
        for tb, a in sorted(tokens, key=lambda t: token_rank.get(
                str(t[1].property(TOOLBAR_TOKEN_PROP) or ""), 2)):
            tb.removeAction(a)
            (finish or tb).addAction(a)
        for tb, key, items in bars:
            tail = self._essentials_tail(tb)
            for act in self._essentials_content(key, items, placed, defaults_only=True):
                if tail is None:
                    tb.addAction(act)
                else:
                    tb.insertAction(tail, act)

    def _ensure_start_panel_button(self):
        """Start Panel on Essentials, after the search box: the start panel,
        over open images too (as View > Start Panel does). Not that menu's
        action: it is a tick that stays on while the panel stands aside for
        images, and on a toolbar it would look pressed with no panel up.
        No command id (no desktop shortcut; the "@start_panel" token keeps its
        place in a saved order), and out of Command Search, where View > Start
        Panel already is."""
        a = getattr(self, "act_start_panel_button", None)
        if a is not None:
            return a
        a = QAction(QIcon(icon_path), self.tr("Start Panel"), self)
        a.setToolTip(self.tr("Start Panel: open images, process step by step, stacking and more"))
        a.setStatusTip(a.toolTip())
        a.setProperty("cmdp_exclude", True)
        a.setProperty(TOOLBAR_TOKEN_PROP, "@start_panel")   # its place in a saved order
        a.triggered.connect(lambda _=False: self._start_panel_menu(True))
        self.act_start_panel_button = a
        return a

    def _ensure_start_panel_tool(self):
        """Start Panel on All Tools (Bundles, with the workflow tools). A tool
        like the rest there: a command id, so it can be moved, hidden and made
        a desktop shortcut. Not Essentials' button, which has no command id;
        Essentials doesn't take this one (_essentials_candidate). Out of
        Command Search, where View > Start Panel already is."""
        a = getattr(self, "act_start_panel_tool", None)
        if a is not None:
            return a
        a = QAction(QIcon(icon_path), self.tr("Start Panel"), self)
        a.setToolTip(self.tr("Start Panel: open images, process step by step, stacking and more"))
        a.setStatusTip(a.toolTip())
        a.setProperty("cmdp_exclude", True)
        a.triggered.connect(lambda _=False: self._start_panel_menu(True))
        self.shortcuts.register_action("start_panel", a)
        self.act_start_panel_tool = a
        return a

    def _add_essentials_search(self, tb):
        """Search Commands at the end of Essentials: Non-Linear, after Add
        Stars: every tool that isn't on Essentials is a search away. It
        searches the same commands as the Command Search panel. Its action
        has no command id; the "@search" token keeps where the user dragged it
        (last until then)."""
        from PyQt6.QtWidgets import QLineEdit, QWidget, QHBoxLayout, QSizePolicy
        # A grip at its left moves it along the bar (the box's own presses are
        # for typing); its token keeps the place in the saved order.
        box = QWidget(tb)
        # Its own size, fixed: a QLineEdit is Expanding, which made the box take
        # a full-width row's spare room and spread grip and box across it.
        box.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        lay = QHBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        grip = ToolbarItemGrip(box)
        grip.setToolTip(self.tr("Drag to move the search box"))
        lay.addWidget(grip)
        edit = QLineEdit(box)
        edit.setObjectName("EssentialsSearch")
        edit.setPlaceholderText(self.tr("Search commands...  (Ctrl+Shift+P)"))
        edit.setClearButtonEnabled(True)
        edit.setFixedWidth(260)
        lay.addWidget(edit)
        tb.addWidget(box).setProperty(TOOLBAR_TOKEN_PROP, "@search")
        self._essentials_search = edit
        # First start: the command list is made after the toolbars, and
        # _install_command_search wires this box then. A rebuild wires it here.
        if getattr(self, "_cmd_model", None) is not None:
            self._attach_command_search_edit(edit)

    def _build_toolbar_mode_bar(self):
        """The Essentials | All Tools switch, first on the top row. A plain
        QToolBar, made once: _rebuild_toolbars only replaces DraggableToolBars."""
        ess, full = self._ensure_toolbar_mode_actions()
        bar = getattr(self, "_toolbar_mode_bar", None)
        if bar is not None:
            try:
                bar.objectName()
                return bar
            except RuntimeError:                 # deleted with its window
                pass
        bar = QToolBar(self.tr("Toolbar Mode"), self)
        bar.setObjectName("ToolbarMode")
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        # No grip and tight padding: All Tools fills the top row at 1920 px
        # (the switch with a grip pushed What's In My... into the >> overflow).
        bar.setMovable(False)
        bar.addAction(ess)
        bar.addAction(full)
        for a, side in ((ess, "left"), (full, "right")):
            w = bar.widgetForAction(a)
            if w is not None:
                w.setObjectName(f"toolbarMode_{side}")
        bar.setStyleSheet(
            "QToolBar { spacing: 0px; padding: 0px 4px 0px 2px; }"
            "QToolButton { padding: 2px 6px; margin: 0px; border: 1px solid palette(mid); }"
            "QToolButton#toolbarMode_left { border-top-left-radius: 4px;"
            " border-bottom-left-radius: 4px; border-right: none; }"
            "QToolButton#toolbarMode_right { border-top-right-radius: 4px;"
            " border-bottom-right-radius: 4px; }"
            "QToolButton:checked { background: palette(highlight);"
            " color: palette(highlighted-text); }")
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, bar)
        self._toolbar_mode_bar = bar
        return bar

    def _set_essentials_labels(self, on: bool):
        self.settings.setValue(self._ESSENTIALS_LABELS_KEY, bool(on))
        self._apply_essentials_labels()

    def _apply_essentials_labels(self):
        on = self.settings.value(self._ESSENTIALS_LABELS_KEY, True, type=bool)
        style = (Qt.ToolButtonStyle.ToolButtonTextUnderIcon if on
                 else Qt.ToolButtonStyle.ToolButtonIconOnly)
        for tb in self.findChildren(EssentialsToolBar):
            tb.setToolButtonStyle(style)

    def _toolbar_mode(self) -> str:
        mode = str(self.settings.value(self._TOOLBAR_MODE_KEY, "", type=str) or "")
        if mode not in ("essentials", "full"):
            # Decided once and written, so an update never changes it. The
            # first start of 2.0 gets Essentials: a new install, and 1.x users
            # too, whose layout was just set aside. Putting the 1.x layout
            # back switches to All Tools (_use_saved_layout). A layout from
            # 2.0 before Essentials existed keeps every toolbar.
            mode = "essentials" if getattr(self, "_fresh_install", False) else "full"
            self.settings.setValue(self._TOOLBAR_MODE_KEY, mode)
        return mode

    def _set_toolbar_mode(self, mode: str):
        mode = "essentials" if mode == "essentials" else "full"
        if self._toolbar_mode() == "full" and mode == "essentials":
            # Remember which full toolbars were up, to bring the same ones back.
            # None up is never a choice (see _apply_toolbar_mode): then nothing
            # is remembered and coming back shows them all.
            shown = [tb.objectName() for tb in self._all_tools_bars() if not tb.isHidden()]
            if shown:
                self.settings.setValue(self._FULL_VISIBLE_KEY, json.dumps(shown))
            else:
                self.settings.remove(self._FULL_VISIBLE_KEY)
            # While the full set is still up: its rows say where they go.
            self._place_essentials_toolbars()
            switching_back = False
        else:
            switching_back = (mode == "full" and self._toolbar_mode() == "essentials")
        self.settings.setValue(self._TOOLBAR_MODE_KEY, mode)
        self._apply_toolbar_mode(restore_full=switching_back)

    def _apply_toolbar_mode(self, restore_full: bool = False):
        """Show the toolbar set for the mode. View and the switch show in both.

        Essentials always hides the full toolbars. All Tools hides the
        Essentials ones and leaves the full ones as the saved layout has them,
        except when switching back from Essentials (restore_full): then the
        ones that were up when Essentials was chosen come back.

        All Tools never comes up with none of its toolbars: then they all come
        back, as when nothing is remembered. The mode is saved when it is
        picked but the layout only when the window closes, so a session that
        ends without a close after picking All Tools (a crash, a force quit)
        starts the next one in All Tools with Essentials' layout, every full
        toolbar hidden. Switching to Essentials from there remembered none of
        them, and All Tools stayed empty for good (an Intel iMac on 2.1.1).
        """
        mode = self._toolbar_mode()
        ess = (mode == "essentials")
        acts = self._ensure_toolbar_mode_actions()
        acts[0 if ess else 1].setChecked(True)
        shown = None
        if restore_full:
            try:
                raw = self.settings.value(self._FULL_VISIBLE_KEY, "", type=str) or ""
                shown = set(json.loads(raw)) if raw else None
            except Exception:
                shown = None
        if not ess:
            try:
                bars = self._all_tools_bars()
                if restore_full:
                    if shown is not None and not any(tb.objectName() in shown for tb in bars):
                        shown = None
                elif bars and all(tb.isHidden() for tb in bars):
                    restore_full = True
            except RuntimeError:                 # deleted in a rebuild
                pass
        for tb in self.findChildren(DraggableToolBar):
            name = tb.objectName()
            try:
                if tb.is_essentials:
                    tb.setVisible(ess)
                elif name == "Hidden":
                    tb.setVisible(False)
                elif name == "View":
                    continue
                elif ess:
                    tb.setVisible(False)
                elif restore_full:
                    tb.setVisible(shown is None or name in shown)
            except RuntimeError:
                continue
        bar = getattr(self, "_toolbar_mode_bar", None)
        if bar is not None:
            try:
                bar.setVisible(True)
            except RuntimeError:
                pass

    # A layout saved before Essentials existed (2.0 before it, or the 1.x
    # layout put back) doesn't know these toolbars, and restoreState leaves
    # them at the end of the top row. Each is put in place once per layout.
    _SWITCH_PLACED_KEY = "Toolbar/SwitchPlaced"
    _ESSENTIALS_PLACED_KEY = "Toolbar/EssentialsPlaced"

    def _place_toolbar_switch(self, force: bool = False):
        """The Essentials | All Tools switch first on View's row. At startup
        (after both saved layouts are restored) and after the 1.x layout is
        put back (force)."""
        s = self.settings
        if not force:
            if s.value(self._SWITCH_PLACED_KEY, False, type=bool):
                return
            if getattr(self, "_fresh_install", False):
                # Code order already; so are the Essentials bars.
                s.setValue(self._SWITCH_PLACED_KEY, True)
                s.setValue(self._ESSENTIALS_PLACED_KEY, True)
                return
        bar = getattr(self, "_toolbar_mode_bar", None)
        view = self._toolbar_by_settings_key("Toolbar/View")
        try:
            if (bar is not None and view is not None and not view.isFloating()
                    and self.toolBarArea(view) == Qt.ToolBarArea.TopToolBarArea):
                self.insertToolBar(view, bar)
                bar.setVisible(True)
        except Exception:
            pass
        s.setValue(self._SWITCH_PLACED_KEY, True)

    def _place_essentials_toolbars(self):
        """
        Linear just after View on View's row, Non-Linear first on the next row
        (a new row when View's is the last), so Essentials reads in workflow
        order on any layout. Done when switching to Essentials, while the
        full toolbars are still up: their positions are what tell the rows
        apart, and a window not yet shown has none.
        """
        s = self.settings
        if s.value(self._ESSENTIALS_PLACED_KEY, False, type=bool):
            return
        top = Qt.ToolBarArea.TopToolBarArea
        lin = self._toolbar_by_settings_key("Toolbar/EssentialsLinear")
        fin = self._toolbar_by_settings_key("Toolbar/EssentialsFinish")
        view = self._toolbar_by_settings_key("Toolbar/View")
        if lin is None or fin is None:
            return
        try:
            up = [t for t in self.findChildren(QToolBar)
                  if t.parent() is self and t.isVisible() and not t.isFloating()
                  and self.toolBarArea(t) == top
                  and not getattr(t, "is_essentials", False)]
            if view is None or view not in up:
                # No View on the top rows: two rows of their own at the bottom.
                for tb in (lin, fin):
                    self.addToolBarBreak(top)
                    self.addToolBar(top, tb)
            else:
                vg = view.geometry()
                after = sorted((t for t in up if t.geometry().y() == vg.y()
                                and t.geometry().x() > vg.x()), key=lambda t: t.geometry().x())
                below = [t for t in up if t.geometry().y() > vg.y()]
                next_row = []
                if below:
                    y2 = min(t.geometry().y() for t in below)
                    next_row = sorted((t for t in below if t.geometry().y() == y2),
                                      key=lambda t: t.geometry().x())
                if after:
                    self.insertToolBar(after[0], lin)
                elif not below:
                    self.addToolBar(top, lin)          # View ends the last row
                else:
                    self.insertToolBar(next_row[0], lin)
                if next_row:
                    self.insertToolBar(next_row[0], fin)
                    if not after and below:            # Linear went there too
                        self.insertToolBarBreak(fin)
                else:
                    self.addToolBarBreak(top)
                    self.addToolBar(top, fin)
            for tb in (lin, fin):
                tb.setVisible(False)                   # _apply_toolbar_mode shows them
        except Exception as e:
            print(f"[toolbar] placing Essentials: {e!r}")
        s.setValue(self._ESSENTIALS_PLACED_KEY, True)

    def _arrange_toolbar_rows(self):
        """Lay the toolbars out in the default rows. A saved layout, restored
        after this, puts them wherever the user had them."""
        from setiastro.saspro.shortcuts import DraggableToolBar
        area = Qt.ToolBarArea.TopToolBarArea
        bars = {tb.objectName(): tb for tb in self.findChildren(DraggableToolBar)}
        mode_bar = getattr(self, "_toolbar_mode_bar", None)
        if mode_bar is not None:                 # a plain QToolBar (not the rails)
            bars[mode_bar.objectName()] = mode_bar
        for i, names in enumerate(self._TOOLBAR_ROWS):
            if i:
                self.addToolBarBreak(area)
            for name in names:
                tb = bars.pop(name, None)
                if tb is not None:
                    self.addToolBar(area, tb)
        for tb in bars.values():                 # one the table doesn't list
            self.addToolBar(area, tb)

    def _apply_toolbar_icon_size(self):
        from PyQt6.QtCore import QSize
        from setiastro.saspro.shortcuts import DraggableToolBar
        size = int(self.settings.value("toolbar/icon_size", 20, type=int))
        qs = QSize(size, size)
        for tb in self.findChildren(DraggableToolBar):
            tb.setIconSize(qs)

        # Keep the dock rails in lockstep with the toolbar icon size.
        applier = getattr(self, "_apply_rail_icon_size", None)
        if callable(applier):
            try:
                applier()
            except Exception:
                pass

    def _toolbar_containing_action(self, action: QAction):
        for tb in self._full_toolbars():
            if action in tb.actions():
                return tb
        return None

    def _rebind_extract_luma_dropdown(self):
        from PyQt6.QtWidgets import QMenu, QToolButton
        from setiastro.saspro.luminancerecombine import LUMA_PROFILES

        tb = self._toolbar_containing_action(self.act_extract_luma)
        if not tb:
            return

        btn = tb.widgetForAction(self.act_extract_luma)
        if not isinstance(btn, QToolButton):
            return

        menu = QMenu(btn)

        # Ensure cache exists (created in _create_actions(), but be defensive)
        if not hasattr(self, "_luma_sensor_actions"):
            self._luma_sensor_actions = {}  # key -> QAction

        cur_method = str(getattr(self, "luma_method", "rec709"))

        # ============================================================
        # PATCH SITE #1 (Standard menu)  <-- THIS IS WHERE "C" GOES
        # Find your old block:
        #
        #   # ---- Standard (use your QActionGroup, keep it simple) ----
        #   if getattr(self, "_luma_group", None) is not None:
        #       std_menu = QMenu(self.tr("Standard"), menu)
        #       std_menu.addActions(self._luma_group.actions())
        #       menu.addMenu(std_menu)
        #
        # Replace it with the block below.
        # ============================================================
        if getattr(self, "_luma_group", None) is not None:
            # Sync standard checked states from self.luma_method
            for a in self._luma_group.actions():
                data = str(a.data() or "")
                if data.startswith("sensor:"):
                    continue  # standards only in Standard menu
                a.blockSignals(True)
                try:
                    a.setChecked(data == cur_method)
                finally:
                    a.blockSignals(False)

            # Add ONLY standard actions to the Standard menu (exclude sensors)
            std_menu = QMenu(self.tr("Standard"), menu)
            for a in self._luma_group.actions():
                data = str(a.data() or "")
                if data.startswith("sensor:"):
                    continue
                std_menu.addAction(a)
            menu.addMenu(std_menu)

        # ---- Sensors (nested by category path) ----
        sensors_root = QMenu(self.tr("Sensors"), menu)

        # Build tree of submenus keyed by "Sensors/<path>"
        submenu_cache: dict[str, QMenu] = {}

        def get_or_make_path(root_menu: QMenu, path: str) -> QMenu:
            parts = [p for p in path.split("/") if p.strip()]
            cur = root_menu
            acc = ""
            for part in parts:
                acc = f"{acc}/{part}" if acc else part
                if acc not in submenu_cache:
                    sm = QMenu(self.tr(part), cur)
                    cur.addMenu(sm)
                    submenu_cache[acc] = sm
                cur = submenu_cache[acc]
            return cur

        any_sensor = False
        for key, prof in LUMA_PROFILES.items():
            if not str(key).startswith("sensor:"):
                continue

            cat = str(prof.get("category", "Sensors/Other"))
            group_path = cat.split("Sensors/", 1)[1] if "Sensors/" in cat else cat
            parent_menu = get_or_make_path(sensors_root, group_path)

            display_name = key.split("sensor:", 1)[1].strip()
            desc = str(prof.get("description", display_name))
            info = str(prof.get("info", "")).strip()

            # ============================================================
            # PATCH SITE #2 (Sensors become mutually exclusive with standards)
            # - Cache the QAction so we don't pile up connections/actions
            # - Add it to the SAME QActionGroup (exclusive) as standards
            # - Do NOT use _pick_sensor; rely on QActionGroup.triggered
            # ============================================================
            act = self._luma_sensor_actions.get(key)
            if act is None:
                # Owned by the window: a menu's own action would be deleted with
                # its toolbar button, leaving this cache with dead ones.
                act = QAction(self.tr(display_name), self)
                parent_menu.addAction(act)
                act.setCheckable(True)
                act.setData(key)  # IMPORTANT: enables group.triggered to set luma_method

                # Put sensors into the SAME exclusive group so selecting one
                # deselects everything else (standards and other sensors).
                if getattr(self, "_luma_group", None) is not None:
                    self._luma_group.addAction(act)

                self._luma_sensor_actions[key] = act
            else:
                # Reuse action, but re-add it to the correct submenu location
                parent_menu.addAction(act)
                act.setText(self.tr(display_name))

            # Update UI info each bind (safe if translations change)
            if info:
                act.setStatusTip(info)
                act.setToolTip(f"{desc}\n{info}")
            else:
                act.setToolTip(desc)

            # Checked state reflects current selection
            act.blockSignals(True)
            try:
                act.setChecked(cur_method == str(key))
            finally:
                act.blockSignals(False)

            any_sensor = True

        if any_sensor:
            menu.addMenu(sensors_root)

        btn.setMenu(menu)
        btn.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        btn.setStyleSheet("""
            QToolButton { color: #dcdcdc; }
            QToolButton:pressed, QToolButton:checked { color: #DAA520; font-weight: 600; }
        """)


    def _rebind_view_dropdowns(self):
        """
        Rebind dropdown menus for Display-Stretch + Fit buttons
        on whatever toolbar those actions currently live in.
        Call this AFTER all restore/reorder/membership moves.
        """
        # ---- Display-Stretch dropdown ----
        tb = self._toolbar_containing_action(self.act_autostretch)
        if tb:
            btn = tb.widgetForAction(self.act_autostretch)
            if isinstance(btn, QToolButton):
                menu = QMenu(btn)
                menu.addAction(self.act_autostretch_continuous)
                menu.addAction(self.act_stretch_linked)
                menu.addAction(self.act_hardstretch)

                menu.addSeparator()
                menu.addAction(self.act_display_target)
                menu.addAction(self.act_display_sigma)
                menu.addAction(self.act_no_black_clip)

                presets = QMenu(self.tr("Presets"), menu)
                a_norm = presets.addAction(self.tr("Normal (target 0.30, σ 5)"))
                a_midy = presets.addAction(self.tr("Mid (target 0.40, σ 3)"))
                a_hard = presets.addAction(self.tr("Hard (target 0.50, σ 2)"))
                menu.addMenu(presets)

                menu.addSeparator()
                menu.addAction(self.act_bake_display_stretch)

                def _apply_preset(t, s, also_enable=True):
                    self.settings.setValue("display/target", float(t))
                    self.settings.setValue("display/sigma", float(s))
                    sw = self.mdi.activeSubWindow()
                    if not sw:
                        return
                    view = sw.widget()
                    if hasattr(view, "set_autostretch_target"):
                        view.set_autostretch_target(float(t))
                    if hasattr(view, "set_autostretch_sigma"):
                        view.set_autostretch_sigma(float(s))
                    if also_enable and not getattr(view, "autostretch_enabled", False):
                        if hasattr(view, "set_autostretch"):
                            view.set_autostretch(True)
                        self._sync_autostretch_action(True)

                a_norm.triggered.connect(lambda: _apply_preset(0.30, 5.0))
                a_midy.triggered.connect(lambda: _apply_preset(0.40, 3.0))
                a_hard.triggered.connect(lambda: _apply_preset(0.50, 2.0))

                btn.setMenu(menu)
                btn.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)

                # Re-apply style: _restore_toolbar_order() calls tb.clear(), which
                # destroys the QToolButton and the stylesheet set in _init_toolbar.
                self._style_toggle_toolbutton(btn)

        # ---- Fit dropdown ----
        tb_fit = self._toolbar_containing_action(self.act_zoom_fit)
        if tb_fit:
            btn_fit = tb_fit.widgetForAction(self.act_zoom_fit)
            if isinstance(btn_fit, QToolButton):
                fit_menu = QMenu(btn_fit)
                fit_menu.addAction(self.act_auto_fit_resize)  # use the real action
                btn_fit.setMenu(fit_menu)
                btn_fit.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)

        tb_save = self._toolbar_containing_action(self.act_save)
        if tb_save:
            btn_save = tb_save.widgetForAction(self.act_save)
            if isinstance(btn_save, QToolButton):
                save_menu = QMenu(btn_save)
                save_menu.addAction(self.act_save_fits)
                save_menu.addAction(self.act_save_xisf)
                #save_menu.addAction(self.act_save_syq)
                save_menu.addAction(self.act_save_tiff)
                save_menu.addAction(self.act_save_png)
                save_menu.addAction(self.act_save_jpeg)
                save_menu.addAction(self.act_save_webp)
                save_menu.addAction(self.act_save_jxl)
                save_menu.addAction(self.act_save_psb)
                btn_save.setMenu(save_menu)
                btn_save.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)

        # ---- Checkpoint / Save dropdown ----
        # tb.clear() during restore destroys this button + its menu, so the
        # dropdown must be reattached here (not only in _init_toolbar).
        tb_ckpt = self._toolbar_containing_action(self.act_checkpoint_now)
        if tb_ckpt:
            btn_ckpt = tb_ckpt.widgetForAction(self.act_checkpoint_now)
            if isinstance(btn_ckpt, QToolButton):
                ckpt_menu = QMenu(btn_ckpt)
                ckpt_menu.addAction(self.act_export_fits)
                btn_ckpt.setMenu(ckpt_menu)
                btn_ckpt.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
                
    def _bind_view_toolbar_menus(self, tb: DraggableToolBar):
        # --- Display-Stretch menu ---
        btn = tb.widgetForAction(self.act_autostretch)
        if isinstance(btn, QToolButton):
            menu = QMenu(btn)
            menu.addAction(self.act_autostretch_continuous)
            menu.addAction(self.act_stretch_linked)
            menu.addAction(self.act_hardstretch)

            menu.addSeparator()
            menu.addAction(self.act_display_target)
            menu.addAction(self.act_display_sigma)
            menu.addAction(self.act_no_black_clip)

            presets = QMenu(self.tr("Presets"), menu)
            a_norm = presets.addAction(self.tr("Normal (target 0.30, σ 5)"))
            a_midy = presets.addAction(self.tr("Mid (target 0.40, σ 3)"))
            a_hard = presets.addAction(self.tr("Hard (target 0.50, σ 2)"))
            menu.addMenu(presets)
            menu.addSeparator()
            menu.addAction(self.act_bake_display_stretch)

            def _apply_preset(t, s, also_enable=True):
                self.settings.setValue("display/target", float(t))
                self.settings.setValue("display/sigma", float(s))
                sw = self.mdi.activeSubWindow()
                if not sw:
                    return
                view = sw.widget()
                if hasattr(view, "set_autostretch_target"):
                    view.set_autostretch_target(float(t))
                if hasattr(view, "set_autostretch_sigma"):
                    view.set_autostretch_sigma(float(s))
                if also_enable and not getattr(view, "autostretch_enabled", False):
                    if hasattr(view, "set_autostretch"):
                        view.set_autostretch(True)
                    self._sync_autostretch_action(True)

            a_norm.triggered.connect(lambda: _apply_preset(0.30, 5.0))
            a_midy.triggered.connect(lambda: _apply_preset(0.40, 3.0))
            a_hard.triggered.connect(lambda: _apply_preset(0.50, 2.0))

            btn.setMenu(menu)
            btn.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)

        # --- Fit menu (Auto-fit checkbox) ---
        btn_fit = tb.widgetForAction(self.act_zoom_fit)
        if isinstance(btn_fit, QToolButton):
            fit_menu = QMenu(btn_fit)

            # IMPORTANT: use your existing action (don’t create a new one)
            fit_menu.addAction(self.act_auto_fit_resize)

            btn_fit.setMenu(fit_menu)
            btn_fit.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)

    def _linux_force_text_action(self, act: QAction, text: str) -> None:
        """On Linux, show text-only for this action (no theme icon)."""
        if not sys.platform.startswith("linux"):
            return
        act.setIcon(QIcon())   # remove whatever theme icon got assigned
        act.setText(text)      # show the glyph/text

    def _create_actions(self):
        # File actions
        self.act_open = QAction(QIcon(openfile_path), self.tr("Open..."), self)
        self.act_open.setIconVisibleInMenu(True)
        self.act_open.setShortcut(QKeySequence.StandardKey.Open)
        self.act_open.setStatusTip(self.tr("Open image(s)"))
        self.act_open.triggered.connect(self.open_files)

        self.act_create_table = QAction(QIcon(collage_path), self.tr("Create Table..."), self)
        self.act_create_table.setIconVisibleInMenu(True)
        self.act_create_table.setStatusTip(self.tr("Create a new editable table document"))
        self.act_create_table.triggered.connect(self.create_table)

        self.act_project_new  = QAction(self.tr("New Project"), self)
        self.act_project_save = QAction(self.tr("Save Project..."), self)
        self.act_project_load = QAction(self.tr("Load Project..."), self)

        self.act_project_new.setStatusTip(self.tr("Close all views and clear shortcuts"))
        self.act_project_save.setStatusTip(self.tr("Save all views, histories, and shortcuts to a .sas file"))
        self.act_project_load.setStatusTip(self.tr("Load a .sas project (views, histories, shortcuts)"))

        self.act_checkpoint_now = QAction(QIcon.fromTheme("document-save"), self.tr("Checkpoint Save"), self)
        self.act_checkpoint_now.setIconVisibleInMenu(True)
        self.act_checkpoint_now.setStatusTip(self.tr("Save a numbered checkpoint copy beside the source (e.g., _proc1, _proc2, ...)"))
        self.act_checkpoint_now.triggered.connect(self._checkpoint_now)

        self.act_export_fits = QAction(QIcon(disk_path), self.tr("Save Checkpoint / Export…"), self)
        self.act_export_fits.setIconVisibleInMenu(True)
        self.act_export_fits.setStatusTip(
            self.tr("Save the current view: numbered checkpoint beside the source, or export into a folder (bundleable)")
        )
        self.act_export_fits.triggered.connect(self._open_export_fits)

        self.act_project_new.triggered.connect(self._new_project)
        self.act_project_save.triggered.connect(self._save_project)
        self.act_project_load.triggered.connect(self._load_project)

        self.act_clear_views = QAction(self.tr("Clear All Views"), self)
        self.act_clear_views.setStatusTip(self.tr("Close all views and documents, keep desktop shortcuts"))
        # optional shortcut (pick anything you like or omit)
        # self.act_clear_views.setShortcut(QKeySequence("Ctrl+Shift+W"))
        self.act_clear_views.triggered.connect(self._clear_views_keep_shortcuts)

        self.act_save = QAction(QIcon(disk_path), self.tr("Save As..."), self)
        self.act_save.setIconVisibleInMenu(True)
        self.act_save.setShortcut(QKeySequence.StandardKey.SaveAs)
        self.act_save.setStatusTip(self.tr("Save the active image"))
        self.act_save.triggered.connect(self.save_active)
        # Save As format submenu actions
        self.act_save_fits  = QAction(self.tr("FITS (.fits)"),  self)
        self.act_save_xisf  = QAction(self.tr("XISF (.xisf)"),  self)
        #self.act_save_syq   = QAction(self.tr("SYQ (.syq)"),    self)
        self.act_save_tiff  = QAction(self.tr("TIFF (.tiff)"),  self)
        self.act_save_png   = QAction(self.tr("PNG (.png)"),    self)
        self.act_save_jpeg  = QAction(self.tr("JPEG (.jpg)"),   self)
        self.act_save_webp  = QAction(self.tr("WebP (.webp)"),  self)
        self.act_save_jxl   = QAction(self.tr("JPEG XL (.jxl)"), self)
        self.act_save_psb = QAction(self.tr("Photoshop Large Doc (.psb)"), self)

        self.act_save_fits.triggered.connect(lambda: self.save_active_as_format("fits"))
        self.act_save_xisf.triggered.connect(lambda: self.save_active_as_format("xisf"))
        #self.act_save_syq.triggered.connect(lambda:  self.save_active_as_format("syq"))
        self.act_save_tiff.triggered.connect(lambda: self.save_active_as_format("tiff"))
        self.act_save_png.triggered.connect(lambda:  self.save_active_as_format("png"))
        self.act_save_jpeg.triggered.connect(lambda: self.save_active_as_format("jpeg"))
        self.act_save_webp.triggered.connect(lambda: self.save_active_as_format("webp"))
        self.act_save_jxl.triggered.connect(lambda: self.save_active_as_format("jxl"))
        self.act_save_psb.triggered.connect(lambda: self.save_active_as_format("psb"))

        self.act_export_fits_bundle = QAction(self.tr("Export FITS Bundle..."), self)
        self.act_export_fits_bundle.setStatusTip(
            self.tr("Export multiple open image views into a single multi-HDU FITS file")
        )
        self.act_export_fits_bundle.triggered.connect(self.export_fits_bundle)

        self.act_exit = QAction(self.tr("&Exit"), self)
        self.act_exit.setShortcut(QKeySequence.StandardKey.Quit)  # Cmd+Q / Ctrl+Q
        # Make it appear under the app menu on macOS automatically:
        self.act_exit.setMenuRole(QAction.MenuRole.QuitRole)
        self.act_exit.triggered.connect(self._on_exit)

        self.act_icon_table = QAction(QIcon(icontable_path), self.tr("Function Icon Table"), self)
        self.act_icon_table.setToolTip(self.tr(
            "Function Icon Table: your tools, shortcuts, scripts and bundle chips in one panel, "
            "sorted into your own categories"))
        self.act_icon_table.setStatusTip(self.act_icon_table.toolTip())
        self.act_icon_table.triggered.connect(self._open_icon_table)

        self.act_open_panel_host = QAction(self.tr("Open Secondary Panel Window"), self)
        self.act_open_panel_host.setStatusTip(self.tr("Open the secondary dock host window"))
        self.act_open_panel_host.triggered.connect(self._show_dock_host)

        self.act_send_panels_to_host = QAction(self.tr("Send Utility Panels to Secondary Window"), self)
        self.act_send_panels_to_host.setStatusTip(self.tr("Move common utility docks to the secondary panel window"))
        self.act_send_panels_to_host.triggered.connect(self._send_default_docks_to_host)

        self.act_return_panels_to_main = QAction(self.tr("Return Panels to Main Window"), self)
        self.act_return_panels_to_main.setStatusTip(self.tr("Move all hosted docks back to the main window"))
        self.act_return_panels_to_main.triggered.connect(self._return_all_host_docks_to_main)

        self.act_cascade = QAction(self.tr("Cascade Views"), self)
        self.act_cascade.setStatusTip(self.tr("Cascade all subwindows"))
        self.act_cascade.setShortcut(QKeySequence("Ctrl+Shift+C"))
        self.act_cascade.triggered.connect(self._cascade_views)

        self.act_tile = QAction(self.tr("Tile Views"), self)
        self.act_tile.setStatusTip(self.tr("Tile all subwindows"))
        self.act_tile.setShortcut(QKeySequence("Ctrl+Shift+T"))
        self.act_tile.triggered.connect(self._tile_views)

        self.act_tile_vert = QAction(self.tr("Tile Vertically"), self)
        self.act_tile_vert.setStatusTip(self.tr("Split the workspace into equal vertical columns"))
        self.act_tile_vert.triggered.connect(lambda: self._tile_views_direction("v"))

        self.act_tile_horiz = QAction(self.tr("Tile Horizontally"), self)
        self.act_tile_horiz.setStatusTip(self.tr("Split the workspace into equal horizontal rows"))
        self.act_tile_horiz.triggered.connect(lambda: self._tile_views_direction("h"))

        self.act_tile_grid = QAction(self.tr("Smart Grid"), self)
        self.act_tile_grid.setStatusTip(self.tr("Arrange subwindows in a near-square grid"))
        self.act_tile_grid.triggered.connect(self._tile_views_grid)

        self.act_link_group = QAction(self.tr("Link Pan/Zoom"), self)
        self.act_link_group.setCheckable(True)  # checked when in any group
        self.act_link_group.triggered.connect(self._cycle_group_for_active)  # << add

        self.act_undo = QAction(QIcon(undoicon_path), self.tr("Undo"), self)
        self.act_redo = QAction(QIcon(redoicon_path), self.tr("Redo"), self)
        self.act_undo.setShortcut(QKeySequence.StandardKey.Undo)               # Ctrl+Z
        self.act_redo.setShortcuts([QKeySequence.StandardKey.Redo])  # Shift+Ctrl+Z / Ctrl+Y
        # Their text becomes "Undo <step name>" as history changes; the cheat
        # sheet wants the command itself.
        self.act_undo.setProperty("cheat_label", self.tr("Undo"))
        self.act_redo.setProperty("cheat_label", self.tr("Redo"))
        self.act_undo.setIconVisibleInMenu(True)
        self.act_redo.setIconVisibleInMenu(True)
        self.act_undo.triggered.connect(self._undo_active)
        self.act_redo.triggered.connect(self._redo_active)

        # View-ish action (toolbar toggle)
        self.act_autostretch = QAction(self.tr("Display-Stretch"), self, checkable=True)
        self.act_autostretch.setStatusTip(self.tr("Toggle display auto-stretch for the active window"))
        self.act_autostretch.setShortcut(QKeySequence("A"))  # optional: mirror the view shortcut
        self.act_autostretch.toggled.connect(self._toggle_autostretch)

        self.act_hardstretch = QAction(self.tr("Hard-Display-Stretch"), self, checkable=True)
        self.addAction(self.act_hardstretch)
        self.act_hardstretch.setShortcut(QKeySequence("H"))
        self.act_hardstretch.setStatusTip(self.tr("Toggle hard profile for Display-Stretch (H)"))

        # use toggled(bool), not triggered()
        self.act_hardstretch.toggled.connect(self._set_hard_autostretch_from_action)

        self.act_autostretch_continuous = QAction(self.tr("Continuous Display-Stretch Updates"), self, checkable=True)
        self.act_autostretch_continuous.setStatusTip(
            self.tr("If enabled, Display-Stretch recalculates continuously. If disabled, it is frozen until toggled off/on.")
        )
        self.act_autostretch_continuous.setChecked(
            self.settings.value("display/autostretch_continuous", True, type=bool)
        )
        self.act_autostretch_continuous.toggled.connect(self._set_autostretch_continuous_from_action)

        # NEW: Linked/Unlinked toggle (global default via QSettings, per-view runtime)
        self.act_stretch_linked = QAction(self.tr("Link RGB channels"), self, checkable=True)
        self.act_stretch_linked.setStatusTip(self.tr("Apply the same stretch to all RGB channels"))
        self.act_stretch_linked.setShortcut(QKeySequence("Ctrl+Shift+L"))
        self.act_stretch_linked.setChecked(
            self.settings.value("display/stretch_linked", False, type=bool)
        )
        self.act_stretch_linked.toggled.connect(self._set_linked_stretch_from_action)

        self.act_display_target = QAction(self.tr("Set Target Median..."), self)
        self.act_display_target.setStatusTip(self.tr("Set the target median for Display-Stretch (e.g., 0.30)"))
        self.act_display_target.triggered.connect(self._edit_display_target)

        self.act_display_sigma = QAction(self.tr("Set Sigma..."), self)
        self.act_display_sigma.setStatusTip(self.tr("Set the sigma for Display-Stretch (e.g., 5.0)"))
        self.act_display_sigma.triggered.connect(self._edit_display_sigma)
        self.act_no_black_clip = QAction(self.tr("No Black Clip"), self, checkable=True)
        self.act_no_black_clip.setStatusTip(
            self.tr("Use image minimum as black point instead of sigma clipping")
        )
        self.act_no_black_clip.setChecked(
            self.settings.value("display/no_black_clip", False, type=bool)
        )
        self.act_no_black_clip.toggled.connect(self._set_no_black_clip_from_action)
        # Defaults if not already present
        if self.settings.value("display/target", None) is None:
            self.settings.setValue("display/target", 0.30)
        if self.settings.value("display/sigma", None) is None:
            self.settings.setValue("display/sigma", 5.0)

        self.act_bake_display_stretch = QAction(self.tr("Make Display-Stretch Permanent"), self)
        self.act_bake_display_stretch.setStatusTip(
            self.tr("Apply the current Display-Stretch to the image and add an undo step")
        )
        # choose any shortcut you like; avoid Ctrl+A etc
        self.act_bake_display_stretch.setShortcut(QKeySequence("Shift+A"))
        self.act_bake_display_stretch.triggered.connect(self._bake_display_stretch)

        # --- Zoom controls ---
        self.act_zoom_out = QAction(QIcon.fromTheme("zoom-out"), self.tr("Zoom Out"), self)
        self.act_zoom_out.setStatusTip(self.tr("Zoom out"))
        self.act_zoom_out.setShortcuts([QKeySequence("Ctrl+-")])
        self.act_zoom_out.triggered.connect(lambda: self._zoom_step_active(-1))
        self._linux_force_text_action(self.act_zoom_out, "−")   # true minus

        self.act_zoom_in = QAction(QIcon.fromTheme("zoom-in"), self.tr("Zoom In"), self)
        self.act_zoom_in.setStatusTip(self.tr("Zoom in"))
        self.act_zoom_in.setShortcuts([QKeySequence("Ctrl++"), QKeySequence("Ctrl+=")])
        self.act_zoom_in.triggered.connect(lambda: self._zoom_step_active(+1))
        self._linux_force_text_action(self.act_zoom_in, "+")

        self.act_zoom_1_1 = QAction(QIcon.fromTheme("zoom-original"), self.tr("1:1"), self)
        self.act_zoom_1_1.setStatusTip(self.tr("Zoom to 100% (pixel-for-pixel)"))
        self.act_zoom_1_1.setShortcut(QKeySequence("Ctrl+1"))
        self.act_zoom_1_1.triggered.connect(self._zoom_active_1_1)
        self._linux_force_text_action(self.act_zoom_1_1, "1:1")

        self.act_zoom_fit = QAction(QIcon.fromTheme("zoom-fit-best"), self.tr("Fit"), self)
        self.act_zoom_fit.setStatusTip(self.tr("Fit image to current window"))
        self.act_zoom_fit.setShortcut(QKeySequence("Ctrl+0"))
        self.act_zoom_fit.triggered.connect(self._zoom_active_fit)
        self.act_zoom_fit.setCheckable(True)
        self._linux_force_text_action(self.act_zoom_fit, self.tr("Fit"))

        self.act_auto_fit_resize = QAction(self.tr("Auto-fit on Resize"), self)
        self.act_auto_fit_resize.setCheckable(True)

        auto_on = self.settings.value("view/auto_fit_on_resize", False, type=bool)
        self._auto_fit_on_resize = bool(auto_on)
        self.act_auto_fit_resize.setChecked(self._auto_fit_on_resize)

        self.act_auto_fit_resize.toggled.connect(self._toggle_auto_fit_on_resize)

        # --- Edit: Mono -> RGB (triplicate channels) ---

        self.act_copy = QAction(QIcon.fromTheme("edit-copy"), self.tr("Copy"), self)
        self.act_paste = QAction(QIcon.fromTheme("edit-paste"),self.tr("Paste"), self)

        self.act_copy.setShortcut(QKeySequence.StandardKey.Copy)    # Ctrl+C
        self.act_paste.setShortcut(QKeySequence.StandardKey.Paste)  # Ctrl+V

        self.act_copy.setIconVisibleInMenu(True)
        self.act_paste.setIconVisibleInMenu(True)

        self.act_copy.triggered.connect(self._copy_active_to_clipboard)
        self.act_paste.triggered.connect(self._paste_clipboard_as_new_document)

        self.act_mono_to_rgb = QAction(self.tr("Convert Mono to RGB"), self)
        self.act_mono_to_rgb.setStatusTip(self.tr("Convert a mono image to RGB by duplicating the channel"))
        self.act_mono_to_rgb.triggered.connect(self._convert_mono_to_rgb_active)

        self.act_rgb_to_mono = QAction(self.tr("Convert RGB to Mono"), self)
        self.act_rgb_to_mono.setStatusTip(self.tr("Convert the active RGB image to mono using the current luminance method"))
        self.act_rgb_to_mono.triggered.connect(self._convert_rgb_to_mono_active)

        self.act_swap_rb = QAction(self.tr("Swap R and B Channels"), self)
        self.act_swap_rb.setStatusTip(self.tr("Swap red and blue channels on the active RGB image"))
        self.act_swap_rb.triggered.connect(self._swap_rb_active)
        # Functions
        self.act_crop = QAction(QIcon(cropicon_path), self.tr("Crop..."), self)
        self.act_crop.setStatusTip(self.tr("Crop / rotate with handles"))
        self.act_crop.setIconVisibleInMenu(True)
        self.act_crop.triggered.connect(self._open_crop_dialog)

        self.act_histogram = QAction(QIcon(histogram_path), self.tr("Histogram..."), self)
        self.act_histogram.setStatusTip(self.tr("View histogram and basic stats for the active image"))
        self.act_histogram.setIconVisibleInMenu(True)
        self.act_histogram.triggered.connect(self._open_histogram)

        self.act_stat_stretch = QAction(QIcon(statstretch_path), self.tr("Statistical Stretch..."), self)
        self.act_stat_stretch.setStatusTip(self.tr("Stretch the image using median/SD statistics"))
        self.act_stat_stretch.setIconVisibleInMenu(True)
        self.act_stat_stretch.triggered.connect(self._open_statistical_stretch)

        self.act_star_stretch = QAction(QIcon(starstretch_path), self.tr("Star Stretch..."), self)
        self.act_star_stretch.setStatusTip(self.tr("Arcsinh star stretch with optional SCNR and color boost"))
        self.act_star_stretch.setIconVisibleInMenu(True)
        self.act_star_stretch.triggered.connect(self._open_star_stretch)

        self.act_curves = QAction(QIcon(curves_path), self.tr("Curves Editor..."), self)
        self.act_curves.setStatusTip(self.tr("Open the Curves Editor for the active image"))
        self.act_curves.setIconVisibleInMenu(True)
        self.act_curves.triggered.connect(self._open_curves_editor)

        self.act_hist_transform = QAction(QIcon(histogram_transform_path), self.tr("Levels..."), self)
        self.act_hist_transform.setStatusTip(self.tr("Old-school levels (histogram transform): black point, midtones, white point"))
        self.act_hist_transform.setIconVisibleInMenu(True)
        self.act_hist_transform.triggered.connect(self._open_histogram_transform)

        self.act_ghs = QAction(QIcon(uhs_path), self.tr("Hyperbolic Stretch..."), self)
        self.act_ghs.setStatusTip(self.tr("Generalized hyperbolic stretch (α/beta/gamma, LP/HP, pivot)"))
        self.act_ghs.setIconVisibleInMenu(True)
        self.act_ghs.triggered.connect(self._open_hyperbolic)

        self.act_satchroma = QAction(QIcon(satchroma_path), self.tr("Saturation / Chroma"), self)
        self.act_satchroma.setStatusTip(self.tr("Adjust saturation and chroma"))
        self.act_satchroma.setIconVisibleInMenu(True)
        self.act_satchroma.triggered.connect(self._open_satchroma_tool)        

        self.act_abe = QAction(QIcon(abeicon_path), self.tr("ADBE..."), self)
        self.act_abe.setStatusTip(self.tr("Automatic (Dynamic) Background Extraction"))
        self.act_abe.setIconVisibleInMenu(True)
        self.act_abe.triggered.connect(self._open_abe_tool)

        self.act_srgc = QAction(QIcon(srgc_path),
                                self.tr("Survey Gradient..."), self)
        self.act_srgc.setStatusTip(self.tr(
            "Survey Reference Gradient Correction — remove the part of your "
            "background that the real sky does not explain"))
        self.act_srgc.setIconVisibleInMenu(True)
        self.act_srgc.triggered.connect(self._open_srgc_tool)

        self.act_graxpert = QAction(QIcon(graxperticon_path), self.tr("Remove Gradient (GraXpert)..."), self)
        self.act_graxpert.setIconVisibleInMenu(True)
        self.act_graxpert.setStatusTip(self.tr("Run GraXpert background extraction on the active image"))
        self.act_graxpert.triggered.connect(self._open_graxpert)

        self.act_remove_stars = QAction(QIcon(starnet_path), self.tr("Remove Stars..."), self)
        self.act_remove_stars.setIconVisibleInMenu(True)
        self.act_remove_stars.setStatusTip(self.tr("Run star removal on the active image"))
        self.act_remove_stars.triggered.connect(lambda: self._remove_stars())

        self.act_add_stars = QAction(QIcon(staradd_path), self.tr("Add Stars..."), self)
        self.act_add_stars.setStatusTip(self.tr("Blend a starless view with a stars-only view"))
        self.act_add_stars.setIconVisibleInMenu(True)
        self.act_add_stars.triggered.connect(lambda: self._add_stars())

        self.act_pedestal = QAction(QIcon(pedestal_icon_path), self.tr("Remove Pedestal"), self)
        self.act_pedestal.setToolTip(self.tr("Subtract per-channel minimum.\nClick: active view\nAlt+Drag: drop onto a view"))
        self.act_pedestal.setShortcut("Ctrl+P")
        self.act_pedestal.triggered.connect(self._on_remove_pedestal)

        self.act_linear_fit = QAction(QIcon(linearfit_path), self.tr("Linear Fit..."), self)
        self.act_linear_fit.setIconVisibleInMenu(True)
        self.act_linear_fit.setStatusTip(self.tr("Match image levels using Linear Fit"))
        # optional shortcut; change if you already use it elsewhere
        self.act_linear_fit.setShortcut("Ctrl+L")
        self.act_linear_fit.triggered.connect(self._open_linear_fit)

        self.act_remove_green = QAction(QIcon(green_path), self.tr("Remove Green (SCNR)..."), self)
        self.act_remove_green.setToolTip(self.tr("SCNR-style green channel removal."))
        self.act_remove_green.setIconVisibleInMenu(True)
        self.act_remove_green.triggered.connect(self._open_remove_green)

        # Texture and Clarity
        self.act_texture_clarity = QAction(QIcon(texture_clarity_path), self.tr("Texture and Clarity..."), self)
        self.act_texture_clarity.setToolTip(self.tr("Enhance texture and clarity using Unsharp Masking"))
        self.act_texture_clarity.setIconVisibleInMenu(True)
        self.act_texture_clarity.triggered.connect(self._open_texture_clarity)

        self.act_background_neutral = QAction(QIcon(neutral_path), self.tr("Background Neutralization..."), self)
        self.act_background_neutral.setStatusTip(self.tr("Neutralize background color balance using a sampled region"))
        self.act_background_neutral.setIconVisibleInMenu(True)
        self.act_background_neutral.triggered.connect(self._open_background_neutral)

        self.act_white_balance = QAction(QIcon(whitebalance_path), self.tr("White Balance..."), self)
        self.act_white_balance.setStatusTip(self.tr("Apply white balance (Star-Based, Manual, or Auto)"))
        self.act_white_balance.triggered.connect(self._open_white_balance)

        self.act_sfcc = QAction(QIcon(spcc_icon_path), self.tr("Spectrophotometric Flux Color Calibration (SPCC)"), self)
        self.act_sfcc.setObjectName("sfcc")
        self.act_sfcc.setToolTip(self.tr("Open SPfCC (Pickles + GAIA + Filters + Sensor QE)"))
        self.act_sfcc.triggered.connect(self.SFCC_show)

        self.act_sssc = QAction(QIcon(sssc_path), self.tr("Spectrophotometric Standard Star Calibration (SSSC)"), self)
        self.act_sssc.setObjectName("sssc")
        self.act_sssc.setToolTip(self.tr("Open SSSC (Spectral Standard Star Calibration)"))
        self.act_sssc.triggered.connect(self.SSSC_show)

        self.act_curve_manager = QAction(QIcon(spcc_icon_path), self.tr("Filter / Sensor Curve Manager..."), self)
        self.act_curve_manager.setObjectName("curve_manager")
        self.act_curve_manager.setIconVisibleInMenu(True)
        self.act_curve_manager.setStatusTip(self.tr("Add, label, edit, share and delete the filter and sensor response curves SPCC and SSSC use"))
        self.act_curve_manager.triggered.connect(self._open_curve_manager)

        self.act_nbextract = QAction(QIcon(nbextract_icon), self.tr("Narrowband Channel Extractor..."), self)
        self.act_nbextract.setObjectName("nbextract")
        self.act_nbextract.setIconVisibleInMenu(True)
        self.act_nbextract.setStatusTip(self.tr("Empirically calibrated dual-band narrowband channel extraction (Ha/OIII, SII/OIII, SII/Hβ)"))
        self.act_nbextract.triggered.connect(self._open_nbextract)

        self.act_gaia_database = QAction(QIcon(gaia_path), self.tr("Gaia Local Library..."), self)
        self.act_gaia_database.setObjectName("gaia_database")
        self.act_gaia_database.setToolTip(self.tr("Manage the local Gaia XP spectral and astrometric libraries"))
        self.act_gaia_database.triggered.connect(self._open_gaia_database)

        self.act_convo = QAction(QIcon(convoicon_path), self.tr("Convolution / Deconvolution..."), self)
        self.act_convo.setObjectName("convo_deconvo")
        self.act_convo.setToolTip(self.tr("Open Convolution / Deconvolution"))
        self.act_convo.triggered.connect(self.show_convo_deconvo)

        self.act_multiscale_decomp = QAction(QIcon(multiscale_decomp_path), self.tr("Multiscale Decomposition..."), self)
        self.act_multiscale_decomp.setStatusTip(self.tr("Multiscale detail/residual decomposition with per-layer controls"))
        self.act_multiscale_decomp.setIconVisibleInMenu(True)
        self.act_multiscale_decomp.triggered.connect(self._open_multiscale_decomp)

        self.act_slap_toolkit = QAction(QIcon(slap_path), self.tr("SLAP Toolkit..."), self)
        self.act_slap_toolkit.setStatusTip(self.tr("Solar Lunar and Planetary (SLAP) Toolkit"))
        self.act_slap_toolkit.setIconVisibleInMenu(True)
        self.act_slap_toolkit.triggered.connect(self._open_slap_toolkit)


        # --- Extract Luminance main action ---
        self.act_extract_luma = QAction(QIcon(LExtract_path), self.tr("Extract Luminance"), self)
        self.act_extract_luma.setStatusTip(self.tr("Create a new mono document using the selected luminance method"))
        self.act_extract_luma.setIconVisibleInMenu(True)
        self.act_extract_luma.triggered.connect(lambda: self._extract_luminance(doc=None))

        # --- Luminance method actions (checkable group) ---
        self.luma_method = getattr(self, "luma_method", "rec709")  # default
        self._luma_group = QActionGroup(self)
        self._luma_group.setExclusive(True)
        self._luma_sensor_actions = {}  # key -> QAction

        def _mk(method_key, text):
            act = QAction(text, self, checkable=True)
            act.setData(method_key)
            self._luma_group.addAction(act)
            return act

        self.act_luma_rec709  = _mk("rec709",  self.tr("Broadband RGB (Rec.709)"))
        self.act_luma_max     = _mk("max",     self.tr("Narrowband mappings (Max)"))
        self.act_luma_snr     = _mk("snr",     self.tr("Unequal Noise (SNR)"))
        self.act_luma_rec601  = _mk("rec601",  "Rec.601")
        self.act_luma_rec2020 = _mk("rec2020", "Rec.2020")

        # restore selection
        for a in self._luma_group.actions():
            a.setChecked(a.data() == self.luma_method)

        # update method when user picks from the menu
        def _on_luma_pick(act):
            key = act.data()
            if key is None:
                return
            self.luma_method = str(key)
            try:
                self.settings.setValue("ui/luminance_method", self.luma_method)
            except Exception:
                pass

        self._luma_group.triggered.connect(_on_luma_pick)

        self.act_recombine_luma = QAction(QIcon(LInsert_path), self.tr("Recombine Luminance..."), self)
        self.act_recombine_luma.setStatusTip(self.tr("Replace the active image's luminance from another view"))
        self.act_recombine_luma.setIconVisibleInMenu(True)
        self.act_recombine_luma.triggered.connect(lambda: self._recombine_luminance_ui(target_doc=None))

        self.act_rgb_extract = QAction(QIcon(rgbextract_path), self.tr("RGB Extract"), self)
        self.act_rgb_extract.setIconVisibleInMenu(True)
        self.act_rgb_extract.setStatusTip(self.tr("Extract R/G/B as three mono documents"))
        self.act_rgb_extract.triggered.connect(self._rgb_extract_active)

        self.act_rgb_combine = QAction(QIcon(rgbcombo_path), self.tr("LRGB Combination..."), self)
        self.act_rgb_combine.setIconVisibleInMenu(True)
        self.act_rgb_combine.setStatusTip(self.tr("Combine four mono images into LRGB"))
        self.act_rgb_combine.triggered.connect(self._open_rgb_combination)

        self.act_blemish = QAction(QIcon(blastericon_path), self.tr("Blemish Blaster..."), self)
        self.act_blemish.setIconVisibleInMenu(True)
        self.act_blemish.setStatusTip(self.tr("Interactive blemish removal on the active view"))
        self.act_blemish.triggered.connect(self._open_blemish_blaster)

        self.act_banding_blaster = QAction(QIcon(bandingblaster_path), self.tr("Banding Blaster..."), self)
        self.act_banding_blaster.setIconVisibleInMenu(True)
        self.act_banding_blaster.setStatusTip(self.tr("Reduce row or column banding across the whole image"))
        self.act_banding_blaster.triggered.connect(self._open_banding_blaster)

        self.act_clone_stamp = QAction(QIcon(clonestampicon_path), self.tr("Clone Stamp..."), self)
        self.act_clone_stamp.setIconVisibleInMenu(True)
        self.act_clone_stamp.setStatusTip(self.tr("Interactive clone stamp on the active view"))
        self.act_clone_stamp.triggered.connect(self._open_clone_stamp)

        self.act_cosmetic_correction = QAction(QIcon(cosmeticcorrection_path), self.tr("Cosmetic Correction..."), self)
        self.act_cosmetic_correction.setStatusTip(self.tr("Detect and repair hot / cold pixels (standalone tool)"))
        self.act_cosmetic_correction.setIconVisibleInMenu(True)
        self.act_cosmetic_correction.triggered.connect(self._open_cosmetic_correction)

        self.act_wavescale_hdr = QAction(QIcon(hdr_path), self.tr("WaveScale HDR..."), self)
        self.act_wavescale_hdr.setStatusTip(self.tr("Wave-scale HDR with luminance-masked starlet"))
        self.act_wavescale_hdr.setIconVisibleInMenu(True)
        self.act_wavescale_hdr.triggered.connect(self._open_wavescale_hdr)

        self.act_wavescale_de = QAction(QIcon(dse_icon_path), self.tr("WaveScale Dark Enhancer..."), self)
        self.act_wavescale_de.setStatusTip(self.tr("Enhance faint/dark structures with wavelet-guided masking"))
        self.act_wavescale_de.setIconVisibleInMenu(True)
        self.act_wavescale_de.triggered.connect(self._open_wavescale_dark_enhance)

        self.act_clahe = QAction(QIcon(clahe_path), self.tr("CLAHE..."), self)
        self.act_clahe.setStatusTip(self.tr("Contrast Limited Adaptive Histogram Equalization"))
        self.act_clahe.setIconVisibleInMenu(True)
        self.act_clahe.triggered.connect(self._open_clahe)

        self.act_morphology = QAction(QIcon(morpho_path), self.tr("Morphological Operations..."), self)
        self.act_morphology.setStatusTip(self.tr("Erosion, dilation, opening, and closing."))
        self.act_morphology.setIconVisibleInMenu(True)
        self.act_morphology.triggered.connect(self._open_morphology)

        self.act_pixelmath = QAction(QIcon(pixelmath_path), self.tr("Pixel Math..."), self)
        self.act_pixelmath.setStatusTip(self.tr("Evaluate expressions using open view names"))
        self.act_pixelmath.setIconVisibleInMenu(True)
        self.act_pixelmath.triggered.connect(self._open_pixel_math)

        self.act_signature = QAction(QIcon(signature_icon_path), self.tr("Signature / Insert..."), self)
        self.act_signature.setIconVisibleInMenu(True)
        self.act_signature.setStatusTip(self.tr("Add signatures/overlays and bake them into the active image"))
        self.act_signature.triggered.connect(self._open_signature_insert)

        self.act_halobgon = QAction(QIcon(halo_path), self.tr("Halo-B-Gon..."), self)
        self.act_halobgon.setIconVisibleInMenu(True)
        self.act_halobgon.setStatusTip(self.tr("Remove those pesky halos around your stars"))
        self.act_halobgon.triggered.connect(self._open_halo_b_gon)

        self.act_image_combine = QAction(QIcon(imagecombine_path), self.tr("Image Combine..."), self)
        self.act_image_combine.setIconVisibleInMenu(True)
        self.act_image_combine.setStatusTip(self.tr("Blend two open images (replace A or create new)"))
        self.act_image_combine.triggered.connect(self._open_image_combine)

        self.act_hdr_composition = QAction(QIcon(hdrcomposition_path), self.tr("HDR Composition..."), self)
        self.act_hdr_composition.setIconVisibleInMenu(True)
        self.act_hdr_composition.setStatusTip(self.tr(
            "Replace saturated pixels in a long exposure with a scaled shorter exposure"
        ))
        self.act_hdr_composition.triggered.connect(self._open_hdr_composition)

        # --- Geometry ---
        self.act_geom_invert = QAction(QIcon(invert_path), self.tr("Invert"), self)
        self.act_geom_invert.setIconVisibleInMenu(True)
        self.act_geom_invert.setStatusTip(self.tr("Invert image colors"))
        self.act_geom_invert.triggered.connect(self._exec_geom_invert)

        self.act_geom_flip_h = QAction(QIcon(fliphorizontal_path), self.tr("Flip Horizontal"), self)
        self.act_geom_flip_h.setIconVisibleInMenu(True)
        self.act_geom_flip_h.setStatusTip(self.tr("Flip image left<->right"))
        self.act_geom_flip_h.triggered.connect(self._exec_geom_flip_h)

        self.act_geom_flip_v = QAction(QIcon(flipvertical_path), self.tr("Flip Vertical"), self)
        self.act_geom_flip_v.setIconVisibleInMenu(True)
        self.act_geom_flip_v.setStatusTip(self.tr("Flip image top<->bottom"))
        self.act_geom_flip_v.triggered.connect(self._exec_geom_flip_v)

        self.act_geom_rot_cw = QAction(QIcon(rotateclockwise_path), self.tr("Rotate 90° Clockwise"), self)
        self.act_geom_rot_cw.setIconVisibleInMenu(True)
        self.act_geom_rot_cw.setStatusTip(self.tr("Rotate image 90° clockwise"))
        self.act_geom_rot_cw.triggered.connect(self._exec_geom_rot_cw)

        self.act_geom_rot_ccw = QAction(QIcon(rotatecounterclockwise_path), self.tr("Rotate 90° Counterclockwise"), self)
        self.act_geom_rot_ccw.setIconVisibleInMenu(True)
        self.act_geom_rot_ccw.setStatusTip(self.tr("Rotate image 90° counterclockwise"))
        self.act_geom_rot_ccw.triggered.connect(self._exec_geom_rot_ccw)

        self.act_geom_rot_180 = QAction(QIcon(rotate180_path), self.tr("Rotate 180°"), self)
        self.act_geom_rot_180.setIconVisibleInMenu(True)
        self.act_geom_rot_180.setStatusTip(self.tr("Rotate image 180°"))
        self.act_geom_rot_180.triggered.connect(self._exec_geom_rot_180)

        self.act_geom_rot_any = QAction(QIcon(rotatearbitrary_path), self.tr("Rotate..."), self)
        self.act_geom_rot_any.setIconVisibleInMenu(True)
        self.act_geom_rot_any.setStatusTip(self.tr("Rotate image by an arbitrary angle (degrees)"))
        self.act_geom_rot_any.triggered.connect(self._exec_geom_rot_any)

        self.act_geom_resize_canvas = QAction(QIcon(resizecanvas_path), self.tr("Resize Canvas..."), self)
        self.act_geom_resize_canvas.setIconVisibleInMenu(True)
        self.act_geom_resize_canvas.setStatusTip(self.tr("Resize the image canvas without resampling pixels"))
        self.act_geom_resize_canvas.triggered.connect(self._exec_geom_resize_canvas)

        self.act_geom_rescale = QAction(QIcon(rescale_path), self.tr("Rescale..."), self)
        self.act_geom_rescale.setIconVisibleInMenu(True)
        self.act_geom_rescale.setStatusTip(self.tr("Rescale image by a factor"))
        self.act_geom_rescale.triggered.connect(self._exec_geom_rescale)

        self.act_debayer = QAction(QIcon(debayer_path), self.tr("Debayer..."), self)
        self.act_debayer.setObjectName("debayer")
        self.act_debayer.setProperty("command_id", "debayer")
        self.act_debayer.setStatusTip(self.tr("Demosaic a Bayer-mosaic mono image to RGB"))
        self.act_debayer.triggered.connect(self._open_debayer)

        # (Optional example shortcuts; uncomment if you want)
        self.act_geom_invert.setShortcut("Ctrl+I")
        
        # self.act_geom_flip_h.setShortcut("H")
        # self.act_geom_flip_v.setShortcut("V")
        # self.act_geom_rot_cw.setShortcut("]")
        # self.act_geom_rot_ccw.setShortcut("[")
        # self.act_geom_rescale.setShortcut("Ctrl+R")


        # actions (use your actual icon paths if you have them)
        try:
            cosmic_icon = QIcon(cosmic_path)  # define cosmic_path like your other icons (same pattern as halo_path)
        except Exception:
            cosmic_icon = QIcon()

        try:
            sat_icon = QIcon(satellite_path)  # optional icon for satellite
        except Exception:
            sat_icon = QIcon()

        self.actCosmicUI  = QAction(cosmic_icon, self.tr("Cosmic Clarity UI..."), self)
        self.actCosmicSat = QAction(sat_icon, self.tr("Cosmic Clarity Satellite..."), self)

        self.actCosmicUI.triggered.connect(self._open_cosmic_clarity_ui)
        self.actCosmicSat.triggered.connect(self._open_cosmic_clarity_satellite)


        ab_icon = QIcon(aberration_path)  # falls back if file missing

        self.actAberrationAI = QAction(ab_icon, self.tr("Aberration Correction (AI)..."), self)
        self.actAberrationAI.triggered.connect(self._open_aberration_ai)

        try:
            syqon_icon = QIcon(syqon_path)   # replace later with a dedicated SyQon icon
        except Exception:
            syqon_icon = QIcon()

        self.actSyQonTools = QAction(syqon_icon, self.tr("SyQon Tools..."), self)
        self.actSyQonTools.triggered.connect(self._open_syqon_tools)

        self.act_rcastro = QAction(QIcon(rcastro_path), self.tr("RC-Astro Tools…"), self)
        self.act_rcastro.setStatusTip(self.tr("Tools from RC-Astro (e.g. BXT, NXT, SXT)"))
        self.act_rcastro.triggered.connect(self._open_rcastro)

        #Tools
        self.act_blink = QAction(QIcon(blink_path), self.tr("Blink Comparator..."), self)
        self.act_blink.setStatusTip(self.tr("Compare a stack of images by blinking"))
        self.act_blink.triggered.connect(self._open_blink_tool)

        self.act_image_compare = QAction(QIcon(imagecompare_path), self.tr("Image Compare..."), self)
        self.act_image_compare.setIconVisibleInMenu(True)
        self.act_image_compare.setStatusTip(
            self.tr("Wipe between two open images with a draggable before/after divider"))
        self.act_image_compare.triggered.connect(self._open_image_compare)

        self.act_ppp = QAction(QIcon(ppp_path), self.tr("Perfect Palette Picker..."), self)
        self.act_ppp.setStatusTip(self.tr("Pick the perfect palette for your image"))
        self.act_ppp.triggered.connect(self._open_ppp_tool) 

        self.act_narrowband_normalization = QAction(QIcon(narrowbandnormalization_path), self.tr("Narrowband Normalization..."), self)
        self.act_narrowband_normalization.setStatusTip(
            self.tr("Normalize HOO/SHO/HSO/HOS (PixelMath port by Bill Blanshan and Mike Cranfield)")
        )

        self.act_narrowband_normalization.triggered.connect(self._open_narrowband_normalization_tool)

        self.act_nbtorgb = QAction(QIcon(nbtorgb_path), self.tr("NB->RGB Stars..."), self)
        self.act_nbtorgb.setStatusTip(self.tr("Combine narrowband to RGB with optional OSC stars"))
        self.act_nbtorgb.setIconVisibleInMenu(True)
        self.act_nbtorgb.triggered.connect(self._open_nbtorgb_tool)

        self.act_selective_color = QAction(QIcon(selectivecolor_path), self.tr("Selective Color Correction..."), self)
        self.act_selective_color.setStatusTip(self.tr("Adjust specific hue ranges with CMY/RGB controls"))
        self.act_selective_color.triggered.connect(self._open_selective_color_tool)

        self.act_selective_lum = QAction(QIcon(selectivelum_path), self.tr("Selective Luminance Correction..."), self)
        self.act_selective_lum.setStatusTip(self.tr("Adjust specific luminance bands with CMY/RGB/L/S/C controls"))
        self.act_selective_lum.triggered.connect(self._open_selective_lum_tool)

        self.act_magnitude = QAction(QIcon(magnitude_path), self.tr("Magnitude / Surface Brightness..."), self)
        self.act_magnitude.setStatusTip(self.tr("Measure magnitude and mag/arcsec² from the active linear view"))
        self.act_magnitude.setIconVisibleInMenu(True)
        self.act_magnitude.triggered.connect(self._open_magnitude_tool)

        self.act_snr = QAction(QIcon(snr_path), self.tr("Object SNR..."), self)
        self.act_snr.setStatusTip(self.tr("Measure object SNR vs background in a selected region"))
        self.act_snr.setIconVisibleInMenu(True)
        self.act_snr.triggered.connect(self._open_snr_tool)

        # NEW: Frequency Separation
        self.act_freqsep = QAction(QIcon(freqsep_path), self.tr("Frequency Separation..."), self)
        self.act_freqsep.setStatusTip(self.tr("Work on fine detail and smooth tone separately, as two layers"))
        self.act_freqsep.setIconVisibleInMenu(True)
        self.act_freqsep.triggered.connect(self._open_freqsep_tool)

        self.act_contsub = QAction(QIcon(contsub_path), self.tr("Continuum Subtract..."), self)
        self.act_contsub.setStatusTip(self.tr("Continuum Subtract (NB - scaled broadband)"))
        self.act_contsub.setIconVisibleInMenu(True)
        self.act_contsub.triggered.connect(self._open_contsub_tool)

        self.act_narrowband_integration = QAction(QIcon(nbi_path), self.tr("Narrowband Integration..."), self)
        self.act_narrowband_integration.setStatusTip(self.tr("Integrate continuum subtracted narrowband data into RGB channels"))
        self.act_narrowband_integration.setIconVisibleInMenu(True)
        self.act_narrowband_integration.triggered.connect(self._open_narrowband_integration)

        self.act_fx = QAction(QIcon(fx_path), self.tr("FX"), self)
        self.act_fx.setStatusTip(self.tr("Open the FX tool for advanced effects"))
        self.act_fx.setIconVisibleInMenu(True)
        self.act_fx.triggered.connect(self._open_fx_tool)

        # History
        self.act_history_explorer = QAction(self.tr("History Explorer..."), self)
        self.act_history_explorer.setStatusTip(self.tr("Inspect and restore from the slot's history"))
        self.act_history_explorer.triggered.connect(self._open_history_explorer)


        #STACKING / ANALYSIS (Star Stuff until 1.24.8)
        self.act_image_peeker = QAction(QIcon(peeker_icon), self.tr("Image Peeker..."), self)
        self.act_image_peeker.setIconVisibleInMenu(True)
        self.act_image_peeker.setStatusTip(self.tr("Image Inspector and Focal Plane Analysis"))
        self.act_image_peeker.triggered.connect(self._open_image_peeker)

        self.act_psf_viewer = QAction(QIcon(psf_path), self.tr("PSF Viewer..."), self)
        self.act_psf_viewer.setIconVisibleInMenu(True)
        self.act_psf_viewer.setStatusTip(self.tr("Inspect star PSF/HFR and flux histograms (SEP)"))
        self.act_psf_viewer.triggered.connect(self._open_psf_viewer)        

        self.act_stacking_suite = QAction(QIcon(stacking_path), self.tr("Stacking Suite..."), self)
        self.act_stacking_suite.setIconVisibleInMenu(True)
        self.act_stacking_suite.setStatusTip(self.tr("Stacking! Darks, Flats, Lights, Calibration, Drizzle, and more!!"))
        self.act_stacking_suite.triggered.connect(self._open_stacking_suite)

        self.act_quick_stack = QAction(QIcon(quickstack_path), self.tr("Quick Stack..."), self)
        self.act_quick_stack.setIconVisibleInMenu(True)
        self.act_quick_stack.setStatusTip(self.tr("Fast trimmed-mean stack of a set of subs, aligned by position and rotation"))
        self.act_quick_stack.triggered.connect(self._open_quick_stack)

        self.act_live_stacking = QAction(QIcon(livestacking_path), self.tr("Live Stacking..."), self)
        self.act_live_stacking.setIconVisibleInMenu(True)
        self.act_live_stacking.setStatusTip(self.tr("Live monitor and stack incoming frames"))
        self.act_live_stacking.triggered.connect(self._open_live_stacking)

        self.act_planetary_stacker = QAction(QIcon(planetarystacker_path), self.tr("Planetary Stacker..."), self)
        self.act_planetary_stacker.setIconVisibleInMenu(True)
        self.act_planetary_stacker.setStatusTip(self.tr("Stack SER videos (planetary/solar/lunar)"))
        self.act_planetary_stacker.triggered.connect(self._open_planetary_stacker)

        self.act_planet_projection = QAction(QIcon(planetprojection_path), self.tr("3D Projection..."), self)
        self.act_planet_projection.setIconVisibleInMenu(True)
        self.act_planet_projection.setStatusTip(self.tr("View your planets with stereographic projection"))
        self.act_planet_projection.triggered.connect(self._open_planet_projection)

        self.act_flythrough = QAction(QIcon(flythrough_path), self.tr("Nebula Flythrough…"), self)
        self.act_flythrough.setIconVisibleInMenu(True)
        self.act_flythrough.setStatusTip(self.tr("Create a flythrough animation compositing starless and stars-only images"))
        self.act_flythrough.triggered.connect(self._open_flythrough)

        self.act_plate_solve = QAction(QIcon(platesolve_path), self.tr("Plate Solver..."), self)
        self.act_plate_solve.setIconVisibleInMenu(True)
        self.act_plate_solve.setStatusTip(self.tr("Solve WCS/SIP for the active image or a file"))
        self.act_plate_solve.triggered.connect(self._open_plate_solver)

        self.act_unwarp = QAction(QIcon(unwarp_path), self.tr("Unwarp..."), self)
        self.act_unwarp.setIconVisibleInMenu(True)
        self.act_unwarp.setStatusTip(self.tr("Remove SIP distortion from a plate-solved image"))
        self.act_unwarp.triggered.connect(self._open_unwarp)

        self.act_lunar_solver = QAction(QIcon(lunarsolver_path), self.tr("Lunar Solver..."), self)
        self.act_lunar_solver.setIconVisibleInMenu(True)
        self.act_lunar_solver.setStatusTip(self.tr("Find where a lunar image sits on the Moon and label its features"))
        self.act_lunar_solver.triggered.connect(self._open_lunar_solver)

        self.act_planet_maps = QAction(QIcon(planetmaps_path), self.tr("Planetary Ephemeris and Maps..."), self)
        self.act_planet_maps.setIconVisibleInMenu(True)
        self.act_planet_maps.setStatusTip(self.tr("Central meridians and events of the planets; derotate, map and measure planet images"))
        self.act_planet_maps.triggered.connect(self._open_planet_maps)

        self.act_star_align = QAction(QIcon(staralign_path), self.tr("Stellar Alignment..."), self)
        self.act_star_align.setIconVisibleInMenu(True)
        self.act_star_align.setStatusTip(self.tr("Align images via astroalign / triangles"))
        self.act_star_align.triggered.connect(self._open_stellar_alignment)

        self.act_star_register = QAction(QIcon(starregistration_path), self.tr("Stellar Register..."), self)
        self.act_star_register.setIconVisibleInMenu(True)
        self.act_star_register.setStatusTip(self.tr("Batch-align frames to a reference"))
        self.act_star_register.triggered.connect(self._open_stellar_registration)

        self.act_dither_analysis = QAction(QIcon(dithericon_path), self.tr("Dither Analysis..."), self)
        self.act_dither_analysis.setIconVisibleInMenu(True)
        self.act_dither_analysis.setStatusTip(self.tr("analyze dither offsets from a set of frames or a completed stack run"))
        self.act_dither_analysis.triggered.connect(self._open_dither_analysis)

        self.act_mosaic_master = QAction(QIcon(mosaic_path), self.tr("Mosaic Master..."), self)
        self.act_mosaic_master.setIconVisibleInMenu(True)
        self.act_mosaic_master.setStatusTip(self.tr("Build mosaics from overlapping frames"))
        self.act_mosaic_master.triggered.connect(self._open_mosaic_master)

        self.act_surface_mosaic = QAction(QIcon(surfacemosaic_path), self.tr("Surface Mosaic..."), self)
        self.act_surface_mosaic.setIconVisibleInMenu(True)
        self.act_surface_mosaic.setStatusTip(self.tr("Build lunar/solar/planetary surface mosaics from overlapping panels"))
        self.act_surface_mosaic.triggered.connect(self._open_surface_mosaic)

        self.act_supernova_hunter = QAction(QIcon(supernova_path), self.tr("Supernova / Asteroid Hunter..."), self)
        self.act_supernova_hunter.setIconVisibleInMenu(True)
        self.act_supernova_hunter.setStatusTip(self.tr("Find transients/anomalies across frames"))
        self.act_supernova_hunter.triggered.connect(self._open_supernova_hunter)

        self.act_star_spikes = QAction(QIcon(starspike_path), self.tr("Diffraction Spikes..."), self)
        self.act_star_spikes.setIconVisibleInMenu(True)
        self.act_star_spikes.setStatusTip(self.tr("Add diffraction spikes to detected stars"))
        self.act_star_spikes.triggered.connect(self._open_star_spikes)

        self.act_astrospike = QAction(QIcon(astrospike_path), self.tr("AstroSpike..."), self)
        self.act_astrospike.setIconVisibleInMenu(True)
        self.act_astrospike.setStatusTip(self.tr("Advanced diffraction spikes with halos, flares and rainbow effects"))
        self.act_astrospike.triggered.connect(self._open_astrospike)

        # "&&": a lone & is a menu mnemonic.
        self.act_exo_detector = QAction(QIcon(exoicon_path), self.tr("Variable Stars && Exoplanets..."), self)
        self.act_exo_detector.setIconVisibleInMenu(True)
        self.act_exo_detector.setStatusTip(self.tr(
            "Find variable stars and exoplanet transits in time-series subs"))
        self.act_exo_detector.triggered.connect(self._open_exo_detector)

        self.act_isophote = QAction(QIcon(isophote_path), self.tr("GLIMR -- Isophote Modeler..."), self)
        self.act_isophote.setIconVisibleInMenu(True)
        self.act_isophote.setStatusTip(self.tr("Fit galaxy isophotes and reveal residuals"))
        self.act_isophote.triggered.connect(self._open_isophote)

        self.act_rgb_align = QAction(QIcon(rgbalign_path), self.tr("RGB Align..."), self)
        self.act_rgb_align.setIconVisibleInMenu(True)
        self.act_rgb_align.setStatusTip(self.tr("Align R and B channels to G using astroalign (affine/homography/poly)"))
        self.act_rgb_align.triggered.connect(self._open_rgb_align)

        self.act_finder_chart = QAction(QIcon(finderchart_path), self.tr("Finder Chart..."), self)
        self.act_finder_chart.setIconVisibleInMenu(True)
        self.act_finder_chart.setStatusTip(self.tr("Show a finder chart for the active plate-solved image"))
        self.act_finder_chart.triggered.connect(self._open_finder_chart)

        self.act_atlas = QAction(QIcon(atlas_path), self.tr("Seti Astro Atlas..."), self)
        self.act_atlas.setIconVisibleInMenu(True)
        self.act_atlas.setStatusTip(self.tr("Share this plate-solved image to the SASpro community sky atlas"))
        self.act_atlas.triggered.connect(self._open_atlas)

        self.act_whats_in_my_sky = QAction(QIcon(wims_path), self.tr("What's In My Sky..."), self)
        self.act_whats_in_my_sky.setIconVisibleInMenu(True)
        self.act_whats_in_my_sky.setStatusTip(self.tr("Plan targets by altitude, transit time, and lunar separation"))
        self.act_whats_in_my_sky.triggered.connect(self._open_whats_in_my_sky)

        self.act_wimi = QAction(QIcon(wimi_path), self.tr("What's In My Image..."), self)
        self.act_wimi.setIconVisibleInMenu(True)
        self.act_wimi.setStatusTip(self.tr("Identify objects in a plate-solved frame"))
        self.act_wimi.triggered.connect(self._open_wimi)

        # --- Scripts actions ---
        self.act_add_script = QAction(self.tr("Add Script..."), self)
        self.act_add_script.setStatusTip(self.tr(
            "Add a script (.py file) to this menu. Dropping a .py file on SASpro does the same."))
        self.act_add_script.triggered.connect(self._add_script)

        # lambdas: the script manager is made after these actions
        self.act_script_repositories = QAction(self.tr("Script Repositories..."), self)
        self.act_script_repositories.setStatusTip(self.tr(
            "Install scripts from their creators' repositories and keep them up to date"))
        self.act_script_repositories.triggered.connect(lambda _=False: self.scriptman.open_repositories())

        self.act_publish_scripts = QAction(self.tr("Publish Scripts..."), self)
        self.act_publish_scripts.setStatusTip(self.tr(
            "Make the zip and the .sri file that let other people install and update your script"))
        self.act_publish_scripts.triggered.connect(lambda _=False: self.scriptman.open_publisher())

        self.act_open_scripts_folder = QAction(self.tr("Open Scripts Folder..."), self)
        self.act_open_scripts_folder.setStatusTip(self.tr("Open the SASpro user scripts folder"))
        self.act_open_scripts_folder.triggered.connect(self._open_scripts_folder)

        self.act_reload_scripts = QAction(self.tr("Reload Scripts"), self)
        self.act_reload_scripts.setStatusTip(self.tr("Rescan the scripts folder and reload .py files"))
        self.act_reload_scripts.triggered.connect(self._reload_scripts)

        self.act_create_sample_script = QAction(self.tr("Create Sample Scripts..."), self)
        self.act_create_sample_script.setStatusTip(self.tr("Write a ready-to-edit sample script into the scripts folder"))
        self.act_create_sample_script.triggered.connect(self._create_sample_script)

        self.act_script_editor = QAction(self.tr("Script Editor..."), self)
        self.act_script_editor.setStatusTip(self.tr("Open the built-in script editor"))
        self.act_script_editor.triggered.connect(self._show_script_editor)

        self.act_open_user_scripts_github = QAction(self.tr("Open User Scripts (GoogleDrive)..."), self)
        self.act_open_user_scripts_github.triggered.connect(self._open_user_scripts_github)

        self.act_open_scripts_discord = QAction(self.tr("Open Scripts Forum (Discord)..."), self)
        self.act_open_scripts_discord.triggered.connect(self._open_scripts_discord_forum)

        # --- FITS Header Modifier action ---
        self.act_fits_modifier = QAction(self.tr("FITS Header Modifier..."), self)
        # self.act_fits_modifier.setIcon(QIcon(path_to_icon))  # (optional) icon goes here later
        self.act_fits_modifier.setIconVisibleInMenu(True)
        self.act_fits_modifier.setStatusTip(self.tr("View/Edit FITS headers"))
        self.act_fits_modifier.triggered.connect(self._open_fits_modifier)

        self.act_fits_batch_modifier = QAction(self.tr("FITS Header Batch Modifier..."), self)
        # self.act_fits_modifier.setIcon(QIcon(path_to_icon))  # (optional) icon goes here later
        self.act_fits_batch_modifier.setIconVisibleInMenu(True)
        self.act_fits_batch_modifier.setStatusTip(self.tr("Batch Modify FITS Headers"))
        self.act_fits_batch_modifier.triggered.connect(self._open_fits_batch_modifier)

        self.act_batch_renamer = QAction(self.tr("Batch Rename from FITS..."), self)
        # self.act_batch_renamer.setIcon(QIcon(batch_renamer_icon_path))  # (optional icon)
        self.act_batch_renamer.triggered.connect(self._open_batch_renamer)

        self.act_astrobin_exporter = QAction(self.tr("AstroBin Exporter..."), self)
        # self.act_astrobin_exporter.setIcon(QIcon(astrobin_icon_path))  # optional icon
        self.act_astrobin_exporter.triggered.connect(self._open_astrobin_exporter)

        self.act_batch_convert = QAction(self.tr("Batch Converter..."), self)
        # self.act_batch_convert.setIcon(QIcon("path/to/icon.svg"))  # optional later
        self.act_batch_convert.triggered.connect(self._open_batch_convert)

        self.act_copy_astrometry = QAction(self.tr("Copy Astrometric Solution..."), self)
        self.act_copy_astrometry.triggered.connect(self._open_copy_astrometry)

        self.act_acv_exporter = QAction(self.tr("Astro Catalogue Viewer Exporter..."), self)
        self.act_acv_exporter.setIconVisibleInMenu(True)
        self.act_acv_exporter.setStatusTip(self.tr("Export current view into Astro Catalogue Viewer folders"))
        self.act_acv_exporter.triggered.connect(self._open_acv_exporter)



        # Create Mask
        self.act_create_mask = QAction(QIcon(maskcreate_path), self.tr("Create Mask..."), self)
        self.act_create_mask.setIconVisibleInMenu(True)
        self.act_create_mask.setStatusTip(self.tr("Create a mask from the active image"))
        self.act_create_mask.triggered.connect(self._action_create_mask)

        # --- Masks ---
        self.act_apply_mask = QAction(QIcon(maskapply_path), self.tr("Apply Mask"), self)
        self.act_apply_mask.setStatusTip(self.tr("Apply a mask document to the active image"))
        self.act_apply_mask.triggered.connect(self._apply_mask_menu)

        self.act_remove_mask = QAction(QIcon(maskremove_path), self.tr("Remove Active Mask"), self)
        self.act_remove_mask.setStatusTip(self.tr("Remove the active mask from the active image"))
        self.act_remove_mask.triggered.connect(self._remove_mask_menu)

        self.act_show_mask = QAction(self.tr("Show Mask Overlay"), self)
        self.act_hide_mask = QAction(self.tr("Hide Mask Overlay"), self)
        self.act_show_mask.triggered.connect(self._show_mask_overlay)
        self.act_hide_mask.triggered.connect(self._hide_mask_overlay)

        self.act_invert_mask = QAction(self.tr("Invert Mask"), self)
        self.act_invert_mask.triggered.connect(self._invert_mask)
        self.act_invert_mask.setShortcut("Ctrl+Shift+I")

        self.act_check_updates = QAction(self.tr("Check for Updates..."), self)
        self.act_check_updates.triggered.connect(self.check_for_updates_now)

        self.act_docs = QAction(self.tr("Documentation..."), self)
        self.act_docs.setStatusTip(self.tr(
            "Browse and search every SASpro help page (the online wiki is linked from there)"))
        self.act_docs.triggered.connect(self._open_docs_explorer)

        # Qt6-safe shortcut for Help/Docs (F1)
        try:
            # Qt6 enum lives under StandardKey
            self.act_docs.setShortcut(QKeySequence(QKeySequence.StandardKey.HelpContents))
        except Exception:
            # Fallback works everywhere
            self.act_docs.setShortcut(QKeySequence("F1"))

        self.act_view_bundles = QAction(QIcon(viewbundles_path), self.tr("View Bundles..."), self)
        self.act_view_bundles.setStatusTip(self.tr("Create bundles of views; drop shortcuts to apply to all"))
        self.act_view_bundles.triggered.connect(self._open_view_bundles)

        self.act_function_bundles = QAction(QIcon(functionbundles_path), self.tr("Function Bundles..."), self)
        self.act_function_bundles.setStatusTip(self.tr("Create and run bundles of functions/shortcuts"))
        self.act_function_bundles.triggered.connect(self._open_function_bundles)

        self.act_workflows = QAction(QIcon(workflowassistant_path), self.tr("Workflow Assistant..."), self)
        self.act_workflows.setStatusTip(self.tr("Create and run guided workflows"))
        self.act_workflows.triggered.connect(self._open_workflows)

        self.act_mini_workflows = QAction(QIcon(runworkflow_path), self.tr("Run Workflow..."), self)
        self.act_mini_workflows.setStatusTip(self.tr("Open the compact workflow runner"))
        self.act_mini_workflows.triggered.connect(self._open_mini_workflow)

        self.act_bored = QAction(self.tr("Bored?"), self)
        self.act_bored.setStatusTip(self.tr("Launch a hidden minigame"))
        self.act_bored.setShortcut(QKeySequence("Ctrl+Alt+M"))
        self.act_bored.triggered.connect(self._launch_bored_minigame)
        
        self.act_welcome = QAction(self.tr("Welcome and Setup…"), self)
        self.act_welcome.setStatusTip(self.tr(
            "Install hardware acceleration, the AI models and the Gaia catalogs, or change layout"))
        self.act_welcome.triggered.connect(self._show_welcome)

        self.act_first_steps = QAction(self.tr("First Steps Tour…"), self)
        self.act_first_steps.setStatusTip(self.tr(
            "Walk through a first edit: open an image, Statistical Stretch, Curves"))
        self.act_first_steps.triggered.connect(self._show_first_steps_tour)

        self.act_file_associations = QAction(
            self.tr("File Associations..."), self
        )
        self.act_file_associations.setStatusTip(self.tr(
            "Make SASpro the default handler for astronomy and image files"
        ))
        self.act_file_associations.setToolTip(self.tr(
            "Register .fits, .xisf, and optionally .tif/.psd/RAW to open in SASpro"
        ))
        self.act_file_associations.triggered.connect(
            self._show_file_associations_dialog
        )

        # give each action a stable id and register
        def reg(cid, act):
            act.setProperty("command_id", cid)
            act.setObjectName(cid)  # also becomes default if we ever need it
            self.shortcuts.register_action(cid, act)

        # create manager once MDI exists
        if not hasattr(self, "shortcuts"):
            # self.mdi is your QMdiArea used elsewhere (stat_stretch uses it)
            self.shortcuts = ShortcutManager(self.mdi, self)

        # register whatever you want draggable/launchable
        reg("open",           self.act_open)
        reg("save_as",        self.act_save)
        reg("checkpoint_save", self.act_checkpoint_now)
        reg("export_fits",    self.act_export_fits)
        reg("undo",           self.act_undo)
        reg("redo",           self.act_redo)
        reg("autostretch",    self.act_autostretch)
        reg("zoom_1_1",       self.act_zoom_1_1)
        reg("crop",           self.act_crop)
        reg("histogram",      self.act_histogram)
        reg("stat_stretch",   self.act_stat_stretch)
        reg("star_stretch",   self.act_star_stretch)
        reg("curves",         self.act_curves)
        reg("satchroma", self.act_satchroma)
        reg("ghs",            self.act_ghs)
        reg("blink",          self.act_blink)
        reg("image_compare",  self.act_image_compare)
        reg("ppp",            self.act_ppp)
        reg("nbtorgb",       self.act_nbtorgb)
        reg("freqsep",       self.act_freqsep)
        reg("selective_color", self.act_selective_color)
        reg("selective_lum", self.act_selective_lum)
        reg("narrowband_normalization", self.act_narrowband_normalization)
        reg("contsub",      self.act_contsub)
        reg("narrowband_integration", self.act_narrowband_integration)
        reg("abe",          self.act_abe)
        reg("srgc",         self.act_srgc)
        reg("create_mask",  self.act_create_mask)
        # Unregistered until 2026-12: with no command id, Apply Mask was the
        # one Masks button that could not be moved, hidden or put on Essentials.
        reg("apply_mask",   self.act_apply_mask)
        reg("invert_mask",  self.act_invert_mask)
        reg("remove_mask",  self.act_remove_mask)
        reg("show_mask",    self.act_show_mask)
        reg("hide_mask",    self.act_hide_mask)
        reg("mono_to_rgb",  self.act_mono_to_rgb)
        reg("graxpert", self.act_graxpert)        
        reg("histogram_transform", self.act_hist_transform)
        reg("levels", self.act_hist_transform)
        reg("remove_stars", self.act_remove_stars)
        reg("add_stars", self.act_add_stars)
        reg("pedestal",       self.act_pedestal)
        reg("remove_green",   self.act_remove_green)
        reg("texture_clarity", self.act_texture_clarity)
        reg("background_neutral", self.act_background_neutral)
        reg("white_balance", self.act_white_balance)
        reg("sfcc",    self.act_sfcc)
        reg("sssc",    self.act_sssc)
        reg("nbextract", self.act_nbextract)
        reg("convo", self.act_convo)
        reg("extract_luminance", self.act_extract_luma)
        reg("recombine_luminance", self.act_recombine_luma)
        reg("rgb_extract", self.act_rgb_extract)
        reg("rgb_combine", self.act_rgb_combine)
        reg("blemish_blaster", self.act_blemish)
        reg("banding_blaster", self.act_banding_blaster)
        reg("clone_stamp", self.act_clone_stamp)
        reg("wavescale_hdr", self.act_wavescale_hdr)
        reg("wavescale_dark_enhance", self.act_wavescale_de)
        reg("clahe", self.act_clahe)
        reg("morphology", self.act_morphology)
        reg("pixel_math", self.act_pixelmath)
        reg("signature_insert", self.act_signature) 
        reg("halo_b_gon", self.act_halobgon)
        reg("planetary_stacker", self.act_planetary_stacker)
        reg("multiscale_decomp", self.act_multiscale_decomp)        
        reg("geom_invert",                 self.act_geom_invert)
        reg("geom_flip_horizontal",        self.act_geom_flip_h)
        reg("geom_flip_vertical",          self.act_geom_flip_v)
        reg("geom_rotate_clockwise",       self.act_geom_rot_cw)
        reg("geom_rotate_counterclockwise",self.act_geom_rot_ccw)
        reg("geom_rotate_180",             self.act_geom_rot_180) 
        reg("geom_rotate_any", self.act_geom_rot_any)
        reg("geom_rescale",                self.act_geom_rescale)   
        reg("geom_resize_canvas", self.act_geom_resize_canvas)     
        reg("project_new",  self.act_project_new)
        reg("project_save", self.act_project_save)
        reg("project_load", self.act_project_load)     
        reg("image_combine", self.act_image_combine)
        reg("hdr_composition", self.act_hdr_composition)   
        reg("psf_viewer", self.act_psf_viewer)
        reg("fx", self.act_fx)
        reg("dither_analysis", self.act_dither_analysis)
        reg("plate_solve", self.act_plate_solve)
        reg("cosmetic_correction", self.act_cosmetic_correction)
        reg("unwarp", self.act_unwarp)
        reg("lunar_solver", self.act_lunar_solver)
        reg("planet_maps", self.act_planet_maps)
        reg("magnitude_tool", self.act_magnitude)
        reg("snr_tool", self.act_snr)
        # Its object name was its id already; registered, Essentials and
        # desktop shortcuts take it too.
        reg("gaia_database", self.act_gaia_database)
        reg("star_align", self.act_star_align)
        reg("star_register", self.act_star_register)
        reg("slap", self.act_slap_toolkit)
        reg("mosaic_master", self.act_mosaic_master)
        reg("surface_mosaic", self.act_surface_mosaic)
        reg("image_peeker", self.act_image_peeker)
        reg("live_stacking", self.act_live_stacking)
        reg("quick_stack", self.act_quick_stack)
        reg("stacking_suite", self.act_stacking_suite)
        reg("planet_projection", self.act_planet_projection)
        reg("supernova_hunter", self.act_supernova_hunter)
        reg("flythrough", self.act_flythrough)
        reg("star_spikes", self.act_star_spikes)
        reg("astrospike", self.act_astrospike)
        reg("exo_detector", self.act_exo_detector)
        reg("isophote", self.act_isophote) 
        reg("finder_chart", self.act_finder_chart)
        reg("atlas", self.act_atlas)
        reg("rgb_align", self.act_rgb_align) 
        reg("whats_in_my_sky", self.act_whats_in_my_sky)
        reg("whats_in_my_image", self.act_wimi)
        reg("linear_fit", self.act_linear_fit)
        reg("debayer", self.act_debayer)
        reg("cosmicclarity", self.actCosmicUI)
        reg("cosmic_clarity", self.actCosmicUI)
        reg("cosmicclaritysat", self.actCosmicSat)
        reg("aberrationai", self.actAberrationAI)
        reg("syqontools", self.actSyQonTools)
        reg("rcastro", self.act_rcastro)
        reg("view_bundles", self.act_view_bundles)
        reg("function_bundles", self.act_function_bundles)
        reg("icon_table", self.act_icon_table)
        reg("workflows", self.act_workflows)
        reg("run_workflow", self.act_mini_workflows)
        reg("file_associations", self.act_file_associations)

    def _reset_all_toolbars_to_factory(self):
        """
        Reset to Factory Layout (toolbar right-click menu): the workspace a new
        install starts with. Clears all persisted toolbar membership/order/
        hidden state and rebuilds the toolbars from code, then
        _reset_workspace_to_factory puts back the toolbar rows, the panels
        (all closed, default places), the Gray theme and the built-in
        background.
        """
        if not hasattr(self, "settings"):
            return
        from setiastro.saspro.widgets.action_prompt import Action, ask_action
        choice = ask_action(
            self, self.tr("Reset to Factory Layout"),
            self.tr("Reset the workspace to how a new install starts?\n\n"
                    "\u2022 Toolbars: default icons and icon size, order and positions, nothing hidden.\n"
                    "\u2022 Panels: all closed and back in their default places. Each "
                    "keeps its button on the edge rail.\n"
                    "\u2022 Gray theme, with the built-in SetiAstro background at 20% "
                    "opacity. A custom background image is cleared.\n\n"
                    "Open images, tool settings, presets and shortcuts are not changed."),
            [Action("reset", self.tr("Reset Layout"), "risky",
                    self.tr("The current toolbars, panels, theme and background are not kept."))],
            icon="question")
        if choice != "reset":
            return
        self._apply_factory_layout()

    def _apply_factory_layout(self):
        """Reset to Factory Layout without the question."""
        # 1) Clear global toolbar persistence
        keys_to_clear = [
            "Toolbar/Assignments",
            "Toolbar/HiddenPrev",
            "Toolbar/HiddenMigrationDone",
            "Toolbar/StarStuffSplitDone",
            "Toolbar/AnalysisMoveDone",

            # Per-toolbar order lists
            "Toolbar/View",
            "Toolbar/Functions",
            "Toolbar/Cosmic",
            "Toolbar/Tools",
            "Toolbar/Geometry",
            "Toolbar/StarStuff",
            "Toolbar/Stacking",
            "Toolbar/Masks",
            "Toolbar/WhatsInMy",
            "Toolbar/Bundles",
            "Toolbar/Hidden",
            "Toolbar/EssentialsLinear",
            "Toolbar/EssentialsFinish",
            # The mode itself is kept; switching to All Tools shows them all.
            "Toolbar/FullVisible",
        ]

        for k in keys_to_clear:
            try:
                self.settings.remove(k)
            except Exception:
                pass

        # 2) Clear legacy hidden lists (old system) if they exist
        # (These are the ones like "Toolbar/Tools/Hidden")
        try:
            # brute-force remove known ones
            legacy_hidden = [
                "Toolbar/View/Hidden",
                "Toolbar/Functions/Hidden",
                "Toolbar/Cosmic/Hidden",
                "Toolbar/Tools/Hidden",
                "Toolbar/Geometry/Hidden",
                "Toolbar/StarStuff/Hidden",
                "Toolbar/Masks/Hidden",
                "Toolbar/WhatsInMy/Hidden",
                "Toolbar/Bundles/Hidden",
            ]
            for k in legacy_hidden:
                self.settings.remove(k)
        except Exception:
            pass

        try:
            self.settings.sync()
        except Exception:
            pass

        # 3) Rebuild toolbars from code defaults, at the default icon size (a
        # layout from before 2.0 brings its own back).
        from setiastro.saspro import workspace_layout
        self.settings.setValue(workspace_layout.ICON_SIZE_KEY, workspace_layout.ICON_SIZE_DEFAULT)
        self._rebuild_toolbars()

        # 4) Toolbar rows, panels, theme and background, as on a new install.
        reset_ws = getattr(self, "_reset_workspace_to_factory", None)
        if reset_ws is not None:
            reset_ws()
        # The factory state shows the toolbar set of the mode at startup, which
        # may not be this one. FullVisible is cleared above, so in All Tools
        # every full toolbar comes back. Every toolbar is in code order now.
        self.settings.setValue(self._SWITCH_PLACED_KEY, True)
        self.settings.setValue(self._ESSENTIALS_PLACED_KEY, True)
        self._apply_toolbar_mode(restore_full=True)

    def _rebuild_toolbars(self):
        """Build the toolbars again from code and the saved toolbar settings."""
        # Safest approach: remove existing toolbars and rebuild.
        from setiastro.saspro.shortcuts import DraggableToolBar
        # Detach each old toolbar now, not just deleteLater(): that only runs on
        # the next event-loop pass, and until then the rebuilt toolbars have
        # same-named twins. findChildren() lookups by settings key (the Hidden
        # toolbar, memberships) and restoreState() by object name could pick
        # the old one. The references are kept until Qt deletes them, because
        # this runs from one of these toolbars' own right-click menu.
        retired = []
        for tb in self.findChildren(DraggableToolBar):
            try:
                self.removeToolBar(tb)
                tb.hide()
                tb.setParent(None)
                retired.append(tb)
                tb.deleteLater()
            except Exception:
                pass
        self._retired_toolbars = retired

        # Build fresh
        self._init_toolbar()

        # Optional: ensure Hidden stays hidden
        tb_hidden = self._hidden_toolbar()
        if tb_hidden:
            tb_hidden.setVisible(False)

    def _restore_toolbar_order(self, tb, settings_key: str):
        """
        Restore toolbar action order from QSettings, using command_id/objectName.
        Unknown actions and separators keep their relative order at the end.
        """
        if not hasattr(self, "settings"):
            return

        order = self.settings.value(settings_key, None)
        if not order:
            return

        # QSettings may return QVariantList or str; normalize to Python list[str]
        if isinstance(order, str):
            # if you ever decide to JSON-encode, you could json.loads here
            order = [order]
        try:
            order_list = list(order)
        except Exception:
            return

        actions = list(tb.actions())
        order_list = [str(x) for x in order_list]

        if DIVIDER_SLOT not in order_list:
            # Saved before dividers could be kept (or with none): as before,
            # by rank, and separators (View's) with the unknown items at the end.
            rank = {cid: i for i, cid in enumerate(order_list)}
            big = len(rank) + len(actions) + 10

            indexed = list(enumerate(actions))
            indexed.sort(
                key=lambda pair: (
                    rank.get(toolbar_slot(pair[1]) if not pair[1].isSeparator() else "", big),
                    pair[0],
                )
            )

            tb.clear()
            for _, act in indexed:
                tb.addAction(act)
            return

        # The saved order exactly, dividers ("|") included: separators on the
        # bar are reused for them and made when short; items it doesn't name
        # (new in this version, or a script added since) follow at the end.
        seps = [a for a in actions if a.isSeparator()]
        by_slot = {}
        for a in actions:
            slot = "" if a.isSeparator() else toolbar_slot(a)
            if slot:
                by_slot.setdefault(slot, a)
        placed, used = [], set()
        for slot in order_list:
            if slot == DIVIDER_SLOT:
                if not placed or placed[-1] is not None:   # no two in a row (an item went)
                    placed.append(None)
                continue
            a = by_slot.get(slot)
            if a is not None and id(a) not in used:
                placed.append(a)
                used.add(id(a))
        rest = [a for a in actions if not a.isSeparator() and id(a) not in used]

        tb.clear()
        for item in placed + rest:
            if item is None:
                if seps:
                    tb.addAction(seps.pop(0))
                else:
                    tb.addSeparator()
            else:
                tb.addAction(item)
        for s in seps:                           # no longer wanted
            s.deleteLater()

    def _restore_toolbar_memberships(self):
        """
        Restore which toolbar each action belongs to, based on Toolbar/Assignments.

        We:
          - Read JSON {command_id: settings_key}.
          - Collect all DraggableToolBar instances and their settings keys.
          - Collect all QActions by command_id/objectName.
          - Move each assigned action to its target toolbar.
          - Re-apply per-toolbar ordering via _restore_toolbar_order.
        """
        if not hasattr(self, "settings"):
            return

        try:
            raw = self.settings.value("Toolbar/Assignments", "", type=str) or ""
        except Exception:
            return

        try:
            mapping = json.loads(raw) if raw else {}
        except Exception:
            return

        if not mapping:
            return

        # Gather the full toolbars (the Essentials ones share their actions)
        toolbars: list[DraggableToolBar] = self._full_toolbars()

        tb_by_key: dict[str, DraggableToolBar] = {}
        for tb in toolbars:
            key = getattr(tb, "_settings_key", None)
            if key:
                tb_by_key[str(key)] = tb

        if not tb_by_key:
            return

        # Map command_id → QAction
        from PyQt6.QtGui import QAction
        acts_by_id: dict[str, QAction] = {}
        for act in self.findChildren(QAction):
            cid = act.property("command_id") or act.objectName()
            if cid:
                acts_by_id[str(cid)] = act

        # Move actions to their assigned toolbars
        for cid, key in mapping.items():
            act = acts_by_id.get(str(cid))
            tb  = tb_by_key.get(str(key))
            if not act or not tb:
                continue

            # Remove from any toolbar that currently contains it
            for t in toolbars:
                if act in t.actions():
                    t.removeAction(act)
            # Add to the desired toolbar
            tb.addAction(act)

        # Re-apply per-toolbar order now that memberships are correct
        for tb in toolbars:
            key = getattr(tb, "_settings_key", None)
            if key:
                self._restore_toolbar_order(tb, str(key))

    # Tools that left the Star Stuff toolbar when it split in 1.24.8.
    _STAR_STUFF_MOVED = frozenset({
        "stacking_suite", "live_stacking", "planetary_stacker", "star_align",
        "star_register", "rgb_align", "mosaic_master", "surface_mosaic",
        "star_spikes", "astrospike", "planet_projection", "flythrough",
    })

    def _migrate_star_stuff_split(self):
        """
        One-time, for the 1.24.8 split of Star Stuff into Stacking and Analysis
        (and the spike and 3D tools moving to Functions and Tools).

        Toolbar/Assignments records cross-toolbar drags as {command_id:
        settings_key}, and Analysis kept Star Stuff's key. An entry sending a
        moved tool to Toolbar/StarStuff -- dragged out and back in -- would pin
        it to Analysis instead of its new toolbar, so those entries are
        dropped. Every other assignment, Hidden included, is kept.
        """
        if not hasattr(self, "settings"):
            return
        if self.settings.value("Toolbar/StarStuffSplitDone", False, type=bool):
            return
        try:
            raw = self.settings.value("Toolbar/Assignments", "", type=str) or ""
            mapping = json.loads(raw) if raw else {}
        except Exception:
            mapping = {}
        if isinstance(mapping, dict):
            stale = [cid for cid, key in mapping.items()
                     if cid in self._STAR_STUFF_MOVED and key == "Toolbar/StarStuff"]
            if stale:
                for cid in stale:
                    mapping.pop(cid, None)
                self.settings.setValue("Toolbar/Assignments", json.dumps(mapping))
        self.settings.setValue("Toolbar/StarStuffSplitDone", True)

    # Tools that moved from Tools to Analysis in 2.0.
    _ANALYSIS_MOVED = frozenset({"blink", "magnitude_tool", "snr_tool"})

    def _migrate_analysis_move(self):
        """
        One-time, for the 2.0 move of Blink, Magnitude and Object SNR from Tools
        to Analysis. As in _migrate_star_stuff_split, a saved drag out of Tools
        and back in would pin one of them to Tools, so those entries are
        dropped; a hidden one that came from Tools goes back to Analysis when
        it is shown again. Every other assignment is kept.
        """
        if not hasattr(self, "settings"):
            return
        s = self.settings
        if s.value("Toolbar/AnalysisMoveDone", False, type=bool):
            return

        def _load(key):
            try:
                raw = s.value(key, "", type=str) or ""
                val = json.loads(raw) if raw else {}
            except Exception:
                val = {}
            return val if isinstance(val, dict) else {}

        mapping = _load("Toolbar/Assignments")
        stale = [cid for cid, key in mapping.items()
                 if cid in self._ANALYSIS_MOVED and key == "Toolbar/Tools"]
        if stale:
            for cid in stale:
                mapping.pop(cid, None)
            s.setValue("Toolbar/Assignments", json.dumps(mapping))
        prev = _load("Toolbar/HiddenPrev")
        back = [cid for cid, key in prev.items()
                if cid in self._ANALYSIS_MOVED and key == "Toolbar/Tools"]
        if back:
            for cid in back:
                prev[cid] = "Toolbar/StarStuff"
            s.setValue("Toolbar/HiddenPrev", json.dumps(prev))
        s.setValue("Toolbar/AnalysisMoveDone", True)

    def _hidden_toolbar(self):
        from setiastro.saspro.shortcuts import DraggableToolBar
        for tb in self.findChildren(DraggableToolBar):
            if getattr(tb, "_settings_key", None) == "Toolbar/Hidden" or tb.objectName() == "Hidden":
                return tb
        return None

    def _toolbar_by_settings_key(self, key: str):
        from setiastro.saspro.shortcuts import DraggableToolBar
        for tb in self.findChildren(DraggableToolBar):
            if getattr(tb, "_settings_key", None) == key:
                return tb
        return None

    def _action_cid(self, act):
        return str(act.property("command_id") or act.objectName() or "")

    def _hide_action_to_hidden_toolbar(self, act):
        """
        Move action to the Hidden toolbar, remembering where it came from.
        """
        tb_hidden = self._hidden_toolbar()
        if not tb_hidden:
            return

        cid = self._action_cid(act)
        if not cid:
            return

        # Find current toolbar (if any) and remember it
        cur_tb = self._toolbar_containing_action(act)
        if cur_tb and getattr(cur_tb, "_settings_key", None) and cur_tb is not tb_hidden:
            prev_key = str(cur_tb._settings_key)

            # Persist "previous toolbar" so unhide can restore
            try:
                raw = self.settings.value("Toolbar/HiddenPrev", "", type=str) or ""
            except Exception:
                raw = ""
            try:
                prev = json.loads(raw) if raw else {}
            except Exception:
                prev = {}
            prev[cid] = prev_key
            self.settings.setValue("Toolbar/HiddenPrev", json.dumps(prev))

        # Remove from all full toolbars (not Essentials), add to hidden
        for t in self._full_toolbars():
            if act in t.actions():
                t.removeAction(act)

        tb_hidden.addAction(act)

        # Update assignment mapping so restore works on next launch
        tb_hidden._update_assignment_for_action(act)

        # Persist ordering (optional but nice)
        try:
            tb_hidden._persist_order()
        except Exception:
            pass
        if cur_tb:
            try:
                cur_tb._persist_order()
            except Exception:
                pass

    def _unhide_action_from_hidden_toolbar(self, act):
        """
        Move action out of Hidden toolbar back to its remembered toolbar.
        Falls back to Toolbar/View if missing.
        """
        tb_hidden = self._hidden_toolbar()
        if not tb_hidden:
            return

        cid = self._action_cid(act)
        if not cid:
            return

        # Load prev mapping
        try:
            raw = self.settings.value("Toolbar/HiddenPrev", "", type=str) or ""
        except Exception:
            raw = ""
        try:
            prev = json.loads(raw) if raw else {}
        except Exception:
            prev = {}

        target_key = prev.get(cid) or "Toolbar/View"
        tb_target = self._toolbar_by_settings_key(target_key) or self._toolbar_by_settings_key("Toolbar/View")
        if not tb_target:
            return

        tb_hidden.removeAction(act)
        tb_target.addAction(act)

        # Update assignment mapping
        tb_target._update_assignment_for_action(act)

        # Cleanup prev mapping (optional)
        if cid in prev:
            prev.pop(cid, None)
            self.settings.setValue("Toolbar/HiddenPrev", json.dumps(prev))

        try:
            tb_target._persist_order()
            tb_hidden._persist_order()
        except Exception:
            pass

    def _migrate_old_hidden_sets_to_hidden_toolbar(self):
        """
        One-time migration:
        Old system: per-toolbar QSettings lists at "<ToolbarKey>/Hidden" storing action IDs
        New system: move those actions into the dedicated Hidden toolbar (Toolbar/Hidden)
                    and persist membership via Toolbar/Assignments.
        """
        if not hasattr(self, "settings"):
            return

        # Run once
        if self.settings.value("Toolbar/HiddenMigrationDone", False, type=bool):
            return

        tb_hidden = self._hidden_toolbar()
        if not tb_hidden:
            return

        # If Hidden toolbar already has actions, assume user is already on new system
        # but we still can migrate any remaining old keys.
        # (We won't early-return.)

        for tb in self._full_toolbars():
            k = getattr(tb, "_settings_key", None)
            if not k or str(k) == "Toolbar/Hidden":
                continue

            # Old storage key
            old_key = f"{k}/Hidden"

            # Read old hidden list (Qt backend may return list OR str)
            try:
                raw = self.settings.value(old_key, [], type=list)
            except Exception:
                raw = self.settings.value(old_key, [])  # fallback

            if not raw:
                continue

            if isinstance(raw, str):
                raw_list = [raw]
            else:
                try:
                    raw_list = list(raw)
                except Exception:
                    raw_list = []

            hidden_ids = {str(x) for x in raw_list if str(x).strip()}
            if not hidden_ids:
                # Clear junk so we don’t keep trying
                self.settings.setValue(old_key, [])
                continue

            # Move matching actions into Hidden toolbar. Look on every toolbar:
            # an action can have moved since the list was saved (Star Stuff's
            # tools went to Stacking, Functions and Tools in 1.24.8).
            for act in [a for t in self._full_toolbars()
                        if t is not tb_hidden for a in t.actions()]:
                if act is None or act.isSeparator():
                    continue
                cid = str(act.property("command_id") or act.objectName() or "")
                if cid and cid in hidden_ids:
                    self._hide_action_to_hidden_toolbar(act)

            # Clear old storage so you don't keep re-migrating
            self.settings.setValue(old_key, [])

        # Mark migration complete
        self.settings.setValue("Toolbar/HiddenMigrationDone", True)


    def update_undo_redo_action_labels(self):
        if not hasattr(self, "act_undo"):  # not built yet
            return

        # Always compute against the history root
        doc = self._active_history_doc()

        if doc:
            try:
                can_u = bool(doc.can_undo()) if hasattr(doc, "can_undo") else False
            except Exception:
                can_u = False
            try:
                can_r = bool(doc.can_redo()) if hasattr(doc, "can_redo") else False
            except Exception:
                can_r = False

            undo_name = None
            redo_name = None
            try:
                undo_name = doc.last_undo_name() if hasattr(doc, "last_undo_name") else None
            except Exception:
                pass
            try:
                redo_name = doc.last_redo_name() if hasattr(doc, "last_redo_name") else None
            except Exception:
                pass

            self.act_undo.setText(self.tr("Undo {0}").format(undo_name) if (can_u and undo_name) else self.tr("Undo"))
            self.act_redo.setText(self.tr("Redo {0}").format(redo_name) if (can_r and redo_name) else self.tr("Redo"))

            self.act_undo.setToolTip(self.tr("Nothing to undo") if not can_u else (self.tr("Undo: {0}").format(undo_name) if undo_name else self.tr("Undo last action")))
            self.act_redo.setToolTip(self.tr("Nothing to redo") if not can_r else (self.tr("Redo: {0}").format(redo_name) if redo_name else self.tr("Redo last action")))

            self.act_undo.setStatusTip(self.act_undo.toolTip())
            self.act_redo.setStatusTip(self.act_redo.toolTip())

            self.act_undo.setEnabled(can_u)
            self.act_redo.setEnabled(can_r)
        else:
            # No active doc
            for a, tip in ((self.act_undo, self.tr("Nothing to undo")),
                           (self.act_redo, self.tr("Nothing to redo"))):
                # Normalize label to plain "Undo"/"Redo"
                # (by action identity, not by its text, which may be translated)
                base = self.tr("Undo") if a is self.act_undo else self.tr("Redo")
                a.setText(base)
                a.setToolTip(tip)
                a.setStatusTip(tip)
                a.setEnabled(False)


    def _sync_link_action_state(self):
        g = self._current_group_of_active()
        self.act_link_group.blockSignals(True)
        try:
            self.act_link_group.setChecked(bool(g))
            self.act_link_group.setText(self.tr("Link Pan/Zoom ({0})").format(g) if g else self.tr("Link Pan/Zoom"))
            try:
                if getattr(self, "_link_btn", None):
                    self._link_btn.setText(self.act_link_group.text())
            except Exception:
                pass
        finally:
            self.act_link_group.blockSignals(False)

    def _undo_active(self):
        doc = self._active_history_doc()
        if doc and getattr(doc, "can_undo", lambda: False)():
            # Ensure the correct view is active so Qt routes shortcut focus correctly
            sw = self._subwindow_for_history_doc(doc)
            if sw is not None:
                try:
                    self.mdi.setActiveSubWindow(sw)
                except Exception:
                    pass
            name = doc.undo()
            if name:
                self._log(f"Undo: {name}")
            else:
                self._tell_history_error(doc, self.tr("Undo"))
        # Defer label refresh to end of event loop (lets views repaint first)
        QTimer.singleShot(0, self.update_undo_redo_action_labels)

    def _redo_active(self):
        doc = self._active_history_doc()
        if doc and getattr(doc, "can_redo", lambda: False)():
            sw = self._subwindow_for_history_doc(doc)
            if sw is not None:
                try:
                    self.mdi.setActiveSubWindow(sw)
                except Exception:
                    pass
            name = doc.redo()
            if name:
                self._log(f"Redo: {name}")
            else:
                self._tell_history_error(doc, self.tr("Redo"))
        QTimer.singleShot(0, self.update_undo_redo_action_labels)

    def _tell_history_error(self, doc, title: str):
        """Undo or redo did nothing: say why (ImageDocument.history_error)."""
        why = (getattr(doc, "history_error", None)
               or getattr(getattr(doc, "_parent_doc", None), "history_error", None))
        if why == "unreadable":
            text = self.tr(
                "The stored image of this step could not be read back, so nothing was changed.\n\n"
                "Other steps may still be there: open History Explorer to look at them and restore one.")
        elif why == "not_kept":
            text = self.tr(
                "There was not enough memory to keep the current image, so nothing was changed.\n\n"
                "Close some images and try again.")
        else:
            return
        QMessageBox.warning(self, title, text)

    def _on_undo_storage_trouble(self, info: dict):
        """The undo folder refuses writes (disk full, drive gone). Nothing is
        lost: the images stay in memory. The box does not block the window."""
        old = getattr(self, "_undo_trouble_box", None)
        if old is not None:
            try:
                old.close()
            except RuntimeError:
                pass
        n, size = int(info["count"]), info["bytes"] / 2**30
        free = info.get("free")
        lines = [self.tr("Folder: {0}").format(info["folder"])]
        if free is not None:
            lines.append(self.tr("Free space there: {0} GB").format(f"{free / 2**30:.1f}"))
        lines.append(self.tr("Reason: {0}").format(info["error"]))
        box = QMessageBox(self)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(self.tr("Undo Storage"))
        box.setText(
            self.tr("Undo steps use a lot of memory because they cannot be written to disk.")
            if info["over_limit"] else self.tr("Undo steps cannot be written to disk."))
        box.setInformativeText(
            self.tr("Nothing is lost. The steps not on disk ({0}, {1} GB) are kept in memory, "
                    "and memory use grows with every edit.").format(n, f"{size:.1f}")
            + "\n\n" + "\n".join(lines) + "\n\n"
            + self.tr("Free some space on that drive, then choose Try Again. "
                      "Drop Older Steps keeps the last 5 undo steps of each open image. "
                      "The folder can be changed in Preferences (needs a restart)."))
        again = box.addButton(self.tr("Try Again"), QMessageBox.ButtonRole.AcceptRole)
        drop = box.addButton(self.tr("Drop Older Steps"), QMessageBox.ButtonRole.DestructiveRole)
        keep = box.addButton(self.tr("Keep Going"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(again)
        box.setEscapeButton(keep)

        def _clicked(button):
            from setiastro.saspro.swap_manager import get_swap_manager
            if button is again:
                get_swap_manager().retry_writes()
            elif button is drop:
                dm = getattr(self, "doc_manager", None)
                gone = sum(d.drop_old_undo_steps(keep=5) for d in list(getattr(dm, "_docs", []) or [])
                           if hasattr(d, "drop_old_undo_steps"))
                self._log(f"Dropped {gone} older undo step{'s' if gone != 1 else ''}.")
                get_swap_manager().retry_writes()
                self.update_undo_redo_action_labels()

        box.buttonClicked.connect(_clicked)
        self._undo_trouble_box = box
        box.setModal(False)
        box.show()

    def _refresh_mask_action_states(self):

        active_doc = self._active_doc()

        can_apply = bool(active_doc and self._list_candidate_mask_sources(exclude_doc=active_doc))
        can_remove = bool(active_doc and getattr(active_doc, "active_mask_id", None))

        if hasattr(self, "act_apply_mask"):
            self.act_apply_mask.setEnabled(can_apply)
        if hasattr(self, "act_remove_mask"):
            self.act_remove_mask.setEnabled(can_remove)

        # NEW: enable/disable Invert
        if hasattr(self, "act_invert_mask"):
            self.act_invert_mask.setEnabled(can_remove)

        vw = self._active_view()
        overlay_on = bool(getattr(vw, "show_mask_overlay", False)) if vw else False
        has_mask   = bool(active_doc and getattr(active_doc, "active_mask_id", None))

        if hasattr(self, "act_show_mask"):
            self.act_show_mask.setEnabled(has_mask and not overlay_on)
        if hasattr(self, "act_hide_mask"):
            self.act_hide_mask.setEnabled(has_mask and overlay_on)

    def _style_toggle_toolbutton(self, btn: QToolButton):
        # Make sure the action visually shows "on" state
        btn.setCheckable(True)  # safe even if already
        btn.setStyleSheet("""
            QToolButton { color: #dcdcdc; }
            QToolButton:checked { color: #DAA520; font-weight: 600; }
        """)

    def _show_file_associations_dialog(self):
        """Open the File Associations dialog (Help → File Associations…).

        Registers SASpro as the default handler for astronomy/image file
        types on Windows (HKCU, no admin) and Linux (~/.local/share/applications
        + xdg-mime). On macOS, shows manual steps since the real association
        story is the .app bundle's Info.plist.
        """
        try:
            from setiastro.saspro.file_associations import FileAssociationsDialog
            dlg = FileAssociationsDialog(self)
            dlg.exec()
        except Exception:
            import logging
            logging.exception("Failed to open File Associations dialog")
            try:
                from PyQt6.QtWidgets import QMessageBox
                QMessageBox.warning(
                    self, self.tr("File Associations"),
                    self.tr("Could not open the File Associations dialog. "
                            "See the log for details."),
                )
            except Exception:
                pass