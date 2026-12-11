# src/setiastro/saspro/imageops/starbasedwhitebalance_worker.py
"""The Qt thread that runs star detection for the white balance dialog.
Kept apart from starbasedwhitebalance so the array math there loads without Qt."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from setiastro.saspro.imageops.starbasedwhitebalance import (
    DEFAULT_AUTO_SIGMA_MIN_STARS, DEFAULT_AUTO_SIGMA_LADDER, _to_float01,
    background_neutralize_rgb, auto_rect_50x50, detect_stars_for_wb, build_wb_preview_overlay,
)

from PyQt6.QtCore import QThread, pyqtSignal as _pyqtSignal

class StarDetectionWorker(QThread):
    # overlay (or None if with_overlay=False), count, resolved_threshold
    #   `resolved_threshold` is the σ that was actually used — identical to
    #   the input threshold in manual mode, or the auto-picked value when
    #   `auto_sigma=True`. Dialogs can use it to drive a slider so the user
    #   sees what Auto chose.
    #
    #   `overlay` is None unless the dialog explicitly asked for the preview
    #   via with_overlay=True. The default is cheap-mode (detection only)
    #   because on big RGB frames the overlay autostretch + full-image WB
    #   math dominate the open-time cost and the preview label itself is
    #   too small for the ellipses to be useful anyway.
    # Not "finished": that would shadow QThread.finished, which is the only
    # signal that fires on every exit (a cancelled run returns silently).
    detected = _pyqtSignal(object, int, float)
    failed   = _pyqtSignal(str)

    def __init__(
        self,
        image: np.ndarray,
        threshold: float,
        autostretch: bool,
        parent=None,
        *,
        auto_sigma: bool = False,
        auto_sigma_min_stars: int = DEFAULT_AUTO_SIGMA_MIN_STARS,
        auto_sigma_ladder: Sequence[float] = DEFAULT_AUTO_SIGMA_LADDER,
        with_overlay: bool = False,
        overlay_max_side: Optional[int] = None,
        known_sources: Optional[np.ndarray] = None,
        known_count: int = 0,
        known_sigma: float = 0.0,
    ):
        super().__init__(parent)
        self._image = np.asarray(image, dtype=np.float32)
        self._threshold = float(threshold)
        self._autostretch = bool(autostretch)
        self._cancelled = False
        self._auto_sigma = bool(auto_sigma)
        self._auto_sigma_min_stars = int(auto_sigma_min_stars)
        self._auto_sigma_ladder = tuple(float(x) for x in auto_sigma_ladder)
        self._with_overlay = bool(with_overlay)
        self._overlay_max_side = overlay_max_side
        # Preview-only mode: the stars were already detected on this exact
        # image (the dialog's open-time pass). Rebuild only the neutralized
        # view and draw them -- no second SEP waterfall.
        self._known_sources = known_sources
        self._known_count = int(known_count)
        self._known_sigma = float(known_sigma)
        # What this run detected (or reused), for the dialog to keep.
        self.sources = None
        # Populated by detect_stars_for_wb via on_sigma_resolved as a
        # fallback — the direct return value is used first.
        self._resolved_threshold: float = float(threshold)

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            if self._known_sources is not None:
                # Same neutralization detect_stars_for_wb does (the
                # background box is deterministic), on the same image.
                img = _to_float01(self._image).astype(np.float32, copy=False)
                bg_neutral = background_neutralize_rgb(
                    img, auto_rect_50x50(img)).astype(np.float32, copy=False)
                sources = self._known_sources
                count, used_sigma = self._known_count, self._known_sigma
            else:
                def _on_resolved(sig: float):
                    self._resolved_threshold = float(sig)

                count, used_sigma, sources, bg_neutral = detect_stars_for_wb(
                    self._image,
                    threshold=self._threshold,
                    reuse_cached_sources=False,
                    auto_sigma=self._auto_sigma,
                    auto_sigma_min_stars=self._auto_sigma_min_stars,
                    auto_sigma_ladder=self._auto_sigma_ladder,
                    on_sigma_resolved=_on_resolved,
                )
            self.sources = sources
            if self._cancelled:
                return

            if self._with_overlay:
                overlay = build_wb_preview_overlay(
                    bg_neutral, sources, autostretch=self._autostretch,
                    max_side=self._overlay_max_side,
                )
                if self._cancelled:
                    return
            else:
                overlay = None

            self.detected.emit(overlay, int(count), float(used_sigma))
        except Exception as e:
            if not self._cancelled:
                self.failed.emit(str(e))