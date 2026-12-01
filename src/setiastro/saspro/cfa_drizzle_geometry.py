"""Measure colour registration from Bayer sites and deposit the original samples."""
import cv2
import numpy as np

from . import astroalign


def _centroid_image(plane):
    valid = np.isfinite(plane) & (plane != 0)
    # Normalized smoothing fills the holes in just this colour for star matching.
    weight = cv2.GaussianBlur(valid.astype("f4"), (0, 0), 1.2)
    signal = cv2.GaussianBlur(np.where(valid, plane, 0).astype("f4"), (0, 0), 1.2)
    return np.divide(signal, weight, out=np.zeros_like(signal), where=weight > 1.e-6)


def bayer_geometry(rgb, frame_matrix, log):
    """Return raw-to-reference matrices and relative drop widths in RGB order."""
    green = _centroid_image(rgb[..., 1])
    matrices = [frame_matrix] * 3
    for c in (0, 2):
        try:
            _, (src, dst) = astroalign.find_transform(
                _centroid_image(rgb[..., c]), green, detector="sep", max_control_points=100)
            local, keep = cv2.estimateAffine2D(src, dst, ransacReprojThreshold=1.5)
            if local is None or keep.sum() < 6 or not np.isfinite(local).all():
                raise ValueError("fewer than six reliable star matches")
            matrices[c] = frame_matrix @ np.vstack((local, [0, 0, 1]))
        except (ValueError, astroalign.MaxIterError, cv2.error) as exc:
            log(f"CFA drizzle: using frame registration for {'RGB'[c]} ({exc}).")
    # A Bayer cell has two green sites and one each of red and blue.
    # Equalize expected covered area: density * width² is constant.
    return list(zip(matrices, (1., np.sqrt(.5), 1.)))


def deposit_colours(image, geometry, science, coverage, scale, width, weight, kernel, sigma):
    from .legacy.numba_utils import drizzle_deposit_kernel_mono_proj

    for c, (matrix, ratio) in enumerate(geometry):
        plane = image if image.ndim == 2 else image[..., c]
        target = science if science.ndim == 2 else science[..., c]
        support = coverage if coverage.ndim == 2 else coverage[..., c]
        drizzle_deposit_kernel_mono_proj(plane, matrix, target, support, scale,
                                         width * ratio, weight, kernel, sigma * ratio)
