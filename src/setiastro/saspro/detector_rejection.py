"""Drizzle rejection against a median sky projected back onto native samples."""
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import cv2
import numpy as np


def _planes(image):
    return image[..., None] if image.ndim == 2 else image


def _warp(plane, valid, matrix, shape, *, inverse=False):
    """Bilinear interpolation normalized by the available same-colour support."""
    flags = cv2.INTER_LINEAR | (cv2.WARP_INVERSE_MAP if inverse else 0)
    def sample(values):
        return cv2.warpPerspective(values, matrix, shape[::-1], flags=flags)
    support = sample(valid.astype(np.float32))
    total = sample(np.where(valid, plane, 0).astype(np.float32))
    return np.divide(total, support, out=np.full_like(total, np.nan), where=support > 0)


def _strips(paths, shape):
    # Limit the frame-axis median/MAD workspace, including NumPy temporaries.
    h, w, channels = shape
    step = max(1, (32 << 20) // (len(paths) * w * channels * 16))
    for y in range(0, h, step):
        rows = slice(y, min(h, y + step))
        tile = np.empty((len(paths), rows.stop - y, w, channels), np.float32)
        for j, path in enumerate(paths):
            tile[j] = np.load(path, mmap_mode="r")[rows]
        yield rows, tile


def _median(values):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        return np.nanmedian(values, axis=0)


def _sky_model(paths, shape, check, weighted):
    model = np.empty(shape, np.float32)
    variance = np.empty_like(model) if weighted else None
    for rows, values in _strips(paths, shape):
        check()
        center = _median(values)
        count = np.isfinite(values).sum(axis=0)
        center[count < 2] = np.nan
        if weighted:
            sigma = 1.4826 * _median(np.abs(values - center))
            sigma[count == 2] = 0.  # Use the detector noise floor for a pair.
            variance[rows] = np.square(sigma)
        model[rows] = center
    return model, variance


def _weighted_residual(residual, variance, native):
    valid = np.isfinite(residual) & np.isfinite(variance)
    result = np.full_like(residual, np.nan)
    if valid.any():
        centered = residual[valid] - np.median(residual[valid])
        floor = 1.4826 * np.median(np.abs(centered))
        sigma = np.maximum(np.sqrt(variance[valid]), floor)
        sigma = np.maximum(sigma, np.finfo(np.float32).eps * np.abs(native[valid]))
        result[valid] = centered / np.maximum(sigma, np.finfo(np.float32).tiny)
    return result


def _frame_flags(scores, low, high):
    """Two-sided Winsorized clipping of one exposure and one colour."""
    sample = scores[np.isfinite(scores)]
    flags = np.zeros(scores.shape, bool)
    while sample.size > 4:
        center = np.median(sample)
        sigma = sample.std(dtype=np.float64, ddof=1)
        work = sample.copy()
        for _ in range(100):
            np.clip(work, center - 1.5*sigma, center + 1.5*sigma, out=work)
            updated = 1.134 * work.std(dtype=np.float64, ddof=1)
            if abs(updated - sigma) <= .0005 * sigma:
                sigma = updated
                break
            sigma = updated
        # Scores are in units of predicted detector noise.
        sigma = max(1., sigma)
        lower, upper = center - low*sigma, center + high*sigma
        keep = (sample >= lower) & (sample <= upper)
        count = np.count_nonzero(keep)
        if count == sample.size or count < 4:
            break
        flags |= (scores < lower) | (scores > upper)
        sample = sample[keep]
    return flags


def _coordinate_flags(scores, low, high, weighted):
    center = _median(scores)
    delta = scores - center
    sigma = 1.4826 * _median(np.abs(delta))
    # In a noiseless stack the MAD may be exactly zero.
    tolerance = np.finfo(np.float32).eps * np.maximum(1, np.abs(center))
    # Standardized measurements already have a predicted unit noise scale.
    sigma = np.maximum(sigma, 1. if weighted else tolerance)
    return ((delta < -low * sigma) | (delta > high * sigma)) & (
        np.isfinite(scores).sum(axis=0) >= 3)


def rejected_frames(frames, ref_shape, directory, low, high, dilation, check, log, *,
                    clipper=None, frame_weights=None, geometry=None, weighted=True, across_frame=True):
    """Yield the original frame order, masking each native colour independently.

    Pixels equal to zero are missing observations in SASpro's drizzle inputs.
    A residual of zero is a valid measurement. Registered-only frames pass
    through to the existing reference-mask path.
    """
    with TemporaryDirectory(dir=directory, prefix="drizzle-reject-") as scratch:
        root = Path(scratch)
        records = []
        sky_paths = []
        score_paths = []
        detector_shape = None
        for index, image, transform, registered in frames:
            check()
            native = root / f"native-{index}.npy"
            np.save(native, image)
            raw = _planes(image)
            levels = []
            per_colour = geometry(index) if geometry else None
            matrices = [m for m, _ in per_colour] if per_colour else [transform] * raw.shape[2]
            if not registered:
                if detector_shape is None:
                    detector_shape = raw.shape
                if detector_shape != raw.shape:
                    raise ValueError("Detector rejection requires matching native dimensions in each group.")
                sky = np.empty((*ref_shape, raw.shape[2]), np.float32)
                for c in range(raw.shape[2]):
                    plane = raw[..., c]
                    valid = np.isfinite(plane) & (plane != 0)
                    level = np.median(plane[valid]) if valid.any() else 0.
                    levels.append(level)
                    sky[..., c] = _warp(plane - level, valid, matrices[c], ref_shape)
                path = root / f"sky-{index}.npy"
                np.save(path, sky)
                sky_paths.append(path)
            else:
                log(f"Frame {index+1} has only registered pixels; using its integration rejection mask.")
            records.append((index, native, transform, registered, levels, matrices))

        if sky_paths:
            model, variance = _sky_model(sky_paths, (*ref_shape, detector_shape[2]), check, weighted)
            for path in sky_paths:
                path.unlink()
            for index, native, transform, registered, levels, matrices in records:
                if registered:
                    continue
                check()
                raw = _planes(np.load(native, mmap_mode="r"))
                scores = np.empty(detector_shape, np.float32)
                for c, level in enumerate(levels):
                    plane = raw[..., c]
                    sky = model[..., c]
                    prediction = _warp(sky, np.isfinite(sky), matrices[c], raw.shape[:2], inverse=True)
                    valid = np.isfinite(plane) & (plane != 0)
                    residual = np.where(valid, (plane - level) - prediction, np.nan)
                    if weighted:
                        var = variance[..., c]
                        mapped = _warp(var, np.isfinite(var), matrices[c], raw.shape[:2], inverse=True)
                        residual = _weighted_residual(residual, mapped, plane)
                        if across_frame:
                            residual[_frame_flags(residual, low, high)] = np.inf
                    scores[..., c] = residual
                path = root / f"scores-{index}.npy"
                np.save(path, scores)
                score_paths.append(path)
            del raw, plane
            weights = [frame_weights[index] if frame_weights is not None else 1.
                       for index, _, _, registered, _, _ in records if not registered]
            # Store the final flags in the score cache a strip at a time.
            for rows, scores in _strips(score_paths, detector_shape):
                check()
                # Preserve frame-wide flags and exclude them from the coordinate fit.
                pooled = np.isinf(scores)
                scores[pooled] = np.nan
                if clipper is None:
                    flags = _coordinate_flags(scores, low, high, weighted)
                else:
                    finite = np.isfinite(scores)
                    _, clipped = clipper(np.ma.array(scores, mask=~finite), weights)
                    flags = clipped & finite & (finite.sum(axis=0) >= 3)
                flags |= pooled
                for path, mask in zip(score_paths, flags):
                    target = np.load(path, mmap_mode="r+")
                    target[rows] = mask
                    del target

        for index, native, transform, registered, _, _ in records:
            check()
            image = np.load(native)
            if not registered:
                flags = np.load(root / f"scores-{index}.npy").astype(bool)
                if dilation is not None:
                    for c in range(flags.shape[2]):
                        flags[..., c] = cv2.dilate(flags[..., c].astype("uint8"), dilation) != 0
                log(f"Detector rejection: frame {index+1}, {flags.sum()} samples masked.")
                planes = _planes(image)
                planes[flags | ~np.isfinite(planes)] = 0
            yield index, image, transform, registered
