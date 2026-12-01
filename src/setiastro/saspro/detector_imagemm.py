"""ImageMM refinement using accepted native samples and full detector footprints."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter

from .legacy.numba_utils import _drop_quad_proj, _quad_cell_overlap


@njit(cache=True)
def project_footprints(matrix, scale, valid, sky, detector, transpose):
    """Gather sky averages or scatter detector terms with the identical area kernel.

    The last dimension holds one prediction or both MM update terms. A partial
    or degenerate pixel has no observation. Boundaries follow SASpro drizzle's
    output cells [i, i+1] and the unshrunk native pixel corners.
    """
    height, width = sky.shape[:2]
    qx, qy = np.empty(4), np.empty(4)
    for y in range(valid.shape[0]):
        for x in range(valid.shape[1]):
            if not valid[y, x]:
                continue
            area = _drop_quad_proj(matrix, x, y, .5, scale, qx, qy)
            if (not np.isfinite(area) or area < 1.e-10 or qx.min() < 0 or qy.min() < 0
                    or qx.max() > width or qy.max() > height):
                valid[y, x] = False
                continue
            for j in range(int(np.floor(qy.min())), int(np.ceil(qy.max()))):
                for i in range(int(np.floor(qx.min())), int(np.ceil(qx.max()))):
                    fraction = _quad_cell_overlap(qx, qy, i, j) / area
                    if fraction <= 0:
                        continue
                    for k in range(sky.shape[2]):
                        if transpose:
                            sky[j, i, k] += fraction * detector[y, x, k]
                        else:
                            detector[y, x, k] += fraction * sky[j, i, k]


@dataclass
class Observation:
    path: Path
    matrices: list
    weight: float
    sigmas: list
    variances: list


def _noise_variance(plane, valid, step):
    # Second differences remove linear sky gradients. Bayer sites two pixels
    # apart in a row have the same colour, including both green phases.
    keep = valid[:, 2*step:] & valid[:, step:-step] & valid[:, :-2*step]
    if not keep.any():
        return 0.
    diff = plane[:, 2*step:][keep] - 2*plane[:, step:-step][keep] + plane[:, :-2*step][keep]
    mad = np.median(np.abs(diff - np.median(diff)))
    return float((1.4826 * mad)**2 / 6.)


def cache_observation(path, image, matrices, weight, scale, sparse, log):
    from .mfdeconv import _estimate_fwhm_from_image
    from .cfa_drizzle_geometry import _centroid_image

    planes = image[..., None] if image.ndim == 2 else image
    sigmas, variances = [], []
    for c in range(planes.shape[-1]):
        plane = planes[..., c]
        valid = np.isfinite(plane) & (plane != 0)
        proxy = _centroid_image(plane) if sparse else np.where(valid, plane, 0.)
        measured = _estimate_fwhm_from_image(proxy)
        if np.isfinite(measured) and 0 < measured <= 100:
            # Remove the native pixel response and any smoothing used only for
            # star detection before applying the full pixel footprint explicitly.
            variance = (measured / 2.35482)**2 - 1/12 - (1.2**2 if sparse else 0.)
            sigma = scale * np.sqrt(max(0., variance))
        else:
            sigma = 3. / 2.35482  # Siril fallback FWHM, in output pixels
            log(f"ImageMM: using a 3-pixel fallback FWHM for {path.stem}, channel {c+1}.")
        sigmas.append(sigma)
        variances.append(_noise_variance(plane, valid, 2 if sparse else 1))
    np.save(path, planes.astype("f4", copy=False))
    return Observation(path, matrices, weight, sigmas, variances)


def refine(seed, coverage, observations, scale, *, iterations, minimum, kappa,
           strength, delta, noise_map, protect_stars, check, log):
    """Solve one positive multiplicative update per colour in the seed grid."""
    if not observations:
        raise ValueError("Detector ImageMM needs accepted unregistered samples.")
    planes = seed[..., None] if seed.ndim == 2 else seed
    cov = coverage[..., None] if coverage.ndim == 2 else coverage
    result = planes.copy()
    update = np.ones(planes.shape[:2], bool)
    for c in range(planes.shape[-1]):
        weights = cov[..., c]
        positive = weights > 0
        if not positive.any():
            return seed.copy()
        update &= positive & (weights >= .2 * np.mean(weights[positive], dtype=np.float64))
    update[[0, -1], :] = False
    update[:, [0, -1]] = False

    for c in range(planes.shape[2]):
        base = planes[..., c]
        pedestal = max(0., -float(base.min()))
        for obs in observations:
            check()
            plane = np.load(obs.path, mmap_mode="r")[..., c]
            valid = np.isfinite(plane) & (plane != 0)
            dummy = np.zeros((*plane.shape, 1), "f4")
            project_footprints(obs.matrices[c], scale, valid, base[..., None], dummy, False)
            pedestal = max(pedestal, -float(np.min(plane, where=valid, initial=np.inf)))
        pedestal += 1.e-7
        estimate = base + pedestal
        floor = np.zeros_like(base)
        if protect_stars:
            detail = base - gaussian_filter(base, 1.)
            cores = (base > 0) & (detail > 3*np.sqrt(np.mean(detail**2)))
            floor[cores] = .5 * estimate[cores]
        for iteration in range(1, iterations + 1):
            sums = np.zeros((*base.shape, 2), "f4")
            for obs in observations:
                check()
                plane = np.load(obs.path, mmap_mode="r")[..., c]
                valid = np.isfinite(plane) & (plane != 0)
                sigma = obs.sigmas[c]
                blurred = gaussian_filter(estimate, sigma, mode="reflect")
                prediction = np.zeros((*plane.shape, 1), "f4")
                project_footprints(obs.matrices[c], scale, valid, blurred[..., None], prediction, False)
                pred = prediction[..., 0]
                if not valid.any():
                    continue
                residual = np.zeros_like(pred)
                residual[valid] = plane[valid] - (pred[valid] - pedestal)
                var = max(np.mean(np.square(residual[valid]), dtype=np.float64), obs.variances[c], 1.e-12)
                weight = valid.astype("f4") * obs.weight
                if strength:
                    cutoff = -delta*np.sqrt(var) if delta < 0 else delta
                    robust = np.minimum(1., cutoff / np.maximum(np.abs(residual), 1.e-20))
                    weight *= 1. - strength * (1. - robust)
                if noise_map:
                    native_sigma = sigma / scale
                    local = gaussian_filter(residual**2, native_sigma)
                    support = gaussian_filter(valid.astype("f4"), native_sigma)
                    local /= np.maximum(support, 1.e-20)
                    weight /= np.maximum(local, max(.1*var, obs.variances[c]))
                elif obs.variances[c] > 0:
                    weight /= obs.variances[c]
                terms = np.zeros((*plane.shape, 2), "f4")
                terms[..., 0][valid] = weight[valid] * (plane[valid] + pedestal)
                terms[..., 1] = weight * pred
                back = np.zeros_like(sums)
                project_footprints(obs.matrices[c], scale, valid, back, terms, True)
                sums += gaussian_filter(back, (sigma, sigma, 0.), mode="reflect")
            num, den = sums[..., 0], sums[..., 1]
            ratio = np.divide(num, den, out=np.ones_like(base), where=den > 1.e-20)
            next_estimate = np.maximum(estimate * np.clip(ratio, 1/kappa, kappa), floor)
            change = (np.abs(next_estimate[update] - estimate[update]).sum(dtype=np.float64)
                      / max(estimate[update].sum(dtype=np.float64), 1.e-20))
            if not np.isfinite(change):
                raise ValueError("Non-finite detector ImageMM update.")
            estimate[update] = next_estimate[update]
            log(f"Detector ImageMM channel {c+1}, iteration {iteration}, relative change {change:.5g}")
            if iteration >= minimum and change <= .0005:
                break
        result[..., c][update] = estimate[update] - pedestal
    return result[..., 0] if seed.ndim == 2 else result
