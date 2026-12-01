import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from setiastro.saspro.detector_imagemm import Observation, project_footprints, refine


@pytest.mark.parametrize("mirror", [False, True])
def test_full_projective_pixel_and_adjoint(mirror):
    rng = np.random.default_rng(731)
    matrix = np.array([[.98, -.1, 2.3], [.13, .97, 1.2], [.001, .002, 1.]])
    if mirror:
        matrix = matrix @ np.array([[-1., 0., 15.], [0., 1., 0.], [0., 0., 1.]])
    sky = rng.random((23, 30, 1)).astype("f4")
    det = rng.normal(size=(18, 19, 1)).astype("f4")
    valid = rng.random(det.shape[:2]) > .2
    prediction = np.zeros_like(det)
    project_footprints(matrix, 1.8, valid, sky, prediction, False)
    back = np.zeros_like(sky)
    project_footprints(matrix, 1.8, valid, back, det, True)
    assert np.vdot(prediction, det) == pytest.approx(np.vdot(sky, back), abs=3.e-5)
    prediction.fill(0)
    project_footprints(matrix, 1.8, valid, np.ones_like(sky), prediction, False)
    np.testing.assert_allclose(prediction[..., 0][valid], 1., atol=1.e-6)
    assert valid.any() and not valid[-1].any()


def test_detector_update_improves_native_fit_and_holds_weak_seed(tmp_path):
    yy, xx = np.indices((48, 48))
    sky = (.1 + np.exp(-((xx-24.5)**2 + (yy-25.)**2)/4.)).astype("f4")
    seed = gaussian_filter(sky, 1.6)
    coverage = np.ones_like(seed)
    coverage[24, 24] = .05
    observations = []
    for j, dx in enumerate([.2, .55, .87]):
        matrix = np.array([[1., 0., dx], [0., 1., .5], [0., 0., 1.]])
        det = np.zeros((24, 24, 1), "f4")
        valid = np.ones(det.shape[:2], bool)
        project_footprints(matrix, 2., valid, gaussian_filter(sky, 1.)[..., None], det, False)
        det[2, 3] = np.nan
        path = tmp_path / f"{j}.npy"
        np.save(path, det)
        observations.append(Observation(path, [matrix], 1., [1.], [1.e-5]))
    result = refine(seed, coverage, observations, 2., iterations=6, minimum=3,
                    kappa=1.3, strength=.5, delta=-2., noise_map=True, protect_stars=True,
                    check=lambda: None, log=lambda msg: None)
    assert np.isfinite(result).all()
    assert np.linalg.norm(result-sky) < np.linalg.norm(seed-sky)
    assert result[24, 24] == seed[24, 24]
    np.testing.assert_equal(result[[0, -1], :], seed[[0, -1], :])
