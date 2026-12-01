import numpy as np

from setiastro.saspro.detector_rejection import _warp, rejected_frames


def run(frames, directory):
    return list(rejected_frames(frames, frames[0][1].shape[:2], directory, 3, 3, None,
                                lambda: None, lambda message: None))


def test_rejects_native_sample_at_fixed_detector_coordinate(tmp_path):
    y, x = np.mgrid[:24, :32]
    frames = []
    for j, dx in enumerate([0, .5, 1, 1.5, 2]):
        h = np.eye(3)
        h[0, 2] = dx
        plane = (100 + .7 * (x + dx) + y + j).astype("f4")
        image = np.stack([plane.copy(), plane.copy(), plane.copy()], axis=-1)
        if j == 1:
            image[12, 15, 0] += 20
        frames.append((j, image, h, False))
    # A registered-only fallback cannot enter the native-coordinate population.
    frames.append((5, frames[0][1], np.eye(3), True))
    output = run(frames, tmp_path)
    assert output[1][1][12, 15, 0] == 0
    np.testing.assert_equal(output[1][1][12, 15, 1:], frames[1][1][12, 15, 1:])
    np.testing.assert_equal(output[-1][1], frames[-1][1])
    assert all(np.all(out[1][6:-6, 6:-6, 1:] != 0) for out in output)
    assert not list(tmp_path.iterdir())


def test_blot_renormalizes_partial_coverage():
    plane = np.full((12, 14), 10., "f4")
    plane[:, 5] = np.nan
    h = np.eye(3)
    h[0, 2] = .5
    out = _warp(plane, np.isfinite(plane), h, plane.shape, inverse=True)
    assert out[6, 5] == 10.


def test_integration_clipper_distinguishes_a_perfect_fit_from_missing_data():
    from setiastro.saspro.stacking_suite import winsorized_sigma_clip_weighted_np
    raw = np.array([0., 0., 0., 50., np.nan], "f4").reshape(-1, 1, 1, 1)
    _, rejected = winsorized_sigma_clip_weighted_np(np.ma.masked_invalid(raw), np.ones(5))
    np.testing.assert_equal(rejected.ravel(), [False, False, False, True, True])
    # A zero-valued intensity still means missing data in ordinary integration.
    _, rejected = winsorized_sigma_clip_weighted_np(raw, np.ones(5))
    np.testing.assert_equal(rejected.ravel(), [True, True, True, False, True])


def test_sky_variance_and_detector_noise_floor(tmp_path):
    from setiastro.saspro.detector_rejection import _sky_model, _weighted_residual

    paths = []
    for i in range(-2, 3):
        path = tmp_path / f"sky{i}.npy"
        np.save(path, np.array([[[i], [10*i]]], dtype="f4"))
        paths.append(path)
    _, variance = _sky_model(paths, (1, 2, 1), lambda: None, weighted=True)
    np.testing.assert_allclose(variance.ravel(), np.square([1.4826, 14.826]), rtol=1e-6)
    residual = np.array([11., 9., 10., 9., 11., 110., 110., np.nan], "f4")
    var = np.array([0., 0., 0., 0., 0., 1., 100., 4.], "f4")
    score = _weighted_residual(residual, var, np.ones_like(var))
    np.testing.assert_allclose(score[5:7], [99/2.9652, 9.9], rtol=1e-5)
    assert np.isnan(score[-1])


def test_frame_pass_catches_a_repeat_defect_in_a_dithered_cfa_stack(tmp_path):
    yy, xx = np.indices((40, 40))
    colors = np.array([[0, 1], [1, 2]])[yy % 2, xx % 2]
    frames = []
    for i in range(7):
        h = np.eye(3)
        h[0, 2] = 2*i
        rgb = np.where(colors[..., None] == np.arange(3), [100., 150., 90.], 0.).astype("f4")
        rgb[18, 18, 0] += 10
        rgb[19, 19, 2] -= 10
        frames.append((i, rgb, h, False))
    for pool in (False, True):
        for _, raw, _, _ in rejected_frames(frames, colors.shape, tmp_path, 3, 3, None,
                                             lambda: None, lambda _: None, across_frame=pool):
            assert (raw[18, 18, 0] == 0) == pool
            assert (raw[19, 19, 2] == 0) == pool
            assert raw[18, 19, 1] == 150
