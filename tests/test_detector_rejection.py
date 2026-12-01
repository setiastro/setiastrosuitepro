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
