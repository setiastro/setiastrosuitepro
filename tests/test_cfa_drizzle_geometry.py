import numpy as np

from setiastro.saspro.cfa_drizzle_geometry import bayer_geometry, deposit_colours


def test_match_sparse_bayer_then_deposit_original_sites():
    rng = np.random.default_rng(17)
    yy, xx = np.indices((160, 160))
    pattern = np.array([[0, 1], [1, 2]])[yy % 2, xx % 2]
    stars = rng.uniform(12, 148, (40, 2))
    amplitudes = rng.uniform(5, 40, len(stars))
    rgb = np.zeros((*yy.shape, 3), "f4")
    for c, dx in enumerate([1.7, 0., -2.2]):
        plane = np.ones_like(xx, dtype=float)
        for (x, y), amp in zip(stars, amplitudes):
            plane += amp*np.exp(-((xx-x-dx)**2 + (yy-y)**2)/5.)
        rgb[..., c] = np.where(pattern == c, plane, 0.)
    frame = np.array([[1., 0, 3.], [0, 1., -1.], [0, 0, 1.]])
    messages = []
    geometry = bayer_geometry(rgb, frame, messages.append)
    assert not messages
    for c, correction in enumerate([-1.7, 0., 2.2]):
        np.testing.assert_allclose(geometry[c][0] @ [70., 64., 1.],
                                   [73.+correction, 63., 1.], atol=.25)
    np.testing.assert_allclose([r for _, r in geometry], [1., np.sqrt(.5), 1.])
    signal = np.zeros_like(rgb)
    cover = np.zeros_like(rgb)
    # Isolate one native green site and test the deposited flux and footprint.
    rgb.fill(0)
    rgb[50, 51, 1] = 7.
    deposit_colours(rgb, geometry, signal, cover, 1., .8, 2., 3, .4)
    np.testing.assert_allclose(signal.sum(axis=(0, 1)), [0., 14., 0.], atol=1.e-5)
    np.testing.assert_allclose(cover.sum(axis=(0, 1)), [0., 2., 0.], atol=1.e-5)
