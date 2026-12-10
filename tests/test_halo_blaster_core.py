"""Synthetic checks for the Halo Blaster core (pure numpy, no Qt)."""
import math

import numpy as np
import pytest

from setiastro.saspro import halo_blaster_core as hb


def _scene(color=False, seed=1):
    rng = np.random.default_rng(seed)
    H, W = 600, 700
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    bg = 0.05 + 2e-6 * xx
    # halo: soft-edged ellipse centred at (360, 300), a=130 b=110, rotated 20 deg
    cx, cy, a, b, phi = 360.0, 300.0, 130.0, 110.0, math.radians(20)
    c, s = math.cos(phi), math.sin(phi)
    u = ((xx - cx) * c + (yy - cy) * s) / a
    v = ((yy - cy) * c - (xx - cx) * s) / b
    rho = np.hypot(u, v)
    halo = 0.02 * 0.5 * (1 - np.tanh((rho - 1.0) / 0.05)) * (0.7 + 0.3 * rho)
    # star off the halo centre (halos are usually displaced from their star)
    sx, sy = 340.0, 290.0
    d = np.hypot(xx - sx, yy - sy)
    star = 0.6 * (1 + (d / 2.5) ** 2) ** -2.5
    img = bg + halo + star + rng.normal(0, 0.002, size=(H, W))
    truth = bg + star
    if color:
        gains = np.array([1.0, 0.8, 1.3])
        img = (bg + star)[..., None] + halo[..., None] * gains + rng.normal(0, 0.002, size=(H, W, 3))
        truth = np.repeat((bg + star)[..., None], 3, axis=2)
    return np.clip(img, 0, 1).astype(np.float32), truth, (cx, cy, a, b, phi, sx, sy), rho


def _sel(cx, cy, a, b, phi, sx, sy, circular=False):
    sel = hb.HaloSelection()
    sel.circular = circular
    sel.set_bounds(cx - a, cx + a, cy - b, cy + b)
    sel.phi = phi
    sel.set_star_position(sx, sy)
    return sel


def test_selection_roundtrip_and_star_offset():
    sel = _sel(100, 80, 40, 20, math.radians(30), 110, 85)
    assert sel.is_defined()
    assert abs(sel.star_x() - 110) < 1e-9 and abs(sel.star_y() - 85) < 1e-9
    sel2 = hb.HaloSelection.from_dict(sel.to_dict())
    assert sel2.to_dict() == sel.to_dict()
    sel.set_circular(True)
    assert sel.semi_x() == sel.semi_y()


def test_ring_fit_recovers_smooth_profile():
    rho = (np.arange(72) + 0.5) * (2.0 / 72)
    truth = 0.01 * np.exp(-0.5 * (rho / 0.6) ** 2)
    rng = np.random.default_rng(0)
    exc = truth + rng.normal(0, 2e-4, rho.size)
    fit = hb.ring_fit(rho, exc, np.ones_like(rho, bool), np.full(rho.size, 200), 2e-3, 2.0)
    assert fit is not None
    assert np.max(np.abs(fit.evaluate(rho) + fit.offset - truth)) < 1.5e-3


@pytest.mark.parametrize("color", [False, True])
def test_subtract_removes_halo(color):
    img, truth, (cx, cy, a, b, phi, sx, sy), rho = _scene(color)
    sel = _sel(cx, cy, a, b, phi, sx, sy)
    st = hb.HaloSettings(strength=1.0, extent=2.0)
    prof = hb.measure(img, sel, st.extent, st.ring_fit, st.star_model, st.star_radius, st.sharp_rim)
    assert prof is not None and prof.peak > 0.01
    tb = hb.current_table(prof, st)
    out, clamped = hb.apply_correction(img, sel, st, tb)
    assert out.shape == img.shape
    zone = (rho > 0.3) & (rho < 0.9)
    err_before = np.abs(np.mean(img[zone] - truth[zone]))
    err_after = np.abs(np.mean(out[zone] - truth[zone]))
    assert err_after < 0.15 * err_before
    # the star is kept
    sy_i, sx_i = int(sy), int(sx)
    assert out[sy_i, sx_i].mean() > 0.5
    # sky beyond the model is untouched
    far = rho > 3.0
    assert np.allclose(out[far], img[far])


def test_midtones_mode_darkens_halo():
    img, truth, (cx, cy, a, b, phi, sx, sy), rho = _scene()
    sel = _sel(cx, cy, a, b, phi, sx, sy)
    st = hb.HaloSettings(method="midtones", midtones=[0.6], sigma=6.0)
    out, _ = hb.apply_correction(img, sel, st, None)
    zone = rho < 0.8
    assert out[zone].mean() < img[zone].mean()


def test_texture_and_options_run():
    img, truth, (cx, cy, a, b, phi, sx, sy), rho = _scene(color=True)
    sel = _sel(cx, cy, a, b, phi, sx, sy)
    st = hb.HaloSettings(strength=1.0, texture=True, azimuthal=True, tail=0.5, sharp_rim=True,
                         star_protection=True)
    prof = hb.measure(img, sel, st.extent, st.ring_fit, st.star_model, st.star_radius, st.sharp_rim)
    tb = hb.current_table(prof, st)
    assert tb is not None and tb.m_sect is not None
    tex, reason = hb.compute_texture(img, sel, st, tb)
    assert tex is not None, reason
    out, _ = hb.apply_correction(img, sel, st, tb, texture=tex)
    assert np.isfinite(out).all()
    assert hb.describe_profile(prof, st)
    assert hb.history_lines(sel, st, tb, tex)


def test_auto_fit_finds_the_halo():
    img, truth, (cx, cy, a, b, phi, sx, sy), rho = _scene()
    rough = _sel(cx + 15, cy - 10, 115, 115, 0.0, cx, cy)
    res = hb.auto_fit(img, rough)
    assert res["ok"], res["notes"]
    fcx, fcy = (res["L"] + res["R"]) / 2, (res["T"] + res["B"]) / 2
    assert abs(fcx - cx) < 10 and abs(fcy - cy) < 10
    assert abs((res["R"] - res["L"]) / 2 - a) < 20
    assert res["star_x"] is not None and math.hypot(res["star_x"] - sx, res["star_y"] - sy) < 5


# ---------------------------------------------------------------------------
# full star model
# ---------------------------------------------------------------------------
def _star_scene(sx, sy, q=1.0, peak=0.5, hc=None, edge=0.08, halo_r=120, glow=0.0, seed=3):
    rng = np.random.default_rng(seed)
    H, W = 700, 900
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    hcx, hcy = hc if hc else (sx + 25, sy + 10)
    rho = np.hypot(xx - hcx, yy - hcy) / halo_r
    halo = 0.02 * 0.5 * (1 - np.tanh((rho - 1) / edge))
    phi = math.atan2(sy - H / 2, sx - W / 2)
    c, s = math.cos(phi), math.sin(phi)
    u = (xx - sx) * c + (yy - sy) * s
    v = (yy - sy) * c - (xx - sx) * s
    n = np.sqrt(u * u + v * v / q ** 2)
    star = peak * (1 + (n / 2.5) ** 2) ** -3.0 + glow * (1 + (np.hypot(xx - sx, yy - sy) / 45) ** 2) ** -1.5
    img = np.clip(0.05 + halo + star + rng.normal(0, 0.0015, (H, W)), 0, 1).astype(np.float32)
    truth = np.clip(0.05 + star, 0, 1)
    sel = hb.HaloSelection()
    sel.set_bounds(hcx - halo_r, hcx + halo_r, hcy - halo_r, hcy + halo_r)
    sel.set_star_position(sx, sy)
    return img, truth, sel, rho


def _measure(img, sel):
    return hb.measure(img, sel, 2.0, True, True, hb.DEFAULT_STAR_RADIUS, False)


def test_elongated_star_off_axis_gets_its_axis_ratio():
    img, truth, sel, rho = _star_scene(780, 120, q=0.6)
    p = _measure(img, sel)
    assert p.star is not None
    assert abs(p.star["q"] - 0.6) < 0.08


def test_saturated_core_is_left_out_of_the_star_fit():
    img, truth, sel, rho = _star_scene(450, 350, peak=8.0, hc=(480, 360))
    p = _measure(img, sel)
    assert p.star is not None and p.star["saturated_to"] > 1.0
    st = hb.HaloSettings(strength=1.0)
    out, _ = hb.apply_correction(img, sel, st, hb.current_table(p, st))
    z = (rho > 0.2) & (rho < 0.9)
    assert abs(np.mean(out[z] - truth[z])) < 0.05 * abs(np.mean(img[z] - truth[z]))


def test_star_slightly_off_centre_uses_the_recentred_frame():
    img, truth, sel, rho = _star_scene(450, 350, hc=(452, 351))
    p = _measure(img, sel)
    assert p.frame is not None
    st = hb.HaloSettings(strength=1.0)
    tb = hb.current_table(p, st)
    assert tb.frame is not None
    out, _ = hb.apply_correction(img, sel, st, tb)
    z = (rho > 0.2) & (rho < 0.9)
    assert abs(np.mean(out[z] - truth[z])) < 0.05 * abs(np.mean(img[z] - truth[z]))


def test_auto_fit_takes_the_star_glow_out():
    # a halo displaced from a star whose own wide glow dominates the marking
    rng = np.random.default_rng(5)
    H, W = 800, 1000
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    sx, sy, hcx, hcy = 640.0, 300.0, 595.0, 320.0
    rho = np.hypot(xx - hcx, yy - hcy) / 110
    halo = 0.012 * 0.5 * (1 - np.tanh((rho - 1) / 0.15))
    d = np.hypot(xx - sx, yy - sy)
    star = 0.6 * (1 + (d / 2.5) ** 2) ** -3 + 0.03 * (1 + (d / 45) ** 2) ** -1.5
    img = np.clip(0.05 + halo + star + rng.normal(0, 0.0015, (H, W)), 0, 1).astype(np.float32)
    rough = hb.HaloSelection()
    rough.circular = False
    rough.set_bounds(sx - 100, sx + 100, sy - 100, sy + 100)
    rough.set_star_position(sx, sy)
    res = hb.auto_fit(img, rough)
    assert res["ok"], res["notes"]
    assert hb.NOTE_GLOW in res["notes"]
    assert abs((res["L"] + res["R"]) / 2 - hcx) < 8 and abs((res["T"] + res["B"]) / 2 - hcy) < 8
