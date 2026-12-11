# tests/tool_layer/test_dialog_apply_detail_group.py
"""
Drive the REAL dialogs of Texture & Clarity, Morphology, Halo-B-Gon, Banding
Blaster, WaveScale HDR and WaveScale Dark Enhancer offscreen, press their own
Apply, and compare with the shared headless path (process_cli TOOLS[...].run):
one undo step, the pre-migration label, the same pixels, the same masked pixels.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
# Never read or write the user's real QSettings.
if "SASPRO_TEST_SANDBOX" not in os.environ:
    _sb = tempfile.mkdtemp(prefix="saspro-dlg-")
    os.environ["SASPRO_TEST_SANDBOX"] = _sb
    for _n in ("config", "data", "cache"):
        os.makedirs(os.path.join(_sb, _n), exist_ok=True)
    os.environ.setdefault("XDG_CONFIG_HOME", os.path.join(_sb, "config"))
    os.environ.setdefault("XDG_DATA_HOME", os.path.join(_sb, "data"))
    os.environ.setdefault("XDG_CACHE_HOME", os.path.join(_sb, "cache"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "tests" / "characterization"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import _watchdog  # noqa: E402

_watchdog.start()

import _support  # noqa: E402

ATOL = 1e-5
MASKS = [False, True, "opacity", "rgb", "u8", "small"]


# What the pre-migration edit recorded beyond step_name / command_id / preset.
EXTRA_META = {"texture_clarity": ("texture_clarity",),
              "banding_blaster": ("banding_blaster", "bit_depth", "is_mono", "masked")}


# ── harness ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def env():
    from setiastro.saspro import process_cli
    app = process_cli._ensure_app()
    return app, process_cli._RunContext.doc_manager()


def _new_doc(dm, label, masked):
    """A document holding the synthetic frame (channels last); optionally with the
    left half of the frame as its active mask."""
    from setiastro.saspro.masks_core import MaskLayer
    img = np.ascontiguousarray(np.moveaxis(_support.synthetic_rgb(), 0, -1))
    doc = dm.open_array(img, {}, label)
    if masked:
        h, w = doc.image.shape[:2]
        m = np.zeros((h, w), np.float32)
        m[:, : w // 2] = 1.0
        m[:, w // 2: w // 2 + 8] = 0.5          # a soft edge: not just 0 and 1
        # The readers differ in how they treat these; each tool keeps its own (pre-migration) one.
        if masked == "rgb":
            m = np.repeat(m[..., None], 3, axis=2) * np.array([1.0, 0.5, 0.2], np.float32)
        elif masked == "u8":
            m = (m * 255).astype(np.uint8)
        elif masked == "small":
            m = np.ascontiguousarray(m[::2, ::2])
        layer = MaskLayer(id="m1", name="half", data=m)
        if masked == "opacity":
            layer.opacity = 0.5
        doc.masks["m1"] = layer
        doc.active_mask_id = "m1"
    return doc


def _headless(dm, tool, preset, masked, want_masks=False):
    from setiastro.saspro import process_cli
    doc = _new_doc(dm, f"hl-{tool}-{masked}", masked)
    t = process_cli.TOOLS[tool]
    ctx = process_cli._RunContext(doc, quiet=True, want_masks=want_masks)
    n0 = len(doc.get_undo_stack())
    t.run(doc, process_cli.build_preset(t, preset, {p.key: None for p in t.params}), ctx)
    return doc, ctx, len(doc.get_undo_stack()) - n0


def _stub(doc):
    from setiastro.saspro import process_cli
    ctx = process_cli._RunContext(doc, quiet=True)
    ctx.stub = process_cli._make_main_stub(ctx)
    return ctx.stub, ctx


def _wait(app, cond, seconds=60.0):
    import time
    from PyQt6.QtTest import QTest
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        if cond():
            return True
        QTest.qWait(20)
    return cond()


def _check_one_step(doc, depth0, name, before):
    assert len(doc.get_undo_stack()) - depth0 == 1, "Apply must push exactly one undo step"
    assert doc.last_undo_name() == name
    assert not np.array_equal(doc.image, before), "Apply changed nothing"
    assert doc.undo()
    assert np.array_equal(doc.image, before), "undo did not restore the image"
    assert doc.redo()


def _run(env, make_dialog, tool, preset, masked, undo_name, set_controls, press):
    """Open the dialog on a fresh document, press its Apply, and compare with the
    headless result of the same preset."""
    app, dm = env
    ref, _ctx, ref_depth = _headless(dm, tool, preset, masked)
    assert ref_depth == 1
    doc = _new_doc(dm, f"dlg-{tool}-{masked}", masked)
    src = np.array(doc.image, copy=True)
    stub, _c = _stub(doc)
    depth0 = len(doc.get_undo_stack())
    dlg = make_dialog(stub, doc)
    if set_controls:
        set_controls(dlg)
    press(dlg, app)
    _check_one_step(doc, depth0, undo_name, src)
    assert np.allclose(doc.image, ref.image, atol=ATOL), \
        f"{tool} dialog differs from headless by {np.abs(doc.image - ref.image).max():.3g}"
    # (the Dark Enhancer dialog's own label differs from the headless one on purpose)
    for k in ("command_id", "preset") + (() if tool == "wavescale_dark_enhance" else ("step_name",)):
        assert doc.metadata.get(k) == ref.metadata.get(k), k
    assert doc.metadata["step_name"] == (undo_name if tool != "wavescale_dark_enhance" else "WaveScale Dark Enhancer")
    for k in EXTRA_META.get(tool, ()):
        assert k in doc.metadata and k in ref.metadata, f"{tool}: the edit no longer records {k!r}"
    if masked:
        assert np.allclose(doc.image[:, -40:], src[:, -40:], atol=ATOL), "protected half changed"
        assert not np.allclose(doc.image[:, :40], src[:, :40], atol=1e-4), "masked half unchanged"
    try:
        dlg.close()
    except Exception:
        pass
    return doc


# ── Texture & Clarity ────────────────────────────────────────────────────────

TC_PRESET = {"t_amt": 0.6, "t_rad": 1.5, "u_amt": 0.5, "u_rad": 2.0, "u_thr": 0.01,
             "c_amt": 0.4, "c_rad": 1.2, "mask_str": 0.8, "dh_amt": 0.3}


@pytest.mark.parametrize("masked", MASKS)
def test_texture_clarity_dialog(env, masked):
    from setiastro.saspro.texture_clarity import TextureClarityDialog
    _run(env, lambda stub, doc: TextureClarityDialog(stub, doc, preset=TC_PRESET),
         "texture_clarity", TC_PRESET, masked, "Texture and Clarity", None,
         lambda dlg, app: dlg.btn_apply.click())
# ── Morphology ───────────────────────────────────────────────────────────────

MORPH = {"operation": "dilation", "kernel": 5, "iterations": 2}


@pytest.mark.parametrize("masked", MASKS)
def test_morphology_dialog(env, masked):
    from setiastro.saspro.morphology import MorphologyDialogPro

    def press(dlg, app):
        # the dialog re-seeds from the active document after Apply; Apply must have run once
        dlg._apply()

    _run(env, lambda stub, doc: MorphologyDialogPro(stub, doc, initial=MORPH),
         "morphology", MORPH, masked, "Morphology", None, press)


# ── Halo-B-Gon ───────────────────────────────────────────────────────────────

HALO = {"reduction": 2, "linear": True}


@pytest.mark.parametrize("masked", MASKS)
def test_halo_b_gon_dialog(env, masked):
    from setiastro.saspro.halobgon import HaloBGonDialogPro

    def controls(dlg):
        dlg.seed_from_preset(HALO)

    _run(env, lambda stub, doc: HaloBGonDialogPro(stub, doc), "halo_b_gon", HALO, masked,
         "Halo-B-Gon", controls, lambda dlg, app: dlg._apply())


# ── Banding Blaster ──────────────────────────────────────────────────────────

BAND = {"direction": "vertical", "amount": 1.5, "protect_highlights": True, "sigma": 1.2}


@pytest.mark.parametrize("masked", MASKS)
def test_banding_blaster_dialog(env, masked):
    from setiastro.saspro.banding_blaster import BandingBlasterDialog

    _run(env, lambda stub, doc: BandingBlasterDialog(stub, doc), "banding_blaster", BAND,
         masked, "Banding Blaster", lambda dlg: dlg.seed_from_preset(BAND),
         lambda dlg, app: dlg.btn_apply.click())


# ── WaveScale HDR / Dark Enhancer ────────────────────────────────────────────

HDR = {"n_scales": 4, "compression_factor": 2.0, "mask_gamma": 3.0, "amount": 0.8}
DSE = {"n_scales": 4, "boost_factor": 3.0, "mask_gamma": 1.5, "iterations": 1, "amount": 0.9}


def _preview_then_apply(dlg, app):
    dlg._start_preview()
    assert _wait(app, lambda: dlg.btn_apply.isEnabled()), "preview did not finish in 60 s"
    dlg.btn_apply.click()


@pytest.mark.parametrize("masked", MASKS)
def test_wavescale_hdr_dialog(env, masked):
    from setiastro.saspro.wavescale_hdr import WaveScaleHDRDialogPro
    _run(env, lambda stub, doc: WaveScaleHDRDialogPro(stub, doc), "wavescale_hdr", HDR, masked,
         "WaveScale HDR", lambda dlg: dlg.apply_preset(HDR), _preview_then_apply)


@pytest.mark.parametrize("masked", MASKS)
def test_wavescale_dark_enhance_dialog(env, masked):
    from setiastro.saspro.wavescalede import WaveScaleDarkEnhancerDialogPro
    # the dialog's own label is "WaveScale Dark Enhancer"; the headless label is "... Enhance"
    _run(env, lambda stub, doc: WaveScaleDarkEnhancerDialogPro(stub, doc),
         "wavescale_dark_enhance", DSE, masked, "WaveScale Dark Enhancer",
         lambda dlg: dlg.seed_from_preset(DSE),
         _preview_then_apply)


# ── masks the wavescale tools hand back ──────────────────────────────────────

@pytest.mark.parametrize("tool,preset", [("wavescale_hdr", HDR), ("wavescale_dark_enhance", DSE)])
@pytest.mark.parametrize("masked", MASKS)
def test_wavescale_mask_is_produced(env, tool, preset, masked):
    _, dm = env
    doc, ctx, depth = _headless(dm, tool, preset, masked, want_masks=True)
    assert depth == 1
    assert ctx.masks is not None and len(ctx.masks) == 1
    m = ctx.masks[0]
    h, w = doc.image.shape[:2]
    assert m.shape == (h, w) and m.dtype == np.float32 and np.isfinite(m).all()
    assert 0.0 <= float(m.min()) and float(m.max()) <= 1.0 and float(m.max()) > 0.0
    if masked:
        assert float(m[:, -40:].max()) == 0.0, "the active mask must be multiplied into the saved mask"
    else:
        assert float(m[:, -40:].max()) > 0.0
# ── tools that keep their own mask reader ────────────────────────────────────

@pytest.mark.parametrize("masked", MASKS[1:])
def test_banding_blaster_uses_its_own_mask_reader(env, masked):
    """Opacity ignored, an RGB mask averaged, a small mask nearest-resized: as the
    preview shows it and as the tool did before the migration."""
    from setiastro.saspro.banding_blaster import reduce_banding
    from setiastro.saspro.widgets.image_utils import blend_with_mask, extract_mask_resized
    _, dm = env
    doc, _c, depth = _headless(dm, "banding_blaster", BAND, masked)
    ref = _new_doc(dm, "ref", masked)
    src = np.clip(ref.image, 0, 1)
    m = extract_mask_resized(ref, *src.shape[:2])
    out = reduce_banding(src, amount=BAND["amount"], protect_highlights=True,
                         sigma=BAND["sigma"], direction=BAND["direction"])
    assert depth == 1
    assert np.allclose(doc.image, blend_with_mask(src, out, m), atol=ATOL)


@pytest.mark.parametrize("masked", MASKS[1:])
def test_halo_b_gon_uses_its_own_mask_reader(env, masked):
    from setiastro.saspro.halobgon import _doc_active_mask, compute_halo_b_gon
    _, dm = env
    doc, _c, depth = _headless(dm, "halo_b_gon", HALO, masked)
    ref = _new_doc(dm, "ref", masked)
    src = np.asarray(ref.image, np.float32)
    m = _doc_active_mask(ref, src.shape[:2])[..., None]
    out = compute_halo_b_gon(src, reduction_level=HALO["reduction"], is_linear=HALO["linear"])
    assert depth == 1
    assert np.allclose(doc.image, np.clip(out * m + src * (1 - m), 0, 1), atol=ATOL)


def test_halo_b_gon_headless_call_from_the_window_leaves_replay_and_autostretch_alone(env):
    """apply_halo_b_gon_to_doc(main, ...) is what the window's headless paths call: as on dev it
    must not switch off the view's autostretch nor add a replay entry (the caller records it)."""
    from setiastro.saspro.halobgon import apply_halo_b_gon_to_doc
    _, dm = env
    doc = _new_doc(dm, "hl-halo-main", False)

    class _View:
        autostretch_enabled = True

        def set_autostretch(self, on):
            self.autostretch_enabled = bool(on)

    class _Sub:
        def __init__(self, v):
            self._v = v

        def widget(self):
            return self._v

    class _Mdi:
        def __init__(self, v):
            self._s = _Sub(v)

        def activeSubWindow(self):
            return self._s

    class _Main:
        def __init__(self, v):
            self.mdi = _Mdi(v)
            self.remembered = []
            self.logged = []

        def remember_last_headless_command(self, **kw):
            self.remembered.append(kw)

        def _log(self, msg):
            self.logged.append(msg)

    view = _View()
    main = _Main(view)
    depth0 = len(doc.get_undo_stack())
    apply_halo_b_gon_to_doc(main, doc, dict(HALO))
    assert len(doc.get_undo_stack()) == depth0 + 1
    assert main.remembered == []
    assert view.autostretch_enabled is True
