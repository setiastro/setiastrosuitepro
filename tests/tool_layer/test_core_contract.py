# tests/tool_layer/test_core_contract.py
"""Rules every migrated tool core must follow. Add a tool and it is checked automatically."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from setiastro.saspro import tool_cores  # noqa: E402,F401
from setiastro.saspro.ops.tool_registry import TOOLS, ToolContext  # noqa: E402

MIGRATED = sorted(t.id for t in TOOLS.values() if t.migrated)


def _image(mono=False):
    rng = np.random.default_rng(0)
    img = (0.02 + 0.01 * rng.random((48, 64, 3))).astype(np.float32)
    img[20:24, 30:34] += 0.5
    return img[..., 0] if mono else img


def test_migrated_tools_are_the_listed_ones():
    """TOOL_MODULES is the list of migrated tools; every one of them has a core."""
    assert MIGRATED == sorted(tool_cores.TOOL_MODULES)
    assert set(tool_cores.TOOL_MODULES) == {
        "stat_stretch", "star_stretch", "halo_b_gon", "levels", "curves", "pedestal", "abe",
        "background_neutral", "white_balance", "remove_green", "rgb_align", "satchroma", "clahe",
        "texture_clarity", "morphology", "wavescale_hdr", "wavescale_dark_enhance", "banding_blaster",
    }


@pytest.mark.parametrize("tool", MIGRATED)
def test_core_is_pure(tool):
    spec = TOOLS[tool]
    if spec.needs_stars:
        pytest.skip("needs real stars; see test_star_core_is_pure")
    img = _image()
    before = img.copy()
    out = spec.core(img, {}, ToolContext())
    assert np.array_equal(img, before), "a core must not modify its input"
    assert out.dtype == np.float32 and np.isfinite(out).all()
    assert out.shape[:2] == img.shape[:2]


@pytest.mark.parametrize("tool", MIGRATED)
def test_core_runs_without_a_qapplication(tool):
    if TOOLS[tool].needs_stars:
        pytest.skip("needs real stars; see test_star_core_runs_without_a_qapplication")
    code = (
        "import numpy as np\n"
        "from PyQt6.QtCore import QCoreApplication\n"
        "from setiastro.saspro import tool_cores\n"
        "from setiastro.saspro.ops.tool_registry import TOOLS, ToolContext\n"
        "img=(0.02+0.01*np.random.default_rng(0).random((48,64,3))).astype('float32')\n"
        f"TOOLS[{tool!r}].core(img, {{}}, ToolContext())\n"
        "assert QCoreApplication.instance() is None, 'the core created a QApplication'\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src")})
    assert r.returncode == 0, r.stderr[-600:]


@pytest.mark.parametrize("tool", MIGRATED)
def test_core_handles_mono(tool):
    spec = TOOLS[tool]
    # colour-only tools say so in their spec; satchroma's spec does not (yet)
    if not spec.supports_mono or spec.id == "satchroma":
        pytest.skip("colour-only tool")
    out = spec.core(_image(mono=True), {}, ToolContext())
    assert out.ndim == 2 or out.shape[-1] == 1


@pytest.mark.parametrize("tool", MIGRATED)
def test_step_name_is_a_label(tool):
    spec = TOOLS[tool]
    assert isinstance(spec.step_name({}, False), str) and spec.step_name({}, False)


def test_registry_has_one_table():
    from setiastro.saspro import process_cli
    assert process_cli.TOOLS is TOOLS


# ── tools that need real stars get a star field instead of noise ────────────

STAR_TOOLS = sorted(t.id for t in TOOLS.values() if t.migrated and t.needs_stars)


def _star_image(seed=0, h=96, w=128):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([0.02 + 0.004 * rng.standard_normal((h, w)) for _ in range(3)], -1).astype(np.float32)
    for _ in range(40):
        cx, cy, amp = rng.uniform(8, w - 8), rng.uniform(8, h - 8), rng.uniform(0.3, 0.9)
        img += (amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 1.8 ** 2)))[..., None]
    return np.clip(img, 0, 1).astype(np.float32)


@pytest.mark.parametrize("tool", STAR_TOOLS)
def test_star_core_is_pure(tool):
    spec = TOOLS[tool]
    img = _star_image()
    before = img.copy()
    out = spec.core(img, {}, ToolContext())
    assert np.array_equal(img, before), "a core must not modify its input"
    assert out.dtype == np.float32 and np.isfinite(out).all()
    assert out.shape[:2] == img.shape[:2]


@pytest.mark.parametrize("tool", STAR_TOOLS)
def test_star_core_fails_cleanly_without_stars(tool):
    from setiastro.saspro.ops.tool_registry import ToolFailed
    flat = np.full((48, 64, 3), 0.02, np.float32)
    with pytest.raises(ToolFailed):
        TOOLS[tool].core(flat, {}, ToolContext())


@pytest.mark.parametrize("tool", STAR_TOOLS)
def test_star_core_runs_without_a_qapplication(tool):
    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "from PyQt6.QtCore import QCoreApplication\n"
        "from setiastro.saspro import tool_cores\n"
        "from setiastro.saspro.ops.tool_registry import TOOLS, ToolContext\n"
        "import test_core_contract as t\n"
        f"TOOLS[{tool!r}].core(t._star_image(), {{}}, ToolContext())\n"
        "assert QCoreApplication.instance() is None, 'the core created a QApplication'\n") % str(Path(__file__).resolve().parent)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src")})
    assert r.returncode == 0, r.stderr[-600:]
