# tests/characterization/_support.py
"""Helpers shared by the characterization tests. No Qt, no SASpro imports."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

# Stored values are rounded, and compared with a tolerance a little looser than
# float32 noise, so the suite follows behaviour rather than the BLAS build.
ATOL = 5e-4


def synthetic_rgb(h: int = 96, w: int = 128, seed: int = 1234) -> np.ndarray:
    """
    A linear-looking RGB frame, channels first, float32 in [0, 1]: a faint sky
    gradient, noise, and 24 Gaussian stars. Each channel's stars are shifted by
    a pixel or two, which gives rgb_align something to register.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 0.02 + 0.01 * xx / w + 0.004 * yy / h
    img = np.stack([base + 0.005 * rng.standard_normal((h, w)) for _ in range(3)], 0)
    stars = [(int(rng.integers(8, w - 8)), int(rng.integers(8, h - 8)),
              float(rng.uniform(0.25, 0.9))) for _ in range(24)]
    shifts = [(0.0, 0.0), (1.2, -0.8), (-1.0, 1.5)]
    for c, (dx, dy) in enumerate(shifts):
        for cx, cy, amp in stars:
            img[c] += amp * np.exp(-((xx - cx - dx) ** 2 + (yy - cy - dy) ** 2) / (2 * 1.8 ** 2))
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def fingerprint(arr: np.ndarray) -> dict:
    """
    A compact, diff-friendly summary of an image: shape, per-channel
    statistics, and an 6x8 grid of block means. Small enough to read in a
    review, specific enough that any real change to a tool moves it.
    """
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 2:
        a = a[None]
    elif a.ndim == 3 and a.shape[-1] in (1, 3) and a.shape[0] not in (1, 3):
        a = np.moveaxis(a, -1, 0)
    flat = a.reshape(a.shape[0], -1)
    lum = a.mean(axis=0)
    gh, gw = 6, 8
    ys = np.linspace(0, lum.shape[0], gh + 1).astype(int)
    xs = np.linspace(0, lum.shape[1], gw + 1).astype(int)
    grid = [[round(float(lum[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].mean()), 5)
             for j in range(gw)] for i in range(gh)]
    r = lambda v: [round(float(x), 5) for x in v]  # noqa: E731
    return {
        "shape": list(arr.shape),
        "mean": r(flat.mean(1)), "std": r(flat.std(1)),
        "min": r(flat.min(1)), "max": r(flat.max(1)),
        "median": r(np.median(flat, axis=1)),
        "grid": grid,
    }


def parser_signature(parser) -> dict:
    """
    What an argparse parser accepts, as plain data: every option's flags,
    default, choices, type, arity and whether it is required; sub-parsers
    recursively. Help text is left out on purpose so rewording is not a diff.
    """
    import argparse
    sig: dict[str, Any] = {"options": {}, "commands": {}}
    for a in parser._actions:
        if isinstance(a, argparse._SubParsersAction):
            for name, sub in sorted(a.choices.items()):
                sig["commands"][name] = parser_signature(sub)
            continue
        if isinstance(a, argparse._HelpAction):
            continue
        key = "/".join(a.option_strings) or a.dest
        sig["options"][key] = {
            "dest": a.dest,
            "default": a.default,
            "choices": sorted(map(str, a.choices)) if a.choices else None,
            "type": getattr(a.type, "__name__", None) if a.type else None,
            "nargs": a.nargs,
            "required": bool(a.required),
            "kind": type(a).__name__,
        }
    return sig


def json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return str(o)


def assert_matches(actual, expected, where: str = "", atol: float = ATOL):
    """Deep compare: exact for everything except numbers, which get `atol`."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{where}: expected an object, got {type(actual).__name__}"
        missing, extra = set(expected) - set(actual), set(actual) - set(expected)
        assert not missing and not extra, (
            f"{where}: keys differ; missing {sorted(missing)}, unexpected {sorted(extra)}")
        for k in expected:
            assert_matches(actual[k], expected[k], f"{where}.{k}", atol)
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), (
            f"{where}: length {len(actual) if isinstance(actual, list) else '?'} != {len(expected)}")
        for i, (a, e) in enumerate(zip(actual, expected)):
            assert_matches(a, e, f"{where}[{i}]", atol)
    elif isinstance(expected, bool) or expected is None or isinstance(expected, str):
        assert actual == expected, f"{where}: {actual!r} != {expected!r}"
    elif isinstance(expected, (int, float)):
        assert isinstance(actual, (int, float)) and not isinstance(actual, bool), (
            f"{where}: expected a number, got {actual!r}")
        if isinstance(expected, int) and isinstance(actual, int):
            assert actual == expected, f"{where}: {actual} != {expected}"
        else:
            assert math.isclose(actual, expected, abs_tol=atol, rel_tol=1e-3), (
                f"{where}: {actual} != {expected} (atol {atol})")
    else:
        assert actual == expected, f"{where}: {actual!r} != {expected!r}"
