# tests/characterization/_cases.py
"""Preset cases per process tool: the defaults, plus one that moves every main control."""
from __future__ import annotations

CASES: dict[str, dict[str, dict]] = {
    "stat_stretch": {"tuned": {"target_median": 0.3, "linked": True, "hdr_compress": True}},
    "star_stretch": {"tuned": {"stretch_factor": 2.0, "color_boost": 1.3, "scnr_green": True}},
    "levels": {"tuned": {"black": 0.01, "mid": 0.3, "white": 0.9}},
    "curves": {"tuned": {"shape": "s_strong", "amount": 0.8}},
    "pedestal": {"tuned": {"mode": "percentile", "percentile": 1.0, "per_channel": False}},
    "abe": {"tuned": {"degree": 1, "samples": 60, "correction_mode": "divide", "rbf": False}},
    "satchroma": {"tuned": {"strength": 1.8}},
    "background_neutral": {},
    "white_balance": {"tuned": {"mode": "manual", "r_gain": 1.2, "b_gain": 0.9}},
    "remove_green": {"tuned": {"amount": 0.5, "mode": "max"}},
    "rgb_align": {},
    "clahe": {"tuned": {"clip_limit": 4.0, "tile": 4}},
    "wavescale_hdr": {"tuned": {"n_scales": 4, "compression_factor": 2.5, "amount": 0.7}},
    "wavescale_dark_enhance": {"tuned": {"n_scales": 4, "boost_factor": 3.0, "iterations": 1}},
    "texture_clarity": {"tuned": {"t_amt": 0.5, "u_amt": 0.8, "c_amt": 0.3}},
    "morphology": {"tuned": {"operation": "dilation", "kernel": 5}},
    "halo_b_gon": {"tuned": {"reduction": 2}},
    "banding_blaster": {"tuned": {"direction": "vertical", "amount": 2.0}},
}


def all_cases():
    out = []
    for tool, extra in CASES.items():
        out.append((tool, "default", {}))
        for name, preset in extra.items():
            out.append((tool, name, preset))
    return out
