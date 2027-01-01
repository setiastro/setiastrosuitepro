# src/setiastro/saspro/dwarf_names.py
# SetiAstro Suite Pro — what a DWARF Labs calibration file says in its name
# Copyright (c) 2026 Franklin Marek / SetiAstro
"""DWARF telescopes keep their finished darks and flats in CALI_FRAME:

    CALI_FRAME/dark/cam_0/dark_exp_60.000000_gain_60_bin_1_13C_stack_20.fits
    CALI_FRAME/flat/cam_0/flat_gain_2_bin_1_ir_2.fits
    CALI_FRAME/flat/cam_1/flat_gain_200_bin_1.fits
    CALI_FRAME/bias/cam_0/bias_gain_2_bin_1.fits

Each is a master already (stack_20: the average of 20 darks), with next to
nothing in its header: the exposure, gain, temperature and filter are only in
the name. cam_0 is the telephoto camera, cam_1 the wide-angle one, and the
number after "ir" is the filter wheel's position. "bias" is a 0 s dark, and is
read as one: a CMOS sensor has no bias frame (its correlated double sampling
takes the bias off in the pixel readout). It is taken at the flats' gain, and
comes off the flats. Single darks the user took
are in DWARF_DARK/tele_exp_60_gain_60_bin_1_<date>/ with full headers.

Shared by the Stacking Suite and Quick Stack, whose worker processes import
it: keep it light (no Qt, no numpy).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

#: The filter at each position, as the lights' FILTER card names it: DWARF's
#: guide (0 standard, 1 astronomy, 2 dual-band), and the same for 1 and 2 on
#: the mini. Newer firmware writes HO for the dual-band filter.
FILTER_AT = {0: "VIS", 1: "Astro", 2: "Duo-Band"}
_POSITION_OF = {"vis": 0, "astro": 1, "duoband": 2, "dualband": 2, "ho": 2}

_CAMERA = {"cam_0": "TELE", "cam_1": "WIDE"}


@dataclass(frozen=True)
class DwarfName:
    """A CALI_FRAME file's name, read. What it does not say is None or ""."""
    kind: str                       # "dark" or "flat"
    exposure: float | None = None
    gain: int | None = None
    binning: int | None = None
    temp: float | None = None
    stack: int | None = None
    position: int | None = None     # the filter wheel's (flats)
    camera: str = ""                # "TELE" or "WIDE", from the cam_N folder
    finished: bool = True           # an average of many, not a single frame

    @property
    def filter(self) -> str:
        """A flat's filter, "" when its position is not one we know. The
        wide-angle camera has no filter wheel."""
        return "" if self.camera == "WIDE" else FILTER_AT.get(self.position, "")


def _number(pattern: str, text: str, kind=float):
    m = re.search(pattern, text)
    return kind(m.group(1)) if m else None


def read_name(path) -> DwarfName | None:
    """What a CALI_FRAME file's name says, or None for any other file. The
    separators may be "_", ".", "-" or a space (dark_exp_30, dark_exp.30)."""
    path = str(path or "")
    low = os.path.splitext(os.path.basename(path))[0].lower()
    kind = next((k for k in ("dark", "flat", "bias") if low.startswith(k)), None)
    if kind is None:
        return None
    gain = _number(r"gain[_.\- ]?(\d+)", low, int)
    binning = _number(r"bin[_.\- ]?(\d+)", low, int)
    exposure = _number(r"exp[_.\- ]?(\d+(?:\.\d+)?)", low)
    position = _number(r"[_.\- ]ir[_.\- ]?(\d+)(?![0-9a-z])", low, int)
    if gain is None or binning is None:
        return None
    camera = _CAMERA.get(os.path.basename(os.path.dirname(path)).lower(), "")
    if kind == "dark" and exposure is None:
        return None
    if kind == "flat" and position is None and not (        # the wide camera's: flat_gain_200_bin_1
            camera and re.fullmatch(r"flat[_.\- ]gain[_.\- ]?\d+[_.\- ]bin[_.\- ]?\d+", low)):
        return None
    stack = _number(r"stack[_.\- ]?(\d+)", low, int)
    # Another program's single darks can be named dark_exp_60_gain_100_bin_1_0001:
    # a DWARF's finished ones say stack_N.
    finished = kind != "dark" or stack is not None
    if kind == "bias":
        if not re.fullmatch(r"bias[_.\- ]gain[_.\- ]?\d+[_.\- ]bin[_.\- ]?\d+"
                            r"([_.\- ]-?\d+(\.\d+)?c)?([_.\- ]stack[_.\- ]?\d+)?", low):
            return None
        kind, exposure = "dark", 0.0
    return DwarfName(
        kind, exposure if kind == "dark" else None, gain, binning,
        _number(r"[_.\- ](-?\d+(?:\.\d+)?)\s*c(?=[_.\- ]|$)", low),
        stack, position if kind == "flat" else None, camera, finished)


def own_dark_folder(path) -> bool:
    """Is this one of the single darks a DWARF keeps in DWARF_DARK? Their own
    names (raw_60s_60_0017_...) do not say dark, and neither does the header."""
    parts = os.path.normpath(str(path or "")).lower().split(os.sep)[:-1]
    return "dwarf_dark" in parts[-2:]


def camera_of(path, card="") -> str:
    """"TELE", "WIDE" or "" for a light: its CAMERA card, else its session
    folder (DWARF_RAW_TELE_M 31_EXP_60_...)."""
    said = str(card or "").strip().upper()
    if said in ("TELE", "WIDE"):
        return said
    m = re.search(r"dwarf_raw_(tele|wide)_", str(path or "").lower())
    return m.group(1).upper() if m else ""


def same_filter(a, b) -> bool:
    """Two names DWARF writes for one filter: HO and Duo-Band. Only its own
    names, so no other maker's dual-band filters are taken for each other."""
    pa, pb = (_POSITION_OF.get(re.sub(r"[^a-z0-9]+", "", str(n or "").lower())) for n in (a, b))
    return pa is not None and pa == pb
