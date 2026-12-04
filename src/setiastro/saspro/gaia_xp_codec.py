# src/setiastro/saspro/gaia_xp_codec.py
# SASpro - Copyright (c) Franklin Marek / www.setiastro.com. GPLv3.
"""
How XP spectra are stored in SASpro's bulk library (spectra.flux_compressed).

Two encodings, told apart by the blob itself, so a reader handles both
without knowing which file a blob came from:

  DR3 (legacy)  zlib( float32[n] )
  DR4 "XPH1"    zlib( b"XPH1" + float32 scale + float16[n] of flux/scale )

all little-endian, n = 343 (336-1020 nm, 2 nm). DR4 files also carry
metadata flux_encoding = "xph1".

XPH1 halves the blob (617 vs 1,261 bytes on real spectra) at a relative
error of ~2e-4 typical and 5e-4 worst for samples above 1% of the peak.
Against Gaia's own per-sample flux_error that is ~0.01 sigma typical and
<= 0.2 sigma for the 0.1% worst samples (the peaks of the brightest, highest
SNR stars), measured on DR4 region 000; far below XP's ~1% calibration
systematics, and a passband integral averages it down further. The scale is needed because
raw float16 can't hold the fluxes (1e-19..1e-11 W m^-2 nm^-1; its smallest
normal number is 6e-5). The magic can't be mistaken for a DR3 blob: as a
float32 it reads ~2.9e-9 W m^-2 nm^-1 at 336 nm, about 300x the brightest
star Gaia measures.

A DR3-era SASpro reads every blob as float32, so XPH1 files must never be
served to it: they live under the dr4/ prefix on B2.

numpy + zlib only: the DR4 builder imports this file directly, outside the
setiastro package.
"""

from __future__ import annotations

import zlib
from typing import List

import numpy as np

MAGIC = b"XPH1"
FLUX_ENCODING = "xph1"
_HEADER = len(MAGIC) + 4


def decode_flux(blob: bytes) -> np.ndarray:
    """float32 flux from a spectra.flux_compressed blob of either encoding."""
    raw = zlib.decompress(blob)
    if raw[:4] == MAGIC and (len(raw) - _HEADER) % 2 == 0:
        scale = np.frombuffer(raw, dtype="<f4", count=1, offset=4)[0]
        half = np.frombuffer(raw, dtype="<f2", offset=_HEADER)
        return half.astype(np.float32) * np.float32(scale)
    return np.frombuffer(raw, dtype=np.float32)


def encode_flux(flux) -> bytes:
    """XPH1 blob for one spectrum. Raises on non-finite samples."""
    return encode_many(np.asarray(flux, dtype=np.float32).reshape(1, -1))[0]


def encode_many(fluxes: np.ndarray, level: int = 6) -> List[bytes]:
    """XPH1 blobs for an (N, n) array of spectra, one per row."""
    f = np.asarray(fluxes, dtype=np.float32)
    if f.ndim != 2:
        raise ValueError(f"expected (N, n) spectra, got shape {f.shape}")
    if not np.isfinite(f).all():
        raise ValueError("non-finite flux: drop partial (BP- or RP-less) spectra first")
    scale = np.abs(f).max(axis=1)
    scale[scale == 0] = 1.0
    half = (f / scale[:, None]).astype("<f2")
    scale = scale.astype("<f4")
    return [zlib.compress(MAGIC + scale[i].tobytes() + half[i].tobytes(), level)
            for i in range(len(f))]
