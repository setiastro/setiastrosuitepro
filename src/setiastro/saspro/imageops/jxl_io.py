# src/setiastro/saspro/imageops/jxl_io.py
# Copyright (c) Franklin Marek / SetiAstro (www.setiastro.com). GPLv3.
"""
JPEG XL (.jxl) reader and writer for SASpro.

The pixels are coded by imagecodecs (libjxl), which SASpro already ships for
TIFF. Its jpegxl_encode takes no colour profile and no metadata, and it tags
every 16-bit and float file as LINEAR sRGB, so a stretched image would open
far too bright in other programs. This module therefore rewrites the image
header at the front of the codestream (the pixel data after it is copied
byte for byte) and builds the file container itself:

  * colour: the space the pixels are in (Display P3, sRGB, Adobe RGB,
    ProPhoto RGB), as JPEG XL's own colour fields. No ICC file is needed.
  * bit depth: the depth other programs should decode to.
  * metadata: SASpro's header sidecar, in an XMP ("xml ") box.

Header layout: ISO/IEC 18181-1, and libjxl's lib/jxl/image_metadata.cc and
lib/jxl/cms/color_encoding_internal.h.
"""
from __future__ import annotations

import re
import struct
from xml.sax.saxutils import escape, unescape

import numpy as np

BIT_DEPTHS = ("8-bit", "16-bit", "32-bit floating point")

_SIGNATURE = b"\x00\x00\x00\x0cJXL \r\n\x87\n"
_FTYP = b"\x00\x00\x00\x14ftypjxl \x00\x00\x00\x00jxl "
_CODESTREAM_MAGIC = b"\xff\x0a"

_XMP_NS = "https://www.setiastro.com/ns/saspro/1.0/"
_XMP = ('<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" xmlns:saspro="' + _XMP_NS + '">'
        '<saspro:Metadata>%s</saspro:Metadata>'
        '</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>')
_XMP_RE = re.compile(r"<saspro:Metadata>(.*?)</saspro:Metadata>", re.DOTALL)

# Lossless files hardly shrink above effort 3 on noisy astro images (126.8 to
# 125.9 MB on a 26 MP 16-bit frame) and take several times longer.
_EFFORT_LOSSLESS = 3
_EFFORT_LOSSY = 7

# JPEG XL enum values (color_encoding_internal.h)
_D65, _CUSTOM, _PRIM_SRGB, _PRIM_P3, _TF_SRGB = 1, 2, 1, 11, 13
_XY_D65 = (0.3127, 0.3290)
_XY_SRGB = ((0.64, 0.33), (0.30, 0.60), (0.15, 0.06))

# key: (white xy, primaries xy, gamma or None for the sRGB curve). The keys
# are color_space_manager.COLOR_SPACES'.
_SPACES = {
    "sRGB": (_XY_D65, _XY_SRGB, None),
    "DisplayP3": (_XY_D65, ((0.680, 0.320), (0.265, 0.690), (0.150, 0.060)), None),
    "AdobeRGB": (_XY_D65, ((0.64, 0.33), (0.21, 0.71), (0.15, 0.06)), 563 / 256),
    "ProPhotoRGB": ((0.3457, 0.3585),
                    ((0.7347, 0.2653), (0.1596, 0.8404), (0.0366, 0.0001)), 1.8),
}


def _codec():
    import imagecodecs
    if not imagecodecs.JPEGXL.available:
        raise RuntimeError("This installation's imagecodecs package has no JPEG XL "
                           "support. Save as PNG or TIFF instead.")
    return imagecodecs


# ---------------------------------------------------------------------------
# Image header (bit-packed, least significant bit first)
# ---------------------------------------------------------------------------
class _Bits:
    def __init__(self, data: bytes, pos: int = 0):
        self.data = data
        self.pos = pos

    def take(self, n: int) -> int:
        v = 0
        for i in range(n):
            v |= ((self.data[self.pos >> 3] >> (self.pos & 7)) & 1) << i
            self.pos += 1
        return v

    def u32(self, *choices) -> int:
        """JPEG XL's U32: a 2-bit selector picks (offset, extra bits)."""
        offset, extra = choices[self.take(2)]
        return offset + self.take(extra)

    def enum(self) -> int:
        return self.u32((0, 0), (1, 0), (2, 4), (18, 6))


class _BitWriter:
    def __init__(self):
        self.bits: list[int] = []

    def put(self, value: int, n: int):
        self.bits.extend((value >> i) & 1 for i in range(n))

    def enum(self, value: int):
        if value < 2:
            self.put(value, 2)
        elif value < 18:
            self.put(2, 2)
            self.put(value - 2, 4)
        else:
            self.put(3, 2)
            self.put(value - 18, 6)

    def xy(self, point):
        """A custom white point or primary, in millionths."""
        for c in point:
            v = 2 * int(round(c * 1e6))          # signed-to-unsigned packing
            for sel, (offset, n) in enumerate(
                    ((0, 19), (524288, 19), (1048576, 20), (2097152, 21))):
                if v < offset + (1 << n):
                    self.put(sel, 2)
                    self.put(v - offset, n)
                    break

    def tobytes(self) -> bytes:
        self.bits.extend([0] * (-len(self.bits) % 8))
        return np.packbits(np.array(self.bits, np.uint8), bitorder="little").tobytes()


def _read_size(r: _Bits):
    dim = (lambda: (r.take(5) + 1) * 8) if r.take(1) else (
        lambda: r.u32((1, 9), (1, 13), (1, 18), (1, 30)))
    dim()
    if r.take(3) == 0:                           # no fixed aspect ratio
        dim()


def _read_bit_depth(r: _Bits) -> tuple[bool, int]:
    """(is float, bits per sample)."""
    if r.take(1):
        bits = r.u32((32, 0), (16, 0), (24, 0), (1, 6))
        r.take(4)                                # exponent bits
        return True, bits
    return False, r.u32((8, 0), (10, 0), (12, 0), (1, 6))


def _declared_depth(codestream: bytes) -> tuple[bool, int] | None:
    """The bit depth a file says it has, or None if its header is unusual."""
    try:
        r = _Bits(codestream, 16)
        _read_size(r)
        if r.take(1):                            # all metadata at its defaults
            return False, 8
        if r.take(1):                            # extra fields
            r.take(3)                            # orientation
            if r.take(1):
                _read_size(r)                    # intrinsic size
            if r.take(1):
                return None                      # preview image
            if r.take(1):                        # animation
                r.u32((100, 0), (1000, 0), (1, 10), (1, 30))
                r.u32((1, 0), (1001, 0), (1, 8), (1, 10))
                r.u32((0, 0), (0, 3), (0, 16), (0, 32))
                r.take(1)
        return _read_bit_depth(r)
    except IndexError:
        return None


def _retag(codestream: bytes, *, mono: bool, color_space: str, bit_depth: str) -> bytes:
    """The codestream with its image header stating this colour space and bit
    depth. Raises if the header is not the plain one jpegxl_encode writes."""
    def expect(ok):
        if not ok:
            raise RuntimeError("The JPEG XL encoder wrote an unexpected header, so the "
                               "file's colors can't be described. Save as PNG or TIFF instead.")

    expect(codestream[:2] == _CODESTREAM_MAGIC)
    r = _Bits(codestream, 16)
    _read_size(r)
    size_bits = _Bits(codestream, 16)
    w = _BitWriter()
    w.put(size_bits.take(r.pos - 16), r.pos - 16)

    mod16, xyb = 1, 1
    if not r.take(1):
        expect(r.take(1) == 0)                   # extra fields
        _read_bit_depth(r)
        mod16 = r.take(1)
        expect(r.take(2) == 0)                   # extra channels
        xyb = r.take(1)
        if not r.take(1):                        # colour encoding
            expect(r.take(1) == 0)               # ICC profile
            gray = r.enum() == 1
            expect(r.enum() == _D65)
            if not gray:
                r.enum()                         # primaries
            expect(r.take(1) == 0)               # gamma instead of a named curve
            r.enum()                             # transfer curve
            r.enum()                             # rendering intent
        expect(r.take(2) == 0)                   # extensions
    expect(r.take(1) == 1)                       # default colour transform
    expect(r.take(-r.pos % 8) == 0)              # padding up to the first frame

    w.put(0, 1)                                  # not all default
    w.put(0, 1)                                  # no extra fields
    if bit_depth == "32-bit floating point":
        w.put(1, 1)
        w.put(0, 2)                              # 32 bits
        w.put(8 - 1, 4)                          # 8 exponent bits
    else:
        w.put(0, 1)
        if bit_depth == "8-bit":
            w.put(0, 2)
        else:
            w.put(3, 2)
            w.put(16 - 1, 6)
    w.put(mod16, 1)
    w.put(0, 2)                                  # no extra channels
    w.put(xyb, 1)

    white, primaries, gamma = _SPACES[color_space]
    w.put(0, 1)                                  # colour encoding: not default
    w.put(0, 1)                                  # no ICC profile
    w.enum(1 if mono else 0)                     # gray / RGB
    if mono or white == _XY_D65:                 # gray has no tint to describe, and
        w.enum(_D65)                             # libjxl decodes it wrong with a custom white
    else:
        w.enum(_CUSTOM)
        w.xy(white)
    if not mono:
        if color_space == "sRGB":
            w.enum(_PRIM_SRGB)
        elif color_space == "DisplayP3":
            w.enum(_PRIM_P3)
        else:
            w.enum(_CUSTOM)
            for point in primaries:
                w.xy(point)
    if gamma is None:
        w.put(0, 1)
        w.enum(_TF_SRGB)
    else:
        w.put(1, 1)
        w.put(int(round(1e7 / gamma)), 24)
    w.enum(1)                                    # relative colorimetric
    w.put(0, 2)                                  # no extensions
    w.put(1, 1)                                  # default colour transform
    return _CODESTREAM_MAGIC + w.tobytes() + codestream[r.pos // 8:]


# ---------------------------------------------------------------------------
# Container
# ---------------------------------------------------------------------------
def _box(kind: bytes, payload: bytes) -> bytes:
    n = 8 + len(payload)
    if n < 1 << 32:
        return struct.pack(">I4s", n, kind) + payload
    return struct.pack(">I4sQ", 1, kind, n + 8) + payload


def _boxes(f):
    """(kind, payload size) of each box, with `f` at the payload's start."""
    f.seek(0, 2)
    end = f.tell()
    pos = 0
    while pos + 8 <= end:
        f.seek(pos)
        n, kind = struct.unpack(">I4s", f.read(8))
        head = 8
        if n == 1:
            n = struct.unpack(">Q", f.read(8))[0]
            head = 16
        elif n == 0:                             # runs to the end of the file
            n = end - pos
        if n < head or pos + n > end:
            return
        yield kind, n - head
        pos += n


def _unpack(encoded: bytes) -> tuple[bytes, bytes]:
    """(codestream, level box or b"") of what jpegxl_encode returned."""
    if encoded[:2] == _CODESTREAM_MAGIC:
        return encoded, b""
    from io import BytesIO
    f = BytesIO(encoded)
    level = b""
    parts = []
    for kind, n in _boxes(f):
        if kind == b"jxll":
            level = _box(kind, f.read(n))
        elif kind == b"jxlc":
            parts.append(f.read(n))
        elif kind == b"jxlp":                    # a numbered part
            parts.append(f.read(n)[4:])
    return b"".join(parts), level


# ---------------------------------------------------------------------------
# Colour (lossy only)
# ---------------------------------------------------------------------------
def _to_xyz(white, primaries) -> np.ndarray:
    p = np.array([[x, y, 1.0 - x - y] for x, y in primaries]).T
    w = np.array([white[0], white[1], 1.0 - sum(white)]) / white[1]
    return p * np.linalg.solve(p, w)


def _to_linear_srgb(img: np.ndarray, color_space: str) -> np.ndarray:
    """[0,1] pixels in `color_space` as linear sRGB (wide-gamut colours fall
    outside [0,1]). The lossy encoder compresses by what the eye sees, so it
    has to be handed the real colours; retagging afterwards is not enough."""
    white, primaries, gamma = _SPACES[color_space]
    if gamma is None:
        lin = np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4)
    else:
        lin = img ** gamma
    lin = np.asarray(lin, dtype=np.float32)
    if img.ndim == 2 or color_space == "sRGB":
        return lin
    m = _to_xyz(white, primaries)
    if white != _XY_D65:                         # Bradford, as libjxl does
        b = np.array([[0.8951, 0.2664, -0.1614],
                      [-0.7502, 1.7135, 0.0367],
                      [0.0389, -0.0685, 1.0296]])
        src, dst = (b @ np.array([x / y, 1.0, (1.0 - x - y) / y]) for x, y in (white, _XY_D65))
        m = np.linalg.inv(b) @ np.diag(dst / src) @ b @ m
    m = np.linalg.inv(_to_xyz(_XY_D65, _XY_SRGB)) @ m
    import cv2
    return cv2.transform(lin, m.astype(np.float32))


def _distance(quality: int) -> float:
    """libjxl's own scale from JPEG-style quality (cjxl -q); 90 = distance 1,
    where the loss is not visible at normal viewing size."""
    q = max(1, min(100, int(quality)))
    if q >= 30:
        return 0.1 + (100 - q) * 0.09
    return 53.0 / 3000.0 * q * q - 23.0 / 20.0 * q + 25.0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def xmp_packet(text: str) -> bytes:
    """SASpro's header sidecar as an XMP packet, which JPEG XL and WebP store."""
    return (_XMP % escape(text)).encode("utf-8")


def read_xmp_packet(data: bytes | None) -> str | None:
    """The text xmp_packet stored, or None (no packet, or another program's)."""
    m = _XMP_RE.search((data or b"").decode("utf-8", "replace"))
    return unescape(m.group(1)) if m else None


def save_jxl(path, img, *, bit_depth: str = "16-bit", lossless: bool = True,
             quality: int = 95, color_space: str = "sRGB", metadata_text: str | None = None):
    """
    Write `img`, (H, W) or (H, W, 3), to a .jxl file.

    lossless: `img` is already uint8 / uint16 / float32 to match `bit_depth`;
        its values are stored exactly (float ones outside [0,1] too).
    lossy: `img` is float in [0,1]. `bit_depth` is then what other programs
        decode the file to and has almost no effect on its size.
    color_space: the space the pixels are in (a color_space_manager key).
    metadata_text: SASpro's header sidecar (encode_metadata_sidecar).
    """
    if bit_depth not in BIT_DEPTHS:
        raise ValueError(f"Unsupported bit depth for JPEG XL: {bit_depth}")
    codec = _codec()
    a = np.asarray(img)
    if a.ndim == 3:
        a = a[..., 0] if a.shape[2] < 3 else a[..., :3]
    # numthreads=0: every core (the default is one)
    if lossless:
        encoded = codec.jpegxl_encode(np.ascontiguousarray(a), lossless=True,
                                      effort=_EFFORT_LOSSLESS, numthreads=0)
    else:
        a = np.clip(np.nan_to_num(np.asarray(a, dtype=np.float32)), 0.0, 1.0)
        encoded = codec.jpegxl_encode(np.ascontiguousarray(_to_linear_srgb(a, color_space)),
                                      lossless=False, distance=_distance(quality),
                                      effort=_EFFORT_LOSSY, numthreads=0)
    codestream, level = _unpack(bytes(encoded))
    codestream = _retag(codestream, mono=a.ndim == 2, color_space=color_space,
                        bit_depth=bit_depth)
    with open(path, "wb") as f:
        f.write(_SIGNATURE + _FTYP + level)
        if metadata_text:
            f.write(_box(b"xml ", xmp_packet(metadata_text)))
        f.write(_box(b"jxlc", codestream))


def load_jxl(path) -> tuple[np.ndarray, str, bool]:
    """
    Read a .jxl file: (float32 image, bit depth, is mono). Integer samples are
    scaled to [0,1], float ones keep their values. The first frame of an
    animation; transparency is dropped.
    """
    with open(path, "rb") as f:
        data = f.read()
    a = np.asarray(_codec().jpegxl_decode(data, index=0, numthreads=0))
    if a.ndim == 3 and a.shape[2] in (2, 4):     # gray or RGB with alpha
        a = a[..., :-1]
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    if a.ndim != 2 and not (a.ndim == 3 and a.shape[2] == 3):
        raise ValueError(f"Unsupported JPEG XL dimensions: {a.shape}")

    if a.dtype.kind == "f":
        return a.astype(np.float32, copy=False), "32-bit floating point", a.ndim == 2
    # A 10- or 12-bit file (phones, cameras) comes back as uint16 on its own
    # 0..1023 / 0..4095 scale, so the full scale is the file's, not uint16's.
    depth = _declared_depth(_unpack(data)[0][:256])
    full = np.iinfo(a.dtype).max
    if depth is not None and not depth[0]:
        full = min(full, (1 << depth[1]) - 1)
    return (a.astype(np.float32) / np.float32(full),
            "8-bit" if a.dtype == np.uint8 else "16-bit", a.ndim == 2)


def read_jxl_metadata(path) -> str | None:
    """The metadata_text save_jxl wrote, without decoding the image."""
    with open(path, "rb") as f:
        if f.read(len(_SIGNATURE)) != _SIGNATURE:
            return None
        for kind, n in _boxes(f):
            if kind == b"xml ":
                text = read_xmp_packet(f.read(n))
                if text:
                    return text
    return None
