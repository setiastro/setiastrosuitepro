"""
File utilities for Seti Astro Suite Pro.

This module provides centralized file handling utilities to avoid
code duplication across the codebase.

Included:
- Extension normalization
- Filename sanitization
- Path utilities
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional, List, Set

# ---------------------------------------------------------------------------
# !! ADDING A NEW FILE FORMAT !! — checklist for future Frank (or future AI)
#
# When adding a new save/load format, update ALL of the following:
#
#  1. file_utils.py          (THIS FILE)
#                             - EXT_ALIASES          if the ext has aliases (e.g. jpeg→jpg)
#                             - ALLOWED_BIT_DEPTHS   add the format + its supported depths
#
#  2. save_options.py        (saspro/save_options.py)
#                             - _BIT_DEPTHS dict     same depths as above, controls Export dialog
#
#  3. doc_manager.py         (saspro/doc_manager.py)
#                             - _ALLOWED_DEPTHS dict  same again, used by save pipeline validation
#                             - _save_lowers_fidelity()  if the format can be lossy
#
#  4. image_manager.py       (saspro/legacy/image_manager.py)
#                             - save_image()          add a new `if fmt == "xyz":` branch
#                             - load_image()          add a new `elif filename.endswith('.xyz'):` branch
#                             - read_embedded_metadata_header()  if the file can carry our header
#                               (then also blink_fast_read._EMBEDDED_META_SUFFIXES)
#                             - The actual writer/reader can live in saspro/imageops/
#
#  5. file_mixin.py          (saspro/gui/mixins/file_mixin.py)
#                             - open_files()          add *.xyz to the file dialog filter string
#                             - save_active()         add to the filter string
#                             - save_active_as_format() add to fmt_map and all_filters
#
#  6. toolbar_mixin.py       (saspro/gui/mixins/toolbar_mixin.py)
#                             - _create_actions()     create self.act_save_xyz + connect
#                             - _init_toolbar()       add act_save_xyz to save_menu dropdown
#                             - _rebind_view_dropdowns() add act_save_xyz to save_menu rebuild
#
#  7. menubar_mixin.py       (saspro/gui/mixins/menubar_mixin.py or _init_menubar in toolbar_mixin)
#                             - Save As Format submenu  add m_save_as.addAction(self.act_save_xyz)
#
#  8. shortcuts.py           (saspro/shortcuts.py)
#                             - OPENABLE_ENDINGS     add .xyz, or drag-and-drop
#                               onto the canvas will silently reject the file
#
#  9. export_fits.py         (saspro/export_fits.py)
#                             - FORMAT_CHOICES, _FORMAT_EXT, _OPTION_FORMATS  Save Checkpoint / Export
#
# 10. menu_spec.py           (saspro/gui/menu_spec.py)
#                             - MENU_CONTENTS["file"]  add act_save_xyz
#
# 11. README.md              the Open / Save format lists
# That's 11 files / 11+ touchpoints. Yes, it's a lot. No, we can't easily collapse them
# without a larger refactor. This comment is the next best thing.
#
# READ-ONLY FORMATS
# -----------------
# Some formats are opened but never written (currently: .psd, .pdf, RAW).
# For those, only two touchpoints apply:
#   * image_manager.load_image()  — add an `elif filename.endswith('.xyz'):` branch
#     (or route through _open_pdf / rawpy as those already do)
#   * file_mixin.open_files()     — add *.xyz to the dialog filter string
#   * shortcuts.OPENABLE_ENDINGS  — add .xyz so drag-and-drop onto the canvas works
# Nothing in ALLOWED_BIT_DEPTHS / _BIT_DEPTHS / _ALLOWED_DEPTHS / save_active_as_format
# touches read-only formats; adding those entries is what promotes a format from
# read-only to full read-write, so leave them untouched until a writer actually exists.
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Whether to replace spaces with underscores in filenames
REPLACE_SPACES_WITH_UNDERSCORES = True

# Windows reserved device names
WIN_RESERVED_NAMES: Set[str] = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}

# Extension normalization mappings
EXT_ALIASES = {
    "jpeg": "jpg",
    "tiff": "tif",
    "psb": "psb",
}

# Allowed bit depths per format
ALLOWED_BIT_DEPTHS = {
    "png":  {"8-bit"},
    "jpg":  {"8-bit"},
    "fits": {"32-bit floating point"},
    "fit":  {"32-bit floating point"},
    "tif":  {"8-bit", "16-bit", "32-bit unsigned", "32-bit floating point"},
    "xisf": {"16-bit", "32-bit unsigned", "32-bit floating point"},
    "psb":  {"16-bit", "32-bit floating point"},
    "webp": {"8-bit"},
    "jxl":  {"8-bit", "16-bit", "32-bit floating point"},
    # SYQ Core 1 samples are u8 / u16 / f32 / f64. SASpro is float32-internal
    # and has no 32-bit-unsigned or 64-bit-float export path, so we expose the
    # three depths SASpro can actually produce; the reader still accepts f64
    # files from Studio and downcasts to f32.
    "syq":  {"8-bit", "16-bit", "32-bit floating point"},
}

WEBP_MAX_DIM = 16383

# ---------------------------------------------------------------------------
# Extension Normalization
# ---------------------------------------------------------------------------

def normalize_ext(ext: str) -> str:
    """
    Normalize a file extension to its canonical form.
    
    - Converts to lowercase
    - Removes leading dot
    - Converts aliases (jpeg→jpg, tiff→tif)
    
    Args:
        ext: Extension string (with or without leading dot)
        
    Returns:
        Normalized extension without leading dot
        
    Example:
        >>> normalize_ext(".JPEG")
        'jpg'
        >>> normalize_ext("TIFF")
        'tif'
        >>> normalize_ext(".png")
        'png'
    """
    e = ext.lower().lstrip(".")
    return EXT_ALIASES.get(e, e)


# Alias for backward compatibility
_normalize_ext = normalize_ext


# ---------------------------------------------------------------------------
# Filename Sanitization
# ---------------------------------------------------------------------------

def sanitize_filename(
    basename: str,
    replace_spaces: bool = REPLACE_SPACES_WITH_UNDERSCORES
) -> str:
    """
    Sanitize a filename for cross-platform compatibility.
    
    Handles:
    - Collapsed/trimmed whitespace
    - Optional spaces→underscores conversion
    - Illegal characters removed (Windows/macOS/Linux superset)
    - No leading/trailing dots/spaces
    - Windows reserved device names avoided by appending '_'
    
    Args:
        basename: The filename to sanitize (without directory path)
        replace_spaces: Whether to replace spaces with underscores
        
    Returns:
        Sanitized filename
        
    Example:
        >>> sanitize_filename("my file: test?.png")
        'my_file_test.png'
        >>> sanitize_filename("CON.txt")
        'CON_.txt'
    """
    name = (basename or "").strip()
    
    # Split name/ext carefully
    stem, ext = os.path.splitext(name)
    
    # Collapse weird whitespace in stem
    stem = " ".join(stem.split())
    
    # Replace spaces if requested
    if replace_spaces and stem:
        stem = stem.replace(" ", "_")
    
    # Remove illegal characters (Windows/macOS/Linux superset)
    # Illegal: < > : " / \ | ? * and control characters
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '', stem)
    ext = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '', ext)
    
    # Strip leading/trailing dots and spaces from stem
    stem = stem.strip(". ")
    
    # Handle Windows reserved names
    stem_upper = stem.upper()
    if stem_upper in WIN_RESERVED_NAMES:
        stem = stem + "_"
    
    # Also check stem without extension for reserved names
    stem_base_upper = stem_upper.split(".")[0] if "." in stem_upper else stem_upper
    if stem_base_upper in WIN_RESERVED_NAMES and stem_upper != stem_base_upper:
        stem = stem + "_"
    
    # Combine stem and extension
    if ext:
        return stem + ext
    return stem if stem else "unnamed"


# Alias for backward compatibility
_sanitize_filename = sanitize_filename


# ---------------------------------------------------------------------------
# Path Utilities
# ---------------------------------------------------------------------------

def is_appledouble(path) -> bool:
    """
    True for a macOS AppleDouble file: the "._<name>" stub macOS writes next
    to each file on exFAT, FAT32, SMB and other non-Apple volumes.

    A stub keeps the real file's name and extension ("._frame_c.fit") but holds
    only Finder metadata (4 KB), so a folder scan that filters on extension
    alone takes it for an image. Every image-folder scan should skip these.
    """
    return os.path.basename(str(path)).startswith("._")


# The prefix Blink's Rename Flagged Images puts on the frames it culls.
CULLED_NAME_PREFIX = "bad_"


def is_culled_name(path) -> bool:
    """
    True for a frame culled by name: "Bad_<name>" (any case), the prefix
    Blink's Rename Flagged Images adds by default. The Stacking Suite's folder
    scans (Add Light Folder / Add Directory, the Calibrated folder) leave these
    out; a file picked by hand still goes in.
    """
    return os.path.basename(str(path)).lower().startswith(CULLED_NAME_PREFIX)


def sqlite_uri(path, query: str = "") -> str:
    """
    A file: URI that sqlite3.connect(uri, uri=True) opens, for a file on a
    local disk, a mapped network drive (H:\\) or a network share
    (\\\\server\\share). Pass the query without its "?" ("mode=ro&immutable=1").

    - No Path.resolve(): on Windows it turns a mapped drive into its share
      path (H:\\Gaia -> \\\\192.168.1.5\\nas\\Gaia).
    - A share path goes in the URI's path, file:////server/share/...: SQLite
      takes no host but localhost, and file://server/share/... fails with
      "invalid uri authority".
    - Path.as_uri() percent-encodes spaces, '#' and '?' in the path.
    """
    uri = Path(os.path.abspath(os.fspath(path))).as_uri()
    if uri.startswith("file://") and not uri.startswith("file:///"):
        uri = "file:////" + uri[len("file://"):]
    return f"{uri}?{query}" if query else uri


def get_unique_path(path: str) -> str:
    """
    Get a unique file path by appending a number if the file exists.
    
    Args:
        path: Original file path
        
    Returns:
        Unique path (original if doesn't exist, or with _1, _2, etc.)
        
    Example:
        >>> get_unique_path("image.png")  # if exists
        'image_1.png'
    """
    if not os.path.exists(path):
        return path
    
    p = Path(path)
    stem = p.stem
    suffix = p.suffix
    parent = p.parent
    
    counter = 1
    while True:
        new_path = parent / f"{stem}_{counter}{suffix}"
        if not os.path.exists(new_path):
            return str(new_path)
        counter += 1


def ensure_extension(path: str, default_ext: str) -> str:
    """
    Ensure a file path has an extension.
    
    Args:
        path: File path
        default_ext: Default extension to add if missing
        
    Returns:
        Path with extension
    """
    p = Path(path)
    if not p.suffix:
        ext = default_ext if default_ext.startswith(".") else f".{default_ext}"
        return str(p) + ext
    return path


def get_extension(path: str) -> str:
    """
    Get the normalized extension from a file path.
    
    Args:
        path: File path
        
    Returns:
        Normalized extension without dot
    """
    ext = Path(path).suffix
    return normalize_ext(ext) if ext else ""


def exts_from_filter(selected_filter: str) -> List[str]:
    """
    Extract extensions from a Qt name filter string.
    
    Args:
        selected_filter: Qt filter string like "TIFF (*.tif *.tiff)"
        
    Returns:
        List of normalized extensions
        
    Example:
        >>> exts_from_filter("TIFF (*.tif *.tiff)")
        ['tif']
    """
    exts = [
        m.group(1).lower()
        for m in re.finditer(r"\*\.\s*([A-Za-z0-9]+)", selected_filter)
    ]
    if not exts:
        return []
    
    # Normalize and uniquify while preserving order
    seen: Set[str] = set()
    out: List[str] = []
    for e in exts:
        n = normalize_ext(e)
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out


# Alias for backward compatibility
_exts_from_filter = exts_from_filter


# ---------------------------------------------------------------------------
# Module exports
# ---------------------------------------------------------------------------

__all__ = [
    # Constants
    'REPLACE_SPACES_WITH_UNDERSCORES',
    'WIN_RESERVED_NAMES',
    'EXT_ALIASES',
    'ALLOWED_BIT_DEPTHS',
    
    # Extension normalization
    'normalize_ext',
    '_normalize_ext',
    
    # Filename sanitization
    'sanitize_filename',
    '_sanitize_filename',
    
    # Path utilities
    'get_unique_path',
    'ensure_extension',
    'get_extension',
    'exts_from_filter',
    '_exts_from_filter',
]