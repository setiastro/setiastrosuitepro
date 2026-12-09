"""
Centralized matplotlib configuration bootstrap.

This module provides a single source of truth for setting up matplotlib's
configuration directory, used by the entry point (__main__.entry, before
multiprocessing takes a spawned worker over), gui_entry and the GUI main
window. Standard library only, and safe to call more than once.

Two things it fixes for frozen builds and macOS:

  * PyInstaller's matplotlib runtime hook points MPLCONFIGDIR at a new
    temporary folder on every start, and in every spawned worker, so the
    font cache was rebuilt each time. Frozen builds now keep it in the
    per-user SASpro folder (frozen_mpl_cache_dir).
  * Building that cache on macOS runs `system_profiler -xml SPFontsDataType`
    and reads d["_items"] from the answer. matplotlib only guards against the
    command failing; an answer without "_items" (seen on a user's Mac,
    2026-12-09, after 20-50 s) raised KeyError at the first matplotlib import
    and SASpro could not start. guard_macos_font_query makes any answer one
    matplotlib can read, with a time limit.
"""
import os
import sys

_FONT_QUERY_TIMEOUT_S = 20.0
_font_guard_installed = False


def frozen_mpl_cache_dir() -> str:
    """matplotlib's config and font-cache folder for frozen builds: a
    per-user folder that survives restarts (<SASpro data folder>/matplotlib,
    the folder data_locations.default_root() names)."""
    from setiastro.saspro.data_locations import default_root
    return str(default_root() / "matplotlib")


def _is_macos_font_query(args) -> bool:
    """True for matplotlib's call: system_profiler -xml SPFontsDataType."""
    if args is None or isinstance(args, (str, bytes)):
        return False
    try:
        parts = [os.fsdecode(a) if isinstance(a, (bytes, os.PathLike)) else str(a)
                 for a in args]
    except TypeError:
        return False
    return (bool(parts) and os.path.basename(parts[0]) == "system_profiler"
            and "-xml" in parts[1:] and "SPFontsDataType" in parts[1:])


def _sanitized_font_plist(raw):
    """system_profiler's font answer in the shape matplotlib reads: a
    one-element list holding a dict whose "_items" all have a "path". A
    well-formed answer is returned untouched; anything else becomes that
    shape with the usable entries, or none. With none, matplotlib still scans
    the standard font folders."""
    import logging
    import plistlib
    if not isinstance(raw, (bytes, bytearray)):
        return raw
    try:
        data = plistlib.loads(raw)
    except Exception:
        data = None

    def _ok(e):
        return isinstance(e, dict) and isinstance(e.get("path"), str)

    if (isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict)
            and isinstance(data[0].get("_items"), list)
            and all(_ok(e) for e in data[0]["_items"])):
        return raw
    items = []
    for d in (data if isinstance(data, list) else [data]):
        if isinstance(d, dict) and isinstance(d.get("_items"), list):
            items.extend({"path": e["path"]} for e in d["_items"] if _ok(e))
    logging.getLogger(__name__).warning(
        "macOS font list from system_profiler was incomplete (%d usable entries); "
        "matplotlib will use those and the standard font folders.", len(items))
    return plistlib.dumps([{"_items": items}])


def guard_macos_font_query() -> None:
    """On macOS, wrap subprocess.check_output so matplotlib's font listing
    (system_profiler -xml SPFontsDataType) always gets an answer it can read,
    within _FONT_QUERY_TIMEOUT_S. Every other call passes straight through.
    Installed once per process; a no-op elsewhere."""
    global _font_guard_installed
    if sys.platform != "darwin" or _font_guard_installed:
        return
    import subprocess
    real = subprocess.check_output

    def check_output(*popenargs, **kwargs):
        args = popenargs[0] if popenargs else kwargs.get("args")
        if not _is_macos_font_query(args):
            return real(*popenargs, **kwargs)
        kwargs.setdefault("timeout", _FONT_QUERY_TIMEOUT_S)
        try:
            raw = real(*popenargs, **kwargs)
        except subprocess.TimeoutExpired:
            import logging
            import plistlib
            logging.getLogger(__name__).warning(
                "macOS font list from system_profiler took over %.0f s; skipped. "
                "matplotlib will use the standard font folders.", _FONT_QUERY_TIMEOUT_S)
            return plistlib.dumps([{"_items": []}])
        return _sanitized_font_plist(raw)

    check_output.__wrapped__ = real
    subprocess.check_output = check_output
    _font_guard_installed = True


def ensure_mpl_config_dir() -> str:
    """
    Make matplotlib use a known, writable folder, and guard its macOS font
    listing (guard_macos_font_query).

    Frozen (PyInstaller): frozen_mpl_cache_dir(), replacing the temporary
                          folder PyInstaller's runtime hook set, so the font
                          cache is built once rather than on every start.
    Dev / IDE / pip:      <package folder>/mpl_config, unless MPLCONFIGDIR
                          is already set.

    Must run before matplotlib's font manager is first imported.

    Returns:
        str: Path to the matplotlib configuration directory
    """
    guard_macos_font_query()
    if getattr(sys, "frozen", False):
        try:
            mpl_cfg = frozen_mpl_cache_dir()
            os.makedirs(mpl_cfg, exist_ok=True)
        except Exception:
            # keep the runtime hook's temporary folder: slow, but it works
            return os.environ.get("MPLCONFIGDIR", "")
        os.environ["MPLCONFIGDIR"] = mpl_cfg
        return mpl_cfg
    else:
        base = os.path.dirname(os.path.abspath(__file__))
        # We're in pro/ directory, go up one level to project root
        base = os.path.dirname(base)

    mpl_cfg = os.path.join(base, "mpl_config")
    try:
        os.makedirs(mpl_cfg, exist_ok=True)
    except OSError:
        # worst case: let matplotlib pick its default
        return mpl_cfg

    # only set if user / env didn't force something else
    os.environ.setdefault("MPLCONFIGDIR", mpl_cfg)
    return mpl_cfg
