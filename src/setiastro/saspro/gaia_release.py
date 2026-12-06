#src/setiastro/saspro/gaia_release.py
# ======================================================
#  SASpro — which Gaia data release a library file holds
#
#  Written by Franklin Marek
#  www.setiastro.com
# ======================================================
"""
Which Gaia data release a SASpro library file was built from.

Every builder in gaia/ stamps metadata key `gaia_release` ('DR3', 'DR4', ...).
Files built before that key existed are all DR3. Their `source` string says so
('Gaia DR3 gaia_source bulk CDN (astrometry only)'), and a file whose metadata
says nothing at all is treated as DR3 too, because that is the only release
SASpro ever shipped before tagging.

Why it matters: Gaia does not guarantee that a source keeps its source_id from
one release to the next (ESA's advice is to match releases through their
dr3_neighbourhood table, never by equal id). So two files may only be joined
by source_id when they report the same release. Positions also refer to each
release's own reference epoch.

Deliberately free of Qt: the blind-index builder imports this from its reader
processes, which must not pull in PyQt.
"""

from __future__ import annotations

import re
import sqlite3
from typing import Dict, Mapping, Optional

RELEASE_KEY = "gaia_release"

# Every file built before release tagging was DR3.
LEGACY_RELEASE = "DR3"

# Reference epoch (Julian year) of each release's astrometry. Builders store a
# per-row ref_epoch; this is only for a row or file that lacks one.
# DR4's J2017.5 is from ESA's DR4 page, before release: confirm it against the
# published data model on release day.
RELEASE_EPOCH: Dict[str, float] = {
    "DR3": 2016.0,
    "DR4": 2017.5,
}

# The live path (GaiaDownloader's ADQL on gaiadr3.*) fills gaia_xp_cache.sqlite
# with DR3 source_ids, so an id from another release must never be answered
# from that cache (gaia_database.get_spectrum_any). Change it only together
# with the live queries.
LIVE_ARCHIVE_RELEASE = "DR3"

_DR_RE = re.compile(r"\bDR\s*(\d+)\b")


def normalize_release(text: Optional[str]) -> Optional[str]:
    """'dr4', 'Gaia DR4', 'DR 4' -> 'DR4'. None if no DRn token is present.

    EDR3 deliberately does not match: it is not a release SASpro builds from.
    """
    if not text:
        return None
    m = _DR_RE.search(str(text).upper())
    return f"DR{int(m.group(1))}" if m else None


def release_from_metadata(meta: Mapping[str, str]) -> str:
    """The release a file's metadata table describes, DR3 if it is silent."""
    tag = normalize_release(meta.get(RELEASE_KEY))
    if tag:
        return tag
    tag = normalize_release(meta.get("source"))
    if tag:
        return tag
    return LEGACY_RELEASE


def release_of_connection(conn: sqlite3.Connection) -> str:
    """Read a library file's release from its metadata table."""
    try:
        rows = conn.execute(
            "SELECT key, value FROM metadata WHERE key IN (?, 'source')",
            (RELEASE_KEY,)).fetchall()
    except Exception:
        return LEGACY_RELEASE
    return release_from_metadata({k: v for k, v in rows})


def release_epoch(release: Optional[str]) -> float:
    """Reference epoch of a release, DR3's for anything unknown."""
    return RELEASE_EPOCH.get(normalize_release(release) or LEGACY_RELEASE,
                             RELEASE_EPOCH[LEGACY_RELEASE])


def release_of_epoch(epoch, default: Optional[str] = None) -> Optional[str]:
    """The release whose reference epoch `epoch` is (2016.0 -> 'DR3', 2017.5 ->
    'DR4'); `default` if it is none of them.

    Library rows carry their own ref_epoch, and a library part-way through an
    update holds both releases, where one source_id can be two different stars.
    So a star is named by its own row's release, never the library's.
    """
    try:
        e = float(epoch)
    except (TypeError, ValueError):
        return default
    for rel, ep in RELEASE_EPOCH.items():
        if abs(e - ep) < 0.01:
            return rel
    return default


def fallback_epoch_of_connection(conn: sqlite3.Connection) -> float:
    """Epoch to assume for rows in this file whose ref_epoch is NULL.

    A `ref_epoch` metadata key wins; otherwise the release's own epoch.
    """
    try:
        row = conn.execute(
            "SELECT value FROM metadata WHERE key='ref_epoch'").fetchone()
        if row and row[0] not in (None, ""):
            return float(row[0])
    except Exception:
        pass
    return release_epoch(release_of_connection(conn))


def describe_releases(counts: Mapping[str, int]) -> str:
    """{'DR3': 3, 'DR4': 2} -> 'DR3 (3 files), DR4 (2 files)'."""
    parts = []
    for rel in sorted(counts, key=lambda r: (len(r), r)):
        n = counts[rel]
        parts.append(f"{rel} ({n} file{'s' if n != 1 else ''})")
    return ", ".join(parts)
