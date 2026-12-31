#saspro/gui/data_updates.py
"""
Help > Check for Updates, the models and data half: which of the things SASpro
downloads apart from itself are missing or have a newer version, each with a
button that starts the download its own window offers.

  Cosmic Clarity AI4    files missing (there is no published version to compare)
  Aberration Correction a new model published but not installed (the full AI4
                        download includes it, so only offered when AI4 is whole)
  Cosmic Clarity AI5    licensed only: the download list names files this
                        computer lacks (the same test the AI5 download uses)
  Minor-body catalog    installed only: the published version differs
  Gaia libraries        groups still holding files from an older release
  Scripts               installed from script repositories: a newer version

check() runs on a worker thread and returns plain data; DataUpdatesDialog words
it. Nothing here raises: an item whose server can't be reached goes in
"unchecked", and the version check already reports a dead connection.
Nothing downloads without a click.
"""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

from PyQt6.QtCore import QCoreApplication, QObject, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QDialog, QDialogButtonBox, QGridLayout, QLabel, QPushButton, QVBoxLayout,
)


def _tr(text: str) -> str:
    return QCoreApplication.translate("DataUpdatesDialog", text)


# ------------------------------------------------------------------ the checks
def _check_ai4() -> dict | None:
    from setiastro.saspro.model_manager import AI4_REQUIRED_MODELS, model_path, models_root
    need = [f for files in AI4_REQUIRED_MODELS.values() for f in files]
    missing = [f for f in need if not model_path(f).exists()]
    if not missing:
        return None
    return {"key": "ai4", "missing": missing, "total": len(need), "folder": str(models_root())}


def _check_correct() -> dict | None:
    """The newest Aberration Correction model, when it is published and not
    installed. V2 supersedes V1. Both probes fail quietly offline: then there
    is simply nothing to offer."""
    from setiastro.saspro import model_manager as mm
    if mm.correct_v2_model_installed():
        return None
    if mm.check_correct_v2_model_available():
        return {"key": "correct", "version": 2}
    if not mm.correct_model_installed() and mm.check_correct_model_available():
        return {"key": "correct", "version": 1}
    return None


def _check_ai5() -> dict | None:
    from setiastro.saspro import ai5_license as lic
    if lic.load_licence() is None:
        return None                                 # not bought here: nothing to offer
    local = lic.read_local_manifest()
    try:
        remote, _ = lic.fetch_manifest(timeout=10.0)
    except Exception:
        return {"key": "ai5", "unchecked": True}
    need = lic.missing_files(remote)
    if not need:
        return None
    return {"key": "ai5",
            "release": str(remote.get("release") or ""),
            "local": str(local.get("release") or "") if local else None,
            "files": len(need),
            "bytes": sum(int(e["enc_size"]) for e in need)}


def _check_minorbody() -> dict | None:
    from setiastro.saspro.ops.settings import minorbody_data_dir, minorbody_versions
    local, remote = minorbody_versions(minorbody_data_dir(None))
    if not local:
        return None                                 # not installed
    if not remote:
        return {"key": "minorbody", "unchecked": True}
    if remote == local:
        return None
    return {"key": "minorbody", "local": local, "remote": remote}


def _check_gaia() -> list[dict]:
    from setiastro.saspro import gaia_database as gd
    by_kind: dict[str, dict] = {}
    for kind, g, n_old, rels in gd.outdated_groups():
        it = by_kind.setdefault(kind, {"key": "gaia", "kind": kind, "groups": [],
                                       "group_keys": [], "old": set(), "to": g.release,
                                       "gb": 0.0})
        it["groups"].append(QCoreApplication.translate("GaiaDatabase", g.label))
        it["group_keys"].append(g.key)
        it["old"].update(r for r in rels if r)
        if g.size_gb:
            it["gb"] += float(g.size_gb) * n_old / max(1, len(g.filenames))
    out = []
    for kind in ("spectral", "astro"):
        if kind in by_kind:
            it = by_kind[kind]
            it["old"] = sorted(it["old"])
            out.append(it)
    return out


def _check_scripts() -> dict | None:
    from setiastro.saspro.ops import script_repos
    ups = script_repos.find_updates()
    return {"key": "scripts", "updates": ups} if ups else None


_CHECKS = (("ai4", _check_ai4), ("correct", _check_correct), ("ai5", _check_ai5),
           ("minorbody", _check_minorbody), ("gaia", _check_gaia), ("scripts", _check_scripts))


def check() -> dict:
    """{"items": [...], "unchecked": [keys]}, items in a fixed order. The
    network checks run side by side, so the slowest server sets the time
    (about 20 s at worst, when the AI5 hosts hang)."""
    results: dict[str, object] = {}
    with ThreadPoolExecutor(max_workers=len(_CHECKS)) as pool:
        futs = {key: pool.submit(fn) for key, fn in _CHECKS}
        for key, fut in futs.items():
            try:
                results[key] = fut.result()
            except Exception as e:
                print(f"[updates] {key} check failed: {type(e).__name__}: {e}")
                results[key] = None
    items, unchecked = [], []
    for key, _ in _CHECKS:
        r = results.get(key)
        for it in (r if isinstance(r, list) else [r] if r else []):
            if it.get("unchecked"):
                unchecked.append(it["key"])
            else:
                items.append(it)
    if any(it["key"] == "ai4" for it in items):     # the full AI4 download brings the correction models
        items = [it for it in items if it["key"] != "correct"]
    return {"items": items, "unchecked": unchecked}


class _Relay(QObject):
    done = pyqtSignal(object)


def start_check(on_done) -> _Relay:
    """Run check() on a daemon thread and call on_done(result) on the GUI
    thread. Keep the returned relay referenced until then. A daemon thread
    rather than a QThread, so quitting SASpro mid-check can't abort on a
    running QThread."""
    # Import here, on the GUI thread, what the checks use: Qt modules are
    # safest imported there, and it is a one-off cost on an explicit click.
    import importlib
    for mod in ("model_manager", "ai5_license", "gaia_database", "minorbodycatalog", "ops.settings",
                "ops.script_repos"):
        try:
            importlib.import_module("setiastro.saspro." + mod)
        except Exception as e:
            print(f"[updates] {mod} unavailable: {type(e).__name__}: {e}")
    relay = _Relay()
    relay.done.connect(on_done, Qt.ConnectionType.QueuedConnection)

    def _run():
        try:
            res = check()
        except Exception as e:
            print(f"[updates] models and data check failed: {type(e).__name__}: {e}")
            res = {"items": [], "unchecked": []}
        try:
            relay.done.emit(res)
        except RuntimeError:
            pass                                    # SASpro closed meanwhile

    threading.Thread(target=_run, name="saspro-data-update-check", daemon=True).start()
    return relay


def start_script_check(on_done) -> _Relay | None:
    """New versions of installed scripts, for the startup check: calls
    on_done(list) on the GUI thread. None, and no server asked, when nothing is
    installed from a script repository."""
    from setiastro.saspro.ops import script_repos
    if not script_repos.installed():
        return None
    relay = _Relay()
    relay.done.connect(on_done, Qt.ConnectionType.QueuedConnection)

    def _run():
        try:
            ups = script_repos.find_updates()
        except Exception as e:
            print(f"[updates] script check failed: {type(e).__name__}: {e}")
            ups = []
        try:
            relay.done.emit(ups)
        except RuntimeError:
            pass                                    # SASpro closed meanwhile

    threading.Thread(target=_run, name="saspro-script-update-check", daemon=True).start()
    return relay


def start_ai5_check(on_done) -> _Relay:
    """The Cosmic Clarity AI5 check alone, for the startup check: calls
    on_done(item or None) on the GUI thread, the item as check() lists it. On a
    computer without a licence it asks no server. Keep the returned relay
    referenced until then."""
    relay = _Relay()
    relay.done.connect(on_done, Qt.ConnectionType.QueuedConnection)

    def _run():
        try:
            it = _check_ai5()
        except Exception as e:
            print(f"[updates] ai5 check failed: {type(e).__name__}: {e}")
            it = None
        try:
            relay.done.emit(it)
        except RuntimeError:
            pass                                    # SASpro closed meanwhile

    threading.Thread(target=_run, name="saspro-ai5-update-check", daemon=True).start()
    return relay


# ------------------------------------------------------------------ the words
def _size_text(n_bytes: float) -> str:
    mb = n_bytes / 1048576.0
    if mb >= 1024:
        return _tr("{0} GB").format("%.1f" % (mb / 1024))
    return _tr("{0} MB").format("%.0f" % max(1, mb))


def _unchecked_names(keys) -> list[str]:
    names = {"ai5": _tr("Cosmic Clarity AI5 models"),
             "minorbody": _tr("Minor-body catalog")}
    return [names.get(k, k) for k in keys]


def unchecked_text(result: dict | None) -> str:
    keys = (result or {}).get("unchecked") or []
    if not keys:
        return ""
    return _tr("Couldn't check: {0}. Check your internet connection and try again.").format(
        ", ".join(_unchecked_names(keys)))


def all_clear_text(result: dict | None) -> str:
    """The line the Up to Date box adds when nothing else needs a download."""
    if result is None:
        return ""
    text = _tr("Your AI models and data libraries are up to date too.")
    extra = unchecked_text(result)
    return text + ("\n\n" + extra if extra else "")


def _row_words(it: dict) -> tuple[str, str, str, str]:
    """(name, status, button text, tooltip) of one item."""
    key = it["key"]
    if key == "ai4":
        if len(it["missing"]) == it["total"]:
            status = _tr("Not installed. About 2.8 GB.")
        else:
            status = _tr("{0} of {1} files are missing.").format(len(it["missing"]), it["total"])
        tip = (_tr("Models folder: {0}").format(it["folder"]) + "\n"
               + _tr("Missing:") + "\n" + "\n".join("  " + f for f in it["missing"]))
        return _tr("Cosmic Clarity AI4 models"), status, _tr("Download…"), tip
    if key == "correct":
        name = (_tr("Aberration Correction V2 model") if it["version"] == 2
                else _tr("Aberration Correction model"))
        return name, _tr("A new Cosmic Clarity model, not installed yet."), _tr("Download…"), ""
    if key == "ai5":
        size = _size_text(it["bytes"])
        if not it["local"]:
            status = _tr("Not downloaded yet. {0}.").format(size)
        elif it["release"] and it["release"] != it["local"]:
            status = _tr("Release {0} is out (you have {1}). {2} to download.").format(
                it["release"], it["local"], size)
        else:
            status = _tr("{0} files are missing or incomplete. {1} to download.").format(
                it["files"], size)
        return _tr("Cosmic Clarity AI5 models"), status, _tr("Download…"), ""
    if key == "minorbody":
        return (_tr("Minor-body catalog"),
                _tr("Version {0} is out (you have {1}). About 350 MB.").format(
                    it["remote"], it["local"]),
                _tr("Update…"),
                _tr("Asteroid and comet orbits, for marking them on your images."))
    if key == "gaia":
        name = (_tr("Gaia Spectrum Library") if it["kind"] == "spectral"
                else _tr("Gaia Astrometry"))
        status = _tr("Groups still on {0}: {1}.").format(
            ", ".join(it["old"]) or "DR3", ", ".join(" ".join(g.split()) for g in it["groups"]))
        if it["gb"] > 0:
            status += " " + _tr("The {0} files are about {1}.").format(
                it["to"], _size_text(it["gb"] * 1024 ** 3))
        return name, status, _tr("Open Gaia Library…"), _tr(
            "Opens the Gaia Local Library at the first group to update. Each group "
            "updates with its own Update button.")
    if key == "scripts":
        return (_tr("Scripts"),
                _tr("New versions: {0}.").format(", ".join(f"{p.name} {p.version}" for p in it["updates"])),
                _tr("Update…"), "")
    return key, "", "", ""


# ------------------------------------------------------------------ the window
class DataUpdatesDialog(QDialog):
    """The list of out-of-date items. Closes with .choice set to the item whose
    button was clicked (None for Close); the caller then starts it."""

    def __init__(self, result: dict, header: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Models and Data Updates"))
        self.setMinimumWidth(560)
        self.choice = None

        lay = QVBoxLayout(self)
        lay.setSpacing(10)
        if header:
            h = QLabel(header)
            h.setWordWrap(True)
            lay.addWidget(h)
        intro = QLabel(self.tr("These have something new to download:"))
        intro.setWordWrap(True)
        lay.addWidget(intro)

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)
        for r, it in enumerate(result.get("items") or []):
            name, status, btn_text, tip = _row_words(it)
            n = QLabel("<b>%s</b>" % name)
            s = QLabel(status)
            s.setTextFormat(Qt.TextFormat.PlainText)
            s.setWordWrap(True)
            b = QPushButton(btn_text)
            b.setObjectName("data_update_" + it["key"] + ("_" + it["kind"] if it["key"] == "gaia" else ""))
            if tip:
                for w in (n, s, b):
                    w.setToolTip(tip)
            b.clicked.connect(lambda _=False, it=it: self._pick(it))
            grid.addWidget(n, r, 0, Qt.AlignmentFlag.AlignTop)
            grid.addWidget(s, r, 1, Qt.AlignmentFlag.AlignTop)
            grid.addWidget(b, r, 2, Qt.AlignmentFlag.AlignTop)
        lay.addLayout(grid)

        note = unchecked_text(result)
        if note:
            q = QLabel(note)
            q.setWordWrap(True)
            q.setStyleSheet("color:#888;")
            lay.addWidget(q)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def _pick(self, it: dict):
        self.choice = it
        self.accept()


def gaia_point_text(it: dict) -> str:
    return _tr("Click Update to download the {0} files for this group.").format(it.get("to") or "DR4")
