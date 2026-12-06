# src/setiastro/saspro/model_manager.py
from __future__ import annotations

import os
import re
import json
import time
import shutil
import hashlib
import zipfile
import tempfile
from typing import Optional, Callable
from urllib.parse import urlparse, parse_qs
from pathlib import Path

APP_FOLDER_NAME = "SetiAstroSuitePro"  # keep stable
ProgressCB = Optional[Callable[[str], None]]


# The files a working Cosmic Clarity needs, by feature.
AI4_REQUIRED_MODELS = {
    "Cosmic Clarity Sharpen (AI4)": [
        "deep_sharp_stellar_AI4.pth",
        "deep_sharp_stellar_AI4.onnx",
        "deep_nonstellar_sharp_conditional_psf_AI4.pth",
        "deep_nonstellar_sharp_conditional_psf_AI4.onnx",
    ],
    "Cosmic Clarity Denoise (AI4)": [
        "deep_denoise_mono_AI4.pth",
        "deep_denoise_mono_AI4.onnx",
        "deep_denoise_color_AI4.pth",
        "deep_denoise_color_AI4.onnx",
    ],
}

# Later additions, installed by the same download.
AI4_SUPPLEMENT_MODELS = {
    "Walking Noise": [
        "deep_denoise_mono_AI4_1w.pth",
        "deep_denoise_color_AI4_1w.pth",
    ],
    "Aberration Correction V2": [
        "deep_correct_stellar_V2_AI4.pth",
    ],
}


def model_path(filename: str) -> Path:
    p = Path(models_root()) / filename
    return p

def require_model(filename: str) -> Path:
    """
    Return full path to a runtime-managed model file.
    Raises FileNotFoundError with a helpful message if missing.
    """
    p = model_path(filename)
    if not p.exists():
        raise FileNotFoundError(
            f"Model not found: {p}\n"
            f"Expected models in: {models_root()}\n"
            f"Please install/download the Cosmic Clarity models."
        )
    return p

def optional_model_path(filename: str) -> Path | None:
    """
    Return full path to a model file if it exists, None if missing.
    Never raises — use for optional/dev models.
    """
    p = model_path(filename)
    return p if p.exists() else None

def app_data_root() -> str:
    """
    Frozen-safe persistent data root.
    MUST match the benchmark cache dir base (runtime_torch._user_runtime_dir()).
    Example on Windows:
      C:\\Users\\YOU\\AppData\\Local\\SASpro
    """
    from setiastro.saspro.runtime_torch import _user_runtime_dir
    root = Path(_user_runtime_dir())  # this is what benchmark_cache_dir() uses
    root.mkdir(parents=True, exist_ok=True)
    return str(root)


def default_models_root() -> str:
    """The models folder SASpro uses unless the user chose another: beside
    the GPU runtime, in the per-user data folder."""
    p = Path(app_data_root()) / "models"
    p.mkdir(parents=True, exist_ok=True)
    return str(p)


def models_root() -> str:
    """The models folder: the one chosen in Settings (AI Models, Change
    Folder…), else the default. Every model lookup comes through here."""
    from setiastro.saspro.data_locations import get_location, MODELS
    chosen = get_location(MODELS)
    if chosen:
        p = Path(chosen)
        try:
            p.mkdir(parents=True, exist_ok=True)
        except OSError:
            # A drive that is not attached: keep the user's choice, so the
            # tools report missing models instead of filling the C: drive.
            pass
        return str(p)
    return default_models_root()


def models_root_is_custom() -> bool:
    from setiastro.saspro.data_locations import get_location, MODELS
    return get_location(MODELS) is not None


def set_models_root(folder: str | os.PathLike | None) -> None:
    """Use `folder` for the models from now on; None (or the default folder)
    goes back to the default. Takes effect at once: model files are looked
    up per load, and the one cached lookup is cleared here."""
    from setiastro.saspro.data_locations import set_location, same_folder, MODELS
    if folder is not None and same_folder(folder, default_models_root()):
        folder = None
    set_location(MODELS, folder)
    try:
        from setiastro.saspro.resources import get_models_dir
        get_models_dir.cache_clear()
    except Exception:
        pass


def core_model_count(folder: str | os.PathLike) -> tuple[int, int]:
    """(present, needed) for the core Cosmic Clarity files in a folder."""
    need = [f for files in AI4_REQUIRED_MODELS.values() for f in files]
    return sum((Path(folder) / f).exists() for f in need), len(need)


def _has_model_files(folder: Path) -> bool:
    try:
        return any(p.is_file() and p.suffix.lower() in (".pth", ".onnx")
                   for p in folder.iterdir())
    except OSError:
        return False


def find_models_folder(picked: str | os.PathLike) -> Path:
    """The folder the user picked, or the one folder inside it that holds the
    Cosmic Clarity models: unzipping often adds a level
    (Models/SASPro_Models_AI4/...)."""
    p = Path(picked)
    if _has_model_files(p):
        return p
    try:
        hits = [d for d in p.iterdir() if d.is_dir() and _has_model_files(d)
                and core_model_count(d)[0] > 0]
    except OSError:
        hits = []
    return hits[0] if len(hits) == 1 else p


def plan_models_move(src: str | os.PathLike, dst: str | os.PathLike) -> dict:
    """What moving the models in `src` into `dst` would do, file by file:

      copy       (src, dst) pairs for files dst lacks
      dup        src files dst already has at the same size (just deleted)
      conflict   src files dst has at another size: left where they are, the
                 copy in the chosen folder wins
      copy_bytes total size of `copy`

    Subfolders (the SyQon models) are planned the same way. manifest.json
    counts as a duplicate when dst has its own."""
    src, dst = Path(src), Path(dst)
    plan = {"copy": [], "dup": [], "conflict": [], "copy_bytes": 0}
    if not src.is_dir():
        return plan
    for dirpath, _dirs, files in os.walk(src):
        rel = Path(dirpath).relative_to(src)
        for f in files:
            s = Path(dirpath) / f
            d = dst / rel / f
            if f.startswith(".saspro_write_test_") or f.endswith(".part"):
                continue
            try:
                ssz = s.stat().st_size
            except OSError:
                continue
            if not d.exists():
                plan["copy"].append((s, d))
                plan["copy_bytes"] += ssz
            elif (rel == Path(".") and f == "manifest.json") or d.stat().st_size == ssz:
                plan["dup"].append(s)
            else:
                plan["conflict"].append(s)
    return plan


def copy_planned_models(plan: dict, *, progress_cb: ProgressCB = None,
                        should_cancel: Optional[Callable[[], bool]] = None) -> None:
    """Copy step of a move. Nothing in the old folder is touched. Each file
    lands under a .part name and is renamed when complete; on any failure or
    cancel the files copied so far are removed again, so the chosen folder
    is left as it was."""
    done: list[Path] = []
    total = len(plan["copy"])
    try:
        for i, (s, d) in enumerate(plan["copy"], 1):
            if should_cancel is not None and should_cancel():
                raise RuntimeError("Cancelled")
            if progress_cb:
                progress_cb(f"Copying {i}/{total}: {s.name}")
            d.parent.mkdir(parents=True, exist_ok=True)
            part = d.with_name(d.name + ".part")
            shutil.copy2(s, part)
            os.replace(part, d)
            done.append(d)
    except BaseException:
        for d in done:
            try:
                d.unlink()
            except OSError:
                pass
        raise


def delete_moved_models(plan: dict, src: str | os.PathLike) -> list[str]:
    """Delete step of a move, after the switch: the copied files and the
    duplicates leave the old folder, then its empty folders. Returns the
    files that could not be deleted."""
    failed = []
    for s in [s for s, _d in plan["copy"]] + list(plan["dup"]):
        try:
            s.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            failed.append(str(s))
    src = Path(src)
    for dirpath, _dirs, _files in sorted(os.walk(src), key=lambda t: -len(t[0])):
        try:
            if not any(Path(dirpath).iterdir()):
                Path(dirpath).rmdir()
        except OSError:
            pass
    return failed


def installed_manifest_path() -> str:
    return str(Path(models_root()) / "manifest.json")


def read_installed_manifest() -> dict:
    try:
        with open(installed_manifest_path(), "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def write_installed_manifest(d: dict) -> None:
    try:
        with open(installed_manifest_path(), "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2)
    except Exception:
        pass


# ---------------- Google Drive helpers ----------------

_DRIVE_FILE_RE = re.compile(r"/file/d/([a-zA-Z0-9_-]+)")
_DRIVE_ID_RE = re.compile(r"[?&]id=([a-zA-Z0-9_-]+)")


def extract_drive_file_id(url_or_id: str) -> Optional[str]:
    s = (url_or_id or "").strip()
    if not s:
        return None

    # raw id
    if re.fullmatch(r"[0-9A-Za-z_-]{10,}", s):
        return s

    try:
        u = urlparse(s)
        if "drive.google.com" not in (u.netloc or "") and "docs.google.com" not in (u.netloc or ""):
            return None

        m = re.search(r"/file/d/([^/]+)", u.path or "")
        if m:
            return m.group(1)

        qs = parse_qs(u.query or "")
        if "id" in qs and qs["id"]:
            return qs["id"][0]
    except Exception:
        return None

    return None


def _looks_like_html_prefix(b: bytes) -> bool:
    head = (b or b"").lstrip()[:256].lower()
    return head.startswith(b"<!doctype html") or head.startswith(b"<html") or (b"<html" in head)


def _parse_gdrive_download_form(html: str) -> tuple[Optional[str], Optional[dict]]:
    m = re.search(r'<form[^>]+id="download-form"[^>]+action="([^"]+)"', html)
    if not m:
        return None, None
    action = m.group(1)
    params: dict[str, str] = {}

    for name, val in re.findall(
        r'<input[^>]+type="hidden"[^>]+name="([^"]+)"[^>]*value="([^"]*)"', html
    ):
        params[name] = val

    for name in re.findall(
        r'<input[^>]+type="hidden"[^>]+name="([^"]+)"(?![^>]*value=)', html
    ):
        params.setdefault(name, "")

    return action, params

def download_http_file(
    url: str,
    dst_path: str | os.PathLike,
    *,
    progress_cb: ProgressCB = None,
    should_cancel=None,
    timeout: int = 60,
    chunk_size: int = 1024 * 1024,
) -> Path:
    import requests

    dst = Path(dst_path)
    tmp = dst.with_suffix(dst.suffix + ".part")
    tmp.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str):
        if progress_cb:
            progress_cb(msg)

    try:
        tmp.unlink(missing_ok=True)
    except Exception:
        pass

    with requests.Session() as s:
        log(f"Connecting… {url}")
        r = s.get(url, stream=True, timeout=timeout, allow_redirects=True)
        r.raise_for_status()

        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        t_last = time.time()
        done_last = 0

        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if should_cancel and should_cancel():
                    try:
                        f.close()
                        tmp.unlink(missing_ok=True)
                    except Exception:
                        pass
                    raise RuntimeError("Download canceled.")

                if not chunk:
                    continue

                f.write(chunk)
                done += len(chunk)

                now = time.time()
                if now - t_last >= 0.5:
                    if total > 0:
                        pct = (done * 100.0) / total
                        log(f"Downloading… {pct:5.1f}% ({done}/{total} bytes)")
                    else:
                        bps = (done - done_last) / max(now - t_last, 1e-9)
                        log(f"Downloading… {done} bytes ({bps/1024/1024:.1f} MB/s)")
                    t_last = now
                    done_last = done

    os.replace(str(tmp), str(dst))
    log(f"Download complete: {dst}")
    return dst


def download_google_drive_file(
    file_id: str,
    dst_path: str | os.PathLike,
    *,
    progress_cb: ProgressCB = None,
    should_cancel=None,  # callable -> bool
    timeout: int = 60,
    chunk_size: int = 1024 * 1024,
) -> Path:
    """
    Downloads a Google Drive file by ID, handling virus-scan interstitial HTML.
    Writes atomically (dst.part -> dst).
    """
    import requests  # local import to keep import cost down

    fid = extract_drive_file_id(file_id) or file_id
    if not fid:
        raise RuntimeError("No Google Drive file id provided.")

    dst = Path(dst_path)
    tmp = dst.with_suffix(dst.suffix + ".part")
    tmp.parent.mkdir(parents=True, exist_ok=True)

    # The “uc” endpoint is best for download
    url = f"https://drive.google.com/uc?export=download&id={fid}"

    def log(msg: str):
        if progress_cb:
            progress_cb(msg)

    # Clean any old partial
    try:
        tmp.unlink(missing_ok=True)
    except Exception:
        pass

    with requests.Session() as s:
        log("Connecting to Google Drive…")
        r = s.get(url, stream=True, timeout=timeout, allow_redirects=True)

        ctype = (r.headers.get("Content-Type") or "").lower()

        # If HTML, parse the interstitial "download anyway" form and re-request.
        if "text/html" in ctype:
            html = r.text
            r.close()
            action, params = _parse_gdrive_download_form(html)
            if not action or not params:
                raise RuntimeError(
                    "Google Drive returned an interstitial HTML page, but the download form could not be parsed."
                )
            log("Google Drive interstitial detected — confirming download…")
            r = s.get(action, params=params, stream=True, timeout=timeout, allow_redirects=True)

        r.raise_for_status()

        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        t_last = time.time()
        done_last = 0

        first = True
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if should_cancel and should_cancel():
                    try:
                        f.close()
                        tmp.unlink(missing_ok=True)
                    except Exception:
                        pass
                    raise RuntimeError("Download canceled.")

                if not chunk:
                    continue

                if first:
                    first = False
                    # extra safety: even if content-type lies
                    if _looks_like_html_prefix(chunk[:256]):
                        raise RuntimeError(
                            "Google Drive returned HTML instead of the file (permission/confirm issue)."
                        )

                f.write(chunk)
                done += len(chunk)

                now = time.time()
                if now - t_last >= 0.5:
                    if total > 0:
                        pct = (done * 100.0) / total
                        log(f"Downloading… {pct:5.1f}% ({done}/{total} bytes)")
                    else:
                        bps = (done - done_last) / max(now - t_last, 1e-9)
                        log(f"Downloading… {done} bytes ({bps/1024/1024:.1f} MB/s)")
                    t_last = now
                    done_last = done

    os.replace(str(tmp), str(dst))
    log(f"Download complete: {dst}")
    return dst

def install_models_zip_supplement(
    zip_path: str | os.PathLike,
    *,
    progress_cb: ProgressCB = None,
) -> None:
    """
    Extracts a models zip and OVERLAYS it into models_root() without clearing existing files.
    Used for supplement packs (e.g. walking noise models) that add files alongside existing ones.
    """
    dst = Path(models_root())

    tmp_extract = Path(tempfile.gettempdir()) / f"saspro_models_extract_{os.getpid()}_{int(time.time())}"

    def log(msg: str):
        if progress_cb:
            progress_cb(msg)

    try:
        shutil.rmtree(tmp_extract, ignore_errors=True)
    except Exception:
        pass

    try:
        log("Extracting supplement zip…")
        tmp_extract.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(str(zip_path), "r") as z:
            z.extractall(tmp_extract)

        # Normalize top-level folder if present
        root = tmp_extract
        kids = list(root.iterdir())
        if len(kids) == 1 and kids[0].is_dir():
            root = kids[0]

        any_model = any(p.suffix.lower() in (".pth", ".onnx") for p in root.rglob("*"))
        if not any_model:
            raise RuntimeError("Supplement zip did not contain any .pth/.onnx files.")

        log(f"Overlaying supplement into: {dst}")
        dst.mkdir(parents=True, exist_ok=True)

        # Copy only — never delete existing files
        for item in root.iterdir():
            target = dst / item.name
            if item.is_dir():
                shutil.copytree(item, target, dirs_exist_ok=True)
            else:
                shutil.copy2(item, target)
                log(f"Installed: {item.name}")

        log("Supplement models installed.")
    finally:
        shutil.rmtree(tmp_extract, ignore_errors=True)

def install_models_zip(
    zip_path: str | os.PathLike,
    *,
    progress_cb: ProgressCB = None,
    manifest: dict | None = None,
) -> None:
    """
    Extracts a models zip and overlays it into models_root(), replacing matching files
    but never deleting existing files or folders (preserves SyQon and other third-party models).
    Writes manifest.json if provided.
    """
    dst = Path(models_root())

    tmp_extract = Path(tempfile.gettempdir()) / f"saspro_models_extract_{os.getpid()}_{int(time.time())}"

    def log(msg: str):
        if progress_cb:
            progress_cb(msg)

    try:
        shutil.rmtree(tmp_extract, ignore_errors=True)
    except Exception:
        pass

    try:
        log("Extracting models zip…")
        tmp_extract.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(str(zip_path), "r") as z:
            z.extractall(tmp_extract)

        # Normalize top-level folder if present
        root = tmp_extract
        kids = list(root.iterdir())
        if len(kids) == 1 and kids[0].is_dir():
            root = kids[0]

        # Sanity: must contain at least one model file
        any_model = any(p.suffix.lower() in (".pth", ".onnx") for p in root.rglob("*"))
        if not any_model:
            raise RuntimeError("Models zip did not contain any .pth/.onnx files.")

        log(f"Installing to: {dst} (overlay — existing files preserved)")
        dst.mkdir(parents=True, exist_ok=True)

        # Overlay only — copy/overwrite files from zip, never delete anything
        for item in root.iterdir():
            target = dst / item.name
            if item.is_dir():
                shutil.copytree(item, target, dirs_exist_ok=True)
            else:
                shutil.copy2(item, target)
                log(f"Installed: {item.name}")

        if manifest:
            log("Writing manifest…")
            write_installed_manifest(manifest)

        log("Models installed.")
    finally:
        shutil.rmtree(tmp_extract, ignore_errors=True)

def sha256_file(path: str | os.PathLike, *, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

CORRECT_MODEL_TERTIARY_URL = "https://github.com/setiastro/setiastrosuitepro/releases/download/benchmarkFIT/SASPro_Models_AI4_Correct.zip"
CORRECT_MODEL_FILENAME = "deep_correct_stellar_AI4.pth"


def check_correct_model_available() -> bool:
    """
    Probe GitHub to see if the correct model zip has been published yet.
    Does a HEAD request only — never downloads anything.
    Returns True if the asset exists (HTTP 200/302), False if not found or any error.
    """
    import urllib.request
    try:
        req = urllib.request.Request(CORRECT_MODEL_TERTIARY_URL, method="HEAD")
        with urllib.request.urlopen(req, timeout=8) as resp:
            return resp.status < 400
    except Exception:
        return False


def correct_model_installed() -> bool:
    """Returns True if the aberration correction model file is present on disk."""
    return os.path.exists(os.path.join(models_root(), CORRECT_MODEL_FILENAME))

CORRECT_V2_MODEL_TERTIARY_URL = "https://github.com/setiastro/setiastrosuitepro/releases/download/benchmarkFIT/SASPro_Models_AI4_CorrectV2.zip"
CORRECT_V2_MODEL_FILENAME = "deep_correct_stellar_V2_AI4.pth"

def check_correct_v2_model_available() -> bool:
    """Probe GitHub to see if the V2 correct model zip has been published yet."""
    import urllib.request
    try:
        req = urllib.request.Request(CORRECT_V2_MODEL_TERTIARY_URL, method="HEAD")
        with urllib.request.urlopen(req, timeout=8) as resp:
            return resp.status < 400
    except Exception:
        return False

def correct_v2_model_installed() -> bool:
    """Returns True if the V2 aberration correction model file is present on disk."""
    return os.path.exists(os.path.join(models_root(), CORRECT_V2_MODEL_FILENAME))