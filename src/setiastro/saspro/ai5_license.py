# src/setiastro/saspro/ai5_license.py
# SetiAstro Suite Pro - Copyright (c) Franklin Marek (www.setiastro.com)
"""
Cosmic Clarity AI5: the licence key, the model download, and unlocking a model in memory.

The AI5 models are proprietary (not open source, not covered by SASpro's GPLv3) and are sold separately.
A member pastes a licence key into SASpro once. From then on:

  * the key is checked HERE, on the user's own computer, against the public key below. Nothing about
    the user, the key or the images is ever sent anywhere;
  * the encrypted model files (.sasai5) are downloaded from public storage with plain web requests;
  * a model is unlocked in memory when a tool loads it. The unlocked model is never written to disk.

No Qt and no torch in this module, and `cryptography` / `requests` are imported only when used, so it can
be imported from anywhere (workers, the command line) and a missing package gives a plain message.

LICENCE KEY
    SASPRO-AI5-1.<payload>.<signature>
  payload   = base64url (no padding) of compact UTF-8 JSON:
              {"v":1,"p":"cc-ai5","id":"A5-7K2M9QXD","n":"Jane Stargazer","e":"jane@example.com",
               "t":1765560000,"kv":1,"k":"<content key: base64url of 32 bytes>"}
  signature = base64url (no padding) of the Ed25519 signature over the ASCII bytes
              "SASPRO-AI5-1." + payload

ENCRYPTED MODEL FILE (.sasai5)
    header | chunk 0 | chunk 1 | ...
  header   = magic "SASAI5" 0x00 0x01 (8 bytes) | key version u16 | chunk size u32 | plain size u64 |
             salt (16) | nonce prefix (7) | name length u16 | name (UTF-8)            (big-endian)
  file key = HKDF-SHA256(content key, salt=salt, info=b"sasai5 file key v1"), 32 bytes
  chunk i  = AES-256-GCM(file key, nonce = prefix | u32 i | last flag (1 byte), aad = header) over up to
             chunk-size plain bytes; the 16-byte tag follows the ciphertext
  A file that was cut short, re-ordered or edited fails to unlock.

DOWNLOAD
  <base>/ai5_manifest.json lists the files of the current release:
      {"product":"cc-ai5","manifest":1,"release":"5.0.0","key_version":1,
       "files":[{"name":"deep_sharpen_AI5.pth","file":"deep_sharpen_AI5.pth.1d316243b4.sasai5",
                 "size":..., "sha256":..., "enc_size":..., "enc_sha256":...}, ...]}
  `name` is what the tools ask for; `file` carries the first characters of its own hash, so a changed
  model gets a new file name and an unchanged one is never downloaded twice.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import struct
from pathlib import Path
from typing import Callable, Optional

# The public half of the signing key. The private half never leaves the key server.
PUBLIC_KEY = "-NlIh14u8eFlUCzQEyqqSXPBZ-hX66tIR2xlA_kbMDE"

# Where the encrypted files are, tried in this order (each file is checked against the list's SHA-256, so a
# mirror can never hand over a wrong file). First a GitHub release: free to serve, no download charge. Then the
# Backblaze bucket, under a daily spending cap (a capped bucket answers 403 until the cap resets), at two
# addresses: some DNS filters (Pi-hole lists, VPN "malware" blocking) refuse one host while the other works.
DOWNLOAD_BASES = (
    "https://github.com/setiastro/cosmic-clarity-models/releases/download/cc5/",
    "https://f005.backblazeb2.com/file/setiastro-cosmicclarity/ai5/",
    "https://s3.us-east-005.backblazeb2.com/setiastro-cosmicclarity/ai5/",
)
MANIFEST_NAME = "ai5_manifest.json"
MODELS_SUBFOLDER = "ai5"
LICENCE_FILE_NAME = "ai5_licence.key"

PREFIX = "SASPRO-AI5-1."
PRODUCT = "cc-ai5"
SIG_CHARS = 86                    # 64 signature bytes as base64url without padding
MAGIC = b"SASAI5\x00\x01"
HEAD_FIXED = struct.Struct(">8sHIQ16s7sH")
TAG = 16

# (bytes done, bytes in all, a short line of text)
ProgressCB = Optional[Callable[[int, int, str], None]]


class Ai5Error(Exception):
    """Something about AI5 could not be done. str() is plain words for the user; `detail` holds the
    technical error, if any, for a "Show details" box or the log."""

    def __init__(self, message: str, detail: str = ""):
        super().__init__(message)
        self.detail = detail


class LicenceError(Ai5Error):
    """The licence key or an encrypted model file could not be used."""


class DownloadError(Ai5Error):
    """The models could not be downloaded."""


class DownloadCancelled(Ai5Error):
    """The user stopped the download. What arrived so far is kept, and the next try carries on from it."""


# ---------------------------------------------------------------- small helpers
def _b64u_dec(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _crypto():
    """The few pieces of `cryptography` this module uses, imported on first use."""
    try:
        from cryptography.exceptions import InvalidSignature, InvalidTag
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    except Exception as e:                                             # missing, or its DLL failed to load
        raise LicenceError(
            "This SASpro install is missing the part that reads AI5 licence keys. "
            "Update or reinstall SASpro and try again.", detail="cryptography: %r" % (e,)) from None
    return InvalidSignature, InvalidTag, hashes, Ed25519PublicKey, AESGCM, HKDF


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def sha256_file(path: str | os.PathLike, should_cancel=None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            if should_cancel and should_cancel():
                raise DownloadCancelled("Download stopped.")
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- the licence key
def clean_key_text(text: str) -> str:
    """Pull the key out of whatever was pasted: a key broken over several lines, with spaces, quote
    marks, or other text around it. Returns the key in its exact form, or raises LicenceError."""
    squeezed = re.sub(r"[^A-Za-z0-9_.\-]", "", text or "")
    start = squeezed.find(PREFIX)
    if start < 0:
        raise LicenceError("That doesn't look like an AI5 licence key. It starts with SASPRO-AI5.")
    rest = squeezed[start + len(PREFIX):]
    dot = rest.find(".")
    if dot <= 0 or len(rest) < dot + 1 + SIG_CHARS:
        raise LicenceError("The licence key is incomplete. Copy the whole key from the member page, "
                           "to its last character.")
    payload, sig = rest[:dot], rest[dot + 1:dot + 1 + SIG_CHARS]
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", payload) or not re.fullmatch(r"[A-Za-z0-9_\-]+", sig):
        raise LicenceError("The licence key is damaged. Copy it again from the member page.")
    return PREFIX + payload + "." + sig


def verify_licence(text: str, public_key: str | bytes | None = None) -> dict:
    """Check a pasted key. Returns
    {"id", "name", "email", "issued", "key_version", "content_key" (32 bytes), "text" (the clean key)}.
    Raises LicenceError with a message for the user."""
    key_text = clean_key_text(text)
    InvalidSignature, _tag, _hashes, Ed25519PublicKey, _aes, _hkdf = _crypto()
    body, sig_text = key_text.rsplit(".", 1)
    pub = PUBLIC_KEY if public_key is None else public_key
    try:
        raw_pub = _b64u_dec(pub) if isinstance(pub, str) else bytes(pub)
        Ed25519PublicKey.from_public_bytes(raw_pub).verify(_b64u_dec(sig_text), body.encode("ascii"))
    except (InvalidSignature, ValueError):
        raise LicenceError("This licence key is not valid. Copy it again from the member page, "
                           "using the Copy key button there.") from None
    try:
        p = json.loads(_b64u_dec(body[len(PREFIX):]).decode("utf-8"))
        content_key = _b64u_dec(p["k"])
        out = {"id": str(p["id"]), "name": str(p["n"]), "email": str(p["e"]), "issued": int(p["t"]),
               "key_version": int(p["kv"]), "content_key": content_key, "text": key_text}
        ok = p.get("v") == 1 and p.get("p") == PRODUCT and len(content_key) == 32
    except Exception:
        ok = False
    if not ok:
        raise LicenceError("This licence key is for a different product or a newer SASpro. "
                           "Update SASpro and try again.")
    return out


def licence_path() -> Path:
    """The stored key: in the per-user data folder, not the models folder, so moving the models to
    another drive (or unplugging it) never loses the licence."""
    from setiastro.saspro.data_locations import default_root
    return default_root() / LICENCE_FILE_NAME


def save_licence(text: str) -> dict:
    """Check a pasted key and, if it is good, remember it. Returns what verify_licence returns."""
    info = verify_licence(text)
    try:
        _write_atomic(licence_path(), (info["text"] + "\n").encode("ascii"))
    except OSError as e:
        raise LicenceError("The licence key is good, but SASpro could not save it in %s."
                           % licence_path().parent, detail=repr(e)) from None
    return info


def load_licence() -> dict | None:
    """The stored licence, checked again, or None when there is none (or it no longer checks out)."""
    try:
        text = licence_path().read_text(encoding="ascii", errors="ignore")
    except OSError:
        return None
    try:
        return verify_licence(text)
    except LicenceError:
        return None


def clear_licence() -> None:
    try:
        licence_path().unlink()
    except OSError:
        pass


def licensed_to() -> str | None:
    """The name on the stored licence ("Licensed to ..."), or None."""
    lic = load_licence()
    return lic["name"] if lic else None


# ---------------------------------------------------------------- encrypted files
def _file_key(content_key: bytes, salt: bytes) -> bytes:
    _sig, _tag, hashes, _pub, _aes, HKDF = _crypto()
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=salt, info=b"sasai5 file key v1").derive(content_key)


def _nonce(prefix: bytes, index: int, last: bool) -> bytes:
    return prefix + struct.pack(">IB", index, 1 if last else 0)


def read_header(f) -> dict:
    fixed = f.read(HEAD_FIXED.size)
    if len(fixed) != HEAD_FIXED.size:
        raise LicenceError("This is not an AI5 model file, or the download is incomplete.")
    magic, key_version, chunk, plain_size, salt, prefix, name_len = HEAD_FIXED.unpack(fixed)
    if magic != MAGIC or not (1024 <= chunk <= 1 << 26):
        raise LicenceError("This is not an AI5 model file, or it needs a newer SASpro.")
    name_b = f.read(name_len)
    if len(name_b) != name_len:
        raise LicenceError("This AI5 model file is incomplete. Download the AI5 models again.")
    return {"key_version": key_version, "chunk": chunk, "plain_size": plain_size, "salt": salt, "prefix": prefix,
            "name": name_b.decode("utf-8", "replace"), "header": fixed + name_b}


def decrypt_chunks(f, content_key: bytes, key_version: int | None = None):
    """Yield the plain bytes of an encrypted file object, chunk by chunk. Nothing is written to disk."""
    h = read_header(f)
    if key_version is not None and h["key_version"] != key_version:
        raise LicenceError("These AI5 models are newer than your licence key. Get your key again on the "
                           "member page (same name and email) and enter it in SASpro.")
    _sig, InvalidTag, _hashes, _pub, AESGCM, _hkdf = _crypto()
    aes = AESGCM(_file_key(content_key, h["salt"]))
    chunk, total = h["chunk"], h["plain_size"]
    n_chunks = max(1, -(-total // chunk))
    done = 0
    for i in range(n_chunks):
        want = min(chunk, total - done)
        block = f.read(want + TAG)
        try:
            if len(block) != want + TAG:
                raise InvalidTag
            plain = aes.decrypt(_nonce(h["prefix"], i, i == n_chunks - 1), block, h["header"])
        except InvalidTag:
            raise LicenceError("This AI5 model file could not be unlocked: it is damaged or incomplete. "
                               "Download the AI5 models again.") from None
        done += want
        yield plain
    if f.read(1):
        raise LicenceError("This AI5 model file has extra data after its end. Download the AI5 models again.")


def decrypt_to_bytes(path_or_file, content_key: bytes, key_version: int | None = None) -> bytes:
    if hasattr(path_or_file, "read"):
        return b"".join(decrypt_chunks(path_or_file, content_key, key_version))
    with open(path_or_file, "rb") as f:
        return b"".join(decrypt_chunks(f, content_key, key_version))


# ---------------------------------------------------------------- the download list
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]{0,150}")
_HEX64 = re.compile(r"[0-9a-f]{64}")


def check_manifest(d) -> dict:
    """Return the manifest if it is one this SASpro can use; raise DownloadError otherwise. File names are
    checked so that nothing in a manifest can point outside the AI5 folder."""
    if not isinstance(d, dict) or d.get("product") != PRODUCT:
        raise DownloadError("The AI5 download list is damaged. Try again in a few minutes.")
    if d.get("manifest") != 1:
        raise DownloadError("These AI5 models need a newer SASpro. Update SASpro and try again.")
    files = d.get("files")
    ok = isinstance(files, list) and len(files) > 0
    seen = set()
    for e in files if ok else []:
        ok = (isinstance(e, dict)
              and isinstance(e.get("name"), str) and bool(_SAFE_NAME.fullmatch(e["name"]))
              and isinstance(e.get("file"), str) and bool(_SAFE_NAME.fullmatch(e["file"]))
              and e["file"].endswith(".sasai5") and e["name"] not in seen
              and isinstance(e.get("enc_size"), int) and e["enc_size"] > HEAD_FIXED.size
              and isinstance(e.get("size"), int) and e["size"] >= 0
              and isinstance(e.get("enc_sha256"), str) and bool(_HEX64.fullmatch(e["enc_sha256"]))
              and ("set" not in e or (isinstance(e["set"], str) and bool(_SAFE_NAME.fullmatch(e["set"])))))
        if not ok:
            break
        seen.add(e["name"])
    if not ok:
        raise DownloadError("The AI5 download list is damaged. Try again in a few minutes.")
    return d


def models_dir() -> Path:
    """Where the encrypted AI5 files live: a subfolder of the models folder, so it follows that folder
    when the user moves it (Settings, AI Models)."""
    from setiastro.saspro.model_manager import models_root
    return Path(models_root()) / MODELS_SUBFOLDER


def local_manifest_path() -> Path:
    return models_dir() / MANIFEST_NAME


def read_local_manifest() -> dict | None:
    try:
        with open(local_manifest_path(), "r", encoding="utf-8") as f:
            return check_manifest(json.load(f))
    except Exception:
        return None


def wanted_sets() -> tuple:
    """The optional file sets this computer uses besides the PyTorch models. An entry of the download list may
    carry "set": such a file is downloaded, and counted as missing, only on a computer that wants its set.
    "onnx": the nets for ONNX Runtime with DirectML, a Windows computer without an NVIDIA card (ai5_onnx).
    "onnx1024": Dark Star's second ONNX twins, for the 1024 px tiles it runs from 2.3.2 on; those computers
    when the card has the memory for them (ai5_onnx.wide_wanted).
    Cheap: it imports neither torch nor onnxruntime."""
    try:
        from setiastro.saspro.cosmicclarity_engines import ai5_onnx
        if not ai5_onnx.wanted():
            return ()
        return (ai5_onnx.ONNX_SET, ai5_onnx.ONNX_WIDE_SET) if ai5_onnx.wide_wanted() else (ai5_onnx.ONNX_SET,)
    except Exception:
        return ()


def missing_files(manifest: dict, sets=None) -> list[dict]:
    """The manifest entries whose file is not here at its full size. Entries of an optional set count only when
    the set is in `sets` (None = the sets this computer wants)."""
    out = []
    folder = models_dir()
    sets = wanted_sets() if sets is None else tuple(sets)
    for e in manifest["files"]:
        if e.get("set") is not None and e["set"] not in sets:
            continue
        try:
            ok = (folder / e["file"]).stat().st_size == e["enc_size"]
        except OSError:
            ok = False
        if not ok:
            out.append(e)
    return out


def installed_manifest() -> dict | None:
    """The local manifest when every file it names is here, else None."""
    m = read_local_manifest()
    if m is None or missing_files(m):
        return None
    return m


def models_ready() -> bool:
    return installed_manifest() is not None


def has_model(name: str) -> bool:
    """Is the file of the download-list entry `name` on this computer at its full size? (Whatever its set.)"""
    m = read_local_manifest()
    e = next((x for x in m["files"] if x["name"] == name), None) if m else None
    if e is None:
        return False
    try:
        return (models_dir() / e["file"]).stat().st_size == e["enc_size"]
    except OSError:
        return False


def status() -> dict:
    """One call for a dialog or a tool: is there a licence, and are the models here?"""
    lic = load_licence()
    m = read_local_manifest()
    missing = missing_files(m) if m else []
    return {
        "licensed": lic is not None,
        "name": lic["name"] if lic else None,
        "email": lic["email"] if lic else None,
        "id": lic["id"] if lic else None,
        "models_ready": m is not None and not missing,
        "release": m.get("release") if m else None,
        "models": [e["name"] for e in m["files"]] if m else [],
        "folder": str(models_dir()),
    }


# ---------------------------------------------------------------- downloading
def _requests():
    try:
        import requests
    except Exception as e:
        raise DownloadError("This SASpro install is missing the part that downloads files. "
                            "Update or reinstall SASpro and try again.", detail="requests: %r" % (e,)) from None
    return requests


_AGENT = {"User-Agent": "SASpro"}


def _no_connection(errors: list[str]) -> DownloadError:
    return DownloadError(
        "SASpro couldn't reach the AI5 download server. Check your internet connection, then try again. "
        "A firewall, VPN or ad blocker that filters web addresses can also cause this.",
        detail="\n".join(errors))


def fetch_manifest(timeout: float = 30.0, bases=None) -> tuple[dict, int]:
    """Read the current download list. Returns (manifest, index of the address that answered)."""
    requests = _requests()
    bases = DOWNLOAD_BASES if bases is None else bases
    errors = []
    for i, base in enumerate(bases):
        url = base + MANIFEST_NAME
        try:
            r = requests.get(url, timeout=timeout, headers=_AGENT)
            r.raise_for_status()
            return check_manifest(r.json()), i
        except DownloadError:
            raise
        except Exception as e:                     # connection, DNS, timeout, HTTP status, not JSON
            errors.append("%s -> %r" % (url, e))
    raise _no_connection(errors)


def _fetch_to_part(requests, url: str, part: Path, size: int, progress, should_cancel, done_before: int,
                   total: int, label: str) -> None:
    """Download url into `part`, carrying on from whatever `part` already holds."""
    have = 0
    try:
        have = part.stat().st_size
    except OSError:
        pass
    if have > size:
        part.unlink()
        have = 0
    if have == size:
        return
    headers = dict(_AGENT)
    if have:
        headers["Range"] = "bytes=%d-" % have
    with requests.get(url, stream=True, timeout=(20, 60), headers=headers) as r:
        if r.status_code == 416:                                   # our part is not a prefix the server accepts
            part.unlink()
            raise requests.exceptions.ConnectionError("range refused; starting over")
        r.raise_for_status()
        if have and r.status_code != 206:                          # the server sent the whole file again
            have = 0
        with open(part, "ab" if have else "wb") as f:
            # small pieces: when a connection drops, only the piece in flight is lost
            for block in r.iter_content(chunk_size=1 << 16):
                if should_cancel and should_cancel():
                    raise DownloadCancelled("Download stopped. What arrived so far is kept.")
                if not block:
                    continue
                f.write(block)
                have += len(block)
                if progress:
                    progress(done_before + have, total, label)
    if have < size:
        raise requests.exceptions.ConnectionError("the connection closed early (%d of %d bytes)" % (have, size))


def sync_models(progress: ProgressCB = None, should_cancel=None, bases=None, sets=None) -> dict:
    """Bring the AI5 folder up to the current release: download what is missing, check every download
    against the list, then drop files of older releases. Needs no licence: the files are useless
    without one. Returns {"release", "downloaded" (files), "bytes", "models"}.
    sets: the optional sets to fetch too (None = the ones this computer wants, see wanted_sets).
    Raises DownloadError, or DownloadCancelled when should_cancel() turned true."""
    requests = _requests()
    bases = DOWNLOAD_BASES if bases is None else bases
    if progress:
        progress(0, 0, "Checking for the AI5 models…")
    manifest, first = fetch_manifest(bases=bases)
    folder = models_dir()
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise DownloadError("SASpro can't write to the models folder %s. Check that its drive is attached."
                            % folder, detail=repr(e)) from None
    need = missing_files(manifest, sets)
    total = sum(e["enc_size"] for e in need)
    if need:
        part_bytes = 0
        for e in need:
            try:
                part_bytes += min((folder / (e["file"] + ".part")).stat().st_size, e["enc_size"])
            except OSError:
                pass
        from setiastro.saspro.data_locations import free_bytes
        free = free_bytes(folder)
        if free is not None and free < (total - part_bytes) + (64 << 20):
            raise DownloadError("The AI5 models need %d MB of free space in %s, and there are %d MB."
                                % ((total - part_bytes + (64 << 20)) >> 20, folder, free >> 20))
    done = 0
    for n, e in enumerate(need, 1):
        dst = folder / e["file"]
        part = folder / (e["file"] + ".part")
        label = "Downloading %s (%d of %d)" % (e["name"], n, len(need))
        errors = []
        ok = False
        for k in range(len(bases)):
            base = bases[(first + k) % len(bases)]
            for _attempt in range(3):                              # each try carries on from the .part file
                try:
                    _fetch_to_part(requests, base + e["file"], part, e["enc_size"], progress, should_cancel,
                                   done, total, label)
                    ok = True
                    break
                except Ai5Error:
                    raise
                except Exception as err:
                    errors.append("%s -> %r" % (base + e["file"], err))
            if ok:
                first = (first + k) % len(bases)
                break
        if not ok:
            raise _no_connection(errors)
        if progress:
            progress(done + e["enc_size"], total, "Checking %s" % e["name"])
        if part.stat().st_size != e["enc_size"] or sha256_file(part, should_cancel) != e["enc_sha256"]:
            try:
                part.unlink()
            except OSError:
                pass
            raise DownloadError("%s arrived damaged. Try the download again." % e["name"])
        os.replace(part, dst)
        done += e["enc_size"]
    _write_atomic(local_manifest_path(), json.dumps(manifest, indent=1).encode("utf-8"))
    keep = {e["file"] for e in manifest["files"]}
    try:
        for p in folder.iterdir():                                 # files of older releases, stale parts
            stem = p.name[:-5] if p.name.endswith(".part") else p.name
            if p.is_file() and stem.endswith(".sasai5") and stem not in keep:
                try:
                    p.unlink()
                except OSError:
                    pass
    except OSError:
        pass
    from setiastro.saspro import galaxy_catalogue               # Dark Star's galaxy list; it fetches it itself if this fails
    galaxy_catalogue.ensure((lambda text: progress(total, total, text)) if progress else None, should_cancel)
    if progress:
        progress(total, total, "The AI5 models are ready.")
    return {"release": manifest.get("release"), "downloaded": len(need), "bytes": total,
            "models": [e["name"] for e in manifest["files"]]}


# ---------------------------------------------------------------- loading a model
def open_model(name: str) -> io.BytesIO:
    """The unlocked model `name` (as the manifest names it, e.g. "deep_sharpen_AI5.pth") as an in-memory
    file for torch.load. Raises LicenceError when there is no licence or the models are not here."""
    lic = load_licence()
    if lic is None:
        raise LicenceError("Cosmic Clarity AI5 needs a licence key. Enter your key to unlock it.")
    m = read_local_manifest()
    entry = next((e for e in m["files"] if e["name"] == name), None) if m else None
    if entry is None:
        raise LicenceError("The AI5 model %s is not on this computer yet. Download the AI5 models." % name)
    path = models_dir() / entry["file"]
    try:
        data = decrypt_to_bytes(path, lic["content_key"], lic["key_version"])
    except OSError as e:
        raise LicenceError("The AI5 model %s is not on this computer yet. Download the AI5 models." % name,
                           detail=repr(e)) from None
    if len(data) != entry["size"]:
        raise LicenceError("This AI5 model file could not be unlocked: it is damaged or incomplete. "
                           "Download the AI5 models again.")
    return io.BytesIO(data)


def load_checkpoint(name: str, torch, map_location="cpu"):
    """torch.load of an unlocked AI5 model. weights_only=True: a model file can never run code."""
    return torch.load(open_model(name), map_location=map_location, weights_only=True)
