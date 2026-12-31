# src/setiastro/saspro/ops/script_repos.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
Script repositories: how creators share scripts, and how everyone gets updates.

A creator keeps one small JSON file, ``saspro.sri``, and one zip per package on
any https address (a GitHub repository, usually). The .sri names each zip with
its SHA-256 and size. SASpro reads the .sri, installs a zip only when it matches,
and offers an update when the version in the .sri goes up. Same idea as a
PixInsight .xri file; the format is described in docs/script_publishing.html.

This module is the part without windows (those are in script_repos_dialog.py):

    index_url()        what a person pastes -> the address of the .sri
    read_repo()        fetch and check a .sri
    install()          fetch, check and unpack one package
    remove()           take one out again
    find_updates()     what has a newer version (reads only the repositories
                       something is installed from)
    build_package()    the creator's side: write the zip and the .sri

What the SHA-256 is for: it proves the zip is the one the .sri names, whole and
unchanged. It is not a signature: whoever controls the repository controls both.
So nothing here installs or updates by itself; every install starts with a click.

Installed packages live in SASpro/script_packages/<package id>/, apart from the
user's own SASpro/scripts folder, so an update can never overwrite a script
someone wrote or edited there.
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import re
import shutil
import sys
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from PyQt6.QtCore import QCoreApplication

INDEX_NAME = "saspro.sri"
FORMAT = 1
RECORD = ".saspro-package.json"         # what is installed, inside the package folder
MAX_INDEX = 2 * 1024 * 1024
MAX_ZIP = 200 * 1024 * 1024
MAX_UNPACKED = 1024 * 1024 * 1024
MAX_FILES = 5000
PLATFORMS = ("windows", "macos", "linux")

_UA = {"User-Agent": "SetiAstroSuitePro"}
_ID = re.compile(r"[a-z0-9][a-z0-9._-]{1,78}[a-z0-9]")
_VERSION = re.compile(r"\d+(\.\d+){0,4}([._-]?[a-z][a-z0-9._-]{0,20})?", re.I)
_SHA = re.compile(r"[0-9a-f]{64}")
_WIN_RESERVED = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?", re.I)
# Programs, launchers and compiled Python: things nobody can read before
# running them, or that only suit one operating system.
_NOT_ALLOWED = re.compile(
    r"\.(exe|dll|pyd|dylib|com|msi|scr|bat|cmd|ps1|vbs|sh|command|jar|pyc|pyo)$|\.so(\.\d+)*$", re.I)
_SKIP_DIRS = {"__pycache__", "__macosx", ".git", ".svn", ".vscode", ".idea", ".venv", "venv"}
_SKIP_FILES = {".ds_store", "thumbs.db", "desktop.ini", ".gitignore", ".gitattributes"}
# Modules that come with hardware acceleration (Preferences), not with SASpro.
RUNTIME_MODULES = {"torch", "torchvision", "torchaudio"}


def _tr(text: str) -> str:
    return QCoreApplication.translate("ScriptRepos", text)


class RepoError(Exception):
    """Something the user can be told as it stands (already translated)."""


class OtherSource(RepoError):
    """The package is installed from a different repository."""


# --------------------------------------------------------------------- folders
def packages_dir(create: bool = True) -> Path:
    from setiastro.saspro.ops.scripts import get_scripts_dir
    d = get_scripts_dir().parent / "script_packages"
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def _write_json(path: Path, data) -> None:
    tmp = path.with_name(path.name + ".new")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# -------------------------------------------------------- the user's repositories
def saved_repos() -> list[dict]:
    """[{"url", "name", "author"}, ...] in the order they were added."""
    data = _read_json(packages_dir() / "repositories.json")
    out = []
    for r in (data or {}).get("repositories", []) if isinstance(data, dict) else []:
        if isinstance(r, dict) and isinstance(r.get("url"), str) and r["url"]:
            out.append({"url": r["url"], "name": str(r.get("name") or ""),
                        "author": str(r.get("author") or "")})
    return out


def _save_repos(repos: list[dict]) -> None:
    _write_json(packages_dir() / "repositories.json", {"repositories": repos})


def same_url(a: str, b: str) -> bool:
    return a.rstrip("/").casefold() == b.rstrip("/").casefold()


def remember_repo(repo: "Repo") -> None:
    repos = saved_repos()
    row = {"url": repo.url, "name": repo.name, "author": repo.author}
    for i, r in enumerate(repos):
        if same_url(r["url"], repo.url):
            if r != row:
                repos[i] = row
                _save_repos(repos)
            return
    _save_repos(repos + [row])


def forget_repo(url: str) -> None:
    _save_repos([r for r in saved_repos() if not same_url(r["url"], url)])


def move_repo(old: str, repo: "Repo") -> list[str]:
    """`repo` is the repository at `old`, now at another address: it keeps its
    place in the list, and scripts installed from `old` take their updates from
    the new one. Returns the names of those scripts."""
    rows = saved_repos()
    if any(same_url(r["url"], repo.url) for r in rows) and not same_url(old, repo.url):
        raise RepoError(_tr("That repository is already in your list."))
    mine = {pid: rec for pid, rec in installed().items() if same_url(str(rec.get("repo") or ""), old)}
    row = {"url": repo.url, "name": repo.name, "author": repo.author}
    new = [row if same_url(r["url"], old) else r for r in rows]
    root, done = packages_dir(), []
    try:
        for pid, rec in mine.items():
            _write_json(root / pid / RECORD, {**rec, "repo": repo.url, "repo_name": repo.name})
            done.append(pid)
        _save_repos(new if row in new else new + [row])
    except OSError as e:
        for pid in done:                            # all of it or none of it
            try:
                _write_json(root / pid / RECORD, mine[pid])
            except OSError:
                pass
        raise RepoError(_tr("{0} could not be written: {1}").format(e.filename or root, e.strerror or e)) from e
    return [str(rec.get("name") or pid) for pid, rec in mine.items()]


# ------------------------------------------------------------------- addresses
def index_url(text: str) -> str:
    """The address of the .sri for what a person typed or pasted: a GitHub or
    GitLab page, "owner/repository", a folder on a web site, the .sri itself,
    or a .sri file on this computer (how a creator tries one before uploading)."""
    t = (text or "").strip().strip("\"'<>").strip()
    if not t:
        raise RepoError(_tr("Paste the address of a script repository first."))
    if t.lower().startswith("file:"):
        t = urllib.request.url2pathname(urllib.parse.urlsplit(t).path)
    p = Path(t).expanduser()
    try:
        if p.is_dir() and (p / INDEX_NAME).is_file():
            p = p / INDEX_NAME
        if p.is_file():
            if p.suffix.lower() != ".sri":
                raise RepoError(_tr("{0} is not a .sri file.").format(p.name))
            return str(p.resolve())
    except OSError:
        pass
    m = re.fullmatch(r"([\w.-]+)/([\w.-]+)", t)
    if m and "." not in m[1]:                       # owner/repository (a host has a dot)
        t = f"https://github.com/{t}"
    if "://" not in t:
        t = "https://" + t
    u = urllib.parse.urlsplit(t)
    host = (u.hostname or "").lower()
    if not host:
        raise RepoError(_tr("That is not a web address."))
    parts = [x for x in u.path.split("/") if x]
    if host in ("github.com", "www.github.com") and len(parts) >= 2:
        owner, repo, rest = parts[0], re.sub(r"\.git$", "", parts[1]), parts[2:]
        branch, sub = "HEAD", []                    # HEAD: whichever branch is the default
        if len(rest) >= 2 and rest[0] in ("tree", "blob", "raw"):
            branch, sub = rest[1], rest[2:]
        if not (sub and sub[-1].lower().endswith(".sri")):
            sub = sub + [INDEX_NAME]
        return "https://raw.githubusercontent.com/" + "/".join([owner, repo, branch] + sub)
    if host == "gitlab.com" and len(parts) >= 2:
        if "-" in parts:
            i = parts.index("-")
            proj, rest = parts[:i], parts[i + 1:]
        else:
            proj, rest = parts, []
        proj[-1] = re.sub(r"\.git$", "", proj[-1])
        branch, sub = "HEAD", []
        if len(rest) >= 2 and rest[0] in ("tree", "blob", "raw"):
            branch, sub = rest[1], rest[2:]
        if not (sub and sub[-1].lower().endswith(".sri")):
            sub = sub + [INDEX_NAME]
        return "https://gitlab.com/" + "/".join(proj + ["-", "raw", branch] + sub)
    path = u.path if u.path.lower().endswith(".sri") else u.path.rstrip("/") + "/" + INDEX_NAME
    return urllib.parse.urlunsplit((u.scheme.lower(), u.netloc, path, u.query, ""))


def is_local(url: str) -> bool:
    return "://" not in url


def web_page(url: str) -> str:
    """The page a person can open in a browser for a .sri address."""
    m = re.match(r"https://raw\.githubusercontent\.com/([^/]+)/([^/]+)/", url)
    if m:
        return f"https://github.com/{m[1]}/{m[2]}"
    m = re.match(r"(https://gitlab\.com/.+?)/-/raw/", url)
    if m:
        return m[1]
    return url.rsplit("/", 1)[0] + "/"


def share_address(url: str) -> str:
    """The address to show and to give other people for a .sri address: the
    shortest one that index_url turns back into `url`."""
    folder, _, name = url.rpartition("/")
    short = ""
    m = re.fullmatch(r"https://raw\.githubusercontent\.com/([^/]+/[^/]+)/([^/]+)((?:/[^/]+)*)", folder)
    if m:
        short = "https://github.com/" + m[1]
    else:
        m = re.fullmatch(r"(https://gitlab\.com/.+?)/-/raw/([^/]+)((?:/[^/]+)*)", folder)
        if m:
            short = m[1]
    if m:
        dash = "/-" if short.startswith("https://gitlab.com/") else ""
        if name != INDEX_NAME:
            short += f"{dash}/blob/{m[2]}{m[3]}/{name}"
        elif m[2] != "HEAD" or m[3]:
            short += f"{dash}/tree/{m[2]}{m[3]}"
    elif name == INDEX_NAME and not is_local(url):
        short = folder
    try:
        return short if short and index_url(short) == url else url
    except RepoError:
        return url


def _allowed(url: str) -> bool:
    u = urllib.parse.urlsplit(url)
    return u.scheme == "https" or (u.scheme == "http" and u.hostname in ("127.0.0.1", "localhost"))


def _fetch(url: str, limit: int, progress=None, landed: list | None = None) -> bytes:
    """The bytes at `url`, never more than `limit` (+1, so the caller can tell).
    `landed` receives the address they came from in the end, after any redirects."""
    if is_local(url):
        try:
            with open(url, "rb") as f:
                return f.read(limit + 1)
        except OSError as e:
            raise RepoError(_tr("Could not read {0}: {1}").format(url, e.strerror or e)) from e
    if not _allowed(url):
        raise RepoError(_tr("The address must start with https://"))
    import requests
    try:
        with requests.get(url, headers=_UA, stream=True, timeout=(10, 30)) as r:
            for hop in list(r.history) + [r]:
                if not _allowed(hop.url):
                    raise RepoError(_tr("The address must start with https://"))
            if r.status_code == 404:
                raise RepoError(_tr("Nothing was found at {0}").format(url))
            if r.status_code != 200:
                raise RepoError(_tr("{0} answered with error {1}.").format(
                    urllib.parse.urlsplit(url).hostname, r.status_code))
            if landed is not None:
                landed.append(r.url)
            out = io.BytesIO()
            for chunk in r.iter_content(256 * 1024):
                out.write(chunk)
                if progress:
                    progress(out.tell())
                if out.tell() > limit:
                    break
            return out.getvalue()
    except requests.RequestException as e:
        raise RepoError(_tr("Could not reach {0}. Check your internet connection and the address.").format(
            urllib.parse.urlsplit(url).hostname)) from e


# -------------------------------------------------------------------- versions
def version_key(v: str):
    """Something comparable for a version number ("1.10" is newer than "1.9")."""
    try:
        from packaging.version import Version
        return (1, Version(v))
    except Exception:
        nums = [int(x) for x in re.findall(r"\d+", v or "")[:6]]
        return (0, tuple(nums + [0] * (6 - len(nums))))


def is_newer(a: str, b: str) -> bool:
    ka, kb = version_key(a), version_key(b)
    if ka[0] != kb[0]:                              # one of them is not a standard version
        nums = [tuple(([int(x) for x in re.findall(r"\d+", v)] + [0] * 6)[:6]) for v in (a, b)]
        return nums[0] > nums[1]
    return ka[1] > kb[1]


def saspro_version() -> str:
    try:
        from setiastro.saspro.versioning import get_app_version
        return str(get_app_version("setiastrosuitepro"))
    except Exception:
        return ""


def this_platform() -> str:
    return "windows" if sys.platform.startswith("win") else "macos" if sys.platform == "darwin" else "linux"


# ------------------------------------------------------------- the .sri, as read
@dataclass
class Package:
    id: str
    name: str
    version: str
    scripts: list[str]
    file: str
    sha256: str
    size: int
    description: str = ""
    notes: str = ""
    date: str = ""
    min_saspro: str = ""
    platforms: list[str] = field(default_factory=list)
    requires: list[str] = field(default_factory=list)
    homepage: str = ""
    repo_url: str = ""
    repo_name: str = ""
    author: str = ""
    found_at: str = ""                              # where repo_url led, when it is forwarded

    def zip_urls(self) -> list[str]:
        """Where the zip can be: next to the .sri's address, then next to the
        file that address is forwarded to (a web site that keeps the list and
        the zips on GitHub forwards only the .sri)."""
        if "://" in self.file:
            return [self.file]
        if is_local(self.repo_url):
            return [str(Path(self.repo_url).parent / self.file)]
        name = urllib.parse.quote(self.file, safe="/%")
        out = [urllib.parse.urljoin(u.split("?", 1)[0], name) for u in (self.repo_url, self.found_at) if u]
        return list(dict.fromkeys(out))

    def blocker(self) -> str:
        """Why this package can't be installed here; "" when it can."""
        if self.platforms and this_platform() not in self.platforms:
            names = {"windows": "Windows", "macos": "macOS", "linux": "Linux"}
            return _tr("Only for {0}").format(", ".join(names[p] for p in self.platforms))
        have = saspro_version()
        if self.min_saspro and re.match(r"\d", have) and is_newer(self.min_saspro, have):
            return _tr("Needs SASpro {0} or newer").format(self.min_saspro)
        return ""

    def missing_modules(self) -> list[str]:
        """The Python modules it lists that this SASpro doesn't have."""
        import importlib.util
        out = []
        for m in self.requires:
            top = m.split(".")[0]
            if top in RUNTIME_MODULES or top in sys.modules:
                continue
            try:
                if importlib.util.find_spec(top) is None:
                    out.append(top)
            except (ImportError, ValueError, AttributeError):
                out.append(top)
        return out


@dataclass
class Repo:
    url: str
    name: str
    author: str = ""
    description: str = ""
    homepage: str = ""
    packages: list[Package] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)       # packages left out, and why


def _text(d: dict, key: str, limit: int = 4000) -> str:
    v = d.get(key, "")
    return v.strip()[:limit] if isinstance(v, str) else ""


def _name_list(d: dict, key: str) -> list[str]:
    v = d.get(key) or []
    if isinstance(v, str):
        v = [v]
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        raise RepoError(_tr("\"{0}\" must be a list of names").format(key))
    return [x.strip() for x in v if x.strip()]


def check_id(pid: str) -> str:
    """Why `pid` can't be a package id; "" when it can. It is a folder name on
    every system, and what ties an update to the package it updates."""
    if (not isinstance(pid, str) or not _ID.fullmatch(pid) or ".." in pid
            or pid.endswith((".old", ".new"))       # install()'s own working folders
            or _WIN_RESERVED.fullmatch(pid)):
        return _tr("the id must be 3 to 80 lowercase letters, digits, dots, dashes or "
                   "underscores, such as yourname.scriptname")
    return ""


def check_version(v: str) -> str:
    if not isinstance(v, str) or not _VERSION.fullmatch(v):
        return _tr("the version must be numbers with dots, such as 1.0 or 1.4.2")
    return ""


def bad_path(name: str) -> str:
    """Why a path inside a zip is refused; "" when it is fine everywhere."""
    raw = name.replace("\\", "/")
    parts = raw.split("/")
    if (raw.startswith("/") or ".." in parts or "." in parts or "" in parts or ":" in raw
            or any(ord(c) < 32 or c in '<>"|?*' for c in raw)
            or any(p != p.rstrip(". ") or _WIN_RESERVED.fullmatch(p) for p in parts)):
        return _tr("the path {0} is not allowed").format(name)
    if parts[-1] == RECORD:
        return _tr("the file name {0} is reserved").format(RECORD)
    if _NOT_ALLOWED.search(parts[-1]):
        return _tr("{0} is a program or compiled file; a package holds Python and data files only").format(name)
    return ""


def _skipped(name: str) -> bool:
    """Leftovers of the operating system, the editor or Python: never installed."""
    parts = [p.lower() for p in name.replace("\\", "/").split("/") if p]
    return (not parts or parts[-1] in _SKIP_FILES or parts[-1].startswith("._")
            or any(p in _SKIP_DIRS for p in parts))


def _package_from(d, repo: Repo) -> Package:
    if not isinstance(d, dict):
        raise RepoError(_tr("a package entry is not a JSON object"))
    pid = _text(d, "id", 80)
    if why := check_id(pid):
        raise RepoError(why)
    version = _text(d, "version", 40)
    if why := check_version(version):
        raise RepoError(why)
    sha = _text(d, "sha256", 80).lower()
    if not _SHA.fullmatch(sha):
        raise RepoError(_tr("\"sha256\" must be the zip's 64-character SHA-256"))
    size = d.get("size")
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise RepoError(_tr("\"size\" must be the zip's size in bytes"))
    if size > MAX_ZIP:
        raise RepoError(_tr("the zip is larger than {0} MB").format(MAX_ZIP // 1048576))
    file = _text(d, "file", 1000)
    if "://" in file:
        if not _allowed(file):
            raise RepoError(_tr("\"file\" must be a file name or an https:// address"))
    elif not file or bad_path(file):
        raise RepoError(_tr("\"file\" must be a file name or an https:// address"))
    scripts = _name_list(d, "scripts")
    if not scripts:
        raise RepoError(_tr("\"scripts\" must name at least one .py file in the zip"))
    for s in scripts:
        if not s.lower().endswith(".py") or bad_path(s):
            raise RepoError(_tr("\"scripts\" must name .py files in the zip, not {0}").format(s))
    platforms = [p.lower() for p in _name_list(d, "platforms")]
    if set(platforms) - set(PLATFORMS):
        raise RepoError(_tr("\"platforms\" can hold windows, macos and linux"))
    min_saspro = _text(d, "min_saspro", 40)
    if min_saspro and check_version(min_saspro):
        raise RepoError(_tr("\"min_saspro\" must be a SASpro version, such as 2.3.9"))
    home = _text(d, "homepage", 1000)
    return Package(
        id=pid, name=_text(d, "name", 120) or pid, version=version,
        scripts=[s.replace("\\", "/") for s in scripts], file=file, sha256=sha, size=size,
        description=_text(d, "description"), notes=_text(d, "notes"), date=_text(d, "date", 20),
        min_saspro=min_saspro, platforms=platforms, requires=_name_list(d, "requires"),
        homepage=home if home.startswith("https://") else "",
        repo_url=repo.url, repo_name=repo.name, author=_text(d, "author", 120) or repo.author)


def parse_index(data: bytes, url: str) -> Repo:
    try:
        d = json.loads(data.decode("utf-8-sig"))
    except json.JSONDecodeError as e:
        raise RepoError(_tr("That file is not a SASpro repository file: it is not valid JSON "
                            "(line {0}, column {1}).").format(e.lineno, e.colno)) from e
    except (ValueError, RecursionError) as e:
        raise RepoError(_tr("That file is not a SASpro repository file.")) from e
    if not isinstance(d, dict) or not isinstance(d.get("sri"), int) or not isinstance(d.get("packages"), list):
        raise RepoError(_tr("That file is not a SASpro repository file."))
    if d["sri"] > FORMAT:
        raise RepoError(_tr("This repository was made for a newer SASpro. Update SASpro to use it."))
    home = _text(d, "homepage", 1000)
    repo = Repo(url=url, name=_text(d, "name", 120) or web_page(url), author=_text(d, "author", 120),
                description=_text(d, "description"),
                homepage=home if home.startswith("https://") else "")
    seen = set()
    for i, p in enumerate(d["packages"], 1):
        # One bad entry must not hide a creator's other scripts.
        try:
            pkg = _package_from(p, repo)
            if pkg.id in seen:
                raise RepoError(_tr("the id is used twice"))
            seen.add(pkg.id)
            repo.packages.append(pkg)
        except RepoError as e:
            label = p.get("id") if isinstance(p, dict) and isinstance(p.get("id"), str) else f"#{i}"
            repo.problems.append(_tr("{0}: {1}").format(label[:80], e))
    return repo


def read_repo(url: str) -> Repo:
    landed: list[str] = []
    data = _fetch(url, MAX_INDEX, landed=landed)
    if len(data) > MAX_INDEX:
        raise RepoError(_tr("That file is not a SASpro repository file."))
    repo = parse_index(data, url)
    for p in repo.packages:
        p.found_at = landed[0] if landed else ""
    return repo


# ---------------------------------------------------------- what is installed here
def _undo_half_install(folder: Path) -> None:
    """SASpro closed or crashed in the middle of an update: the old files are
    still in the backup folder, so put them back."""
    bak = folder.with_name(folder.name + ".old")
    if not bak.is_dir():
        return
    for f in [p for p in bak.rglob("*") if p.is_file()]:
        dst = folder / f.relative_to(bak)
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.replace(f, dst)
    shutil.rmtree(bak, ignore_errors=True)
    print(f"[Scripts] {folder.name}: an interrupted update was undone.")


def installed() -> dict[str, dict]:
    """{package id: its record}, for every package whose files are here."""
    out = {}
    root = packages_dir()
    try:
        folders = sorted(p for p in root.iterdir() if p.is_dir())
    except OSError:
        return out
    for d in folders:
        if check_id(d.name):
            continue
        try:
            _undo_half_install(d)
        except OSError as e:
            print(f"[Scripts] {d.name}: could not undo an interrupted update: {e}")
        rec = _read_json(d / RECORD)
        if (isinstance(rec, dict) and rec.get("id") == d.name
                and isinstance(rec.get("scripts"), list) and isinstance(rec.get("files"), list)):
            out[d.name] = rec
    return out


def script_module_name(pid: str) -> str:
    """The Python package a script package is imported as: unique, so two
    creators can both ship a helpers.py."""
    return "saspro_pkg_%s_%s" % (re.sub(r"\W", "_", pid), hashlib.sha1(pid.encode()).hexdigest()[:6])


# ------------------------------------------------------------------ zip checking
def entry_problem(source: bytes, name: str) -> str:
    """Why a .py file can't be a menu script, from reading it; "" if it can."""
    try:
        tree = ast.parse(source, filename=name)
    except SyntaxError as e:
        return _tr("{0}: Python can't read it (line {1}: {2})").format(name, e.lineno, e.msg)
    except ValueError as e:
        return _tr("{0}: Python can't read it ({1})").format(name, e)
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.ImportFrom):
            names.update(a.asname or a.name for a in node.names)
    if not names & {"run", "main"}:
        return _tr("{0} has no run(ctx) function, which is what the Scripts menu calls").format(name)
    return ""


def read_zip(data: bytes, scripts: list[str]) -> dict[str, bytes]:
    """{path: contents} of a package zip, after checking all of it. Nothing is
    written, and nothing in it runs."""
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
        infos = [i for i in z.infolist() if not i.is_dir() and not _skipped(i.filename)]
    except zipfile.BadZipFile as e:
        raise RepoError(_tr("The package is not a zip file.")) from e
    if len(infos) > MAX_FILES or sum(i.file_size for i in infos) > MAX_UNPACKED:
        raise RepoError(_tr("The package holds too much to unpack."))
    seen: set[str] = set()
    out: dict[str, bytes] = {}
    for i in infos:
        if why := bad_path(i.filename):
            raise RepoError(_tr("The package was refused: {0}.").format(why))
        if (i.external_attr >> 16) & 0o170000 == 0o120000:
            raise RepoError(_tr("The package was refused: {0}.").format(
                _tr("{0} is a link to another file").format(i.filename)))
        if i.flag_bits & 0x1:
            raise RepoError(_tr("The package was refused: {0}.").format(_tr("it is password-protected")))
        path = i.filename.replace("\\", "/")
        if path.casefold() in seen:                 # one file on Windows and macOS
            raise RepoError(_tr("The package was refused: {0}.").format(
                _tr("{0} is in it twice").format(path)))
        seen.add(path.casefold())
        try:
            with z.open(i) as f:
                body = f.read(i.file_size + 1)      # the stated size was counted above
        except (zipfile.BadZipFile, NotImplementedError, RuntimeError, OSError, EOFError) as e:
            raise RepoError(_tr("The package can't be unpacked: {0}").format(e)) from e
        if len(body) != i.file_size:
            raise RepoError(_tr("The package can't be unpacked: {0}").format(path))
        out[path] = body
    for s in scripts:
        if s not in out:
            raise RepoError(_tr("The package was refused: {0}.").format(
                _tr("{0} is named in the .sri file but is not in the zip").format(s)))
        if why := entry_problem(out[s], s):
            raise RepoError(_tr("The package was refused: {0}.").format(why))
    return out


def download(pkg: Package, progress=None) -> bytes:
    """The package's zip, only if it is exactly the one the .sri names."""
    urls = pkg.zip_urls()
    for u in urls[:-1]:
        try:
            return _download_from(u, pkg, progress)
        except RepoError:
            pass                                    # the last place says what is wrong
    return _download_from(urls[-1], pkg, progress)


def _download_from(url: str, pkg: Package, progress=None) -> bytes:
    data = _fetch(url, pkg.size, progress)
    if data[:40].startswith(b"version https://git-lfs"):
        raise RepoError(_tr("{0} is stored with Git LFS, so its address holds a pointer and not the "
                            "zip. Its creator needs to upload it as a normal file.").format(pkg.file))
    if len(data) != pkg.size or hashlib.sha256(data).hexdigest() != pkg.sha256:
        raise RepoError(_tr("{0} is not the file the repository describes (its SHA-256 or size differs), "
                            "so it was not installed. If the creator has just uploaded it, try again in "
                            "ten minutes.").format(pkg.file.rsplit("/", 1)[-1]))
    return data


# -------------------------------------------------------------- install and remove
def _drop_empty_dirs(folder: Path) -> None:
    for d in sorted((p for p in folder.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):
        try:
            d.rmdir()
        except OSError:
            pass


def install(pkg: Package, *, replace_source: bool = False, progress=None) -> dict:
    """Download, check, then unpack `pkg`. The installed version is untouched
    until everything has been read and checked, and is put back if writing the
    new one fails. Files the script made itself in its folder are kept."""
    if why := pkg.blocker():
        raise RepoError(_tr("{0}: {1}.").format(pkg.name, why))
    old = installed().get(pkg.id)
    if old and not same_url(str(old.get("repo") or ""), pkg.repo_url) and not replace_source:
        raise OtherSource(_tr("{0} is already installed from {1}.").format(
            pkg.name, old.get("repo_name") or old.get("repo")))
    files = read_zip(download(pkg, progress), pkg.scripts)

    root = packages_dir()
    dst, new, bak = root / pkg.id, root / (pkg.id + ".new"), root / (pkg.id + ".old")
    moved: list[str] = []                           # new files already in place
    try:
        shutil.rmtree(new, ignore_errors=True)
        for rel, body in files.items():
            t = new / rel
            t.parent.mkdir(parents=True, exist_ok=True)
            t.write_bytes(body)
        dst.mkdir(exist_ok=True)
        bak.mkdir(exist_ok=True)
        # out with the old version's files, kept aside until the new ones are in
        for rel in [f for f in (old or {}).get("files", []) if not bad_path(f)] + [RECORD]:
            if (dst / rel).is_file():
                (bak / rel).parent.mkdir(parents=True, exist_ok=True)
                os.replace(dst / rel, bak / rel)
        for rel in files:
            t = dst / rel
            t.parent.mkdir(parents=True, exist_ok=True)
            os.replace(new / rel, t)
            moved.append(rel)
        # Python matches a cached .pyc by size and whole second only
        for c in [p for p in dst.rglob("__pycache__") if p.is_dir()]:
            shutil.rmtree(c, ignore_errors=True)
        rec = {"id": pkg.id, "name": pkg.name, "version": pkg.version, "author": pkg.author,
               "repo": pkg.repo_url, "repo_name": pkg.repo_name, "sha256": pkg.sha256,
               "scripts": pkg.scripts, "files": sorted(files)}
        _write_json(dst / RECORD, rec)
    except OSError as e:
        try:
            for rel in moved:
                (dst / rel).unlink(missing_ok=True)
            _undo_half_install(dst)
        except OSError:
            pass
        shutil.rmtree(new, ignore_errors=True)
        _drop_empty_dirs(dst)
        try:
            dst.rmdir()                             # a first install leaves nothing behind
        except OSError:
            pass
        raise RepoError(_tr("{0} could not be written: {1}").format(pkg.name, e.strerror or e)) from e
    shutil.rmtree(bak, ignore_errors=True)
    shutil.rmtree(new, ignore_errors=True)
    _drop_empty_dirs(dst)
    return rec


def own_files(pid: str) -> list[Path]:
    """Files in the package's folder that it didn't ship: models or settings
    the script saved there."""
    rec = installed().get(pid)
    if not rec:
        return []
    d = packages_dir() / pid
    shipped = {str(f) for f in rec["files"]} | {RECORD}
    return [p for p in d.rglob("*") if p.is_file() and "__pycache__" not in p.parts
            and p.relative_to(d).as_posix() not in shipped]


def remove(pid: str, *, everything: bool = False) -> None:
    """Take a package out. Files its script made stay unless `everything`."""
    rec = installed().get(pid)
    if not rec:
        return
    d = packages_dir() / pid
    try:
        if everything or not own_files(pid):
            shutil.rmtree(d)
            return
        for rel in rec["files"]:
            if not bad_path(rel):
                (d / rel).unlink(missing_ok=True)
        (d / RECORD).unlink(missing_ok=True)
        for c in [p for p in d.rglob("__pycache__") if p.is_dir()]:
            shutil.rmtree(c, ignore_errors=True)
        _drop_empty_dirs(d)
    except OSError as e:
        raise RepoError(_tr("{0} could not be removed: {1}").format(rec.get("name") or pid, e.strerror or e)) from e


# --------------------------------------------------------------------- updates
def read_repos(urls: list[str]) -> dict[str, "Repo | RepoError"]:
    """Read several repositories side by side; a dead one is its own error."""
    def one(u):
        try:
            return read_repo(u)
        except RepoError as e:
            return e
        except Exception as e:
            print(f"[Scripts] {u}: {type(e).__name__}: {e}")
            return RepoError(str(e))
    urls = list(dict.fromkeys(urls))
    if not urls:
        return {}
    with ThreadPoolExecutor(max_workers=min(8, len(urls))) as pool:
        return dict(zip(urls, pool.map(one, urls)))


def updates_in(repos: dict, inst: dict[str, dict]) -> list[Package]:
    """The packages in `repos` (from read_repos) newer than what is installed.
    Only the repository a package came from can update it."""
    out = []
    for url, repo in repos.items():
        if not isinstance(repo, Repo):
            continue
        for p in repo.packages:
            rec = inst.get(p.id)
            if (rec and same_url(str(rec.get("repo") or ""), url) and not p.blocker()
                    and is_newer(p.version, str(rec.get("version") or "0"))):
                out.append(p)
    return out


def find_updates() -> list[Package]:
    inst = installed()
    urls = [str(r.get("repo")) for r in inst.values() if r.get("repo") and not is_local(str(r["repo"]))]
    return updates_in(read_repos(urls), inst)


# ------------------------------------------------------------ the creator's side
def source_files(paths: list[Path]) -> dict[str, Path]:
    """{path in the zip: file} for what a creator picked: one folder (its
    contents go in at the top level) or some files."""
    out: dict[str, Path] = {}
    for p in (Path(x) for x in paths):
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                rel = f.relative_to(p).as_posix()
                if f.is_file() and not _skipped(rel) and f.suffix.lower() != ".sri":
                    out[rel] = f
        elif p.is_file():
            out[p.name] = p
    return out


def _string_constants(tree: ast.Module) -> dict[str, str]:
    out = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    out[t.id.lower()] = n.value.value.strip()
    return out


@dataclass
class SourceReport:
    scripts: list[str] = field(default_factory=list)        # .py files with a run(ctx)
    errors: list[str] = field(default_factory=list)         # must be fixed first
    requires: list[str] = field(default_factory=list)       # third-party modules imported
    meta: dict = field(default_factory=dict)                # {path: {"script_name": ...}}


def inspect_source(files: dict[str, Path]) -> SourceReport:
    """Read (never run) a creator's files: which can be menu scripts, what they
    import, and what would go wrong on somebody else's computer."""
    rep = SourceReport()
    local = {PurePosixPath(f).stem for f in files if f.lower().endswith(".py")}
    local |= {PurePosixPath(f).parts[0] for f in files if "/" in f and f.lower().endswith(".py")}
    std = set(getattr(sys, "stdlib_module_names", ()))
    needs: set[str] = set()
    for rel, path in files.items():
        if why := bad_path(rel):
            rep.errors.append(why)
            continue
        if not rel.lower().endswith(".py"):
            continue
        try:
            body = path.read_bytes()
            tree = ast.parse(body, filename=rel)
        except OSError as e:
            rep.errors.append(_tr("{0} could not be read: {1}").format(rel, e.strerror or e))
            continue
        except (SyntaxError, ValueError) as e:
            rep.errors.append(_tr("{0}: Python can't read it (line {1}: {2})").format(
                rel, getattr(e, "lineno", None) or "?", getattr(e, "msg", e)))
            continue
        if not entry_problem(body, rel) and not PurePosixPath(rel).name.startswith((".", "_")):
            rep.scripts.append(rel)
        rep.meta[rel] = _string_constants(tree)

        # an import inside try: is one the script can do without
        optional = {id(x) for t in ast.walk(tree) if isinstance(t, ast.Try) and t.handlers
                    for b in t.body for x in ast.walk(b)}
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                mods = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and not n.level and n.module:
                mods = [n.module]
            else:
                continue
            for m in mods:
                top = m.split(".")[0]
                if top in std or top == "setiastro":
                    continue
                if top in local:
                    want = (f'"from . import {m}"' if isinstance(n, ast.Import) else
                            f'"from .{m} import ..."')
                    if "/" in rel:
                        want = _tr("a relative import (from . import ...)")
                    rep.errors.append(_tr(
                        "{0}, line {1}: \"{2}\" is a file in this package, so import it with {3}. "
                        "Scripts by other people can have a file with the same name.").format(
                            rel, n.lineno, m, want))
                elif id(n) not in optional:
                    needs.add(top)
    rep.requires = sorted(needs)
    return rep


def suggest_id(author: str, name: str) -> str:
    def slug(s):
        return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
    pid = ".".join(x for x in (slug(author), slug(name)) if x)[:80].strip("-._")
    return pid if not check_id(pid) else ""


def make_zip(files: dict[str, Path]) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in sorted(files):
            # a fixed date: the same files always give the same zip and SHA-256
            info = zipfile.ZipInfo(rel, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, files[rel].read_bytes())
    return out.getvalue()


def published(folder: Path) -> Repo | None:
    """The repository file already in a creator's folder, if there is one."""
    f = Path(folder) / INDEX_NAME
    return read_repo(str(f)) if f.is_file() else None


def build_package(folder: Path, files: dict[str, Path], entry: dict, repo_info: dict) -> tuple[Path, Path]:
    """Write the zip and add or update its entry in folder/saspro.sri. Everything
    else in an existing .sri is kept. Returns (zip, sri). `entry` holds the
    package's fields without file, sha256 and size, which are worked out here."""
    folder = Path(folder)
    data = make_zip(files)
    if len(data) > MAX_ZIP:
        raise RepoError(_tr("the zip is larger than {0} MB").format(MAX_ZIP // 1048576))
    zname = f"{entry['id']}-{entry['version']}.zip"
    entry = dict(entry, file=zname, sha256=hashlib.sha256(data).hexdigest(), size=len(data))

    def updated(row: dict) -> dict:
        """`row` with this version's fields; ones a creator added by hand stay."""
        out = {k: v for k, v in entry.items() if v not in ("", [], None)}
        out.update({k: v for k, v in row.items() if k not in entry})
        return out

    sri = folder / INDEX_NAME
    doc = {"sri": FORMAT, "name": "", "packages": []}
    if sri.is_file():
        old = _read_json_strict(sri)
        doc.update(old)
        doc["sri"] = FORMAT
    for k, v in repo_info.items():
        if v:
            doc[k] = v
        else:
            doc.pop(k, None)
    rows, done = [], False
    for p in doc.get("packages") or []:
        if isinstance(p, dict) and p.get("id") == entry["id"]:
            if not done:
                rows.append(updated(p))
            done = True
        else:
            rows.append(p)
    if not done:
        rows.append(updated({}))
    doc.pop("packages", None)
    doc["packages"] = rows                          # last in the file, after the names

    # Read it back the way SASpro will, before anything is written.
    repo = parse_index(json.dumps(doc).encode("utf-8"), str(sri))
    mine = next((p for p in repo.packages if p.id == entry["id"]), None)
    if mine is None:
        raise RepoError(next((x for x in repo.problems if x.startswith(entry["id"])), "") or
                        _tr("That file is not a SASpro repository file."))
    read_zip(data, mine.scripts)

    try:
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / (zname + ".new")
        tmp.write_bytes(data)
        os.replace(tmp, folder / zname)
        _write_json(sri, doc)
    except OSError as e:
        raise RepoError(_tr("{0} could not be written: {1}").format(folder, e.strerror or e)) from e
    return folder / zname, sri


def _read_json_strict(path: Path) -> dict:
    try:
        d = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(d, dict) and isinstance(d.get("packages", []), list):
            return d
    except (OSError, ValueError):
        pass
    # Never write over a file we can't read: it lists the creator's other scripts.
    raise RepoError(_tr("{0} is there already but can't be read, so it was left alone. "
                        "Fix or move it first.").format(path))
