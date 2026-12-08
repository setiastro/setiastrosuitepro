# ops/sign_windows.py
r"""
Authenticode-sign the Windows build with the Certum code-signing certificate.

    python ops\sign_windows.py dist\SetiAstroSuitePro
        Signs every .exe/.dll/.pyd under the folder that has no signature yet.
        Files their vendor already signed (Qt, Microsoft, PSF, Intel) keep
        that signature untouched.

    python ops\sign_windows.py --file <path>
        Signs one file unconditionally. This is the command Inno Setup runs
        (SignTool=saspro in saspro_setup.iss) for the setup exe, the temporary
        self-copies it starts from, and the uninstaller. build_installer.cmd
        hands it to ISCC with /S.

    python ops\sign_windows.py --check
        Makes one test signature with the cloud key and waits until that works.
        build_installer.cmd runs this FIRST, so a logged-out SimplySign shows
        its login window at the start of the build instead of 15 minutes in.

Why: Windows 11 Smart App Control blocks unsigned exe/dll/pyd files and the
installer's unsigned temp copy outright (error 4551), with no user override.

The private key lives on Certum's SimplySign cloud card, so SimplySign Desktop
must be logged in (email + 6-digit code from the phone app) for the whole run.
"No certificates were found that met all the given criteria" means it is not.

The certificate is picked by subject name, so next year's renewal (same name)
works without editing this file. Every signature is RFC 3161 timestamped;
without a timestamp a signature stops validating when the certificate expires.
"""
import argparse
import glob
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

CERT_SUBJECT = "Open Source Developer Franklin Marek"
KSP_NAME = "SimplySign KSP"     # CNG provider that holds the cloud key
# Any RFC 3161 server timestamps any certificate. Certum's is first; when it
# does not answer, the retry moves to the next one. Certum's DNS names live
# only 60 s, so a flaky local DNS server fails on them first (2026-12-06).
TIMESTAMP_URLS = (
    "http://time.certum.pl",
    "http://timestamp.digicert.com",
    "http://timestamp.sectigo.com",
)
SIGN_EXTS = (".exe", ".dll", ".pyd")

# Each signature is a round trip to Certum's cloud (~0.9 s) plus one to the
# timestamp server (~0.4 s), so signtool processes run in parallel. Measured
# 2026-11-26: 1.35 s/file in series, 0.41 s/file with 8 at once, every file valid.
JOBS = int(os.environ.get("SASPRO_SIGN_JOBS", "8"))
BATCH_FILES = 10        # files per signtool call; a failed batch is re-signed whole
MAX_CMDLINE = 30000     # CreateProcess caps a command line at 32767 chars
RETRY_WAITS = (5, 10, 20, 30)   # seconds before attempts 2..5
ATTEMPTS = len(RETRY_WAITS) + 1

# What a failed signtool run means, judged from its output.
FAILURE_KINDS = {
    "login": "no usable certificate",
    "timestamp": "timestamp server did not answer",
    "cloud": "SimplySign cloud signature failed",
    "other": "see signtool output",
}

FAIL_HINTS = {
    "login": """\
[sign] Signing FAILED: "No certificates were found" - SimplySign Desktop is not logged in.
[sign]   Tray icon -> Connect to SimplySign, email + code from the phone app.
[sign]   Still failing while logged in (e.g. after reinstalling SimplySign)? Its installer
[sign]   fails to register the KSP; from an ADMIN prompt run python ops\\register_simplysign_ksp.py""",
    "timestamp": """\
[sign] Signing FAILED: no timestamp server answered (Certum, DigiCert and Sectigo all tried).
[sign]   This is the network, NOT the SimplySign login. Usually DNS: run it again in a minute.""",
    "cloud": """\
[sign] Signing FAILED: the SimplySign cloud signature failed (SignerSign 0x80090020).
[sign]   This is the network or Certum's server, NOT the login (the login was checked).
[sign]   Usually DNS: run it again in a minute. If it keeps failing, reconnect SimplySign.""",
    "other": """\
[sign] Signing FAILED - see the signtool output above.""",
}
RERUN_NOTE = "[sign]   Re-running is safe: files that are already signed are skipped."


def failure_kind(out):
    if "No certificates were found" in out:
        return "login"
    if "timestamp server" in out:
        return "timestamp"
    if "SignerSign() failed" in out or "0x80090020" in out:
        return "cloud"
    return "other"


def log(msg):
    print(msg, flush=True)


def find_signtool():
    env = os.environ.get("SIGNTOOL")
    if env and os.path.isfile(env):
        return env
    kits = os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                        "Windows Kits", "10", "bin")
    found = glob.glob(os.path.join(kits, "10.*", "x64", "signtool.exe"))
    if found:
        def sdk_version(p):
            name = os.path.basename(os.path.dirname(os.path.dirname(p)))
            return tuple(int(x) for x in name.split(".") if x.isdigit())
        return max(found, key=sdk_version)
    on_path = shutil.which("signtool")
    if on_path:
        return on_path
    sys.exit("[sign] signtool.exe not found. Install the Windows SDK "
             "'Signing Tools for Desktop Apps', or set SIGNTOOL=<path>.")


def has_signature(path):
    """True if the PE file carries an embedded Authenticode signature,
    False if it does not, None if the file is not a PE image at all."""
    with open(path, "rb") as f:
        dos = f.read(64)
        if len(dos) < 64 or dos[:2] != b"MZ":
            return None
        f.seek(struct.unpack_from("<I", dos, 0x3C)[0])
        hdr = f.read(24 + 240)
    if len(hdr) < 26 or hdr[:4] != b"PE\0\0":
        return None
    # Optional header starts 24 bytes in; its data directories start 96 (PE32)
    # or 112 (PE32+) bytes later. Entry 4 is the certificate table.
    magic = struct.unpack_from("<H", hdr, 24)[0]
    cert_dir = 24 + (112 if magic == 0x20B else 96) + 4 * 8
    if len(hdr) < cert_dir + 8:
        return None
    _offset, size = struct.unpack_from("<II", hdr, cert_dir)
    return size > 0


def batches(files):
    batch, length = [], 0
    for p in files:
        if batch and (len(batch) >= BATCH_FILES or length + len(p) + 3 > MAX_CMDLINE):
            yield batch
            batch, length = [], 0
        batch.append(p)
        length += len(p) + 3
    if batch:
        yield batch


def sign_args(files, tsa):
    return ["sign", "/a", "/n", CERT_SUBJECT, "/fd", "sha256",
            "/tr", tsa, "/td", "sha256", *files]


def verify_args(files, tsa=None):
    # /tw turns a missing timestamp into a warning (exit 2), which counts as a failure.
    return ["verify", "/pa", "/tw", *files]


def run_signtool(signtool, make_args, files):
    """Run signtool with retries; None on success, else the failure kind.
    A failed sign leaves the files unsigned (checked 2026-12-06), so a batch
    is simply redone. A timestamp failure moves to the next timestamp server."""
    out, kind, tsa = "", "other", 0
    for attempt in range(1, ATTEMPTS + 1):
        args = make_args(files, TIMESTAMP_URLS[tsa])
        r = subprocess.run([signtool, *args], capture_output=True, text=True)
        if r.returncode == 0:
            return None
        out = (r.stdout + r.stderr).strip()
        kind = failure_kind(out)
        if kind == "login":
            break   # no usable certificate: retrying cannot help
        if kind == "timestamp":
            tsa = (tsa + 1) % len(TIMESTAMP_URLS)
        if attempt < ATTEMPTS:
            wait = RETRY_WAITS[attempt - 1]
            log(f"[sign]   signtool {args[0]} failed: {FAILURE_KINDS[kind]} "
                f"(attempt {attempt}/{ATTEMPTS}), retrying in {wait} s...")
            time.sleep(wait)
    log(out)
    return kind


def run_parallel(signtool, files, make_args, progress=None):
    """Run signtool over the files in batches, JOBS processes at once.
    Stops handing out batches at the first one that fails for good.
    None when every batch worked, else the failure kind."""
    chunks = list(batches(files))
    lock = threading.Lock()
    state = {"done": 0, "last": 0.0}
    t0 = time.perf_counter()

    def work(chunk):
        failed = run_signtool(signtool, make_args, chunk)
        if not failed and progress:
            with lock:
                state["done"] += len(chunk)
                now = time.perf_counter() - t0
                if now - state["last"] >= 5 or state["done"] == len(files):
                    state["last"] = now
                    log(f"[sign] {progress}: signed {state['done']}/{len(files)}  ({now:.0f} s)")
        return failed

    with ThreadPoolExecutor(max_workers=max(1, min(JOBS, len(chunks)))) as pool:
        futures = [pool.submit(work, c) for c in chunks]
        for fut in as_completed(futures):
            failed = fut.result()
            if failed:
                for other in futures:
                    other.cancel()
                return failed
    return None


def sign_files(signtool, files, label):
    t0 = time.perf_counter()
    failed = run_parallel(signtool, files, sign_args, progress=label)
    if failed:
        log(FAIL_HINTS[failed])
        log(RERUN_NOTE)
        return False
    if run_parallel(signtool, files, verify_args):
        log("[sign] Verification FAILED for the files above (bad chain, no timestamp, "
            "or the revocation check could not reach the network).")
        return False
    log(f"[sign] {label}: {len(files)} file(s) signed, timestamped and verified "
        f"in {time.perf_counter() - t0:.0f} s")
    return True


def hx(status):
    return "0x%08X" % (status & 0xFFFFFFFF)


def key_test():
    """One end-to-end test of the cloud key: find the certificate, open its
    private key and sign a dummy SHA-256 digest with it. When SimplySign is
    logged out, opening the key makes SimplySign Desktop show its login window
    (its ShowLoginDialogOnAppRequest setting) and this call waits for it.
    Returns (state, message): state is "ok", "login" or "fatal"."""
    import ctypes
    import hashlib
    from ctypes import wintypes as wt

    ncrypt = ctypes.WinDLL("ncrypt.dll")
    ncrypt.NCryptOpenStorageProvider.argtypes = [ctypes.POINTER(ctypes.c_size_t), wt.LPCWSTR, wt.DWORD]
    ncrypt.NCryptOpenStorageProvider.restype = ctypes.c_long
    ncrypt.NCryptFreeObject.argtypes = [ctypes.c_size_t]
    ncrypt.NCryptFreeObject.restype = ctypes.c_long
    ncrypt.NCryptSignHash.argtypes = [ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, wt.DWORD,
                                      ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD), wt.DWORD]
    ncrypt.NCryptSignHash.restype = ctypes.c_long

    prov = ctypes.c_size_t(0)
    st = ncrypt.NCryptOpenStorageProvider(ctypes.byref(prov), KSP_NAME, 0)
    if st != 0:
        return "fatal", (
            f"[sign] Windows has no '{KSP_NAME}' key provider ({hx(st)}). SimplySign's\n"
            "[sign] installer fails to register it; from an ADMIN prompt run\n"
            "[sign]     python ops\\register_simplysign_ksp.py")
    ncrypt.NCryptFreeObject(prov)

    class CERT_CONTEXT(ctypes.Structure):
        _fields_ = [("dwCertEncodingType", wt.DWORD), ("pbCertEncoded", ctypes.c_void_p),
                    ("cbCertEncoded", wt.DWORD), ("pCertInfo", ctypes.c_void_p),
                    ("hCertStore", ctypes.c_void_p)]

    PCCERT = ctypes.POINTER(CERT_CONTEXT)
    crypt32 = ctypes.WinDLL("crypt32.dll", use_last_error=True)
    crypt32.CertOpenSystemStoreW.argtypes = [ctypes.c_void_p, wt.LPCWSTR]
    crypt32.CertOpenSystemStoreW.restype = ctypes.c_void_p
    crypt32.CertFindCertificateInStore.argtypes = [ctypes.c_void_p, wt.DWORD, wt.DWORD, wt.DWORD,
                                                   wt.LPCWSTR, PCCERT]
    crypt32.CertFindCertificateInStore.restype = PCCERT
    crypt32.CertVerifyTimeValidity.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    crypt32.CertVerifyTimeValidity.restype = ctypes.c_long
    crypt32.CertFreeCertificateContext.argtypes = [PCCERT]
    crypt32.CertCloseStore.argtypes = [ctypes.c_void_p, wt.DWORD]
    crypt32.CryptAcquireCertificatePrivateKey.argtypes = [
        PCCERT, wt.DWORD, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(wt.DWORD), ctypes.POINTER(wt.BOOL)]
    crypt32.CryptAcquireCertificatePrivateKey.restype = wt.BOOL

    store = crypt32.CertOpenSystemStoreW(None, "MY")
    if not store:
        return "fatal", "[sign] Cannot open your personal certificate store (CurrentUser\\My)."
    cert = None
    try:
        # CERT_FIND_SUBJECT_STR; each call frees the context passed back in.
        cur = crypt32.CertFindCertificateInStore(store, 0x10001, 0, 0x00080007, CERT_SUBJECT, None)
        while cur:
            if crypt32.CertVerifyTimeValidity(None, cur.contents.pCertInfo) == 0:
                cert = cur
                break
            cur = crypt32.CertFindCertificateInStore(store, 0x10001, 0, 0x00080007, CERT_SUBJECT, cur)
        if cert is None:
            return "login", (f"No valid '{CERT_SUBJECT}' certificate in your store. Logging in to\n"
                             "[sign] SimplySign registers it; if it expired, renew it at Certum first.")

        key = ctypes.c_size_t(0)
        spec = wt.DWORD(0)
        caller_frees = wt.BOOL(0)
        # CRYPT_ACQUIRE_ONLY_NCRYPT_KEY_FLAG. No silent flag: when logged out
        # we WANT SimplySign's login window, here at the start of the build.
        if not crypt32.CryptAcquireCertificatePrivateKey(cert, 0x40000, None, ctypes.byref(key),
                                                         ctypes.byref(spec), ctypes.byref(caller_frees)):
            return "login", (f"SimplySign did not open the key ({hx(ctypes.get_last_error())}): "
                             "the login was cancelled or timed out.")
        try:
            class BCRYPT_PKCS1_PADDING_INFO(ctypes.Structure):
                _fields_ = [("pszAlgId", wt.LPCWSTR)]

            pad = BCRYPT_PKCS1_PADDING_INFO("SHA256")
            digest = (ctypes.c_ubyte * 32).from_buffer_copy(hashlib.sha256(b"SASpro signing check").digest())
            sig = (ctypes.c_ubyte * 1024)()
            n = wt.DWORD(0)
            st = ncrypt.NCryptSignHash(key, ctypes.byref(pad), digest, 32, sig, len(sig),
                                       ctypes.byref(n), 0x2)   # BCRYPT_PAD_PKCS1
            if st != 0 or n.value == 0:
                return "login", f"The test signature failed ({hx(st)})."
        finally:
            if caller_frees.value:
                ncrypt.NCryptFreeObject(key)
        return "ok", ""
    finally:
        if cert:
            crypt32.CertFreeCertificateContext(cert)
        crypt32.CertCloseStore(store, 0)


WAIT_BANNER = """\
[sign] ============================================================
[sign]  SimplySign is NOT logged in - log in now.
[sign]  Its login window should be open (check the taskbar if it is
[sign]  hidden): email + 6-digit code from the phone app.
[sign]  The build carries on by itself once you are logged in.
[sign] ============================================================"""


def beep():
    try:
        import winsound
        winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
    except Exception:
        print("\a", end="", flush=True)


def ensure_logged_in():
    """Block until the cloud key signs, so a logged-out SimplySign gets ONE
    login window with time to answer it (not 8 parallel signtools racing it).
    True when ready; False on a fatal problem, Ctrl+C or no console to ask."""
    while True:
        log("[sign] Checking the SimplySign login (one test signature)...")
        t0 = time.perf_counter()
        result = {}

        def run():
            try:
                result["r"] = key_test()
            except Exception as e:   # a ctypes/DLL failure must not hang the wait below
                result["r"] = ("fatal", f"[sign] The SimplySign check crashed: {e!r}")

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        worker.join(4)
        if worker.is_alive():           # the key open is waiting on the login window
            beep()
            log(WAIT_BANNER)
            while worker.is_alive():
                worker.join(0.5)        # short joins so Ctrl+C still gets through
        state, msg = result["r"]
        if state == "ok":
            log(f"[sign] SimplySign is logged in; the key signs ({time.perf_counter() - t0:.1f} s).")
            return True
        if state == "fatal":
            log(msg)
            return False
        beep()
        log(f"[sign] Not ready: {msg}")
        log("[sign] Log in to SimplySign Desktop (tray icon -> Connect to SimplySign),")
        try:
            input("[sign] then press Enter to check again, or Ctrl+C to stop... ")
        except EOFError:
            return False


def sign_tree(signtool, root):
    if not os.path.isdir(root):
        sys.exit(f"[sign] folder not found: {root}")
    todo, vendor, not_pe = [], 0, []
    for dirpath, _dirs, names in os.walk(root):
        for name in names:
            if not name.lower().endswith(SIGN_EXTS):
                continue
            path = os.path.join(dirpath, name)
            state = has_signature(path)
            if state is None:
                not_pe.append(path)
            elif state:
                vendor += 1
            else:
                todo.append(path)
    todo.sort()
    for p in not_pe:
        log(f"[sign] skipping, not a PE file: {p}")
    log(f"[sign] {root}: {len(todo)} to sign, {vendor} already signed (kept as is)")
    if not todo:
        return True
    # The login was checked when the build started, but the build takes a while.
    if not ensure_logged_in():
        return False
    if not sign_files(signtool, todo, os.path.basename(os.path.normpath(root))):
        return False
    left = [p for p in todo if not has_signature(p)]
    if left:
        log(f"[sign] {len(left)} file(s) still unsigned, e.g. {left[0]}")
        return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", help="sign every unsigned binary under this folder")
    ap.add_argument("--file", help="sign this one file unconditionally (Inno Setup SignTool)")
    ap.add_argument("--check", action="store_true",
                    help="wait until SimplySign is logged in and the key signs (build start)")
    a = ap.parse_args()
    if sum(map(bool, (a.folder, a.file, a.check))) != 1:
        ap.error("give one of: a folder, --file <path>, --check")

    signtool = find_signtool()   # in --check too: a missing signtool should fail at the start
    try:
        if a.check:
            ok = ensure_logged_in()
        elif a.file:
            ok = sign_files(signtool, [os.path.abspath(a.file)], os.path.basename(a.file))
        else:
            ok = sign_tree(signtool, a.folder)
    except KeyboardInterrupt:
        log("[sign] Stopped (Ctrl+C).")
        ok = False
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
