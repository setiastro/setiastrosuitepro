# src/setiastro/saspro/nina_planetarium.py
# SetiAstro Suite Pro — send a target to N.I.N.A.
# Copyright (c) 2026 Franklin Marek / SetiAstro
"""Send a target to N.I.N.A. by answering it as if SASpro were Stellarium.

NINA does not take pushed coordinates from a planetarium: its Framing
Assistant and sequence targets *ask* the planetarium chosen under Options >
Equipment > Planetarium for the selected object. For Stellarium that is a
plain HTTP GET to the Remote Control plugin (default localhost:8090). This
module serves the few routes NINA's Stellarium client reads, with the object
SASpro last sent as the "selected object":

  /api/objects/info?format=json   raJ2000 / decJ2000 (deg), name, localized-name
  /api/main/view                  the same direction as a J2000 unit vector
  /api/stelproperty/list          Oculars.enableCCD false, so NINA uses
                                  objects/info and not the view centre
  /api/main/status                404: SASpro has no site elevation, and a
                                  made-up one must not overwrite NINA's

(Read from NINA's Stellarium.cs, NINA.Equipment/Equipment/MyPlanetarium,
2026-12-20. A 404 on objects/info makes NINA fall back to main/view.)

The server binds 127.0.0.1 and ::1 only: NINA on the same PC. It starts on
the first send and runs until SASpro exits. The core is Qt-free; the Qt
helpers at the bottom import Qt lazily.
"""
from __future__ import annotations

import json
import math
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional, Tuple

DEFAULT_PORT = 8090          # NINA's default Stellarium port
_PORT_KEY = "nina/planetarium_port"
_HELP_SHOWN_KEY = "nina/planetarium_help_shown"

_lock = threading.Lock()
_target: Optional[dict] = None          # {"name", "ra", "dec"} J2000 degrees
_servers: list = []
_port: Optional[int] = None


# ── the HTTP side ────────────────────────────────────────────────────────────

def _j2000_vector(ra_deg: float, dec_deg: float) -> list:
    ra, dec = math.radians(ra_deg), math.radians(dec_deg)
    return [math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)]


class _Handler(BaseHTTPRequestHandler):
    server_version = "SASproPlanetarium/1.0"

    def log_message(self, fmt, *args):      # no per-request lines on stderr
        pass

    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802 (http.server's name)
        path = self.path.split("?", 1)[0].rstrip("/")
        with _lock:
            tgt = dict(_target) if _target else None
        if path == "/api/objects/info":
            if tgt is None:
                self._send(404, {"error": "no object selected"})
                return
            self._send(200, {"name": tgt["name"], "localized-name": tgt["name"],
                             "raJ2000": tgt["ra"], "decJ2000": tgt["dec"],
                             "type": "SASpro target", "found": True})
        elif path == "/api/main/view":
            if tgt is None:
                self._send(404, {"error": "no target sent from SASpro"})
                return
            v = _j2000_vector(tgt["ra"], tgt["dec"])
            self._send(200, {"j2000": v, "jNow": v})
        elif path == "/api/stelproperty/list":
            self._send(200, {"Oculars.enableCCD": {"value": "false"},
                             "Oculars.selectedCCDRotationAngle": {"value": "0"}})
        else:
            self._send(404, {"error": "not served by SASpro"})


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False      # never share a port someone else listens on

    def server_bind(self):
        if sys.platform == "win32" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class _Server6(_Server):
    address_family = socket.AF_INET6


def _port_answers(port: int) -> bool:
    """Something already accepts connections on localhost:port."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def running_port() -> Optional[int]:
    with _lock:
        return _port if _servers else None


def start(port: int) -> Tuple[bool, str]:
    """Serve on localhost:port. (True, "") when serving (already or now);
    (False, reason) when the port is taken or can't be bound."""
    global _port
    if running_port() == port:
        return True, ""
    # A move to a new port keeps the old server until the new one is bound.
    if _port_answers(port):
        return False, "in use"
    servers = []
    try:
        servers.append(_Server(("127.0.0.1", port), _Handler))
    except OSError as e:
        return False, str(e)
    if socket.has_ipv6:
        # NINA's default host is "localhost", which Windows resolves to ::1
        # first; with nothing on ::1 each request waits ~2 s for the retry.
        try:
            servers.append(_Server6(("::1", port), _Handler))
        except OSError:
            pass
    for s in servers:
        threading.Thread(target=s.serve_forever, name=f"nina-planetarium-{port}",
                         daemon=True).start()
    with _lock:
        old = list(_servers)
        _servers[:] = servers
        _port = port
    for s in old:
        try:
            s.shutdown()
            s.server_close()
        except Exception:
            pass
    print(f"[NINA] answering as Stellarium on localhost:{port}")
    return True, ""


def set_target(name: str, ra_deg: float, dec_deg: float) -> None:
    global _target
    with _lock:
        _target = {"name": str(name or "").strip() or "SASpro target",
                   "ra": float(ra_deg) % 360.0, "dec": float(dec_deg)}


def current_target() -> Optional[dict]:
    with _lock:
        return dict(_target) if _target else None


def stop() -> None:
    global _port
    with _lock:
        servers = list(_servers)
        _servers.clear()
        _port = None
    for s in servers:
        try:
            s.shutdown()
            s.server_close()
        except Exception:
            pass


# ── the Qt side ──────────────────────────────────────────────────────────────

def available() -> bool:
    """NINA runs on Windows only, and the server only listens on this PC."""
    return sys.platform == "win32"


def _tr(text: str) -> str:
    from PyQt6.QtCore import QCoreApplication
    return QCoreApplication.translate("NinaPlanetarium", text)


def send_to_nina(parent, name: str, ra_deg: float, dec_deg: float) -> Optional[str]:
    """Make (name, ra, dec) the object NINA gets from its planetarium button.
    Returns a one-line status, or None when the user cancelled."""
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QInputDialog, QMessageBox

    settings = QSettings()
    try:
        port = int(settings.value(_PORT_KEY, DEFAULT_PORT))
    except (TypeError, ValueError):
        port = DEFAULT_PORT
    started_now = running_port() is None
    while True:
        ok, why = start(port)
        if ok:
            break
        if why == "in use":
            text = _tr("Port {0} on this PC is already in use, usually by Stellarium's Remote "
                       "Control plugin. Pick another port for SASpro, then set the same port in "
                       "NINA under Options > Equipment > Planetarium.").format(port)
        else:
            text = _tr("SASpro could not listen on port {0}: {1}\n\nPick another port, then set "
                       "the same port in NINA under Options > Equipment > Planetarium.").format(port, why)
        new_port, accepted = QInputDialog.getInt(parent, _tr("Send to NINA"), text,
                                                 value=min(port + 1, 65535), min=1024, max=65535)
        if not accepted:
            return None
        port = new_port
        settings.setValue(_PORT_KEY, port)
    set_target(name, ra_deg, dec_deg)
    if started_now and not settings.value(_HELP_SHOWN_KEY, False, type=bool):
        settings.setValue(_HELP_SHOWN_KEY, True)
        QMessageBox.information(parent, _tr("Send to NINA"), _tr(
            "SASpro now answers NINA as if it were Stellarium, with {0} as the selected "
            "object.\n\n"
            "One-time setup in NINA: Options > Equipment > Planetarium, choose Stellarium, "
            "host localhost, port {1}.\n\n"
            "Then click the planetarium button in NINA's Framing Assistant or in a sequence "
            "target to get the coordinates. Send another object from SASpro to change it; "
            "SASpro keeps answering until you close it.").format(name, port))
    return _tr("Sent {0} to NINA (planetarium port {1}). Click the planetarium button in NINA "
               "to fetch it.").format(name, port)
