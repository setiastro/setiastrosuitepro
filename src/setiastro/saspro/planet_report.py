# src/setiastro/saspro/planet_report.py
# Copyright (c) Franklin Marek / SetiAstro (www.setiastro.com). GPLv3.
"""Measured positions on planets kept from night to night, the figures drawn
from them, and the observation report (PDF or a single HTML file).

Words inside the figures stay English in every language: they are meant for
publication, and matplotlib's fonts have no Chinese, Japanese, Hindi or Arabic.
"""
from __future__ import annotations

import base64
import csv
import datetime as _dt
import html as _html
import io
import json
import os
import uuid
from typing import Optional

import numpy as np

from setiastro.saspro import planet_geometry as G
from setiastro.saspro import planet_images as I

ROMAN = {"I": "I", "II": "II", "III": "III"}


# ---------------------------------------------------------------------------
# measurements
# ---------------------------------------------------------------------------

def store_path() -> str:
    from PyQt6.QtCore import QStandardPaths
    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation) or os.path.expanduser("~")
    os.makedirs(base, exist_ok=True)
    return os.path.join(base, "planet_measurements.json")


class Measurements:
    """Every position the user has measured: a list of plain dicts in one file.
    Keys: id, planet, feature, utc (ISO), lon {system: deg}, lat (planetographic),
    lat_c, lon_err, lat_err, source, and for a size width, height (deg) and km."""

    def __init__(self, path: Optional[str] = None):
        self.path = path or store_path()
        self.rows = []
        self.error = ""
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                d = json.load(f)
            self.rows = [r for r in d.get("measurements", []) if isinstance(r, dict) and "utc" in r and "lon" in r]
        except FileNotFoundError:
            pass
        except Exception as e:
            # keep the unreadable file: a fresh save must not erase it
            self.error = str(e)
            try:
                os.replace(self.path, self.path + ".unreadable")
            except OSError:
                pass

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"version": 1, "measurements": self.rows}, f, indent=1, ensure_ascii=False)
        os.replace(tmp, self.path)

    def add(self, **row) -> dict:
        row.setdefault("id", uuid.uuid4().hex[:12])
        self.rows.append(row)
        self.save()
        return row

    def remove(self, ids):
        ids = set(ids)
        self.rows = [r for r in self.rows if r.get("id") not in ids]
        self.save()

    def of(self, planet: str, feature: Optional[str] = None) -> list:
        rows = [r for r in self.rows if r.get("planet") == planet and (feature is None or r.get("feature") == feature)]
        return sorted(rows, key=lambda r: r["utc"])

    def features(self, planet: str) -> list:
        seen = []
        for r in self.of(planet):
            f = r.get("feature") or ""
            if f and f not in seen:
                seen.append(f)
        return seen

    def drift(self, planet: str, feature: str, system: str) -> Optional[dict]:
        rows = [r for r in self.of(planet, feature) if system in r["lon"]]
        if len(rows) < 2:
            return None
        rate = float(G.spin_rate(planet, system, 0.0))
        d = I.drift_fit([r["utc"] for r in rows], [r["lon"][system] for r in rows], rate)
        if d is not None:
            d["rows"] = rows
            d["period_h"] = I.rotation_period_h(rate, d["rate"], G.BODIES[planet].east_positive)
        return d


def write_csv(path: str, rows: list):
    systems = []
    for r in rows:
        for s in r["lon"]:
            if s not in systems:
                systems.append(s)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["planet", "feature", "utc"] + [f"longitude_{s}" if s else "longitude" for s in systems]
                   + ["latitude_planetographic", "latitude_planetocentric", "longitude_error", "latitude_error",
                      "width_deg", "height_deg", "length_km", "source"])
        for r in rows:
            num = lambda k: "" if r.get(k) is None else "%.3f" % float(r[k])
            w.writerow([r.get("planet", ""), r.get("feature", ""), r["utc"]]
                       + ["" if s not in r["lon"] else "%.3f" % float(r["lon"][s]) for s in systems]
                       + [num("lat"), num("lat_c"), num("lon_err"), num("lat_err"), num("width"), num("height"),
                          "" if r.get("km") is None else "%.0f" % float(r["km"]), r.get("source", "")])


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------

def _style():
    from setiastro.saspro.exoplanet_sciplot import STYLE
    return STYLE


def display01(a: np.ndarray, hi: float = 99.8) -> np.ndarray:
    """0..1 for showing: black stays black, one factor for every channel."""
    a = np.nan_to_num(np.asarray(a, np.float32))
    v = a[a > 0]
    top = float(np.percentile(v, hi)) if v.size else 1.0
    return np.clip(a / max(top, 1e-9), 0.0, 1.0)


def system_text(key: str, system: str) -> str:
    return f"System {system}" if system else ("Carrington longitude" if key == "sun" else "")


def draw_map(fig, arr, spec: I.MapSpec, key: str, title: str = "", note: str = "", step_lon=30.0, step_lat=15.0,
             grid=True):
    """The map with its grid and labels, on white."""
    import matplotlib as mpl
    with mpl.rc_context(_style()):
        fig.clear()
        ax = fig.add_subplot(111)
        W, H = spec.size()
        a = display01(arr)
        img = np.dstack([a] * 3) if a.ndim == 2 else a
        empty = (np.asarray(arr) <= 0) if arr.ndim == 2 else (np.asarray(arr) <= 0).all(axis=2)
        img = np.where(empty[..., None], 1.0, img)
        ax.imshow(img, interpolation="bilinear", extent=(-0.5, W - 0.5, H - 0.5, -0.5))
        rect = spec.projection in ("cylindrical", "mercator")
        lines, labels = I.graticule(spec, G.BODIES[key], step_lon, step_lat)
        if grid:
            for x, y in lines:
                ax.plot(x, y, color="#4a4a4a", lw=0.45, alpha=0.75)
        if rect:
            # longitude and latitude on the axes, like any chart
            xt = [(x, t) for x, _y, t, k in labels if k == "lon"]
            yt = [(y, t) for _x, y, t, k in labels if k == "lat"]
            ax.set_xticks([x for x, _t in xt], [t for _x, t in xt])
            ax.set_yticks([y for y, _t in yt], [t for _y, t in yt])
            ax.minorticks_off()
            s = system_text(key, spec.system)
            ax.set_xlabel("Longitude" + (f" ({s})" if s else ""))
            ax.set_ylabel("Planetographic latitude" if spec.graphic else "Planetocentric latitude")
        else:
            ax.set_axis_off()
            for x, y in I.rim(spec):
                ax.plot(x, y, color="#1a1a1a", lw=0.9)
            for x, y, t, k in labels:
                dx, dy = I.label_side(spec, x, y, k)
                ha = "left" if dx > 0.35 else "right" if dx < -0.35 else "center"
                va = "top" if dy > 0.35 else "bottom" if dy < -0.35 else "center"
                ax.annotate(t, (x, y), xytext=(4 * dx, -4 * dy), textcoords="offset points", ha=ha, va=va, fontsize=7.5,
                            color="#1a1a1a", annotation_clip=False,
                            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.72)
                            if k == "lon" and not spec.projection.endswith("polar") else None)
        ax.set_xlim(-0.5, W - 0.5)
        ax.set_ylim(H - 0.5, -0.5)
        if title:
            ax.set_title(title, pad=14 if spec.projection.endswith("polar") else 8)
        if note:
            fig.supxlabel(note, fontsize=8, color="#52514e")
    return ax


def draw_drift(fig, fit: dict, feature: str, system: str, key: str):
    import matplotlib as mpl
    from matplotlib import dates as md
    with mpl.rc_context(_style()):
        fig.clear()
        ax = fig.add_subplot(111)
        t0 = fit["epoch"]
        t = [t0 + _dt.timedelta(days=float(d)) for d in fit["days"]]
        y, u = fit["lon"], fit["used"]
        err = np.array([float(fit["rows"][i].get("lon_err") or 0.0) for i in fit["order"]])
        sel = lambda m: [x for x, ok in zip(t, m) if ok]
        ax.errorbar(sel(u), y[u], yerr=err[u] if np.any(err > 0) else None, fmt="o", ms=5, color="#2a78d6",
                    ecolor="#9a9a9a", elinewidth=0.9, label="measured", zorder=3)
        if (~u).any():
            ax.plot(sel(~u), y[~u], "x", ms=6, color="#e34948", label="left out of the fit")
        span = float(fit["days"][-1])
        dd = np.linspace(-0.03 * span, 1.03 * span, 50)
        c0, c1 = fit["line"]
        ax.plot([t0 + _dt.timedelta(days=float(d)) for d in dd], c0 + c1 * dd, color="#1a1a1a", lw=1.1, label="fit")
        loc = md.AutoDateLocator()
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(md.ConciseDateFormatter(loc))
        ax.yaxis.set_major_formatter(lambda v, _p: "%g°" % (round(v % 360.0, 2)))
        s = system_text(key, system)
        ax.set_ylabel("Longitude" + (f" ({s})" if s else ""))
        ax.set_xlabel("Date (UT)")
        sg = "" if not np.isfinite(fit["sigma"]) else " ± %.1f" % fit["sigma"]
        ax.set_title(f"{feature}: {fit['drift']:+.1f}{sg}° per 30 days, rotation {hms(fit['period_h'])}")
        ax.legend(loc="best")


def hms(hours: float) -> str:
    s = abs(hours) * 3600.0
    h = int(s // 3600)
    m = int((s - 3600 * h) // 60)
    sec = s - 3600 * h - 60 * m
    if h >= 48:
        return "%.3f d" % (abs(hours) / 24.0)
    return "%dh %02dm %04.1fs" % (h, m, sec)


def draw_profile(fig, lat, val, key: str, label: str = ""):
    """Brightness against latitude, latitude up the side like the planet itself."""
    import matplotlib as mpl
    with mpl.rc_context(_style()):
        fig.clear()
        ax = fig.add_subplot(111)
        v = np.asarray(val, np.float64)
        top = np.nanmax(v) if np.isfinite(v).any() else 1.0
        if v.ndim == 1:
            ax.plot(v / top, lat, color="#1a1a1a", lw=1.2)
        else:
            for c, (col, nm) in enumerate((("#d62f2f", "R"), ("#008300", "G"), ("#2a78d6", "B"))[:v.shape[1]]):
                ax.plot(v[:, c] / top, lat, color=col, lw=1.1, label=nm)
            ax.legend(loc="best")
        ax.set_ylim(-90, 90)
        ax.set_yticks(range(-90, 91, 15))
        ax.set_ylabel("Planetographic latitude (°)")
        ax.set_xlabel("Brightness near the central meridian, limb darkening removed (relative)")
        ax.grid(True, lw=0.4, color="#d0d0d0")
        if label:
            ax.set_title(label)


def figure_png(draw, size=(8.0, 4.6), dpi=170) -> bytes:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=size, layout="constrained", facecolor="white")
    FigureCanvasAgg(fig)
    draw(fig)
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=dpi, facecolor="white")
    return b.getvalue()


def image_png(u8: np.ndarray) -> bytes:
    import cv2
    a = u8 if u8.ndim == 2 else u8[..., ::-1]
    ok, b = cv2.imencode(".png", a)
    return b.tobytes() if ok else b""


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def build_html(title: str, subtitle: str, sections: list, footer: str, *, embed: bool = True) -> tuple:
    """-> (html, {name: png bytes}). sections: ("table", heading, rows),
    ("grid", heading, header, rows), ("image", heading, png, caption, width %),
    ("text", heading, text). embed=False names the pictures instead of
    embedding them, for a QTextDocument that is given them separately."""
    e = lambda t: _html.escape(str(t)).replace("\n", "<br>")
    res, out = {}, []
    # a QTextDocument leaves no room after a table of its own accord
    gap = "" if embed else '<p style="font-size:5pt;margin-top:0;margin-bottom:0">&nbsp;</p>'
    for n, s in enumerate(sections):
        kind, head = s[0], s[1]
        if head:
            out.append(f"<h2>{e(head)}</h2>")
        if kind == "table":
            rows = s[2]
            half = (len(rows) + 1) // 2
            out.append('<table width="100%" cellspacing="0" cellpadding="3" class="facts">')
            for i in range(half):
                cells = ""
                for j in (i, i + half):
                    a, b = rows[j] if j < len(rows) else ("", "")
                    cells += f'<td class="k" width="24%">{e(a)}</td><td width="26%"><b>{e(b)}</b></td>'
                out.append(f"<tr>{cells}</tr>")
            out.append("</table>" + gap)
        elif kind == "grid":
            out.append('<table width="100%" cellspacing="0" cellpadding="5" class="grid">')
            out.append('<tr bgcolor="#e3e9f2">' + "".join(f"<th align=\"left\">{e(h)}</th>" for h in s[2]) + "</tr>")
            out += [('<tr bgcolor="#f5f7fa">' if i % 2 else "<tr>") + "".join(f"<td>{e(c)}</td>" for c in r) + "</tr>"
                    for i, r in enumerate(s[3])]
            out.append("</table>" + gap)
        elif kind == "image":
            png, cap, width = s[2], s[3], s[4]
            name = f"picture{n}.png"
            res[name] = png
            src = ("data:image/png;base64," + base64.b64encode(png).decode("ascii")) if embed else name
            px = int(660 * width / 100)
            out.append(f'<p align="center"><img src="{src}" width="{px if not embed else str(width) + "%"}"></p>')
            if cap:
                out.append(f'<p align="center" class="cap">{e(cap)}</p>')
        else:
            out.append(f"<p>{e(s[2])}</p>")
    css = ("body{font-family:'Segoe UI',Helvetica,Arial,sans-serif;font-size:10pt;color:#1a1a1a;%s}"
           "h1{font-size:19pt;margin-bottom:2px}h2{font-size:12.5pt;margin-top:16px;margin-bottom:6px;color:#1d4f91}"
           ".sub{color:#52514e}.cap{color:#52514e;font-size:9pt}.k{color:#52514e}"
           "table.grid{font-size:9pt}img{max-width:100%%}"
           ".foot{color:#777;font-size:8pt}" % ("max-width:900px;margin:28px auto;padding:0 18px" if embed else ""))
    doc = (f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>{e(title)}</title><style>{css}</style></head><body>'
           f'<h1>{e(title)}</h1><p class="sub">{e(subtitle)}</p>' + "".join(out)
           + f'<hr><p class="foot">{e(footer)}</p></body></html>')
    return doc, res


def _keep_together(td):
    """Start a new page before a heading whose picture, caption or first line
    would land on the next one."""
    from PyQt6.QtGui import QTextCursor, QTextFormat
    lay, H = td.documentLayout(), td.pageSize().height()
    b = td.begin()
    while b.isValid():
        pic = "\ufffc" in b.text()
        prev = b.previous()
        head = b.blockFormat().headingLevel() == 2
        if head or (pic and not (prev.isValid() and prev.blockFormat().headingLevel() == 2)):
            last = b.next() if head else b
            if "\ufffc" in last.text() and last.next().isValid() and last.next().blockFormat().alignment() \
                    == last.blockFormat().alignment() and last.next().blockFormat().headingLevel() == 0:
                last = last.next()
            if last.isValid():
                top = lay.blockBoundingRect(b).top()
                if top > 1 and int(top // H) != int((lay.blockBoundingRect(last).bottom() - 2) // H):
                    f = b.blockFormat()
                    f.setPageBreakPolicy(QTextFormat.PageBreakFlag.PageBreak_AlwaysBefore)
                    QTextCursor(b).setBlockFormat(f)
        b = b.next()


def save_report(path: str, title: str, subtitle: str, sections: list, footer: str):
    """PDF or HTML, by the file's extension."""
    if path.lower().endswith((".html", ".htm")):
        doc, _r = build_html(title, subtitle, sections, footer, embed=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(doc)
        return
    from PyQt6.QtCore import QMarginsF, QSizeF, QUrl
    from PyQt6.QtGui import QImage, QPageLayout, QPageSize, QPdfWriter, QTextDocument
    doc, res = build_html(title, subtitle, sections, footer, embed=False)
    w = QPdfWriter(path)
    from PyQt6.QtCore import QLocale
    us = QLocale.system().measurementSystem() != QLocale.MeasurementSystem.MetricSystem
    w.setPageSize(QPageSize(QPageSize.PageSizeId.Letter if us else QPageSize.PageSizeId.A4))
    w.setPageMargins(QMarginsF(15, 15, 15, 15), QPageLayout.Unit.Millimeter)
    w.setResolution(300)
    w.setTitle(title)
    w.setCreator("SetiAstro Suite Pro")
    td = QTextDocument()
    for n, png in res.items():
        im = QImage.fromData(png, "PNG")
        td.addResource(QTextDocument.ResourceType.ImageResource.value, QUrl(n), im)
    td.setDocumentMargin(0)
    td.setHtml(doc)
    # lay out at the 96 dpi the widths were written for, then scale to the page
    td.setPageSize(QSizeF(w.width() / (300 / 96.0), w.height() / (300 / 96.0)))
    _keep_together(td)
    from PyQt6.QtGui import QPainter
    p = QPainter(w)
    if not p.isActive():
        raise OSError("could not write " + path)
    try:
        k = 300 / 96.0
        ps = td.pageSize()
        from PyQt6.QtCore import QRectF
        for i in range(td.pageCount()):
            if i:
                w.newPage()
            p.save()
            p.scale(k, k)
            p.translate(0, -i * ps.height())
            td.drawContents(p, QRectF(0, i * ps.height(), ps.width(), ps.height()))
            p.restore()
    finally:
        p.end()
