# src/setiastro/saspro/clipboard_table.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
Turn text from the clipboard into a table: column names, rows and column kinds.

Ctrl+V (and Paste from Clipboard on the canvas) uses this when the clipboard
holds text, and opens the result as an editable table document. No Qt here.

What it reads:
  * cells copied from a spreadsheet (Excel, LibreOffice, Google Sheets):
    tab-separated, quoted cells may hold line breaks
  * CSV text: comma, semicolon or bar separated
  * columns lined up with spaces (a log, a catalogue printout), when every
    line splits the same way
  * anything else: one cell per line, in one column

The first row becomes the column names when it reads like names: text above
columns of numbers, or, for a table with no numbers, a row of distinct
non-empty names. Otherwise the columns are named "Column 1", "Column 2"...

Numbers are stored as int or float, so Plot and the column statistics work
straight away. A decimal comma ("1,5") is read as a decimal only when the
text is not comma-separated and the column cannot be thousands ("1,234"
alone stays text: guessing wrong would silently change the value).
"""
from __future__ import annotations

import csv
import io
import re

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_COMMA_DEC_RE = re.compile(r"[+-]?\d+(?:,\d+)?(?:[eE][+-]?\d+)?")
_SPECIAL = {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}

# A delimiter is taken when this share of the rows splits into the same
# number (> 1) of cells.
_CONSISTENT = 0.8


def parse_table_text(text: str, column_name: str = "Column {0}"):
    """
    (headers, rows, kinds) for `text`, or None when it holds no cells.

    `column_name` is the pattern for generated column names; {0} is the
    1-based column number. kinds are "int", "float" or "text" per column.
    """
    if text is None:
        return None
    text = str(text).replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        return None

    cells, delim = _split_cells(text)
    cells = [[c.strip() for c in row] for row in cells]
    cells = [row for row in cells if any(row)]
    if not cells:
        return None

    ncols = max(len(r) for r in cells)
    cells = [r + [""] * (ncols - len(r)) for r in cells]
    allow_comma_dec = delim != ","

    has_header = _first_row_is_header(cells, allow_comma_dec)
    if has_header:
        head, data = cells[0], cells[1:]
    else:
        head, data = [""] * ncols, cells
    headers = [h if h else column_name.format(i + 1) for i, h in enumerate(head)]

    kinds = []
    for c in range(ncols):
        kind, comma_dec = _column_kind([r[c] for r in data], allow_comma_dec)
        kinds.append(kind)
        if kind != "text":
            for r in data:
                r[c] = _to_number(r[c], kind, comma_dec)
    return headers, data, kinds


# ---------------------------------------------------------------- splitting
def _split_cells(text: str):
    """(rows of cells, delimiter used). The delimiter is None for one column
    and " " for columns lined up with spaces."""
    if "\t" in text:
        return _csv_rows(text, "\t"), "\t"

    # Semicolon before comma: semicolon CSV is what a decimal-comma locale
    # writes, and its numbers then hold commas too.
    for d in (";", ",", "|"):
        if d in text:
            rows = _csv_rows(text, d)
            if _consistent(rows, min_rows=1):
                return rows, d

    lines = [ln for ln in text.split("\n") if ln.strip()]
    for pat in (r"\s{2,}", r"\s+"):
        rows = [re.split(pat, ln.strip()) for ln in lines]
        # Needs two lines: one line of prose splits "consistently" too.
        if _consistent(rows, min_rows=2):
            return rows, " "
    return [[ln] for ln in lines], None


def _csv_rows(text: str, delim: str):
    try:
        return [row for row in csv.reader(io.StringIO(text), delimiter=delim) if row]
    except csv.Error:
        return [ln.split(delim) for ln in text.split("\n") if ln.strip()]


def _consistent(rows, *, min_rows: int) -> bool:
    rows = [r for r in rows if any(c.strip() for c in r)]
    if len(rows) < min_rows:
        return False
    counts = {}
    for r in rows:
        counts[len(r)] = counts.get(len(r), 0) + 1
    n, hits = max(counts.items(), key=lambda kv: (kv[1], kv[0]))
    return n > 1 and hits >= _CONSISTENT * len(rows)


# ---------------------------------------------------------------- numbers
def _is_number(s: str, allow_comma_dec: bool) -> bool:
    t = s.strip()
    if not t:
        return False
    if t.lower() in _SPECIAL or _FLOAT_RE.fullmatch(t):
        return True
    return allow_comma_dec and bool(_COMMA_DEC_RE.fullmatch(t))


def _column_kind(values, allow_comma_dec: bool):
    """("int" | "float" | "text", reads a decimal comma)."""
    vals = [v.strip() for v in values if str(v).strip()]
    if not vals:
        return "text", False
    if all(v.lower() in _SPECIAL or _FLOAT_RE.fullmatch(v) for v in vals):
        if all(_INT_RE.fullmatch(v) for v in vals):
            return "int", False
        return "float", False
    if allow_comma_dec and all(v.lower() in _SPECIAL or _FLOAT_RE.fullmatch(v)
                               or _COMMA_DEC_RE.fullmatch(v) for v in vals):
        # A comma followed by exactly three digits could be thousands
        # ("1,234"); only a column with some other comma group is decimal.
        groups = [m.group(1) for v in vals for m in [re.search(r",(\d+)", v)] if m]
        if any(len(g) != 3 for g in groups):
            return "float", True
    return "text", False


def _to_number(s: str, kind: str, comma_dec: bool):
    t = s.strip()
    if not t:
        return ""
    if comma_dec:
        t = t.replace(",", ".")
    try:
        return int(t) if kind == "int" else float(t)
    except ValueError:
        return s


def _first_row_is_header(cells, allow_comma_dec: bool) -> bool:
    if len(cells) < 2:
        return False
    first, rest = cells[0], cells[1:]
    numeric_cols = [c for c in range(len(first))
                    if _column_kind([r[c] for r in rest], allow_comma_dec)[0] != "text"]
    if numeric_cols:
        # Names above numbers: every numeric column has a text cell on top.
        return all(first[c] and not _is_number(first[c], allow_comma_dec)
                   for c in numeric_cols)
    # No numbers to go by: a row of distinct, non-empty names over 2+ columns.
    return (len(first) >= 2 and all(first) and len(set(first)) == len(first)
            and not any(_is_number(x, allow_comma_dec) for x in first))
