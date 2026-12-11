"""Presentation helpers of the research notebook: readable tables, verdicts and a progress line.

* ``table`` shows a DataFrame without its index, with readable column headers (optionally grouped under a second
  header row), one number format per column, booleans as ✓ / ✗, missing values as "–", the best value of a column in
  bold, selected rows shaded and optional section rows that group the rows.
* ``verdict`` states the outcome of a check in one line – ✓ (green) when it holds, ✗ (red) when it does not – before
  any detail, so that the result of a check is visible without reading a table.
* ``Progress`` shows one status line that is updated in place while a long cell runs; ``Progress.done`` replaces it by
  the verdict, so that a saved notebook keeps only the outcome, not the progress messages.
* ``caption`` shows the caption of a table or figure (``archive.label`` builds it). A table's caption and the table
  that follows it form one output of the cell, so that a cell with several tables keeps one output per table.

In Jupyter and Colab everything is rendered as HTML; elsewhere (scripts, tests) it is printed as plain text. Nothing
here computes a result: the helpers only format values that the notebook has computed.
"""
from __future__ import annotations

import html
import math
import re

import numpy as np
import pandas as pd

OK, FAIL, DASH = "✓", "✗", "–"
_GREEN, _RED, _GREY = "#1b7f3b", "#b3261e", "#5f6368"
_DIM = "opacity:0.7;"          # secondary text: the text colour of the theme, dimmed (readable on light and dark themes)
_SHADE = "rgba(213, 94, 0, 0.12)"                 # rows of the proposed method (its colour in the figures)
_SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def _ipython():
    """(HTML, display) inside IPython (Jupyter, Colab), None elsewhere."""
    try:
        from IPython import get_ipython
        if get_ipython() is None:
            return None
        from IPython.display import HTML, display
        return HTML, display
    except ImportError:
        return None


# ---------------------------------------------------------------------------------------------------- numbers
def sci(v, digits: int = 2) -> str:
    """Scientific notation for small magnitudes such as relative errors: 1.2 × 10⁻⁷."""
    if _missing(v):
        return DASH
    v = float(v)
    if v == 0:
        return "0"
    mant, exp = f"{v:.{digits - 1}e}".split("e")
    return f"{mant} × 10{str(int(exp)).translate(_SUP)}"


def pval(p) -> str:
    """A p-value: three decimals from 0.001 on; below, one significant digit in scientific notation, and
    '< 10⁻¹⁰⁰' below 10⁻¹⁰⁰ (the paper's convention)."""
    if _missing(p):
        return DASH
    p = float(p)
    if p >= 0.001:
        return f"{p:.3f}"
    return "< 10⁻¹⁰⁰" if p < 1e-100 else sci(p, 1)


def sig(v, digits: int = 3, max_dec: int = 3) -> str:
    """`digits` significant digits, but at most `max_dec` decimals – the precision of the paper's tables
    (5.22, 19.0, 0.681, 0.084, 563)."""
    if _missing(v):
        return DASH
    v = float(v)
    if v == 0:
        return "0"
    dec = int(min(max_dec, max(0, digits - 1 - math.floor(math.log10(abs(v))))))
    return f"{v:,.{dec}f}"


def ci(lo, hi, spec=None) -> str:
    """A confidence interval as '[lo, hi]'."""
    return f"[{fmt(lo, spec)}, {fmt(hi, spec)}]"


NET_NAME = {"SiouxFalls": "Sioux Falls", "Anaheim": "Anaheim", "ChicagoSketch": "Chicago-Sketch"}


def instance(scenario_id: str, K=None, seed=None) -> str:
    """Readable name of a test instance: 'TE_SiouxFalls_R10_s900000' -> 'Sioux Falls, n = 10, random'
    (+ ', K = 2', ', seed 0')."""
    try:
        _, net, kind, _ = scenario_id.split("_")
        s = f"{NET_NAME.get(net, net)}, n = {int(kind[1:])}, {'random' if kind[0] == 'R' else 'clustered'}"
    except ValueError:
        s = scenario_id
    if K is not None:
        s += f", K = {int(K)}"
    if seed is not None:
        s += f", seed {int(seed)}"
    return s


def _missing(v) -> bool:
    if v is None:
        return True
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):            # lists, dicts, arrays
        return False


def fmt(v, spec=None) -> str:
    """Format one value. `spec`: a callable, a format string such as "{:.2f}", or one of "sci" (1.2 × 10⁻⁷),
    "p" (p-value), "int" (thousands separators), "pct" (a share in 0..1 as a percentage with one decimal).
    Without a spec, booleans become ✓ / ✗, integers get thousands separators and other floats three significant
    digits. Missing values become "–"."""
    if callable(spec):
        return spec(v)
    if isinstance(v, (bool, np.bool_)):
        return OK if v else FAIL
    if _missing(v):
        return DASH
    if spec == "sci":
        return sci(v)
    if spec == "p":
        return pval(v)
    if spec == "int":
        return f"{int(round(float(v))):,}"
    if spec == "pct":
        return f"{100 * float(v):.1f} %"
    if isinstance(spec, str):
        return spec.format(v)
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if v.is_integer() and abs(v) < 1e15:
            return f"{int(v):,}"
        return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.3g}"
    return str(v)


# ---------------------------------------------------------------------------------------------------- tables
def table(df: pd.DataFrame, cols=None, formats: dict | None = None, best: dict | None = None, shade=None,
          groups: list | None = None, sections=None, note: str | None = None, mono=(), align: dict | None = None,
          strong=()):
    """Display `df` as a readable table.

    cols      {column: header} (order kept) or a list of columns; default: all columns, headers unchanged
    formats   {column: spec} for `fmt`
    best      {column: "min" | "max"}: the best value(s) of the column in bold
    shade     boolean sequence (one per row) or callable(row) -> bool: rows shown with a light background
    groups    [(group header, [columns])]: a second, upper header row over the listed columns
    sections  sequence of row-group titles (one per row); a full-width title row is inserted where it changes
    note      a line of small text under the table
    mono      columns shown in a small monospaced font (code identifiers)
    align     {column: "left" | "center" | "right"}; default: numbers right, booleans centred, text left
    strong    columns shown in bold (e.g. a decision)
    """
    d = df.reset_index(drop=True)
    if cols is None:
        cols = {c: c for c in d.columns}
    elif not isinstance(cols, dict):
        cols = {c: c for c in cols}
    keys, formats, align = list(cols), formats or {}, dict(align or {})
    text = {c: [fmt(v, formats.get(c)) for v in d[c]] for c in keys}
    for c in keys:                     # numbers right, ✓ / ✗ centred, text left (unless `align` says otherwise)
        if c not in align:
            s = d[c]
            align[c] = ("center" if pd.api.types.is_bool_dtype(s) else
                        "right" if pd.api.types.is_numeric_dtype(s) else "left")
    bold = {c: np.zeros(len(d), bool) for c in keys}
    for c, how in (best or {}).items():
        v = pd.to_numeric(d[c], errors="coerce").to_numpy(float)
        if np.isfinite(v).any():
            target = np.nanmin(v) if how == "min" else np.nanmax(v)
            bold[c] = np.isfinite(v) & np.isclose(v, target, rtol=1e-12, atol=0)
    if shade is None:
        shaded = np.zeros(len(d), bool)
    elif callable(shade):
        shaded = np.array([bool(shade(r)) for _, r in d.iterrows()])
    else:
        shaded = np.asarray(list(shade), bool)
    sec = list(sections) if sections is not None else None

    ip = _ipython()
    if ip is None:                                                  # plain text
        out = pd.DataFrame({cols[c]: text[c] for c in keys})
        if sec is not None:
            out.insert(0, "", sec)
        print(out.to_string(index=False))
        if note:
            print(note)
        return
    HTML, display = ip
    # Colab's style for tables of class "dataframe" sets the header row in its code font and right-aligns every cell:
    # the header (thead) keeps the text font, and every cell, section rows included, states its own alignment.
    th = "padding:3px 9px;border-bottom:1px solid #888;font-family:inherit;"
    head = []
    if groups:
        grouped = {c: g for g, cs in groups for c in cs}
        top, done = [], set()
        for c in keys:
            if c not in grouped:
                top.append(f'<th rowspan="2" style="{th}text-align:{align[c]};'
                           f'vertical-align:bottom">{html.escape(cols[c])}</th>')
            elif grouped[c] not in done:
                g = grouped[c]
                span = sum(1 for k in keys if grouped.get(k) == g)
                top.append(f'<th colspan="{span}" style="{th}text-align:center">{html.escape(g)}</th>')
                done.add(g)
        head.append("<tr>" + "".join(top) + "</tr>")
        head.append("<tr>" + "".join(f'<th style="{th}text-align:{align[c]}">'
                                     f'{html.escape(cols[c])}</th>' for c in keys if c in grouped) + "</tr>")
    else:
        head.append("<tr>" + "".join(f'<th style="{th}text-align:{align[c]}">'
                                     f'{html.escape(cols[c])}</th>' for c in keys) + "</tr>")
    body, last = [], object()
    for i in range(len(d)):
        if sec is not None and sec[i] != last:
            body.append(f'<tr><td colspan="{len(keys)}" style="padding:6px 9px 2px 9px;font-weight:600;'
                        f'text-align:left;border-bottom:1px solid #bbb">{html.escape(str(sec[i]))}</td></tr>')
            last = sec[i]
        tds = []
        for c in keys:
            s = html.escape(text[c][i])
            if c in mono:
                s = f'<code style="font-size:0.85em">{s}</code>'
            if bold[c][i] or c in strong:
                s = f"<b>{s}</b>"
            nowrap = "white-space:nowrap;" if align[c] != "left" else ""     # numbers and intervals stay on one line
            tds.append(f'<td style="padding:2px 9px;{nowrap}text-align:{align[c]}">{s}</td>')
        bg = f' style="background:{_SHADE}"' if shaded[i] else ""
        body.append(f"<tr{bg}>" + "".join(tds) + "</tr>")
    foot = f'<div style="font-size:0.85em;{_DIM}margin:2px 0 8px 0">{html.escape(note)}</div>' if note else ""
    tbl = ('<table class="dataframe" style="border-collapse:collapse;margin:4px 0">'
           f'<thead style="font-family:inherit">{"".join(head)}</thead><tbody>{"".join(body)}</tbody></table>{foot}')
    handle, cap = release_caption()
    if handle is None:
        display(HTML(tbl))
    else:                                   # the caption shown just before: caption and table become one output
        handle.update(HTML(cap + tbl))


# ---------------------------------------------------------------------------------------------------- captions
_CAPTION: dict = {"handle": None, "html": ""}        # the caption of a table that has not been shown yet


def caption(text_html: str, table: bool = False):
    """Display a caption given as HTML (archive.label builds it from a provenance tag and a text). With table=True
    the caption is kept, with its display handle, until the next output of this module: table() then replaces it by
    caption and table together, so that a table and its caption are one output of the cell. Any other output of this
    module (verdict, note, progress line) or a figure (manuscript.show_figure) releases it unchanged."""
    ip = _ipython()
    if ip is None:
        print(re.sub(r"<[^>]+>", "", html.unescape(text_html)))
        return
    HTML, display = ip
    release_caption()
    if table:
        _CAPTION.update(handle=display(HTML(text_html), display_id=True), html=text_html)
    else:
        display(HTML(text_html))


def release_caption():
    """Return (display handle, HTML) of a table caption that is still waiting for its table, and forget it; the
    caption stays displayed as it is. (None, "") when there is none."""
    handle, text = _CAPTION["handle"], _CAPTION["html"]
    _CAPTION.update(handle=None, html="")
    return handle, text


# ---------------------------------------------------------------------------------------------------- verdicts
def _lines(detail) -> list[str]:
    if not detail:
        return []
    return [detail] if isinstance(detail, str) else list(detail)


def verdict_html(ok: bool | None, text: str, detail=None) -> str:
    """HTML of a verdict: ok True ✓ (green), False ✗ (red), None ℹ (grey, information only)."""
    sym, col = {True: (OK, _GREEN), False: (FAIL, _RED), None: ("ℹ", _GREY)}[ok]
    bg = {True: "rgba(27,127,59,0.08)", False: "rgba(179,38,30,0.08)", None: "rgba(95,99,104,0.08)"}[ok]
    det = "".join(f'<div style="font-size:0.9em;margin-top:2px">{html.escape(x)}</div>' for x in _lines(detail))
    return (f'<div style="border-left:5px solid {col};background:{bg};padding:6px 10px;margin:6px 0">'
            f'<span style="color:{col};font-weight:700;font-size:1.05em">{sym} {html.escape(text)}</span>{det}</div>')


def note(text: str):
    """A line of small, dimmed text (a remark under a table or figure)."""
    ip = _ipython()
    if ip is None:
        print(text)
        return
    HTML, display = ip
    release_caption()
    display(HTML(f'<div style="font-size:0.88em;{_DIM}margin:2px 0 8px 0">{html.escape(text)}</div>'))


def verdict(ok: bool | None, text: str, detail=None):
    """Show the outcome of a check: ✓ text (ok True), ✗ text (ok False) or ℹ text (None: information only), with
    optional detail lines (a string or a list of strings)."""
    ip = _ipython()
    if ip is None:
        sym = {True: OK, False: FAIL, None: "i"}[ok]
        print(f"{sym} {text}" + "".join(f"\n    {x}" for x in _lines(detail)))
        return
    HTML, display = ip
    release_caption()
    display(HTML(verdict_html(ok, text, detail)))


class Progress:
    """One status line that is updated in place (IPython display_id). `done` replaces it by a verdict, so that the
    saved notebook keeps only the outcome. Outside IPython every message is printed."""

    def __init__(self, text: str):
        ip = _ipython()
        self._handle = None
        if ip is None:
            print(text)
            return
        self._HTML, display = ip
        release_caption()
        self._handle = display(self._HTML(self._line(text)), display_id=True)

    @staticmethod
    def _line(text: str) -> str:
        return f'<div style="{_DIM}font-style:italic;margin:4px 0">{html.escape(text)}</div>'

    def update(self, text: str):
        if self._handle is None:
            print(text)
        else:
            self._handle.update(self._HTML(self._line(text)))

    def done(self, ok: bool | None, text: str, detail=None):
        if self._handle is None:
            verdict(ok, text, detail)
        else:
            self._handle.update(self._HTML(verdict_html(ok, text, detail)))
