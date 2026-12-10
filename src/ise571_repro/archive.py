"""Archived outputs of the HPC study (hpc_results/): reading, integrity check and provenance labels.

Every result shown by the notebook carries one of the labels below, so that original HPC results, results
recomputed from the archived run records, precomputed inputs, demonstration runs and full reproductions are never
confused.
"""
from __future__ import annotations

import csv
import hashlib
import html
from pathlib import Path

import pandas as pd

from ue_recovery.config import ROOT

ARCHIVE = ROOT / "hpc_results"
RESULTS = ARCHIVE / "results"
TABLES = ARCHIVE / "tables" / "csv"
REPO_MANIFEST = ROOT / "MANIFEST.sha256.csv"

LABELS = {
    "HPC-ARCHIVED": ("Original output of the HPC study, loaded from hpc_results/ (archived, SHA-256 verified). "
                     "Nothing in this cell re-runs an experiment."),
    "RECOMPUTED": ("Recomputed in this session from the archived per-run records of the HPC study (analysis code "
                   "only; no experiment is re-run)."),
    "PRECOMPUTED-INPUT": ("Input computed before this session and loaded from the repository: trained surrogate "
                          "models, generated damage scenarios or exact reference tables."),
    "COMPUTED": ("Computed in this session by the research code from the downloaded public data (network sizes, "
                 "equilibrium checks, regenerated scenarios, illustrations); no archived result is used."),
    "DEMO": ("Computed in this session by re-executing a small subset of the study's runs with their original "
             "instance, seed and budget. Illustrates and spot-checks the pipeline; it is NOT a reproduction of the "
             "study's statistics."),
    "REPRODUCED": ("Computed in this session by the complete pipeline with the study's settings (Full "
                   "Reproduction Mode)."),
}
_COLORS = {"HPC-ARCHIVED": "#1f4e79", "RECOMPUTED": "#2e7d32", "PRECOMPUTED-INPUT": "#6d4c41", "COMPUTED": "#00796b",
           "DEMO": "#b26a00",
           "REPRODUCED": "#6a1b9a"}


def label(kind: str, what: str = "", key: bool = False):
    """Display the caption `what` of a table or figure with its provenance tag `kind`. In Jupyter and Colab the tag
    is a small coloured label whose meaning (LABELS[kind]) appears as a tooltip; the notebook explains the tags once,
    at its top, instead of under every result. The part of the caption before " – " (e.g. "Table 8.3") is set in bold;
    key=True marks a main result of the study. The caption of a table ("Table ...") and the table shown next
    (present.table) form one output of the cell. Plain text outside IPython."""
    from . import present
    star = "★ Key result · " if key else ""
    if present._ipython() is None:                        # not in IPython
        print(f"[{kind}] {star}{what}")
        return
    num, sep, rest = what.partition(" – ")
    cap = f"<b>{html.escape(num)}</b>" + (f" – {html.escape(rest)}" if sep else "")
    tag = (f'<span title="{html.escape(LABELS[kind])}" style="background:{_COLORS[kind]};color:#ffffff;'
           f'border-radius:3px;padding:1px 6px;font-size:0.78em;font-weight:600">{kind}</span>')
    present.caption(f'<div style="margin:12px 0 3px 0">{tag} {html.escape(star)}{cap}</div>',
                    table=num.startswith("Table"))


_SOURCE = {"root": ARCHIVE, "label": "HPC-ARCHIVED"}


def set_source(root: Path | str | None = None):
    """Read results from `root` instead of hpc_results/: the output folder of a Full Reproduction (it has the same
    layout, results/... and tables/...). Values read from there are labelled REPRODUCED. None restores the archive."""
    if root is None:
        _SOURCE.update(root=ARCHIVE, label="HPC-ARCHIVED")
    else:
        _SOURCE.update(root=Path(root), label="REPRODUCED")


def source_label() -> str:
    """HPC-ARCHIVED (hpc_results/) or REPRODUCED (a Full Reproduction output folder)."""
    return _SOURCE["label"]


def path(rel: str) -> Path:
    """Path of a result file of the current source; large CSV files of the archive are gzip-compressed."""
    base = _SOURCE["root"]
    p = base / rel
    if p.exists():
        return p
    if (base / (rel + ".gz")).exists():
        return base / (rel + ".gz")
    raise FileNotFoundError(f"not found: {rel} (source: {source_label()})")


def read_csv(rel: str, **kw) -> pd.DataFrame:
    """Read an archived CSV. Floats are parsed with float_precision="round_trip" so that every value is
    bit-identical to the value the HPC pipeline wrote: pandas' default fast parser can be one unit in the last place
    off, which is enough to turn an exact tie into a strict order (and change an average Friedman rank by 1/64)."""
    kw.setdefault("low_memory", False)
    kw.setdefault("float_precision", "round_trip")
    return pd.read_csv(path(rel), **kw)


def runs() -> pd.DataFrame:
    """All 23,314 run records of the study (one row per run; experiments E1-E5 of the first campaign and R0-R5
    of the revision), with gaps to the final reference values."""
    return read_csv("results/analysis/runs_all.csv")


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_integrity(prefixes=("hpc_results/", "models/", "data/processed/", "data/reference/",
                               "src/", "scripts/")) -> pd.DataFrame:
    """Compare the shipped files under `prefixes` with the repository manifest (MANIFEST.sha256.csv)."""
    with open(REPO_MANIFEST, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["path"].startswith(tuple(prefixes))]
    out = []
    for r in rows:
        p = ROOT / r["path"]
        status = "missing" if not p.exists() else ("verified" if _sha(p) == r["sha256"] else "MODIFIED")
        out.append(dict(path=r["path"], group=r["path"].split("/")[0], status=status))
    return pd.DataFrame(out)
