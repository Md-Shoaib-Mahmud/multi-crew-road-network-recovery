"""Public data access: the Transportation Networks for Research (TNTP) files at the commit used in the study.

The files are downloaded from raw.githubusercontent.com at the pinned commit and accepted only if their size and
SHA-256 equal the values recorded when the HPC study read them (data/tntp_files.sha256.csv). They are not
redistributed with this repository: the TNTP README (section "License") states that the data sets are for academic
research purposes only and that their source must be cited, and it grants no redistribution right.
"""
from __future__ import annotations

import csv
import hashlib
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from ue_recovery.config import RAW_DIR, ROOT, TNTP_COMMIT, TNTP_REPO

MANIFEST = ROOT / "data" / "tntp_files.sha256.csv"
URL = "https://raw.githubusercontent.com/{repo}/{commit}/{path}"
FOLDER = {"SiouxFalls": "SiouxFalls", "Anaheim": "Anaheim", "ChicagoSketch": "Chicago-Sketch",
          "EasternMassachusetts": "Eastern-Massachusetts", "Braess": "Braess-Example"}
STUDY_NETWORKS = ["SiouxFalls", "Anaheim", "ChicagoSketch"]      # the three test networks of the study
ALL_NETWORKS = list(FOLDER)                                       # + the two used for solver validation/catalogue
USER_AGENT = "ise571-reproducibility-notebook/1.0"


def expected_files(networks=STUDY_NETWORKS) -> list[dict]:
    """Manifest rows (path relative to the TNTP repository root, bytes, sha256) of the given networks, plus the
    repository README (which holds the license statement)."""
    folders = {FOLDER[n] for n in networks}
    with open(MANIFEST, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if "/" not in r["path"] or r["path"].split("/")[0] in folders]


def file_url(rel_path: str) -> str:
    return URL.format(repo=TNTP_REPO, commit=TNTP_COMMIT, path=rel_path)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dst: Path, timeout: float, retries: int):
    tmp = dst.with_name(dst.name + ".part")
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
                while True:
                    b = r.read(1 << 16)
                    if not b:
                        break
                    f.write(b)
            return tmp
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:   # transient network failure: retry
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"download failed after {retries} attempts: {url} ({last})")


def fetch(networks=STUDY_NETWORKS, raw_dir: Path = RAW_DIR, timeout: float = 60.0, retries: int = 3,
          log=print) -> list[dict]:
    """Make sure every raw file of `networks` is present and verified; download what is missing or differs.
    Returns one record per file. Raises if a downloaded file does not match the recorded SHA-256 (it is never
    used in that case)."""
    out = []
    raw_dir = Path(raw_dir)
    for r in expected_files(networks):
        dst = raw_dir / r["path"]
        if dst.exists() and dst.stat().st_size == int(r["bytes"]) and sha256_of(dst) == r["sha256"]:
            status = "already present"
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            url = file_url(r["path"])
            tmp = _download(url, dst, timeout, retries)
            got = sha256_of(tmp)
            if tmp.stat().st_size != int(r["bytes"]) or got != r["sha256"]:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"{r['path']}: downloaded file does not match the study's SHA-256 "
                                   f"(expected {r['sha256']}, got {got}); it was discarded")
            os.replace(tmp, dst)
            status = "downloaded"
            if log:
                log(f"downloaded {r['path']} ({int(r['bytes']):,} bytes)")
        out.append(dict(file=r["path"], bytes=int(r["bytes"]), sha256=r["sha256"],
                        status=status, verified=True))
    return out


def verify(networks=STUDY_NETWORKS, raw_dir: Path = RAW_DIR) -> list[dict]:
    """Check the local raw files without downloading anything."""
    out = []
    for r in expected_files(networks):
        p = Path(raw_dir) / r["path"]
        ok = p.exists() and p.stat().st_size == int(r["bytes"]) and sha256_of(p) == r["sha256"]
        out.append(dict(file=r["path"], present=p.exists(), verified=ok))
    return out


def license_statement(raw_dir: Path = RAW_DIR) -> str:
    """The "License" section of the downloaded TNTP README (quoted for attribution and terms of use)."""
    text = (Path(raw_dir) / "README.md").read_text(encoding="utf-8")
    lines, keep = [], False
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            if keep:
                break
            keep = line.strip("# ").strip().lower() == "license"
            continue
        if keep and line.strip():
            lines.append(line.strip())
    return " ".join(lines)
