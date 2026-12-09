"""Check the repository against MANIFEST.sha256.csv (every shipped file) and, if present, the downloaded raw data
against data/tntp_files.sha256.csv.

    python scripts/verify_repository.py            # exit code 0 = every file verified
"""
import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    rows = list(csv.DictReader(open(ROOT / "MANIFEST.sha256.csv", encoding="utf-8")))
    status = Counter()
    bad = []
    for r in rows:
        p = ROOT / r["path"]
        s = "missing" if not p.exists() else ("verified" if sha256(p) == r["sha256"] else "MODIFIED")
        status[s] += 1
        if s != "verified":
            bad.append((s, r["path"]))
    print(f"repository files: {dict(status)} (of {len(rows)} listed in MANIFEST.sha256.csv)")
    for s, p in bad[:40]:
        print(f"  {s:8s} {p}")
    raw = ROOT / "data" / "raw" / "TransportationNetworks"
    if raw.exists():
        rs = Counter()
        for r in csv.DictReader(open(ROOT / "data" / "tntp_files.sha256.csv", encoding="utf-8")):
            p = raw / r["path"]
            if p.exists():
                rs["verified" if sha256(p) == r["sha256"] else "DIFFERS"] += 1
            else:
                rs["not downloaded"] += 1
        print(f"raw TNTP files: {dict(rs)}")
        if rs["DIFFERS"]:
            bad.append(("DIFFERS", "data/raw"))
    else:
        print("raw TNTP files: not downloaded yet (python scripts/download_data.py)")
    note = ROOT / "hpc_results" / "SANITIZATION.csv"
    if note.exists():
        n = sum(1 for _ in csv.DictReader(open(note, encoding="utf-8")))
        print(f"archived files changed for privacy (listed with their original SHA-256): {n} "
              "(hpc_results/SANITIZATION.csv)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
