"""Download the public TNTP network files used in the study (pinned commit) and verify their SHA-256.

    python scripts/download_data.py                    # the three test networks (Sioux Falls, Anaheim, Chicago-Sketch)
    python scripts/download_data.py --all              # + Eastern-Massachusetts and Braess (solver validation, catalogue)
    python scripts/download_data.py --verify-only      # check the local copies, download nothing

Source: https://github.com/bstabler/TransportationNetworks at commit d1639b4ef218c17928ba573e806ddf8ba5e7ae6d.
The files are written to data/raw/TransportationNetworks/ and are not part of the repository (see data/README.md).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ise571_repro import data_access as D  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--networks", nargs="+", default=D.STUDY_NETWORKS, choices=D.ALL_NETWORKS)
    ap.add_argument("--all", action="store_true", help="all five networks of the study's input manifest")
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()
    nets = D.ALL_NETWORKS if a.all else a.networks
    if a.verify_only:
        rows = D.verify(nets)
        for r in rows:
            print(f"{'ok      ' if r['verified'] else 'MISSING ' if not r['present'] else 'DIFFERS '} {r['file']}")
        sys.exit(0 if all(r["verified"] for r in rows) else 1)
    rows = D.fetch(nets)
    print(f"{len(rows)} files verified against the SHA-256 recorded in the study "
          f"({sum(r['status'] == 'downloaded' for r in rows)} downloaded, "
          f"{sum(r['status'] == 'already present' for r in rows)} already present)")
    print("\nTerms of use (TNTP README, section License):\n  " + D.license_statement())


if __name__ == "__main__":
    main()
