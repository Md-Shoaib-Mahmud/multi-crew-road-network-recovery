"""Progress of the experiment runs (safe to call while jobs are running; reads only small progress logs).

    python scripts/progress.py --profile revision
    python scripts/progress.py --profile revision --errors      # also show the first line of every run error
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ue_recovery.config import RESULTS_DIR  # noqa: E402
from ue_recovery.hpc import progress_snapshot  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="revision")
    ap.add_argument("--errors", action="store_true")
    a = ap.parse_args()
    runs = RESULTS_DIR / "runs"
    plan = runs / f"plan_{a.profile}.csv"
    snap = progress_snapshot(runs, plan if plan.exists() else None)
    pd.set_option("display.width", 160)
    print(snap.to_string(index=False) if len(snap) else "no runs logged yet")
    if len(snap) and snap["planned"].notna().any():
        tot, done = int(snap["planned"].sum()), int(snap["done"].sum())
        print(f"\nTOTAL: {done:,} of {tot:,} planned runs finished ({100 * done / max(tot, 1):.1f} %); "
              f"{int(snap['error_lines'].sum())} error record(s)")
    if a.errors:
        for p in sorted(runs.rglob("*.errors.jsonl")):
            if any(part.startswith("_") for part in p.relative_to(runs).parts):
                continue
            for line in p.read_text(encoding="utf-8").splitlines()[:3]:
                e = json.loads(line)
                print(f"{p.relative_to(runs)}: {e['job'].get('method')} K{e['job'].get('K')} "
                      f"s{e['job'].get('seed')}: {e['error'][:160]}")


if __name__ == "__main__":
    main()
