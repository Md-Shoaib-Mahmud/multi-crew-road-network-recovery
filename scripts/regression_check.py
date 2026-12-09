"""Regression check (R0): do the v2 code and environment reproduce the v1 runs?

    python scripts/regression_check.py [--v1-runs <v1 results>/runs] [--v2-runs <results>/runs]

Every R0 anchor is a v1 E1 configuration re-run with the v2 code. A run passes if it reproduces, exactly, the v1
schedule, number of exact states and number of generations, and the v1 loss to config.CERT_RTOL (relative). On the
same cluster with the consolidated v1 cache the loss is expected to be identical to the last bit; on another machine
the intact-network baseline TSTT_0 is re-solved and differs in the last digits (about 1e-10 to 1e-9 relative), which
changes no decision. This is the evidence that merging the v1 runs into the v2 analysis is valid: the methods the
revision does not change still compute exactly what they computed in v1.
Output: <results>/regression/regression_check.csv; exit code 4 if an anchor fails (the analysis continues, but the
merge is then flagged in the comparison report).
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ue_recovery.analysis import load_runs  # noqa: E402
from ue_recovery.config import CERT_RTOL, PREVIOUS_RESULTS, RESULTS_DIR  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1-runs", default=str(PREVIOUS_RESULTS / "runs"))
    ap.add_argument("--v2-runs", default=str(RESULTS_DIR / "runs"))
    args = ap.parse_args()
    out = RESULTS_DIR / "regression"
    out.mkdir(parents=True, exist_ok=True)
    r2, *_ = load_runs(Path(args.v2_runs), source="v2", experiments={"R0_regression"})
    if r2.empty:
        print("no R0 runs found")
        return
    r1, *_ = load_runs(Path(args.v1_runs), source="v1", experiments={"E1_main"})
    key = ["network", "scenario_id", "K", "method", "seed", "budget"]
    for d in (r1, r2):
        d["budget"] = pd.to_numeric(d["budget"], errors="coerce")
    m = r2.merge(r1, on=key, how="left", suffixes=("_v2", "_v1"))
    rows = []
    for r in m.itertuples():
        found = pd.notna(r.best_loss_v1)
        rel = abs(r.best_loss_v2 - r.best_loss_v1) / abs(r.best_loss_v1) if found else float("nan")
        same_sched = found and json.loads(r.best_crews_v2) == json.loads(r.best_crews_v1)
        ok = bool(found and same_sched and r.n_exact_v2 == r.n_exact_v1 and r.generations_v2 == r.generations_v1
                  and rel <= CERT_RTOL)
        rows.append(dict(network=r.network, scenario_id=r.scenario_id, K=r.K, method=r.method, seed=r.seed,
                         found_in_v1=found, identical_schedule=same_sched, identical_n_exact=r.n_exact_v2 == r.n_exact_v1,
                         identical_generations=r.generations_v2 == r.generations_v1,
                         identical_loss=bool(found and r.best_loss_v2 == r.best_loss_v1), loss_rel_diff=rel,
                         loss_v1=r.best_loss_v1, loss_v2=r.best_loss_v2, passed=ok))
    res = pd.DataFrame(rows)
    res.to_csv(out / "regression_check.csv", index=False)
    print(res.to_string(index=False))
    print(f"{int(res['passed'].sum())} of {len(res)} anchors reproduce v1 "
          f"({int(res['identical_loss'].sum())} with a bit-identical loss)")
    if not res["passed"].all():
        sys.exit(4)


if __name__ == "__main__":
    main()
