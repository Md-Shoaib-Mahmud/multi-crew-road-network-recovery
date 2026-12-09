"""Schedule-level ranking quality of the pre-trained surrogates (no online fine-tuning) on the instances whose full
state table is known exactly (Sioux Falls test scenarios, results/reference/<scenario>_table.npz).

For every scenario and crew count, `--n-schedules` random schedules (uniform random permutation and crew assignment)
are scored by the exact resilience loss (from the table) and by the surrogate ensembles (mean mu, spread sigma).
Metrics: Kendall tau-b and Spearman rho between mu and the exact loss, precision of the predicted top decile,
coverage of mu +/- 2 sigma, median relative error. Output: results/surrogate/schedule_ranking.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ue_recovery.config import PROCESSED_DIR, RESULTS_DIR  # noqa: E402
from ue_recovery.datagen import load_scenarios  # noqa: E402
from ue_recovery.experiments import WorkerContext  # noqa: E402
from ue_recovery.objective import crews_from_encoding, events_of  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", default="SiouxFalls")
    ap.add_argument("--n-schedules", type=int, default=500)
    ap.add_argument("--crews", nargs="+", type=int, default=[1, 2, 4])
    args = ap.parse_args()
    rows = []
    for sc in load_scenarios(PROCESSED_DIR / "scenarios" / f"{args.network}_test.json"):
        tp = RESULTS_DIR / "reference" / f"{sc.scenario_id}_table.npz"
        if not tp.exists():
            continue
        ctx = WorkerContext(args.network, sc)
        d = np.load(tp)
        tab = ctx.oracle.delta_from(d["tstt"], d["unmet"])
        tab[-1] = 0.0
        for K in args.crews:
            rng = np.random.default_rng(7 + K)
            scheds = [crews_from_encoding(rng.permutation(sc.n), rng.integers(0, K, sc.n), K)
                      for _ in range(args.n_schedules)]
            exact = []
            for c in scheds:
                m, dt = events_of(c, sc.duration)
                exact.append(float(np.dot(dt, tab[m])))
            exact = np.array(exact)
            top = exact <= np.quantile(exact, 0.1)
            for kind in ("gnn", "tree"):
                sur = ctx.surrogate(kind, seed=0)
                mu, sd, _ = sur.schedule_predictions(scheds, {ctx.oracle.full_mask: 0.0})
                ptop = mu <= np.quantile(mu, 0.1)
                rows.append(dict(network=args.network, scenario_id=sc.scenario_id, n=sc.n, K=K, model=kind,
                                 n_schedules=len(scheds), kendall_tau=float(kendalltau(mu, exact).statistic),
                                 spearman=float(spearmanr(mu, exact).statistic),
                                 top_decile_precision=float((top & ptop).sum() / max(ptop.sum(), 1)),
                                 coverage_2sd=float(np.mean(np.abs(mu - exact) <= 2 * sd)),
                                 median_rel_err=float(np.median(np.abs(mu - exact) / exact)),
                                 sd_rel_median=float(np.median(sd / exact))))
                print(rows[-1], flush=True)
    out = RESULTS_DIR / "surrogate" / "schedule_ranking.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).groupby(["n", "K", "model"])[["kendall_tau", "spearman", "top_decile_precision",
                                                          "coverage_2sd", "median_rel_err"]].mean().round(3))


if __name__ == "__main__":
    main()
