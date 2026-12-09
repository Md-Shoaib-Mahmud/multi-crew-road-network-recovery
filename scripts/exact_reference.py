"""Certified optima: all 2^n repair states solved exactly (v1: Sioux Falls n <= 14; v2: also Anaheim n = 20).

    python scripts/exact_reference.py --network SiouxFalls --max-n 14 --jobs 28              # v1 tables (shipped)
    python scripts/exact_reference.py --network Anaheim --max-n 20 --crews 1 --jobs 28       # v2 extension (R4)

For every test scenario with n <= max-n:
  * the full table of all 2^n states. v2: states already solved in the v1 study (consolidated cache
    <results>/oracle_cache_v1) are reused; the others are solved in chunks of --chunk states, each chunk written to
    <out>/_chunks/<scenario>/ as soon as it is done, so an interrupted job resumes where it stopped (2^20 states of
    Anaheim take about 5 core-hours per scenario on the cluster);
  * the regularity check (does every repair reduce the extra travel time?);
  * one crew: the optimum over all repair sequences by dynamic programming over subsets (exact for any objective);
  * n <= 10 and K >= 2: the exact K-crew optimum over the whole no-idle solution space (full enumeration);
  * n > 10 and K >= 2: no certified value (stated, not approximated).
The certified table <out>/certified_optima.csv starts from the shipped v1 table (data/reference) and gets one row per
new (scenario, K), with the penalty factor and penalty per trip it was computed with (v2 references are matched by
penalty). Delta is recomputed from the stored TSTT and unmet demand with the current penalty.
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ue_recovery.config import PROCESSED_DIR, REFERENCE_DATA_DIR, RESULTS_DIR, NETWORKS  # noqa: E402
from ue_recovery.datagen import load_scenarios, make_oracle  # noqa: E402
from ue_recovery.exact import (full_encoding_optimum, is_regular, multi_crew_list_optimum,  # noqa: E402
                               single_crew_optimum)
from ue_recovery.scenarios import DamageScenario  # noqa: E402

from reference_export import task_path, primary_path, atomic_rows, SCHEMA

FIELDS = ("mask", "tstt", "unmet", "seconds", "gap", "iterations")


def _solve_chunk(network, sc_dict, masks, path):
    """Solve one chunk of states and write it atomically (skipped if the file exists)."""
    path = Path(path)
    if path.exists():
        return str(path)
    sc = DamageScenario.from_dict(sc_dict)
    orc = make_oracle(network, sc)
    out = {k: [] for k in FIELDS}
    for m in masks:
        r = orc.state(int(m))
        for k, v in zip(FIELDS, (int(m), r.tstt, r.unmet, r.seconds, r.gap, r.iterations)):
            out[k].append(v)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez(tmp, **{k: np.asarray(v) for k, v in out.items()})
    os.replace(tmp, path)
    return str(path)


def build_table(network, sc, out_dir: Path, jobs: int, chunk: int, v1_cache: Path | None) -> Path:
    from joblib import Parallel, delayed
    tab_path = out_dir / f"{sc.scenario_id}_table.npz"
    if tab_path.exists():
        return tab_path
    n = sc.n
    N = 1 << n
    t0 = time.time()
    tstt = np.full(N, np.nan)
    unmet = np.full(N, np.nan)
    secs = np.zeros(N)
    gap = np.zeros(N)
    iters = np.zeros(N, dtype=np.int64)
    known = 0
    if v1_cache is not None and (v1_cache / f"{sc.scenario_id}.npz").exists():
        z = np.load(v1_cache / f"{sc.scenario_id}.npz")
        m = z["mask"].astype(np.int64)
        tstt[m], unmet[m], secs[m], gap[m], iters[m] = z["tstt"], z["unmet"], z["seconds"], z["gap"], z["iterations"]
        known = int(np.isfinite(tstt).sum())
    todo = np.flatnonzero(~np.isfinite(tstt))
    ch_dir = out_dir / "_chunks" / sc.scenario_id
    ch_dir.mkdir(parents=True, exist_ok=True)
    parts = [todo[i:i + chunk] for i in range(0, len(todo), chunk)]
    files = [ch_dir / f"chunk_{i:06d}.npz" for i in range(len(parts))]
    pending = [(p, f) for p, f in zip(parts, files) if not f.exists()]
    print(f"{sc.scenario_id}: {N} states, {known} reused from the v1 cache, {len(todo)} to solve in {len(parts)} "
          f"chunks ({len(parts) - len(pending)} already done)", flush=True)
    if pending:
        Parallel(n_jobs=jobs, verbose=5)(delayed(_solve_chunk)(network, sc.to_dict(), p, str(f)) for p, f in pending)
    for f in files:
        z = np.load(f)
        m = z["mask"].astype(np.int64)
        tstt[m], unmet[m], secs[m], gap[m], iters[m] = z["tstt"], z["unmet"], z["seconds"], z["gap"], z["iterations"]
    if not np.isfinite(tstt).all():
        raise RuntimeError(f"{sc.scenario_id}: {int((~np.isfinite(tstt)).sum())} states missing after solving")
    orc = make_oracle(network, sc)
    delta = orc.delta_from(tstt, unmet)
    delta[-1] = 0.0
    np.savez_compressed(tab_path, mask=np.arange(N, dtype=np.int64), delta=delta, tstt=tstt, unmet=unmet,
                        seconds=secs, gap=gap, iterations=iters, reused_from_v1=known)
    shutil.rmtree(ch_dir, ignore_errors=True)
    print(f"{sc.scenario_id}: table written in {time.time() - t0:.0f} s (recorded solve time {secs.sum():.0f} s)",
          flush=True)
    return tab_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", default="SiouxFalls")
    ap.add_argument("--max-n", type=int, default=14)
    ap.add_argument("--crews", nargs="+", type=int, default=[1, 2, 3, 4])
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=512, help="states per chunk file (resumable unit)")
    ap.add_argument("--scenarios", nargs="*", default=None, help="restrict to these scenario ids")
    ap.add_argument("--v1-cache", default=str(RESULTS_DIR / "oracle_cache_v1"))
    args = ap.parse_args()
    out_dir = RESULTS_DIR / "reference"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv = task_path()
    if not csv.exists() and csv != primary_path() and primary_path().exists():
        from reference_export import read_rows
        fields, seed = read_rows(primary_path())
        atomic_rows(csv, fields, seed)
    if not csv.exists() and (REFERENCE_DATA_DIR / "certified_optima.csv").exists():
        v1 = pd.read_csv(REFERENCE_DATA_DIR / "certified_optima.csv")
        v1["penalty_factor"] = 50.0                     # the v1 tables were computed with the v1 default factor
        v1["source"] = "v1 (shipped)"
        atomic_rows(csv, list(v1.columns), v1.fillna("").to_dict("records"))
    rows = pd.read_csv(csv, float_precision="round_trip").to_dict("records") if csv.exists() else []
    factor = NETWORKS[args.network].penalty_factor
    done = {(r["network"], r["scenario_id"], int(r["K"]), float(r["penalty_factor"])) for r in rows}
    if not csv.exists():
        atomic_rows(csv, SCHEMA, [])
    v1_cache = Path(args.v1_cache) if args.v1_cache and Path(args.v1_cache).exists() else None
    for sc in load_scenarios(PROCESSED_DIR / "scenarios" / f"{args.network}_test.json"):
        if sc.n > args.max_n or (args.scenarios and sc.scenario_id not in args.scenarios):
            continue
        if all((args.network, sc.scenario_id, K, factor) in done for K in args.crews if K == 1 or sc.n <= 10):
            continue
        shipped = REFERENCE_DATA_DIR / f"{sc.scenario_id}_table.npz"
        tab_path = shipped if shipped.exists() else build_table(args.network, sc, out_dir, args.jobs, args.chunk,
                                                                 v1_cache)
        orc = make_oracle(args.network, sc)
        d = np.load(tab_path)
        tab = orc.delta_from(d["tstt"], d["unmet"])
        tab[-1] = 0.0
        solve_s = float(d["seconds"].sum())
        regular, worst = is_regular(tab, sc.n, tol=0.0)
        orc.import_cache(dict(mask=d["mask"], delta=tab, tstt=d["tstt"], unmet=d["unmet"], seconds=d["seconds"],
                              gap=d["gap"], iterations=d["iterations"].astype(int)))
        for K in args.crews:
            if (args.network, sc.scenario_id, K, factor) in done:
                continue
            t0 = time.time()
            v_list = np.nan
            if K == 1:
                v, order = single_crew_optimum(tab, sc.duration)
                sol = [order]
                method, exact = "DP over subsets", True
            elif sc.n <= 10:
                v, sol = full_encoding_optimum(tab, sc.duration, K)
                v_list, _ = multi_crew_list_optimum(tab, sc.duration, K)
                if v > v_list * (1 + 1e-12):
                    raise AssertionError("full enumeration worse than list enumeration")
                method, exact = "full enumeration of K-crew schedules", True
            else:
                continue
            check = orc.evaluate(sol)  # re-evaluate the optimal schedule through the oracle
            assert abs(check - v) <= 1e-9 * abs(v), (check, v)
            rows.append(dict(network=args.network, scenario_id=sc.scenario_id, n=sc.n, K=K, optimum=check,
                             list_schedule_optimum=v_list, method=method, certified_optimal=exact,
                             regular=bool(regular), max_regularity_violation=worst, solution=json.dumps(sol),
                             penalty_per_trip=orc.penalty_per_trip, penalty_factor=orc.cfg.penalty_factor,
                             tstt0=orc.tstt0, table_solver_seconds=solve_s, seconds=time.time() - t0,
                             max_gap=float(d["gap"].max()), source="v2 exact_reference.py"))
            print({k: rows[-1][k] for k in ("scenario_id", "K", "optimum", "method", "regular")}, flush=True)
            frame = pd.DataFrame(rows)
            atomic_rows(csv, list(frame.columns), frame.fillna("").to_dict("records"))
            done.add((args.network, sc.scenario_id, K, factor))


if __name__ == "__main__":
    main()
