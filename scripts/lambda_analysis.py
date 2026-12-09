"""Justification and sensitivity of the unserved-demand penalty lambda = kappa x T_max (professor's feedback: "The lambda
penalty choice is noted as sensitive but not justified further"). No equilibrium is solved: the stored TSTT of the
served demand and the unmet demand of every exactly solved state are re-weighted.

    python scripts/lambda_analysis.py --part states     # (a) thresholds, (b) exact decision sensitivity
    python scripts/lambda_analysis.py --part runs       # (c) re-scoring of the runs' schedules, (d) interpretation
                                                        #     (needs <results>/analysis/runs_all.csv)

(a) Reconnection threshold. Disconnected trips leave the equilibrium, so reconnecting an OD pair can *raise* the
    served TSTT. With Phi_k(S) = TSTT(S) + k * T_max * unmet(S), a repair j that reconnects demand never increases the
    state cost iff  k >= (TSTT(S+j) - TSTT(S)) / (T_max * (unmet(S) - unmet(S+j))).  kappa*(scenario) is the largest
    right-hand side over all pairs (S, S+j) with both states solved: the smallest penalty factor for which no
    observed reconnection is penalised. Repairs that raise TSTT without changing unmet demand (Braess-type) are
    counted separately: no penalty can remove them (they are a property of user equilibrium, assumption iv of the
    formulation), and they are reported above the solver precision.
(b) Exact decision sensitivity (single crew, all 2^n states solved: Sioux Falls n <= 14 and Anaheim n = 20 tables):
    the optimal repair order for every kappa in config.LAMBDA_GRID by dynamic programming, its loss, the regret of the
    kappa = 50 optimal order under every other kappa, and the distance between optimal orders (Kendall tau distance).
    Only scenarios with disconnected demand are affected; all others have identical objectives for every kappa.
(c) Re-scoring: every equal-budget run's best schedule (found under kappa = 50) is re-evaluated under every kappa of the
    grid, on the scenarios with disconnected demand -> are the method rankings of the stored results stable?
(d) Interpretation: T_max and the penalty per unserved trip in hours for every network; share of the resilience loss
    that comes from the penalty.
Outputs: <results>/lambda/*.csv (+ certified_optima_lambda.csv: exact single-crew optima under the other factors).
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ue_recovery.config import (LAMBDA_GRID, PENALTY_FACTOR, PROCESSED_DIR, REFERENCE_DATA_DIR,  # noqa: E402
                                RESULTS_DIR)
from ue_recovery.datagen import load_scenarios  # noqa: E402
from ue_recovery.exact import single_crew_optimum  # noqa: E402
from ue_recovery.objective import TIME_UNIT_HOURS, events_of  # noqa: E402

OUT = RESULTS_DIR / "lambda"
BRAESS_THR = (1e-6, 1e-5, 1e-4, 1e-3)


def _net_of(sid: str) -> str:
    return sid.split("_")[1]


def load_state_sources():
    """{scenario: dict(mask, tstt, unmet, tstt0, penalty_per_trip(kappa=cache factor), source, full_table)}"""
    out = {}
    ref_dirs = [RESULTS_DIR / "reference", REFERENCE_DATA_DIR]
    seen_tables = set()
    for d in ref_dirs:
        for f in sorted(Path(d).glob("*_table.npz")) if Path(d).exists() else []:
            sid = f.name[: -len("_table.npz")]
            if sid in seen_tables:
                continue
            seen_tables.add(sid)
            z = np.load(f)
            full = int(z["mask"].max())
            out[sid] = dict(mask=z["mask"].astype(np.int64), tstt=z["tstt"].astype(float), unmet=z["unmet"].astype(float),
                            tstt0=float(z["tstt"][np.argmax(z["mask"])]), full_mask=full, source=f"table {f.parent.name}",
                            full_table=True)
    caches = defaultdict(list)
    for d in (RESULTS_DIR / "oracle_cache_v1", RESULTS_DIR / "oracle_cache"):
        if d.exists():
            for f in d.glob("*.npz"):
                if not f.name.endswith(".tmp.npz"):
                    caches[f.stem.split("__")[0]].append(f)
    for sid, files in caches.items():
        parts = []
        meta = None
        for f in files:
            z = np.load(f)
            if meta is None:
                meta = dict(tstt0=float(z["tstt0"]), pen=float(z["penalty"]))
            parts.append((z["mask"].astype(np.int64), z["tstt"].astype(float), z["unmet"].astype(float)))
        m = np.concatenate([p[0] for p in parts])
        t = np.concatenate([p[1] for p in parts])
        u = np.concatenate([p[2] for p in parts])
        m, idx = np.unique(m, return_index=True)
        rec = dict(mask=m, tstt=t[idx], unmet=u[idx], tstt0=meta["tstt0"], cache_penalty_per_trip=meta["pen"],
                   source="oracle caches", full_table=False)
        if sid in out:
            # a full table exists: keep its states, but use the oracle's baseline TSTT_0 (the value the runs and the
            # certified optima use) instead of the table's re-solved intact state (they differ by about 1e-9)
            out[sid]["cache_penalty_per_trip"] = meta["pen"]
            out[sid]["tstt0"] = meta["tstt0"]
        else:
            out[sid] = rec
    return out


def tmax_by_scenario(sources: dict) -> dict:
    """T_max (max intact free-flow OD time) per scenario, from the oracle (cheap: one shortest-path tree per zone)."""
    from ue_recovery.datagen import make_oracle
    res = {}
    for net in sorted({_net_of(s) for s in sources}):
        scs = {s.scenario_id: s for s in load_scenarios(PROCESSED_DIR / "scenarios" / f"{net}_test.json")}
        for sid in [s for s in sources if _net_of(s) == net and s in scs]:
            res[sid] = make_oracle(net, scs[sid]).max_ff_od_time
    return res


def pairs(mask, tstt, unmet, n):
    """All (S, S + j) pairs with both states known: arrays (i, k, j)."""
    order = np.argsort(mask)
    ms, T, U = mask[order], tstt[order], unmet[order]
    I, Kk = [], []
    for j in range(n):
        bit = np.int64(1) << np.int64(j)
        base = np.flatnonzero((ms & bit) == 0)
        target = ms[base] | bit
        pos = np.searchsorted(ms, target)
        ok = pos < len(ms)
        ok[ok] = ms[pos[ok]] == target[ok]
        I.append(base[ok])
        Kk.append(pos[ok])
    I = np.concatenate(I) if I else np.array([], int)
    Kk = np.concatenate(Kk) if Kk else np.array([], int)
    return T, U, I, Kk


def part_states():
    OUT.mkdir(parents=True, exist_ok=True)
    src = load_state_sources()
    tmax = tmax_by_scenario(src)
    scen = {}
    for net in sorted({_net_of(s) for s in src}):
        for s in load_scenarios(PROCESSED_DIR / "scenarios" / f"{net}_test.json"):
            scen[s.scenario_id] = s
    thr_rows, dec_rows, cert_rows = [], [], []
    for sid, d in sorted(src.items()):
        if sid not in scen or sid not in tmax:
            continue
        sc = scen[sid]
        n = sc.n
        T, U, I, Kk = pairs(d["mask"], d["tstt"], d["unmet"], n)
        tm = tmax[sid]
        dU = U[I] - U[Kk]
        dT = T[Kk] - T[I]
        rec = dU > 1e-9 * np.maximum(1.0, U[I])
        same = np.abs(dU) <= 1e-9 * np.maximum(1.0, U[I])
        ratio = dT[rec] / (tm * dU[rec]) if rec.any() else np.array([])
        braess = dT[same] / d["tstt0"]
        ms_sorted = np.sort(d["mask"])
        unmet_empty = float(U[0]) if len(ms_sorted) and ms_sorted[0] == 0 else np.nan   # U is sorted by mask
        thr_rows.append(dict(
            scenario_id=sid, network=_net_of(sid), n=n, damage_type=sc.config.damage_type, source=d["source"],
            states=int(len(d["mask"])), states_full=int(1 << n), pairs=int(len(I)),
            states_with_unmet_share=float(np.mean(d["unmet"] > 0)), unmet_trips_fully_damaged=unmet_empty,
            reconnecting_pairs=int(rec.sum()), kappa_star=float(ratio.max()) if len(ratio) else 0.0,
            kappa_star_p99=float(np.quantile(ratio, 0.99)) if len(ratio) else 0.0,
            kappa_star_median=float(np.median(ratio)) if len(ratio) else 0.0,
            default_kappa=PENALTY_FACTOR, default_satisfies=bool((ratio.max() if len(ratio) else 0) <= PENALTY_FACTOR),
            margin_default_over_kappa_star=float(PENALTY_FACTOR / ratio.max()) if len(ratio) and ratio.max() > 0
            else np.inf,
            braess_pairs_same_unmet=int(same.sum()), braess_max_rel_increase=float(braess.max()) if len(braess) else 0.0,
            **{f"braess_pairs_gt_{t:g}": int((braess > t).sum()) for t in BRAESS_THR},
            T_max=tm, T_max_hours=tm * TIME_UNIT_HOURS.get(_net_of(sid), 1.0)))
        # (b) exact decision sensitivity, single crew, full tables of scenarios with unmet demand
        if not d["full_table"] or not (d["unmet"] > 0).any():
            continue
        order_all = np.argsort(d["mask"])
        tstt_t, unmet_t = d["tstt"][order_all], d["unmet"][order_all]
        assert len(tstt_t) == (1 << n)
        res = {}
        for kap in LAMBDA_GRID:
            tab = tstt_t + kap * tm * unmet_t - d["tstt0"]
            tab[-1] = 0.0
            v, order = single_crew_optimum(tab, sc.duration)
            res[kap] = (v, order, tab)
            cert_rows.append(dict(network=_net_of(sid), scenario_id=sid, n=n, K=1, penalty_factor=kap,
                                  optimum=v, method="DP over subsets (re-weighted table)", certified_optimal=True,
                                  penalty_per_trip=kap * tm, tstt0=d["tstt0"], solution=json.dumps([order])))
        o50 = res[PENALTY_FACTOR][1] if PENALTY_FACTOR in res else None
        for kap, (v, order, tab) in res.items():
            row = dict(scenario_id=sid, network=_net_of(sid), n=n, K=1, penalty_factor=kap, optimum=v,
                       optimal_order=json.dumps(order))
            # penalty share of the optimal loss
            from ue_recovery.objective import completion_times, schedule_events
            C = completion_times([order], sc.duration)
            masks, dts, _ = schedule_events(C)
            dts = np.asarray(dts)
            pen = float(dts @ (kap * tm * unmet_t[masks]))
            row["penalty_share_of_optimum"] = pen / v if v else np.nan
            if o50 is not None:
                C5 = completion_times([o50], sc.duration)
                m5, dt5, _ = schedule_events(C5)
                v50 = float(np.asarray(dt5) @ tab[m5])
                row["loss_of_kappa50_order"] = v50
                row["regret_of_kappa50_order_pct"] = 100 * (v50 - v) / v if v else np.nan
                row["kendall_distance_to_kappa50_order"] = _kendall_distance(order, o50)
                row["same_order_as_kappa50"] = bool(list(order) == list(o50))
            dec_rows.append(row)
    thr = pd.DataFrame(thr_rows)
    thr.to_csv(OUT / "reconnection_thresholds.csv", index=False)
    pd.DataFrame(dec_rows).to_csv(OUT / "exact_decision_sensitivity.csv", index=False)
    cert = pd.DataFrame(cert_rows)
    if len(cert):
        cert[cert["penalty_factor"] != PENALTY_FACTOR].to_csv(OUT / "certified_optima_lambda.csv", index=False)
    if len(thr):
        net = thr.groupby("network").agg(scenarios=("scenario_id", "size"), kappa_star_max=("kappa_star", "max"),
                                         scenarios_with_unmet=("unmet_trips_fully_damaged", lambda x: int((x > 0).sum())),
                                         braess_max_rel_increase=("braess_max_rel_increase", "max"),
                                         T_max_hours=("T_max_hours", "first")).reset_index()
        net["penalty_per_trip_hours_default"] = PENALTY_FACTOR * net["T_max_hours"]
        net.to_csv(OUT / "penalty_by_network.csv", index=False)
        print(thr[["scenario_id", "states", "reconnecting_pairs", "kappa_star", "default_satisfies",
                   "braess_max_rel_increase"]].to_string(index=False))
        print(net.to_string(index=False))


def _kendall_distance(a, b) -> float:
    """Normalised Kendall tau distance between two orders of the same jobs (0 identical, 1 reversed)."""
    pos = {j: i for i, j in enumerate(b)}
    x = [pos[j] for j in a]
    n = len(x)
    if n < 2:
        return 0.0
    disc = sum(1 for i in range(n) for k in range(i + 1, n) if x[i] > x[k])
    return disc / (n * (n - 1) / 2)


def part_runs():
    OUT.mkdir(parents=True, exist_ok=True)
    runs_p = RESULTS_DIR / "analysis" / "runs_all.csv"
    if not runs_p.exists():
        raise SystemExit(f"{runs_p} not found: run scripts/analyze.py first")
    runs = pd.read_csv(runs_p)
    src = load_state_sources()
    tmax = tmax_by_scenario({s: v for s, v in src.items()})
    scen = {}
    for net in runs["network"].unique():
        for s in load_scenarios(PROCESSED_DIR / "scenarios" / f"{net}_test.json"):
            scen[s.scenario_id] = s
    # (d) interpretation of the penalty in the stored results (default factor)
    e = runs[runs["experiment"].isin(["E1_main", "R1_baselines"])]
    share = e.assign(penalty_share=e["loss_unmet_penalty"] / e["best_loss"])
    (share.groupby(["network", "scenario_id"]).agg(runs=("penalty_share", "size"),
                                                   penalty_share_mean=("penalty_share", "mean"),
                                                   penalty_share_max=("penalty_share", "max"))
     .reset_index().to_csv(OUT / "penalty_share_in_results.csv", index=False))
    # (c) re-scoring on the scenarios with unmet demand
    rows = []
    unmet_by = e.groupby("scenario_id")["unmet_trip_days"].max()
    dis = [s for s, v in unmet_by.items() if v > 0]          # scenarios where some schedule has unserved demand
    for sid in dis:
        if sid not in src or sid not in scen:
            continue
        d = src[sid]
        lookup = dict(zip(d["mask"].tolist(), zip(d["tstt"].tolist(), d["unmet"].tolist())))
        tm = tmax[sid]
        sc = scen[sid]
        g = e[e["scenario_id"] == sid]
        for r in g.itertuples():
            crews = json.loads(r.best_crews)
            masks, dts = events_of(crews, sc.duration)
            try:
                tu = np.array([lookup[m] if m != (1 << sc.n) - 1 else (d["tstt0"], 0.0) for m in masks])
            except KeyError:
                continue                       # a state of this schedule is not stored (should not happen)
            dts = np.asarray(dts)
            for kap in LAMBDA_GRID:
                rows.append(dict(network=r.network, scenario_id=sid, K=r.K, method=r.method, seed=r.seed,
                                 penalty_factor=kap, loss=float(dts @ (tu[:, 0] + kap * tm * tu[:, 1] - d["tstt0"]))))
    rs = pd.DataFrame(rows)
    if len(rs):
        rs["best_in_instance"] = rs.groupby(["scenario_id", "K", "penalty_factor"])["loss"].transform("min")
        rs["gap_pct"] = 100 * (rs["loss"] - rs["best_in_instance"]) / rs["best_in_instance"]
        rs.to_csv(OUT / "rescored_runs.csv.gz", index=False)
        from ue_recovery.stats_v2 import kendall_w
        st = []
        for (sid, K), g in rs.groupby(["scenario_id", "K"]):
            mg = g.groupby(["penalty_factor", "method"])["gap_pct"].mean().unstack("method").dropna(axis=1)
            if mg.shape[1] >= 2:
                st.append(dict(scenario_id=sid, K=K, methods=mg.shape[1], kendall_w=kendall_w(
                    mg.rank(axis=1).to_numpy()), best_by_factor=json.dumps({f"{k:g}": v for k, v in
                                                                            mg.idxmin(axis=1).items()})))
        pd.DataFrame(st).to_csv(OUT / "rescored_rank_stability.csv", index=False)
        print(pd.DataFrame(st).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["states", "runs", "all"], default="all")
    args = ap.parse_args()
    if args.part in ("states", "all"):
        part_states()
    if args.part in ("runs", "all"):
        part_runs()


if __name__ == "__main__":
    main()
