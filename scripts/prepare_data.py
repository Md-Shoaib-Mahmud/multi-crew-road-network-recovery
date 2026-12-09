"""Data preparation: raw-file manifest, processed network tables, solver validation, scenario sets and the
exact-equilibrium surrogate datasets.

    python scripts/prepare_data.py --steps manifest tables validate scenarios surrogate_data --networks SiouxFalls

Raw files under data/raw are never modified. Steps that produce large files skip existing outputs unless --force.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ue_recovery import tntp  # noqa: E402
from ue_recovery.config import NETWORKS, PROCESSED_DIR, RAW_DIR, TNTP_COMMIT, TNTP_REPO  # noqa: E402
from ue_recovery.datagen import (build_dataset, load_scenarios, save_dataset, save_scenarios,  # noqa: E402
                                 test_scenarios, train_scenarios)
from ue_recovery.network import load_network, network_to_frames  # noqa: E402
from ue_recovery.ue import _beckmann, solve_ue  # noqa: E402
from ue_recovery.ue_gp import solve_ue_gp  # noqa: E402


def step_manifest(args):
    rows = []
    for p in sorted(RAW_DIR.rglob("*")):
        if p.is_file():
            rows.append(dict(path=str(p.relative_to(RAW_DIR)).replace("\\", "/"), bytes=p.stat().st_size,
                             sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    df = pd.DataFrame(rows)
    out = PROCESSED_DIR / "raw_manifest.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    (PROCESSED_DIR / "raw_source.json").write_text(json.dumps(dict(
        repository=f"https://github.com/{TNTP_REPO}", commit=TNTP_COMMIT,
        license="Academic research purposes only; cite the repository (repository README, section License)",
        citation="Transportation Networks for Research Core Team. Transportation Networks for Research. "
                 "https://github.com/bstabler/TransportationNetworks"), indent=2))
    print(f"manifest: {len(df)} raw files -> {out}")


def step_tables(args):
    rows = []
    for name in ["SiouxFalls", "Anaheim", "ChicagoSketch", "EasternMassachusetts", "Braess"]:
        dm = NETWORKS[name].demand_multiplier if name in NETWORKS else 1.0
        net = load_network(RAW_DIR, name, demand_multiplier=1.0)
        fr = network_to_frames(net)
        d = PROCESSED_DIR / "networks" / name
        d.mkdir(parents=True, exist_ok=True)
        for k, df in fr.items():
            df.to_csv(d / f"{k}.csv", index=False)
        s = net.summary()
        s.update(used_in_experiments=name in NETWORKS, experiment_demand_multiplier=dm,
                 time_unit=net.spec.time_unit, toll_factor=net.spec.toll_factor,
                 distance_factor=net.spec.distance_factor, notes=net.spec.notes)
        (d / "summary.json").write_text(json.dumps(s, indent=2))
        rows.append(s)
    pd.DataFrame(rows).to_csv(PROCESSED_DIR / "network_catalog.csv", index=False)
    print(pd.DataFrame(rows)[["network", "nodes", "links", "zones", "segments", "damage_eligible_segments",
                              "od_pairs_positive", "total_demand"]].to_string(index=False))


def step_validate(args):
    """Both UE solvers vs the best-known flow files of the repository (and the Braess analytic solution)."""
    rows = []
    net = load_network(RAW_DIR, "Braess")
    for solver in ["gp", "bfw"]:
        r = solve_ue_gp(net, tol=1e-12) if solver == "gp" else solve_ue(net, tol=1e-12, method="bfw")
        rows.append(dict(network="Braess", solver=solver, tol=1e-12, gap=r.gap, iterations=r.iterations,
                         seconds=r.seconds, reference="analytic UE: path flows 2/2/2, cost 92",
                         max_abs_flow_err=float(np.abs(r.flow - np.array([4, 2, 2, 2, 4])).max()),
                         od_cost=r.sptt / 6.0))
    for name in ["SiouxFalls", "Anaheim", "ChicagoSketch"]:
        net = load_network(RAW_DIR, name, demand_multiplier=1.0)
        fl = tntp.read_flow(RAW_DIR / net.spec.folder / net.spec.flow_file)
        key = {(a, b): k for k, (a, b) in enumerate(zip(net.init + 1, net.term + 1))}
        xbk = np.zeros(net.n_links)
        for a, b, v, c in fl.itertuples(index=False):
            xbk[key[(a, b)]] = v
        act = np.ones(net.n_links, bool)
        bk_ref = float(_beckmann(xbk, net.fft, net.b, net.power, net.capacity, net.gc_const, act))
        tt = net.fft * (1 + net.b * (xbk / net.capacity) ** net.power)
        tstt_ref = float(xbk @ tt)
        for solver, tol in [("gp", 1e-6), ("gp", 1e-8), ("gp", 1e-10), ("bfw", 1e-5)]:
            if name == "ChicagoSketch" and tol == 1e-10:
                continue
            r = solve_ue_gp(net, tol=tol) if solver == "gp" else solve_ue(net, tol=tol, max_iter=20000, method="bfw")
            rows.append(dict(network=name, solver=solver, tol=tol, gap=r.gap, iterations=r.iterations,
                             seconds=r.seconds, reference="repository best-known flow file",
                             rel_tstt_err=(r.tstt - tstt_ref) / tstt_ref,
                             rel_beckmann_err=(r.beckmann - bk_ref) / bk_ref,
                             l1_flow_err=float(np.abs(r.flow - xbk).sum() / xbk.sum()),
                             beckmann_ref=bk_ref, readme_objective=net.spec.readme_objective))
            print({k: rows[-1][k] for k in ("network", "solver", "tol", "gap", "seconds", "rel_tstt_err")})
    df = pd.DataFrame(rows)
    df.to_csv(PROCESSED_DIR / "solver_validation.csv", index=False)
    print(df.to_string())


def step_scenarios(args):
    for name in args.networks:
        tr = train_scenarios(name)
        te = test_scenarios(name)
        d = PROCESSED_DIR / "scenarios"
        save_scenarios(d / f"{name}_train.json", tr)
        save_scenarios(d / f"{name}_test.json", te)
        rows = []
        for sc in tr + te:
            part = sc.residual[sc.residual > 0]
            rows.append(dict(scenario_id=sc.scenario_id, network=name, split=sc.split, seed=sc.seed,
                             damage_type=sc.config.damage_type, n_jobs=sc.n, n_closed=int((sc.residual == 0).sum()),
                             mean_residual_partial=float(part.mean()) if len(part) else np.nan,
                             total_duration=int(sc.duration.sum()), max_duration=int(sc.duration.max()),
                             segments=";".join(map(str, sc.segments.tolist()))))
        pd.DataFrame(rows).to_csv(d / f"{name}_scenarios.csv", index=False)
        print(f"{name}: {len(tr)} training/validation scenarios, {len(te)} test scenarios")


def step_surrogate_data(args):
    for name in args.networks:
        st = NETWORKS[name]
        d = PROCESSED_DIR / "surrogate_data"
        for split, k_states, seed in [("train", st.states_per_train_scenario, 11),
                                      ("test", st.states_per_test_scenario, 22)]:
            out = d / f"{name}_{split}"
            if out.with_suffix(".npz").exists() and not args.force:
                print(f"{out}.npz exists; skip")
                continue
            scs = load_scenarios(PROCESSED_DIR / "scenarios" / f"{name}_{split}.json")
            data, meta = build_dataset(name, scs, k_states, seed=seed, n_jobs=args.jobs)
            save_dataset(out, data, meta)
            print(meta.groupby("split")[["y", "solve_seconds", "iterations", "gap"]].describe().T.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", default=["manifest", "tables", "validate", "scenarios", "surrogate_data"])
    ap.add_argument("--networks", nargs="+", default=list(NETWORKS))
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for s in args.steps:
        t0 = time.time()
        globals()[f"step_{s}"](args)
        print(f"[{s}] done in {time.time() - t0:.1f}s")
