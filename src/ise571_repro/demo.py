"""Demonstration Mode: re-execute a small subset of the study's own runs and compare each with its archived record.

Every run below is a run of the HPC study (same instance, number of crews K, seed and exact-solve budget), executed
with the unchanged research code (ue_recovery.experiments.run_one). The comparison is with that run's archived record
in hpc_results/results/analysis/runs_all.csv.gz:
  * same schedule (crew sequences), same number of exact solves and generations: exact equality;
  * objective value: relative difference at most config.CERT_RTOL (1e-7). The equilibrium is solved to a relative gap
    of 1e-8 (1e-6 on the larger networks), so the same schedule is valued about 1e-9 differently on two machines
    (floating-point summation order); 1e-7 is the study's own tolerance for "the same value".
Running times are machine dependent and are reported, not compared.

Not part of the demonstration: methods that use the XGBoost surrogate (their replay data, data/processed/
surrogate_data, is derived from the TNTP files and is not redistributed; Full Reproduction Mode regenerates it) and
every Chicago-Sketch run (one equilibrium solve takes about 1 s there; a single run takes 0.5-2.7 h).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ue_recovery.config import CERT_RTOL, MODELS_DIR, OUTPUT_DIR, PROCESSED_DIR, RAW_DIR

# (scenario, K, seed, methods): the 13 equal-budget methods that do not need the tree surrogate, on one Sioux Falls
# instance with K = 2 crews and seed 0, plus four of the study's own regression anchors (R0) on other instances.
DEMO_RUNS = [
    ("TE_SiouxFalls_R10_s900000", 2, 0, ["rule_flow_ratio", "greedy_ratio", "rule_wspt_ue", "mip_wct_ue", "sa_exact",
                                         "greedy_ratio_sa", "ga_exact", "ga_exact_p10", "ga_exact_p10_gs",
                                         "ga_gnn_surrogate_only", "ga_gnn_fixed_noft", "ga_gnn_adaptive",
                                         "ga_gnn_adaptive_gs"]),
    ("TE_SiouxFalls_R10_s900000", 3, 5, ["ga_gnn_adaptive"]),
    ("TE_SiouxFalls_R14_s900006", 2, 1, ["ga_gnn_adaptive"]),
    ("TE_Anaheim_C20_s900001", 4, 0, ["greedy_ratio"]),
    ("TE_Anaheim_C20_s900001", 4, 1, ["ga_gnn_fixed_noft"]),
]
EQUAL_BUDGET = ("E1_main", "R1_baselines")
DEMO_DIR = OUTPUT_DIR / "demo"


def network_of(scenario_id: str) -> str:
    return scenario_id.split("_")[1]


def load_test_scenario(scenario_id: str):
    from ue_recovery.datagen import load_scenarios
    net = network_of(scenario_id)
    return {s.scenario_id: s for s in load_scenarios(PROCESSED_DIR / "scenarios" / f"{net}_test.json")}[scenario_id]


def make_context(scenario_id: str):
    """WorkerContext of the study with the trained GNN ensemble. The XGBoost ensemble is not loaded (its replay set
    needs the regenerated surrogate training data, see the module docstring)."""
    from ue_recovery.experiments import WorkerContext
    from ue_recovery.gnn import GNNEnsemble, get_device
    sc = load_test_scenario(scenario_id)
    net = network_of(scenario_id)
    ctx = WorkerContext(net, sc, load_models=False, cache_dir=DEMO_DIR / "oracle_cache")
    ctx.gnn = GNNEnsemble.load(MODELS_DIR / f"{net}_gnn.pt", ctx.sg, device=get_device("cpu"))
    return ctx


def archived_record(runs: pd.DataFrame, scenario_id: str, K: int, seed: int, method: str, budget: int) -> pd.Series:
    from ue_recovery.plans import DETERMINISTIC
    r = runs[(runs.scenario_id == scenario_id) & (runs.K == K) & (runs.method == method) & (runs.budget == budget)
             & runs.experiment.isin(EQUAL_BUDGET) & (runs.penalty_factor == 50)
             & (runs.seed == (0 if method in DETERMINISTIC else seed))]
    if len(r) != 1:
        raise LookupError(f"{len(r)} archived records for {scenario_id} K={K} seed={seed} {method}")
    return r.iloc[0]


def compare(row: dict, rec: pd.Series) -> dict:
    rel = abs(row["best_loss"] - rec.best_loss) / abs(rec.best_loss)
    same_sched = json.loads(rec.best_crews) == row["best_crews"]
    same_n = int(row["n_exact"]) == int(rec.n_exact)
    same_g = int(row["generations"]) == int(rec.generations)
    return dict(loss_demo=row["best_loss"], loss_hpc=float(rec.best_loss), rel_diff=rel, same_schedule=same_sched,
                n_exact_demo=int(row["n_exact"]), n_exact_hpc=int(rec.n_exact), generations_demo=int(row["generations"]),
                generations_hpc=int(rec.generations), gap_hpc_pct=float(rec.gap_pct), experiment_hpc=rec.experiment,
                wall_s_demo=row["wall_s"], wall_s_hpc=float(rec.wall_s), best_crews_demo=json.dumps(row["best_crews"]),
                reproduced=bool(same_sched and same_n and same_g and rel <= CERT_RTOL))


def run_demo(runs: pd.DataFrame, selection=DEMO_RUNS, log=print) -> tuple[pd.DataFrame, dict]:
    """Re-execute the selected runs. Returns (one row per run, {(scenario, K, seed, method): generation log})."""
    from ue_recovery.experiments import run_one
    from ue_recovery.plans import BUDGET
    rows, logs, ctxs = [], {}, {}
    for sid, K, seed, methods in selection:
        if sid not in ctxs:
            t = time.perf_counter()
            ctxs.clear()                                   # one scenario context in memory at a time
            ctxs[sid] = make_context(sid)
            log(f"{sid}: network, intact equilibrium and GNN ensemble loaded in {time.perf_counter() - t:.1f} s")
        ctx = ctxs[sid]
        budget = BUDGET[(ctx.network, ctx.sc.n)]
        for m in methods:
            row = run_one(ctx, m, K, seed, budget)
            res = dict(network=ctx.network, scenario_id=sid, n=ctx.sc.n, K=K, seed=seed, method=m, budget=budget,
                       **compare(row, archived_record(runs, sid, K, seed, m, budget)))
            rows.append(res)
            logs[(sid, K, seed, m)] = row["gen_log"]
            log(f"  {m:24s} K={K} seed={seed}: {res['wall_s_demo']:6.1f} s, relative difference "
                f"{res['rel_diff']:.1e}, same schedule {res['same_schedule']}, "
                f"n_exact {res['n_exact_demo']}/{res['n_exact_hpc']} -> "
                f"{'REPRODUCED' if res['reproduced'] else 'DIFFERENT'}")
    return pd.DataFrame(rows), logs


def plot_controller_trace(gen_log: list, budget: int, title: str = ""):
    """rho, smoothed tau and u of one run against the share of the exact-solve budget used."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    g = pd.DataFrame(gen_log)
    x = g["n_exact"] / budget
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.4))
    ax[0].step(x, g["rho"], where="post", color="#D55E00", lw=1.8)
    ax[0].set_title("(a) share evaluated exactly, ρ", loc="left", weight="bold")
    ax[1].plot(x, g["tau_ema"].astype(float), color="#0072B2", marker="o", ms=3.5, lw=1.2)
    ax[1].set_title("(b) smoothed rank agreement, τ", loc="left", weight="bold")
    ax[2].plot(x, g["u"].astype(float), color="#009E73", marker="o", ms=3.5, lw=1.2)
    ax[2].set_title("(c) spread ratio, u", loc="left", weight="bold")
    for a in ax:
        a.set_xlabel("share of the exact-solve budget used")
        a.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0, symbol=" %"))
    if title:
        fig.suptitle(title, fontsize=10.5)
    fig.tight_layout(w_pad=1.6)
    return fig


# ---------------------------------------------------------------------------------------------------- data checks
def network_summary(names) -> pd.DataFrame:
    """Size of each network as read from the downloaded TNTP files by the research code."""
    from ue_recovery.network import load_network
    rows = []
    for name in names:
        net = load_network(RAW_DIR, name)
        rows.append(dict(network=name, nodes=net.n_nodes, links=net.n_links, zones=net.n_zones,
                         segments=len(net.segments), damage_eligible_segments=int(net.damage_eligible_segment.sum()),
                         od_pairs_positive=int((net.od > 0).sum()), total_demand=net.total_demand))
    return pd.DataFrame(rows)


def intact_equilibrium_check(name: str, tol: float = 1e-8) -> dict:
    """Solve the user equilibrium of the intact network and compare it with the repository's best-known flow file
    (same computation as step 'validate' of scripts/prepare_data.py)."""
    from ue_recovery import tntp
    from ue_recovery.network import load_network
    from ue_recovery.ue import _beckmann
    from ue_recovery.ue_gp import solve_ue_gp
    net = load_network(RAW_DIR, name)
    fl = tntp.read_flow(RAW_DIR / net.spec.folder / net.spec.flow_file)
    key = {(a, b): k for k, (a, b) in enumerate(zip(net.init + 1, net.term + 1))}
    xbk = np.zeros(net.n_links)
    for a, b, v, c in fl.itertuples(index=False):
        xbk[key[(a, b)]] = v
    act = np.ones(net.n_links, bool)
    bk_ref = float(_beckmann(xbk, net.fft, net.b, net.power, net.capacity, net.gc_const, act))
    tstt_ref = float(xbk @ (net.fft * (1 + net.b * (xbk / net.capacity) ** net.power)))
    r = solve_ue_gp(net, tol=tol)
    return dict(network=name, solver="gradient projection", target_gap=tol, gap=r.gap, iterations=r.iterations,
                seconds=r.seconds, tstt=r.tstt, tstt_best_known=tstt_ref, rel_tstt_err=(r.tstt - tstt_ref) / tstt_ref,
                rel_beckmann_err=(r.beckmann - bk_ref) / bk_ref,
                l1_flow_err=float(np.abs(r.flow - xbk).sum() / xbk.sum()))


def scenario_regeneration_check(name: str) -> pd.DataFrame:
    """Regenerate the test damage scenarios of a network from their seeds and compare them field by field with the
    shipped data/processed/scenarios/<network>_test.json (both as JSON values: the file's own content, not the objects
    loaded from it, whose configuration holds tuples where the file holds lists)."""
    from ue_recovery.datagen import test_scenarios
    raw = json.loads((PROCESSED_DIR / "scenarios" / f"{name}_test.json").read_text(encoding="utf-8"))
    shipped = {d["scenario_id"]: d for d in raw}
    rows = []
    for s in test_scenarios(name):
        d = s.to_dict()
        ref = shipped.get(s.scenario_id)
        rows.append(dict(network=name, scenario_id=s.scenario_id, n=len(d["segments"]),
                         damage_type=d["config"]["damage_type"], identical=ref == json.loads(json.dumps(d))))
    missing = set(shipped) - {r["scenario_id"] for r in rows}
    for sid in sorted(missing):
        rows.append(dict(network=name, scenario_id=sid, n=None, damage_type=None, identical=False))
    return pd.DataFrame(rows)


def loss_curve(ctx, crews: list) -> pd.DataFrame:
    """Phi(S) - Phi_0 on every interval of a schedule (a step function of time; its area is the loss L of Eq. (3)).
    Uses the research code's own event decomposition (objective.completion_times / schedule_events) and the exact
    oracle of the scenario (states that are not cached are solved)."""
    from ue_recovery.objective import completion_times, schedule_events
    C = completion_times(crews, ctx.sc.duration)
    masks, dts, times = schedule_events(C)
    rec = [ctx.oracle.state(m) for m in masks]
    df = pd.DataFrame(dict(start_day=times, length_days=dts, repaired_jobs=[bin(m).count("1") for m in masks],
                           delta=[r.delta for r in rec], tstt=[r.tstt for r in rec], unmet=[r.unmet for r in rec]))
    df["area"] = df["delta"] * df["length_days"]
    return df


#: line styles of plot_loss_curves: the curves are told apart by line style as well as by colour (grayscale print)
LOSS_STYLES = ["-", "--", "-.", ":", (0, (6, 1.5, 1, 1.5, 1, 1.5))]


def plot_loss_curves(curves: dict, title: str = "", linthresh: float = 1e3):
    """curves: {label: loss_curve(...)}; step plot of Phi(S) - Phi_0 over time on a symmetric-log axis (linear
    below `linthresh`; ticks at 0 and at the decades above it)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    ymax = 0.0
    for i, (lab, df) in enumerate(curves.items()):
        x = np.r_[df.start_day.to_numpy(), df.start_day.iloc[-1] + df.length_days.iloc[-1]]
        y = np.r_[df.delta.to_numpy(), 0.0]
        ymax = max(ymax, float(np.max(y)))
        ax.step(x, y, where="post", ls=LOSS_STYLES[i % len(LOSS_STYLES)], lw=1.3,
                label=f"{lab} (L = {df.area.sum():.4g})")
    ax.set_xlabel("time (days)")
    ax.set_ylabel(r"$\Phi(S) - \Phi_0$ (network time units)")
    ax.set_yscale("symlog", linthresh=linthresh)
    lo, hi = int(round(np.log10(linthresh))), int(np.floor(np.log10(max(ymax, linthresh))))
    ax.set_yticks([0.0] + [10.0 ** k for k in range(lo, hi + 1)])
    ax.legend(fontsize=9, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    if title:
        ax.set_title(title, fontsize=10.5)
    fig.tight_layout()
    return fig


def save_table(df: pd.DataFrame, name: str) -> Path:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    p = DEMO_DIR / name
    df.to_csv(p, index=False)
    return p
