"""Derived evaluation tables (and diagnostic figures) from the stored analysis outputs.

Reads only <results>/analysis and <results>/surrogate; writes <results>/evaluation/. No run is re-executed and no
stored result is changed. Every block is independent: a block whose inputs do not exist (e.g. a smoke run, or an
experiment that has not finished) is skipped with a message instead of failing the whole step.

    python scripts/evaluate_results.py
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ue_recovery.analysis import holm, wilcoxon_paired  # noqa: E402
from ue_recovery.config import PREVIOUS_RESULTS, RESULTS_DIR  # noqa: E402

A = RESULTS_DIR / "analysis"
# v2 reuses the v1 surrogates unchanged: their test outputs come from the v1 results when this run has none
S = RESULTS_DIR / "surrogate" if (RESULTS_DIR / "surrogate").exists() else PREVIOUS_RESULTS / "surrogate"
OUT = RESULTS_DIR / "evaluation"
FIG = OUT / "figures"
PROPOSED = "ga_gnn_adaptive"
KEY = ["ga_gnn_adaptive", "ga_gnn_adaptive_gs", "ga_gnn_fixed_noft", "ga_tree_fixed", "ga_gnn_surrogate_only",
       "ga_exact", "ga_exact_p10", "ga_exact_p10_gs", "sa_exact", "greedy_ratio", "greedy_ratio_sa", "greedy_dtstt",
       "rule_flow", "rule_wspt_ue", "mip_wct_ue"]
NETS = ["SiouxFalls", "Anaheim", "ChicagoSketch"]
COLORS = {"ga_gnn_adaptive_gs": "#8b1a00", "ga_exact_p10": "#1b4f8a", "ga_exact_p10_gs": "#2e86c1",
          "greedy_ratio_sa": "#5c3a0a", "rule_wspt_ue": "#7b3294", "mip_wct_ue": "#c2a5cf", "ga_gnn_adaptive": "#d62728", "ga_gnn_fixed_noft": "#ff9896", "ga_tree_fixed": "#2ca02c",
          "ga_gnn_surrogate_only": "#9467bd", "ga_exact": "#1f77b4", "sa_exact": "#17becf",
          "greedy_ratio": "#8c564b", "greedy_dtstt": "#c49c94", "rule_flow": "#7f7f7f"}
GRP = ["network", "n", "K"]
STATUS = []


def block(name):
    """Decorator: run one evaluation block; on missing inputs or errors record 'skipped' and continue."""
    def deco(fn):
        def wrapper(*a, **k):
            try:
                out = fn(*a, **k)
                STATUS.append(dict(block=name, status="written" if out is not False else "skipped (no data)"))
                return out
            except FileNotFoundError as e:
                STATUS.append(dict(block=name, status=f"skipped (missing input: {Path(str(e.filename)).name})"))
            except Exception as e:  # noqa: BLE001
                STATUS.append(dict(block=name, status=f"error: {type(e).__name__}: {e}"))
                traceback.print_exc()
            return None
        return wrapper
    return deco


@block("e1_equal_budget")
def b_equal_budget(e1):
    if e1.empty:
        return False
    t1 = (e1[e1["method"].isin(KEY)].groupby(GRP + ["method"])
          .agg(runs=("gap_pct", "size"), gap_mean=("gap_pct", "mean"), gap_median=("gap_pct", "median"),
               hit_1=("gap_pct", lambda x: (x <= 1).mean()), n_exact=("n_exact", "mean"),
               total_s=("total_s", "mean"), overhead_s=("overhead_s", "mean"), generations=("generations", "median"))
          .reset_index())
    t1.to_csv(OUT / "e1_equal_budget.csv", index=False)
    return t1


@block("certified_optimum_rates")
def b_certified(e1):
    cert = e1[e1["reference_type"] == "certified_optimum"]
    if cert.empty:
        return False
    t2 = (cert[cert["method"].isin(KEY)].groupby("method")
          .agg(runs=("gap_pct", "size"), optimum_rate=("attained_reference", "mean"),
               gap_mean=("gap_pct", "mean"), gap_max=("gap_pct", "max")).reindex(KEY).dropna(how="all").reset_index())
    t2.to_csv(OUT / "certified_optimum_rates.csv", index=False)
    by = (cert[cert["method"].isin(KEY)].groupby(["network", "n", "K", "method"])
          .agg(runs=("gap_pct", "size"), optimum_rate=("attained_reference", "mean")).reset_index())
    by.to_csv(OUT / "certified_optimum_rates_by_instance_group.csv", index=False)


@block("e1_per_instance_direction")
def b_direction():
    pi = pd.read_csv(A / "tests_equal_budget_per_instance.csv" if (A / "tests_equal_budget_per_instance.csv").exists()
                     else A / "tests_E1_main_per_instance.csv")
    if pi.empty:
        return False
    sig = pi["p_holm"] < 0.05
    pi["better"] = pi["median_a"] < pi["median_b"]
    pi["worse"] = pi["median_a"] > pi["median_b"]
    pi["sig_better"] = sig & (pi["rank_biserial"] > 0)
    pi["sig_worse"] = sig & (pi["rank_biserial"] < 0)
    t3 = (pi.groupby(["network", "method_b"])
          .agg(instances=("p", "size"), median_better=("better", "sum"), median_worse=("worse", "sum"),
               sig_better=("sig_better", "sum"), sig_worse=("sig_worse", "sum"), a12_median=("a12", "median"))
          .reset_index())
    t3.to_csv(OUT / "e1_per_instance_direction.csv", index=False)


@block("e1_loss_reduction_vs_baselines")
def b_reduction(e1):
    if e1.empty or PROPOSED not in set(e1["method"]):
        return False
    med = e1.groupby(GRP + ["scenario_id", "method"])["best_loss"].median().unstack("method")
    rows = []
    for b in ["ga_exact", "sa_exact", "greedy_ratio", "ga_tree_fixed", "ga_gnn_fixed_noft", "ga_gnn_surrogate_only"]:
        if b not in med:
            continue
        rel = (100 * (med[b] - med[PROPOSED]) / med[b]).dropna()
        for k, v in rel.groupby(level=GRP):
            rows.append(dict(zip(GRP, k), baseline=b, instances=len(v), reduction_pct_median=float(v.median()),
                             reduction_pct_min=float(v.min()), reduction_pct_max=float(v.max())))
    pd.DataFrame(rows).to_csv(OUT / "e1_loss_reduction_vs_baselines.csv", index=False)


@block("e1_equal_time_from_traces")
def b_equal_time(e1):
    """Post-hoc equal-time read: gap of each run at the exact GA's median total time of its group."""
    if e1.empty or "ga_exact" not in set(e1["method"]):
        return False
    anyt = pd.read_csv(A / "anytime.csv.gz")
    anyt = anyt[anyt["experiment"] == "E1_main"]
    T = e1[e1["method"] == "ga_exact"].groupby(GRP)["total_s"].median().rename("T_exact_s")
    meta = e1.set_index(["network", "scenario_id", "K", "method", "seed"])[["n", "reference"]]
    rows = []
    sel = ["ga_gnn_adaptive", "ga_gnn_fixed_noft", "ga_tree_fixed", "ga_gnn_surrogate_only", "ga_exact", "sa_exact"]
    for (net, sid, K, m, seed), g in anyt[anyt["method"].isin(sel)].groupby(["network", "scenario_id", "K", "method",
                                                                              "seed"]):
        if (net, sid, K, m, seed) not in meta.index:
            continue
        n, ref = meta.loc[(net, sid, K, m, seed)]
        if (net, n, K) not in T.index:
            continue
        t = T.loc[(net, n, K)]
        h = g[g["total_s"] <= t]
        best = h["best"].min() if len(h) else np.nan
        rows.append(dict(network=net, n=n, K=K, scenario_id=sid, method=m, seed=seed, T_exact_s=t,
                         gap_at_T=max(0.0, 100 * (best - ref) / ref) if np.isfinite(best) else np.nan))
    eqt = pd.DataFrame(rows)
    if eqt.empty:
        return False
    t5 = (eqt.groupby(GRP + ["method"])
          .agg(T_exact_s=("T_exact_s", "first"), gap_at_T_mean=("gap_at_T", "mean"),
               no_solution_by_T=("gap_at_T", lambda x: x.isna().mean())).reset_index())
    t5.to_csv(OUT / "e1_equal_time_from_traces.csv", index=False)
    return t5


@block("cost_breakeven")
def b_cost(e1):
    if e1.empty or PROPOSED not in set(e1["method"]) or "ga_exact" not in set(e1["method"]):
        return False
    ex = e1[(e1["method"] == "ga_exact") & (e1["n_exact"] > 0)].assign(
        solve_ms=lambda d: 1000 * d["charged_solve_s"] / d["n_exact"])
    pr = e1[(e1["method"] == PROPOSED) & (e1["n_exact"] > 0)].assign(
        pred_ms=lambda d: 1000 * (d["sur_feature_s"] + d["sur_inference_s"]) / d["n_state_predictions"],
        preds_per_exact=lambda d: d["n_state_predictions"] / d["n_exact"],
        overhead_per_exact_ms=lambda d: 1000 * d["overhead_s"] / d["n_exact"])
    t6 = pd.concat([ex.groupby("network")["solve_ms"].median().rename("exact_solve_ms"),
                    pr.groupby("network")[["pred_ms", "preds_per_exact", "overhead_per_exact_ms"]].median()], axis=1)
    t6["prediction_cost_per_exact_solve_ms"] = t6["pred_ms"] * t6["preds_per_exact"]
    t6["overhead_to_solve_ratio"] = t6["overhead_per_exact_ms"] / t6["exact_solve_ms"]
    train = []
    for n in t6.index:
        p = S / f"{n}_train_info.json"
        train.append(json.loads(p.read_text()).get("gnn_train_seconds") if p.exists() else np.nan)
    t6["gnn_train_s_offline"] = train
    t6.reset_index().rename(columns={"index": "network"}).to_csv(OUT / "cost_breakeven.csv", index=False)
    return t6


@block("controller_behaviour")
def b_controller():
    cs = pd.read_csv(A / "control_summary.csv")
    cs = cs[(cs["experiment"] == "E1_main") & (cs["method"] == PROPOSED)]
    if cs.empty:
        return False
    cs.groupby(GRP)[["rho_mean", "rho_final", "tau_mean", "u_median", "n_finetunes", "generations"]].median() \
        .reset_index().to_csv(OUT / "controller_behaviour.csv", index=False)


@block("e3_variants_vs_default")
def b_e3(runs):
    e3 = runs[runs["experiment"] == "E3_params"].copy()
    if e3.empty:
        return False
    e3["variant"] = e3["variant"].fillna("default")
    rows = []
    for m in ["ga_gnn_adaptive", "ga_gnn_fixed", "ga_exact"]:
        base = e3[(e3["method"] == m) & (e3["variant"] == "default")].set_index(["scenario_id", "seed"])["gap_pct"]
        if base.empty:
            continue
        for v in sorted(set(e3.loc[(e3["method"] == m) & (e3["variant"] != "default"), "variant"])):
            x = e3[(e3["method"] == m) & (e3["variant"] == v)].set_index(["scenario_id", "seed"])["gap_pct"]
            c = base.index.intersection(x.index)
            w = wilcoxon_paired(x.loc[c].to_numpy(), base.loc[c].to_numpy())
            rows.append(dict(method=m, variant=v, pairs=len(c), gap_mean_variant=x.mean(),
                             gap_mean_default=base.mean(), p=w["p"], rank_biserial_variant_better=w["rank_biserial"]))
    t8 = pd.DataFrame(rows)
    if t8.empty:
        return False
    t8["p_holm"] = holm(t8["p"].fillna(1.0).to_numpy())
    t8.to_csv(OUT / "e3_variants_vs_default.csv", index=False)


@block("best_known_attainment")
def b_bk(runs):
    bk = runs[runs["reference_type"] == "best_known"]
    if bk.empty:
        return False
    att = bk[np.isclose(bk["best_loss"], bk["reference"], rtol=1e-12, atol=0)]
    rows = []
    for (net, sid, K), g in bk.groupby(["network", "scenario_id", "K"]):
        a = att[(att["network"] == net) & (att["scenario_id"] == sid) & (att["K"] == K)]
        rows.append(dict(network=net, scenario_id=sid, K=K, n=g["n"].iloc[0],
                         attained_by=";".join(sorted(set(a["experiment"] + ":" + a["method"])))))
    pd.DataFrame(rows).to_csv(OUT / "best_known_attainment.csv", index=False)


@block("timing_reproducibility")
def b_timing(runs):
    """Identical runs stored in E1 and E2 (same key, identical search): how much do their timings vary?"""
    k = ["network", "scenario_id", "K", "method", "seed", "budget"]
    j = runs[runs["experiment"] == "E1_main"].set_index(k).join(
        runs[runs["experiment"] == "E2_ablation"].set_index(k), how="inner", lsuffix="_e1", rsuffix="_e2")
    if j.empty:
        return False
    j = j.assign(identical_loss=lambda d: d["best_loss_e1"] == d["best_loss_e2"],
                 overhead_ratio=lambda d: d["overhead_s_e2"] / d["overhead_s_e1"])
    (j.groupby(["network", "method"]).agg(pairs=("identical_loss", "size"), identical_loss=("identical_loss", "mean"),
                                          overhead_ratio_min=("overhead_ratio", "min"),
                                          overhead_ratio_median=("overhead_ratio", "median"),
                                          overhead_ratio_max=("overhead_ratio", "max"))
     .reset_index().to_csv(OUT / "timing_reproducibility.csv", index=False))


@block("robustness")
def b_robustness(runs):
    """Variability across seeds, damage types and crew counts (descriptive)."""
    e1 = runs[runs["experiment"] == "E1_main"]
    if e1.empty:
        return False
    st = e1[e1["method"].str.startswith(("ga_", "sa_"))]
    per_inst = st.groupby(["network", "n", "K", "scenario_id", "damage_type", "method"])["gap_pct"].agg(
        ["mean", "std", "max", "size"]).reset_index()
    per_inst["cv_across_seeds"] = per_inst["std"] / per_inst["mean"].replace(0, np.nan)
    per_inst.to_csv(OUT / "robustness_per_instance.csv", index=False)
    by_type = e1.groupby(["network", "damage_type", "method"]).agg(
        runs=("gap_pct", "size"), gap_mean=("gap_pct", "mean"), gap_median=("gap_pct", "median"),
        gap_p90=("gap_pct", lambda x: float(np.quantile(x, 0.9))), gap_max=("gap_pct", "max"),
        hit_1=("gap_pct", lambda x: float(np.mean(x <= 1.0)))).reset_index()
    by_type.to_csv(OUT / "robustness_by_damage_type.csv", index=False)
    by_k = e1.groupby(["network", "K", "method"]).agg(
        runs=("gap_pct", "size"), gap_mean=("gap_pct", "mean"), gap_median=("gap_pct", "median"),
        gap_max=("gap_pct", "max")).reset_index()
    by_k.to_csv(OUT / "robustness_by_crews.csv", index=False)


@block("surrogate_generalisation")
def b_surrogate():
    rows = []
    for n in NETS:
        p = S / f"{n}_surrogate_metrics.csv"
        if not p.exists():
            continue
        m = pd.read_csv(p)
        m = m[(m["split"] == "test") & m["subset"].isin(["all", "config_unseen_in_train", "disconnected=False"])]
        rows.append(m)
    if not rows:
        return False
    pd.concat(rows).to_csv(OUT / "surrogate_generalisation.csv", index=False)


def groups_of(e1):
    return sorted(e1.groupby(["network", "n"]).groups.keys(), key=lambda k: (NETS.index(k[0]) if k[0] in NETS else 9,
                                                                               k[1]))


@block("diagnostic_figures")
def b_figures(t1, t5, t6, e1):
    if e1.empty or t1 is None:
        return False
    groups = groups_of(e1)
    fig, axes = plt.subplots(1, len(groups), figsize=(4 * len(groups), 4.2), squeeze=False)
    for ax, (net, n) in zip(axes[0], groups):
        d = e1[(e1["network"] == net) & (e1["n"] == n) & e1["method"].isin(KEY)]
        d = d.groupby("method").agg(gap=("gap_pct", "mean"), t=("total_s", "mean"))
        for m, r in d.iterrows():
            ax.scatter(max(r.t, 1e-2), max(r.gap, 1e-3), color=COLORS.get(m, "#555"), s=90 if m == PROPOSED else 35,
                       marker="*" if m == PROPOSED else "o", label=m, zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{net}, n = {n}", fontsize=10)
        ax.set_xlabel("mean total seconds per run")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("mean gap (%)")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=9, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / "quality_vs_time_E1.png", dpi=150)
    plt.close(fig)

    if t6 is not None and len(t6):
        fig, ax = plt.subplots(figsize=(6.5, 4))
        nets = [n for n in NETS if n in t6.index]
        x = np.arange(len(nets))
        ax.bar(x - 0.2, t6.loc[nets, "exact_solve_ms"], 0.4, label="one exact equilibrium solve", color="#1f77b4")
        ax.bar(x + 0.2, t6.loc[nets, "overhead_per_exact_ms"], 0.4, label="proposed: overhead per exact solve",
               color="#d62728")
        ax.set_xticks(x, nets)
        ax.set_yscale("log")
        ax.set_ylabel("milliseconds")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig(FIG / "cost_breakeven.png", dpi=150)
        plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    rp = A / "runs_all.csv"
    if not rp.exists():
        print(f"{rp} not found: run scripts/analyze.py first")
        return
    runs = pd.read_csv(rp)
    runs["variant"] = runs["variant"].fillna("")
    if "attained_reference" not in runs:
        runs["attained_reference"] = runs["gap_pct"] <= 1e-9
    # v2: the equal-budget design = v1 E1 + v2 R1 (same instances, budgets and seeds), default penalty only
    runs = runs[np.isclose(runs["penalty_factor"].fillna(50.0), 50.0)]
    e1 = runs[runs["experiment"].isin(["E1_main", "R1_baselines"])].assign(experiment="E1_main")
    t1 = b_equal_budget(e1)
    b_certified(e1)
    b_direction()
    b_reduction(e1)
    t5 = b_equal_time(e1)
    t6 = b_cost(e1)
    b_controller()
    b_e3(runs)
    b_bk(runs)
    b_timing(runs)
    b_robustness(runs)
    b_surrogate()
    b_figures(t1 if isinstance(t1, pd.DataFrame) else None, t5, t6 if isinstance(t6, pd.DataFrame) else None, e1)
    status = pd.DataFrame(STATUS)
    status.to_csv(OUT / "evaluation_status.csv", index=False)
    print(status.to_string(index=False))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
