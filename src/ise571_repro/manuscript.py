"""Regeneration of the manuscript's tables, figure and quoted numbers from the archived HPC outputs.

Tables I-IV and the in-text quantities are computed from the per-run records (hpc_results/results/analysis/
runs_all.csv.gz) with the same definitions as the analysis pipeline; the stratified tests are re-run with the
pipeline's own functions (ue_recovery.stats_v2). A few quantities that the pipeline derives from data not shipped
here (surrogate test states, exact state tables of other penalties) are read from the archived analysis tables and
labelled as such. `compare_with_manuscript` then checks every value printed in the manuscript
(reproducibility/manuscript_reported_values.csv, transcribed from the manuscript source) against the regenerated
value at the printed precision. The transcribed values are only test expectations: no table or figure is built
from them.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ue_recovery.config import ROOT
from ue_recovery.stats_v2 import compare, holm

from . import archive as A

NETS = ["SiouxFalls", "Anaheim", "ChicagoSketch"]
SHORT = {"SiouxFalls": "SF", "Anaheim": "AN", "ChicagoSketch": "CH"}
SIZES = {"SiouxFalls": (10, 14), "Anaheim": (20, 40), "ChicagoSketch": (20, 40)}
EQUAL_BUDGET = ["E1_main", "R1_baselines"]
PROPOSED, PROPOSED_GS = "ga_gnn_adaptive", "ga_gnn_adaptive_gs"
TABLE2 = [("rule_wspt_ue", "Separable model, WSPT rule"), ("mip_wct_ue", "Separable model, exact MIP"),
          ("greedy_ratio", "Greedy (Δ per repair day)"), ("greedy_ratio_sa", "Greedy + exact SA"),
          ("sa_exact", "Exact SA"), ("ga_exact_p10", "Exact GA, tuned (pop. 10)"),
          ("ga_exact_p10_gs", "Exact GA, tuned, greedy-seeded"), ("ga_gnn_surrogate_only", "Surrogate-only GA (GNN)"),
          ("ga_tree_fixed", "XGBoost, fixed ρ"), ("ga_gnn_fixed_noft", "GNN, fixed ρ, no fine-tuning"),
          ("ga_gnn_adaptive", "Proposed"), ("ga_gnn_adaptive_gs", "Proposed, greedy-seeded")]
RULES = ["rule_flow_ratio", "rule_flow", "rule_spt", "rule_betweenness", "rule_closed_first_spt"]
TABLE4 = [("greedy_ratio", "Greedy (Δ per repair day)"), ("greedy_ratio_sa", "Greedy + exact SA"),
          ("sa_exact", "Exact SA"), ("ga_exact_p10", "Exact GA, tuned (pop. 10)"),
          ("ga_tree_fixed", "XGBoost, fixed ρ"), ("ga_gnn_fixed", "GNN, fixed ρ"),
          ("ga_gnn_adaptive", "Proposed"), ("ga_gnn_adaptive_gs", "Proposed, greedy-seeded")]
TABLE4_COLS = [("SiouxFalls", 14), ("Anaheim", 40), ("ChicagoSketch", 20), ("ChicagoSketch", 40)]
HYPOTHESES = {"H1": (PROPOSED, "ga_exact_p10", EQUAL_BUDGET, NETS),
              "H2": (PROPOSED, "ga_exact_p10", ["R5_wallclock_exclusive"], ["ChicagoSketch"]),
              "H3": (PROPOSED, "ga_gnn_fixed_noft", EQUAL_BUDGET, ["Anaheim", "ChicagoSketch"]),
              "H4": (PROPOSED_GS, "greedy_ratio_sa", EQUAL_BUDGET, ["Anaheim", "ChicagoSketch"])}
FIXTURE = ROOT / "reproducibility" / "manuscript_reported_values.csv"


def equal_budget(runs: pd.DataFrame) -> pd.DataFrame:
    eb = runs[runs.experiment.isin(EQUAL_BUDGET)]
    assert (eb.penalty_factor == 50).all()
    return eb


# ---------------------------------------------------------------------------------------------------- Table I
def table_design(runs: pd.DataFrame, network_sizes: dict) -> pd.DataFrame:
    """network_sizes: {network: (nodes, links)} measured on the downloaded TNTP files."""
    eb = equal_budget(runs)
    e1 = runs[runs.experiment == "E1_main"]
    rows = []
    for net in NETS:
        g = eb[eb.network == net]
        prop = g[g.method == PROPOSED]
        ex = e1[(e1.network == net) & (e1.method == "ga_exact") & (e1.n_exact > 0)]
        solve_ms = float((1000 * ex.charged_solve_s / ex.n_exact).median())
        nodes, links = network_sizes.get(net, (np.nan, np.nan))
        rows.append({"Network": net, "|N|/|A|": f"{nodes}/{links}",
                     "n": ", ".join(str(n) for n in sorted(g.n.unique())),
                     "K": ", ".join(str(k) for k in sorted(g.K.unique())),
                     "Inst.": g[["scenario_id", "K"]].drop_duplicates().shape[0],
                     "Seeds": prop.seed.nunique(),
                     "Budget": ", ".join(str(int(prop[prop.n == n].budget.iloc[0])) for n in sorted(g.n.unique())),
                     "Solve (ms)": solve_ms})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------- Table II
def _ranks(eb):
    """Average Friedman ranks per network, computed by the pipeline's own function (ue_recovery.analysis.friedman):
    instances (scenario, K) are the blocks, the value of a method in a block is its mean gap over seeds, and tied
    values share the average rank. Exact ties are common (e.g. when SA never improves on the greedy start), so the
    run records must be read bit-exactly (archive.read_csv uses float_precision="round_trip")."""
    from ue_recovery.analysis import friedman
    d = eb.assign(experiment="equal_budget", variant=eb["variant"].fillna(""))
    methods = [PROPOSED] + sorted(m for m in d.method.unique() if m != PROPOSED)
    _, rk = friedman(d, methods, experiment="equal_budget")
    return rk.set_index(["network", "method"])["avg_rank"]


def table_main(runs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    eb = equal_budget(runs)
    gap = eb.groupby(["network", "n", "method"]).gap_pct.mean()
    rank = _ranks(eb)
    cert = eb[eb.reference_type == "certified_optimum"]
    att = 100 * cert.groupby("method").attained_reference.mean()
    rows = []
    for key, lab in TABLE2:
        r = {"Method": lab, "key": key}
        for net in NETS:
            for n in SIZES[net]:
                r[f"{SHORT[net]} {n}"] = gap[(net, n, key)]
        for net in NETS:
            r[f"rank {SHORT[net]}"] = rank[(net, key)]
        r["Optimum reached (%)"] = att[key]
        rows.append(r)
    cols = [(net, n) for net in NETS for n in SIZES[net]]
    notes = {
        "methods": eb.method.nunique(),
        "rules_gap_min": min(gap[(net, n, m)] for net, n in cols for m in RULES),
        "rules_gap_max": max(gap[(net, n, m)] for net, n in cols for m in RULES),
        "rules_rank_min": min(rank[(net, m)] for net in NETS for m in RULES),
        "rules_rank_max": max(rank[(net, m)] for net in NETS for m in RULES),
        "greedy_dtstt_gap_min": min(gap[(net, n, "greedy_dtstt")] for net, n in cols),
        "greedy_dtstt_gap_max": max(gap[(net, n, "greedy_dtstt")] for net, n in cols),
        "ga_exact_gap_min": min(gap[(net, n, "ga_exact")] for net, n in cols),
        "ga_exact_gap_max": max(gap[(net, n, "ga_exact")] for net, n in cols),
        "certified_runs_stochastic": int(cert[cert.method == PROPOSED].shape[0]),
        "certified_runs_deterministic": int(cert[cert.method == "mip_wct_ue"].shape[0]),
        # claims of the text, evaluated over all 19 methods
        "claim_gs_lowest_gap_every_column": all(gap.loc[(net, n)].idxmin() == PROPOSED_GS for net, n in cols),
        "claim_gs_best_rank_every_network": all(rank.loc[net].idxmin() == PROPOSED_GS for net in NETS),
        "claim_proposed_second_on_SF": all(gap.loc[("SiouxFalls", n)].sort_values().index[:2].tolist()
                                           == [PROPOSED_GS, PROPOSED] for n in SIZES["SiouxFalls"]),
        "claim_unseeded_GAs_above_10pct_AN40": all(
            gap[("Anaheim", 40, m)] > 10 for m in ["ga_exact", "ga_exact_p10", "ga_gnn_surrogate_only",
                                                   "ga_tree_fixed", "ga_gnn_fixed_noft", PROPOSED]),
    }
    return pd.DataFrame(rows), notes


# ---------------------------------------------------------------------------------------------------- Table III
def table_hypotheses(runs: pd.DataFrame) -> pd.DataFrame:
    """Re-runs the pre-registered stratified tests (stats_v2.compare; bootstrap seed fixed in the pipeline) and the
    Holm adjustment over the family of eight tests."""
    res = []
    for h, (a, b, exps, nets) in HYPOTHESES.items():
        d = runs[runs.experiment.isin(exps)]
        for net in nets:
            r = compare(d[d.network == net], a, b)
            r.update(hypothesis=h, network=net, method_a=a, method_b=b)
            res.append(r)
    res = pd.DataFrame(res)
    res["p_holm"] = holm(res["p"].to_numpy())
    return res[["hypothesis", "network", "method_a", "method_b", "instances", "z", "p", "p_holm", "boot_ps",
                "boot_ps_ci_low", "boot_ps_ci_high", "boot_mean_diff", "boot_ci_low", "boot_ci_high"]]


def decide(r) -> str:
    return "supported" if (r.p_holm < 0.05 and r.boot_ps_ci_low > 0.5) else "not supported"


# ---------------------------------------------------------------------------------------------------- Table IV
def table_wallclock(runs: pd.DataFrame) -> pd.DataFrame:
    r5 = runs[runs.experiment == "R5_wallclock_exclusive"]
    g = r5.groupby(["network", "n", "method"]).gap_pct.mean()
    rows = []
    for key, lab in TABLE4:
        r = {"Method": lab, "key": key}
        for net, n in TABLE4_COLS:
            r[f"{SHORT[net]} {n}"] = g[(net, n, key)]
        rows.append(r)
    limits = {f"{SHORT[net]} {n}": float(r5[(r5.network == net) & (r5.n == n)].max_seconds.max())
              for net, n in TABLE4_COLS}
    return pd.DataFrame(rows), limits


# ---------------------------------------------------------------------------------------------------- Fig. 2
def figure_controller(out_path: Path | None = None):
    """Fig. 2: exactly evaluated share rho, rank agreement tau and spread u of the proposed method (E1, equal
    budget) against the share of the budget used; median and interquartile band over runs. Same data selection and
    aggregation as the pipeline function publication.fig_control."""
    import matplotlib
    import matplotlib.pyplot as plt
    backend = matplotlib.get_backend()
    from ue_recovery.publication import COL2, GROUP_COLOR, NET_ORDER, STYLE, net_label
    if matplotlib.get_backend() != backend:   # the pipeline module selects Agg when imported (cluster use); keep the
        plt.switch_backend(backend)           # notebook's own backend so that the figure is shown
    plt.rcParams.update(STYLE)
    tr = A.read_csv("results/analysis/control_traces.csv")
    tr["variant"] = tr["variant"].fillna("")
    g = tr[(tr["method"] == PROPOSED) & (tr["experiment"] == "E1_main") & (tr["variant"] == "")]
    n_bins = max(int(g["bin"].max()) + 1, 40)
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.15))
    labels = {"rho": "ρ (share evaluated exactly)", "tau": "Kendall τ (per generation)", "u": "u (spread ratio)"}
    summary = []
    for ax, col in zip(axes, ["rho", "tau", "u"]):
        groups = sorted(g.groupby(["network", "n"]),
                        key=lambda kv: (NET_ORDER.index(kv[0][0]) if kv[0][0] in NET_ORDER else 9, kv[0][1]))
        for i, (key, sub) in enumerate(groups):
            per_run = sub.groupby(["scenario_id", "K", "seed", "bin"])[col].mean().reset_index()
            q = per_run.groupby("bin")[col].quantile([0.25, 0.5, 0.75]).unstack()
            if q.empty:
                continue
            x = (q.index.to_numpy() + 0.5) / n_bins
            c = GROUP_COLOR[i % len(GROUP_COLOR)]
            ax.plot(x, q[0.5], color=c, label=net_label(*key))
            ax.fill_between(x, q[0.25], q[0.75], color=c, alpha=0.12, lw=0)
            summary.append(dict(signal=col, network=key[0], n=int(key[1]),
                                runs=per_run.groupby(["scenario_id", "K", "seed"]).ngroups))
        ax.set_xlabel("Share of the exact-solve budget used")
        ax.set_ylabel(labels[col])
    h, lab = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(h, lab, loc="lower center", ncol=6, fontsize=6.5, handlelength=1.5, columnspacing=1.2)
    if out_path is not None:
        fig.savefig(out_path)
    return fig, pd.DataFrame(summary).drop_duplicates(["network", "n"])[["network", "n", "runs"]]


def show_figure(fig, dpi: int = 150):
    """Display a figure as a PNG image and close it. Works whatever matplotlib backend is active (the pipeline's
    publication module switches to the non-interactive Agg backend when it is imported)."""
    import io

    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    try:
        from IPython.display import Image, display
        display(Image(buf.getvalue()))
    except ImportError:          # not in IPython: nothing to show
        pass


# ---------------------------------------------------------------------------------------------------- text
def text_numbers(runs: pd.DataFrame) -> dict:
    """Quantities quoted in the text. Value: (number or bool, provenance), provenance RECOMPUTED (from the run
    records) or HPC-ARCHIVED (read from an archived pipeline table)."""
    R, H = "RECOMPUTED", A.source_label()
    eb = equal_budget(runs)
    out = {"runs_total": (len(runs), R),
           "instances_total": (eb[["network", "scenario_id", "K"]].drop_duplicates().shape[0], R),
           "certified_instances": (eb[eb.reference_type == "certified_optimum"][["network", "scenario_id", "K"]]
                                   .drop_duplicates().shape[0], R),
           "methods_total": (eb.method.nunique(), R)}
    e1 = runs[runs.experiment == "E1_main"]
    for net in NETS:
        for m in (PROPOSED, "ga_exact_p10"):
            out[f"total_s_mean_{net}_{m}"] = (eb[(eb.network == net) & (eb.method == m)].total_s.mean(), R)
        ex = e1[(e1.network == net) & (e1.method == "ga_exact") & (e1.n_exact > 0)]
        pr = e1[(e1.network == net) & (e1.method == PROPOSED) & (e1.n_exact > 0)]
        solve = (1000 * ex.charged_solve_s / ex.n_exact).median()
        out[f"overhead_ratio_{net}"] = ((1000 * pr.overhead_s / pr.n_exact).median() / solve, R)
        mip = eb[(eb.network == net) & (eb.method == "mip_wct_ue")]
        out[f"additivity_error_median_pct_{net}"] = (100 * mip.additivity_error.median(), R)
    out["mip_seconds_max"] = (eb[eb.method == "mip_wct_ue"].mip_seconds.max(), R)
    r5 = runs[(runs.experiment == "R5_wallclock_exclusive") & (runs.network == "Anaheim")]
    out["R5_AN_overhead_s_mean_proposed"] = (r5[r5.method == PROPOSED].overhead_s.mean(), R)
    out["R5_AN_n_exact_mean_proposed"] = (r5[r5.method == PROPOSED].n_exact.mean(), R)
    out["R5_AN_n_exact_mean_ga_exact_p10"] = (r5[r5.method == "ga_exact_p10"].n_exact.mean(), R)
    # archived pipeline tables (their inputs are not all shipped, or they are the pipeline's statistics)
    wt = A.read_csv("results/analysis/wallclock_tests.csv")
    wt = wt[(wt.experiment == "R5_wallclock_exclusive") & (wt.method_a == PROPOSED)].set_index(["network", "method_b"])
    out["R5_PS_AN_vs_ga_tree_fixed"] = (wt.loc[("Anaheim", "ga_tree_fixed"), "boot_ps"], H)
    out["R5_PS_AN_vs_greedy_ratio_sa"] = (wt.loc[("Anaheim", "greedy_ratio_sa"), "boot_ps"], H)
    out["R5_PS_SF_vs_greedy_ratio_sa"] = (wt.loc[("SiouxFalls", "greedy_ratio_sa"), "boot_ps"], H)
    sc = A.read_csv("results/analysis/secondary_comparisons.csv").set_index(["network", "method_a", "method_b"])
    ps = [sc.loc[(net, PROPOSED, b), "boot_ps"] for net in ("Anaheim", "ChicagoSketch")
          for b in ("greedy_ratio", "greedy_ratio_sa")]
    out["PS_proposed_vs_greedy_larger_min"] = (min(ps), H)
    out["PS_proposed_vs_greedy_larger_max"] = (max(ps), H)
    gm = sc.loc[("ChicagoSketch", PROPOSED_GS, "mip_wct_ue")]
    out["PS_gs_vs_mip_CH"] = (gm.boot_ps, H)
    out["PS_gs_vs_mip_CH_lo"] = (gm.boot_ps_ci_low, H)
    out["PS_gs_vs_mip_CH_hi"] = (gm.boot_ps_ci_high, H)
    out["gs_vs_mip_CH_significant"] = (gm.decision == "supported", H)
    e2 = A.read_csv("results/analysis/stratified_E2_ablation.csv")
    e2 = e2[(e2.network == "Anaheim") & (e2.method_a == PROPOSED)].set_index("method_b")
    for b in ("ga_gnn_fixed", "ga_gnn_adaptive_noft", "ga_random_prescreen", "ga_exact"):
        out[f"E2_PS_AN_vs_{b}"] = (e2.loc[b, "boot_ps"], H)
    e2r = runs[(runs.experiment == "E2_ablation") & (runs.network == "Anaheim")]
    out["E2_AN_gap_mean_ga_tree_adaptive"] = (e2r[e2r.method == "ga_tree_adaptive"].gap_pct.mean(), R)
    out["E2_AN_gap_mean_proposed"] = (e2r[e2r.method == PROPOSED].gap_pct.mean(), R)
    cb = A.read_csv("tables/csv/tab_controller_behaviour.csv")
    sf, an40 = cb[cb.network == "SiouxFalls"], cb[(cb.network == "Anaheim") & (cb.n == 40)]
    out["ctrl_tau_mean_SF_min"], out["ctrl_tau_mean_SF_max"] = (sf.tau_mean.min(), H), (sf.tau_mean.max(), H)
    out["ctrl_tau_mean_AN40_min"], out["ctrl_tau_mean_AN40_max"] = (an40.tau_mean.min(), H), (an40.tau_mean.max(), H)
    out["ctrl_rho_mean_AN40_min"], out["ctrl_rho_mean_AN40_max"] = (an40.rho_mean.min(), H), (an40.rho_mean.max(), H)
    out["ctrl_rho_final_median_SF"] = (eb[(eb.network == "SiouxFalls") & (eb.method == PROPOSED)].final_rho.median(),
                                       R)
    sa = A.read_csv("tables/csv/tab_surrogate_accuracy.csv")
    sa = sa[(sa.model == "gnn") & (sa.subset == "all")].set_index("network")
    out["surrogate_kendall_min"] = (sa.mean_within_scenario_kendall.min(), H)
    out["surrogate_kendall_max"] = (sa.mean_within_scenario_kendall.max(), H)
    for net in NETS:
        out[f"surrogate_coverage_pct_{net}"] = (100 * sa.loc[net, "coverage_2sd"], H)
    pbn = A.read_csv("results/lambda/penalty_by_network.csv").set_index("network")
    for net in NETS:
        out[f"penalty_hours_{net}"] = (pbn.loc[net, "penalty_per_trip_hours_default"], H)
    out["kappa_star_max_AN_CH"] = (max(pbn.loc["Anaheim", "kappa_star_max"], pbn.loc["ChicagoSketch", "kappa_star_max"]),
                                   H)
    out["kappa_star_max_SF"] = (pbn.loc["SiouxFalls", "kappa_star_max"], H)
    out["braess_max_pct_AN"] = (100 * pbn.loc["Anaheim", "braess_max_rel_increase"], H)
    rs = A.read_csv("results/analysis/lambda_rank_stability.csv")
    out["kendall_W_min"], out["kendall_W_max"] = (rs.kendall_w.min(), H), (rs.kendall_w.max(), H)
    best = [json.loads(b) for b in rs.best_method_by_factor]
    out["best_method_same_at_all_penalties"] = (all(len(set(b.values())) == 1 for b in best), H)
    out["best_method_gs_scenarios"] = (sum(set(b.values()) == {PROPOSED_GS} for b in best), H)
    ds = A.read_csv("results/lambda/exact_decision_sensitivity.csv")
    d = ds[(ds.scenario_id == "TE_SiouxFalls_R14_s900006") & (ds.K == 1)].set_index("penalty_factor")
    out["regret_kappa100_pct"] = (d.loc[100.0, "regret_of_kappa50_order_pct"], H)
    out["regret_kappa1000_pct"] = (d.loc[1000.0, "regret_of_kappa50_order_pct"], H)
    e3 = A.read_csv("tables/csv/tab_parameter_sensitivity_E3.csv")
    out["E3_proposed_levels"] = (int((e3.method == PROPOSED).sum()), H)
    out["E3_proposed_min_p_holm"] = (e3[e3.method == PROPOSED].p_holm.min(), H)
    out["E3_exact_pop10_p_holm"] = (e3[(e3.method == "ga_exact") & (e3.variant == "pop_size=10")].p_holm.iloc[0], H)
    rg = A.read_csv("results/regression/regression_check.csv")
    out["regression_anchors"] = (len(rg), H)
    out["regression_all_identical"] = (bool(rg.passed.all() and rg.identical_schedule.all()), H)
    return out


# ---------------------------------------------------------------------------------------------------- comparison
def _decimals(s: str) -> int:
    s = s.replace(",", "")
    return len(s.split(".")[1]) if "." in s else 0


def _agree(reported: str, value) -> tuple[bool, str]:
    rep = str(reported).strip()
    if rep.lower() in ("true", "false"):
        return bool(value) == (rep.lower() == "true"), str(bool(value))
    if rep.startswith("<"):                                   # e.g. "<1e-100"
        return float(value) < float(rep[1:]), f"{float(value):.2g}"
    if "e" in rep.lower():                                    # one significant digit, e.g. "9e-15"
        v = float(value)
        return f"{v:.0e}".replace("e-0", "e-") == f"{float(rep):.0e}".replace("e-0", "e-"), f"{v:.0e}"
    d = _decimals(rep)
    r = float(rep.replace(",", ""))
    return abs(float(value) - r) <= 0.5 * 10 ** (-d) + 1e-12, f"{float(value):.{d}f}"


def computed_values(runs: pd.DataFrame, network_sizes: dict | None = None) -> dict:
    """All regenerated quantities, keyed as in the fixture: (table, row key, column) -> (value, provenance)."""
    vals = {}
    t2, notes = table_main(runs)
    for _, r in t2.iterrows():
        for c in t2.columns:
            if c not in ("Method", "key"):
                vals[("II", r["key"], c)] = (r[c], "RECOMPUTED")
    for k, v in notes.items():
        vals[("II-note", k, "")] = (v, "RECOMPUTED")
    t3 = table_hypotheses(runs)
    for _, r in t3.iterrows():
        key = f"{r.hypothesis}-{SHORT[r.network]}"
        for c in ("z", "p_holm", "boot_ps", "boot_ps_ci_low", "boot_ps_ci_high", "boot_mean_diff", "boot_ci_low",
                  "boot_ci_high"):
            vals[("III", key, c)] = (r[c], "RECOMPUTED")
        vals[("III", key, "decision")] = (decide(r) == "supported", "RECOMPUTED")
    t4, _ = table_wallclock(runs)
    for _, r in t4.iterrows():
        for c in t4.columns:
            if c not in ("Method", "key"):
                vals[("IV", r["key"], c)] = (r[c], "RECOMPUTED")
    if network_sizes:
        t1 = table_design(runs, network_sizes)
        for _, r in t1.iterrows():
            vals[("I", r["Network"], "Solve (ms)")] = (r["Solve (ms)"], "RECOMPUTED")
            vals[("I", r["Network"], "Inst.")] = (r["Inst."], "RECOMPUTED")
            vals[("I", r["Network"], "Seeds")] = (r["Seeds"], "RECOMPUTED")
            nodes, links = r["|N|/|A|"].split("/")
            vals[("I", r["Network"], "nodes")] = (int(nodes), "RECOMPUTED")
            vals[("I", r["Network"], "links")] = (int(links), "RECOMPUTED")
    for k, (v, prov) in text_numbers(runs).items():
        vals[("text", k, "")] = (v, prov)
    return vals


def compare_with_manuscript(vals: dict, fixture: Path = FIXTURE) -> pd.DataFrame:
    fx = pd.read_csv(fixture, dtype=str, keep_default_na=False)
    rows = []
    for _, f in fx.iterrows():
        key = (f["table"], f["row"], f["column"])
        if key not in vals:
            rows.append(dict(**f, regenerated="", provenance="", agreement="NOT REGENERATED"))
            continue
        v, prov = vals[key]
        ok, shown = _agree(f["reported"], v)
        rows.append(dict(**f, regenerated=shown, provenance=prov, agreement="MATCH" if ok else "DIFF"))
    return pd.DataFrame(rows)
