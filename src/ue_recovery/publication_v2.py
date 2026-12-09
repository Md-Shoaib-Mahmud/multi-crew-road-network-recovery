"""v2 manuscript figures and tables (in addition to the v1 items of publication.py, which now show the combined
equal-budget design E1 + R1). Same rules as publication.py: no finding is stated inside a figure; every item is
generated from the stored analysis outputs and skipped (logged) if its input is missing.

New items
  fig_lambda_exact_decision     regret of the default-penalty optimal schedule and penalty share vs kappa (exact)
  fig_lambda_search             mean gap per method under kappa = 10, 50, 250 (R2)
  fig_modelling_approaches      quality vs exact solves per method, coloured by modelling approach (professor)
  fig_equal_wallclock_R5        gap distributions at equal wall-clock on exclusive nodes
  tab_lambda_thresholds         reconnection threshold kappa* per scenario, Braess-type pairs, penalty in hours
  tab_lambda_decision           exact decision sensitivity table
  tab_modelling_approaches      exact / MIP / rules / greedy / metaheuristics per network
  tab_mip_diagnostics           MIP optimality, solve time and error of the separable approximation
  tab_primary_hypotheses        H1-H4 with stratified tests, bootstrap CIs and Holm
  tab_proposed_vs_all           proposed (and greedy-seeded proposed) vs every method, per network
  tab_regression                R0 anchors
  tab_exact_cost                cost of the exact approach (all 2^n states) vs the heuristics' budgets
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import publication as P
from .publication import (COL1, COL2, COLOR, NET_NAME, NET_ORDER, Data, Writer, fmt_num, fmt_p, latex_escape,
                          mname, net_label, tabular, tname)

APPROACH_COLOR = {"priority rule": "#7F7F7F", "separable model: WSPT rule": "#7B3294",
                  "separable model: exact MIP": "#C2A5CF", "greedy (exact UE)": "#8C510A",
                  "greedy + local search (exact UE)": "#5C3A0A", "metaheuristic (exact UE)": "#0072B2",
                  "metaheuristic (exact UE), greedy-seeded": "#2E86C1", "surrogate only": "#CC79A7",
                  "surrogate-screened metaheuristic": "#009E73",
                  "surrogate-screened metaheuristic (proposed)": "#D55E00",
                  "surrogate-screened metaheuristic (proposed, greedy-seeded)": "#8B1A00"}


def _get(D: Data, rel: str):
    p = D.r / rel
    if not p.exists():
        raise FileNotFoundError(p)
    return pd.read_csv(p)


def fig_lambda_exact_decision(W: Writer, D: Data, name="fig_lambda_exact_decision"):
    d = _get(D, "lambda/exact_decision_sensitivity.csv")
    if d.empty:
        return W.done(name, "skipped (no scenario with unmet demand has a full table)")
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.3))
    for sid, g in d.groupby("scenario_id"):
        g = g.sort_values("penalty_factor")
        lab = sid.replace("TE_", "").replace("_s9", " s9")
        axes[0].plot(g["penalty_factor"], g["regret_of_kappa50_order_pct"], marker="o", ms=3, label=lab)
        axes[1].plot(g["penalty_factor"], 100 * g["penalty_share_of_optimum"], marker="o", ms=3, label=lab)
    for ax in axes:
        ax.set_xscale("log")
        ax.axvline(50, color="#999", lw=0.6, ls="--")
        ax.set_xlabel(r"Penalty factor $\kappa$ ($\lambda = \kappa\,T_{\max}$)")
    axes[0].set_ylabel(r"Regret of the $\kappa=50$ optimum (%)")
    axes[1].set_ylabel("Penalty share of the optimal loss (%)")
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    W.figure(fig, name, "Exact single-crew optima under each penalty factor (all 2^n states solved): regret of the "
                        "schedule that is optimal for the default factor 50 (left) and share of the optimal loss that "
                        "is unserved-demand penalty (right); scenarios with disconnected demand only.",
             "lambda/exact_decision_sensitivity.csv")
    W.done(name, "written")


def fig_lambda_search(W: Writer, D: Data, name="fig_lambda_search"):
    s = _get(D, "analysis/lambda_search_summary.csv")
    if s.empty:
        return W.done(name, "skipped (no R2 runs)")
    sids = sorted(s["scenario_id"].unique(), key=lambda x: (NET_ORDER.index(x.split("_")[1]) if x.split("_")[1]
                                                             in NET_ORDER else 9, x))
    fig, axes = P.grid(len(sids), panel_h=2.0, max_cols=3)
    for ax, sid in zip(axes.flat, sids):
        g = s[s["scenario_id"] == sid]
        for m, gm in g.groupby("method"):
            gm = gm.sort_values("penalty_factor")
            ax.plot(gm["penalty_factor"], gm["gap_mean"], marker="o", ms=2.5, color=COLOR.get(m, "#555"),
                    label=mname(m), lw=1.4 if m.startswith("ga_gnn_adaptive") else 0.9)
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=0.1, linscale=0.6)
        ax.set_ylim(bottom=0)
        ax.set_title(sid.replace("TE_", ""), fontsize=7)
        ax.set_xlabel(r"$\kappa$")
        ax.set_ylabel("Mean gap (%)")
    h, lab = [], []
    for ax in axes.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    W.figure(fig, name, "Search under different penalty factors (R2; kappa = 50 from E1/R1 on the same seeds): mean "
                        "gap to the best value found under the same factor, scenarios with disconnected demand, K = 2.",
             "analysis/lambda_search_summary.csv")
    W.done(name, "written")


def fig_modelling_approaches(W: Writer, D: Data, name="fig_modelling_approaches"):
    m = _get(D, "analysis/modelling_approaches.csv")
    nets = [n for n in NET_ORDER if n in set(m["network"])]
    fig, axes = plt.subplots(1, len(nets), figsize=(COL2, 2.4), squeeze=False)
    for ax, net in zip(axes[0], nets):
        g = m[m["network"] == net]
        for r in g.itertuples():
            ax.scatter(max(r.n_exact_mean, 1.0), max(r.gap_mean, 1e-3), s=28 if "proposed" in r.approach else 16,
                       color=APPROACH_COLOR.get(r.approach, "#555"), marker="*" if "proposed" in r.approach else "o",
                       edgecolor="black", linewidth=0.3, label=r.approach, zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Mean exact equilibrium solves per run")
        ax.set_title(NET_NAME.get(net, net))
    axes[0][0].set_ylabel("Mean gap (%)")
    h, lab = [], []
    for ax in axes[0]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=6, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    W.figure(fig, name, "Modelling approaches at an equal exact-solve budget (E1 + R1): mean gap against mean exact "
                        "equilibrium solves per run, one point per method, coloured by approach (priority rules, "
                        "separable models solved by Smith's rule and exactly by MIP, greedy, metaheuristics with exact "
                        "evaluation, surrogate-screened metaheuristics).", "analysis/modelling_approaches.csv")
    W.done(name, "written")


def fig_equal_wallclock_r5(W: Writer, D: Data, name="fig_equal_wallclock_R5"):
    from .plans import R5_METHODS
    P.fig_gap_boxplots(W, D, "R5_wallclock_exclusive", ["greedy_ratio"] + R5_METHODS, name,
                       "Equal wall-clock comparison on exclusive nodes (R5): gap at the same time limit "
                       "(greedy ratio: one run, not time-limited).")


def tab_lambda_thresholds(W: Writer, D: Data, name="tab_lambda_thresholds"):
    t = _get(D, "lambda/reconnection_thresholds.csv")
    t = t.sort_values(["network", "scenario_id"])
    disp = pd.DataFrame({"Scenario": t["scenario_id"].map(lambda s: latex_escape(s.replace("TE_", ""))),
                         "States": t["states"].map(lambda v: fmt_num(int(v))),
                         "Reconnecting pairs": t["reconnecting_pairs"].map(lambda v: fmt_num(int(v))),
                         r"$\kappa^*$": t["kappa_star"].map(lambda v: fmt_num(v, 2)),
                         r"Braess pairs $>10^{-4}$": t["braess_pairs_gt_0.0001"].map(lambda v: fmt_num(int(v))),
                         "Max. Braess increase (\\% of TSTT$_0$)": (100 * t["braess_max_rel_increase"]).map(
                             lambda v: fmt_num(v, 3)),
                         r"$T_{\max}$ (h)": t["T_max_hours"].map(lambda v: fmt_num(v, 2))})
    W.table(t, name, "Reconnection threshold kappa* (smallest penalty factor for which no observed reconnection "
                     "raises the state cost), Braess-type repairs (TSTT rises without a change of unmet demand, above "
                     "1e-4 of the intact TSTT) and the longest free-flow OD time, from every exactly solved state.",
            "lambda/reconnection_thresholds.csv", tabular(disp.reset_index(drop=True), align="lrrrrrr",
                                                          header=list(disp.columns)))
    W.done(name, "written")


def tab_lambda_decision(W: Writer, D: Data, name="tab_lambda_decision"):
    d = _get(D, "lambda/exact_decision_sensitivity.csv")
    if d.empty:
        return W.done(name, "skipped (empty)")
    disp = pd.DataFrame({"Scenario": d["scenario_id"].map(lambda s: latex_escape(s.replace("TE_", ""))),
                         r"$\kappa$": d["penalty_factor"].map(lambda v: fmt_num(v, 0)),
                         "Penalty share (\\%)": (100 * d["penalty_share_of_optimum"]).map(lambda v: fmt_num(v, 1)),
                         r"Regret of $\kappa=50$ optimum (\%)": d["regret_of_kappa50_order_pct"].map(
                             lambda v: fmt_num(v, 2)),
                         "Kendall distance": d["kendall_distance_to_kappa50_order"].map(lambda v: fmt_num(v, 3))})
    W.table(d, name, "Exact decision sensitivity to the penalty factor (single crew, all 2^n states solved).",
            "lambda/exact_decision_sensitivity.csv", tabular(disp.reset_index(drop=True), align="lrrrr",
                                                             header=list(disp.columns)))
    W.done(name, "written")


def tab_modelling_approaches(W: Writer, D: Data, name="tab_modelling_approaches"):
    m = _get(D, "analysis/modelling_approaches.csv")
    m["no"] = m["network"].map(lambda n: NET_ORDER.index(n) if n in NET_ORDER else 9)
    m["mo"] = m["method"].map(lambda x: P.MAIN_ORDER.index(x) if x in P.MAIN_ORDER else 99)
    m = m.sort_values(["no", "mo"]).drop(columns=["no", "mo"])
    disp = pd.DataFrame({"Network": m["network"].map(lambda n: NET_NAME.get(n, n)),
                         "Approach": m["approach"].map(latex_escape), "Method": [tname(x) for x in m["method"]],
                         "Mean gap (\\%)": m["gap_mean"].map(lambda v: fmt_num(v, 3)),
                         "Median gap (\\%)": m["gap_median"].map(lambda v: fmt_num(v, 3)),
                         "Optimum/BK reached (\\%)": (100 * m["attained"]).map(lambda v: fmt_num(v, 1)),
                         "Exact solves": m["n_exact_mean"].map(lambda v: fmt_num(v, 0)),
                         "Time (s)": m["total_s_mean"].map(lambda v: fmt_num(v, 1))})
    W.table(m, name, "Modelling approaches side by side at an equal exact-solve budget (E1 + R1). Exact optimisation "
                     "of the full model (all 2^n states) is reported in tab_exact_cost.",
            "analysis/modelling_approaches.csv", tabular(disp.reset_index(drop=True), align="lllrrrrr",
                                                         header=list(disp.columns)))
    W.done(name, "written")


def tab_mip_diagnostics(W: Writer, D: Data, name="tab_mip_diagnostics"):
    d = _get(D, "analysis/mip_diagnostics.csv")
    d = d[d["method"] == "mip_wct_ue"] if "method" in d else d
    if d.empty:
        return W.done(name, "skipped (no MIP runs)")
    d["proven_optimal"] = d["mip_status"].astype(str).str.contains("Optimal|optimal", regex=True)
    g = d.groupby(["network", "n", "K"]).agg(instances=("scenario_id", "nunique"),
                                             proven_optimal=("proven_optimal", "mean"),
                                             mip_seconds_max=("mip_seconds", "max"),
                                             separable_error_mean=("additivity_error", "mean"),
                                             gap_mean=("gap_pct", "mean")).reset_index()
    disp = pd.DataFrame({"Network": [net_label(a, b) for a, b in zip(g["network"], g["n"])],
                         "$K$": g["K"].map(lambda v: str(int(v))),
                         "MIP optimal (\\%)": (100 * g["proven_optimal"]).map(lambda v: fmt_num(v, 0)),
                         "Max. MIP time (s)": g["mip_seconds_max"].map(lambda v: fmt_num(v, 2)),
                         "Separable error (\\%)": (100 * g["separable_error_mean"]).map(lambda v: fmt_num(v, 1)),
                         "Mean gap of the MIP schedule (\\%)": g["gap_mean"].map(lambda v: fmt_num(v, 3))})
    W.table(g, name, "Exact MIP on the separable approximation: share of instances solved to proven optimality, "
                     "solve time, error of the separable approximation |sum w - Delta(empty)| / Delta(empty), and the "
                     "exact gap of the MIP schedule (it is optimal only for the approximation).",
            "analysis/mip_diagnostics.csv", tabular(disp.reset_index(drop=True), align="lrrrrr",
                                                    header=list(disp.columns)))
    W.done(name, "written")


def tab_primary(W: Writer, D: Data, name="tab_primary_hypotheses"):
    p = _get(D, "analysis/primary_hypotheses.csv")
    disp = pd.DataFrame({"H": p["hypothesis"], "Network": p["network"].map(lambda n: NET_NAME.get(n, n)),
                         "Comparison": [f"{tname(a)} vs {tname(b)}" for a, b in zip(p["method_a"], p["method_b"])],
                         "Inst.": p["instances"].map(lambda v: fmt_num(int(v)) if np.isfinite(v) else "--"),
                         "Mean diff. (pp)": p.get("boot_mean_diff", pd.Series(np.nan, index=p.index)).map(
                             lambda v: fmt_num(v, 3)),
                         "95\\% CI": [f"[{fmt_num(a, 3)}, {fmt_num(b, 3)}]" for a, b in
                                      zip(p.get("boot_ci_low", pd.Series(np.nan, index=p.index)),
                                          p.get("boot_ci_high", pd.Series(np.nan, index=p.index)))],
                         "$z$": p["z"].map(lambda v: fmt_num(v, 2)), r"$p_{\mathrm{Holm}}$": p["p_holm_family"].map(
                             fmt_p)})
    W.table(p, name, "Pre-registered primary hypotheses: mean paired gap difference (a - b, percentage points; "
                     "negative = a better) with a two-stage bootstrap 95 % CI, stratified signed-rank z (instances = "
                     "strata, seeds = pairs) and Holm adjustment over the whole family.",
            "analysis/primary_hypotheses.csv", tabular(disp.reset_index(drop=True), align="lllrrrrr",
                                                       header=list(disp.columns)))
    W.done(name, "written")


def tab_proposed_vs_all(W: Writer, D: Data, name="tab_proposed_vs_all"):
    s = _get(D, "analysis/secondary_comparisons.csv")
    s = s[s["method_a"].isin(["ga_gnn_adaptive", "ga_gnn_adaptive_gs"])]
    s["no"] = s["network"].map(lambda n: NET_ORDER.index(n) if n in NET_ORDER else 9)
    s = s.sort_values(["method_a", "no", "boot_mean_diff"])
    disp = pd.DataFrame({"Method": [tname(m) for m in s["method_a"]],
                         "Network": s["network"].map(lambda n: NET_NAME.get(n, n)),
                         "Comparator": [tname(m) for m in s["method_b"]],
                         "Inst. better/worse": [f"{int(a)}/{int(b)}" for a, b in
                                                zip(s["instances_a_better_median"], s["instances_a_worse_median"])],
                         "Mean diff. (pp)": s["boot_mean_diff"].map(lambda v: fmt_num(v, 3)),
                         "95\\% CI": [f"[{fmt_num(a, 3)}, {fmt_num(b, 3)}]" for a, b in
                                      zip(s["boot_ci_low"], s["boot_ci_high"])],
                         r"$p_{\mathrm{Holm}}$": s["p_holm_network"].map(fmt_p)})
    W.table(s.drop(columns=["no"]), name, "Proposed method and its greedy-seeded variant against every method at an "
                                          "equal exact-solve budget (E1 + R1); Holm within network.",
            "analysis/secondary_comparisons.csv", tabular(disp.reset_index(drop=True), align="lllrrrr",
                                                          header=list(disp.columns)))
    W.done(name, "written")


def tab_regression(W: Writer, D: Data, name="tab_regression_anchors"):
    r = _get(D, "regression/regression_check.csv")
    disp = pd.DataFrame({"Network": r["network"].map(lambda n: NET_NAME.get(n, n)),
                         "Scenario": r["scenario_id"].map(lambda s: latex_escape(s.replace("TE_", ""))),
                         "$K$": r["K"].map(lambda v: str(int(v))), "Method": [tname(m) for m in r["method"]],
                         "Seed": r["seed"].map(lambda v: str(int(v))),
                         "Same schedule": r["identical_schedule"].map(lambda v: "yes" if v else "no"),
                         "Rel. loss diff.": r["loss_rel_diff"].map(lambda v: f"{v:.1e}")})
    W.table(r, name, "Regression anchors: v1 runs re-run with the v2 code (schedule, exact states and generations "
                     "must be identical; loss within 1e-7).", "regression/regression_check.csv",
            tabular(disp.reset_index(drop=True), align="lllllll", header=list(disp.columns)))
    W.done(name, "written")


def tab_exact_cost(W: Writer, D: Data, name="tab_exact_cost"):
    """Cost of the exact approach (every one of the 2^n states solved; dynamic programming / enumeration on top) from
    the stored tables, and the extrapolated cost for the instance sizes where it was not run."""
    rows, note = [], ""
    for sid, f in sorted(D.table_paths().items()):
        z = np.load(f)
        rows.append(dict(scenario_id=sid, network=sid.split("_")[1], n=int(round(np.log2(len(z["mask"])))),
                         states=len(z["mask"]), solve_core_hours=float(z["seconds"].sum()) / 3600,
                         median_solve_s=float(np.median(z["seconds"][z["seconds"] > 0]))))
    t = pd.DataFrame(rows)
    try:
        runs = D.runs()
        ex = runs[(runs["experiment"] == "E1_main") & (runs["method"] == "ga_exact") & (runs["n_exact"] > 0)]
        per = (ex["charged_solve_s"] / ex["n_exact"]).groupby(ex["network"]).median()
        budget = runs[runs["experiment"] == "E1_main"].groupby(["network", "n"])["budget"].max()
        ext = []
        for (net, n), B in budget.items():
            ext.append(dict(scenario_id="(extrapolated)", network=net, n=int(n), states=float(2 ** int(n)),
                            solve_core_hours=float(2 ** int(n) * per.get(net, np.nan) / 3600),
                            median_solve_s=float(per.get(net, np.nan)), heuristic_budget=float(B)))
        t = pd.concat([t, pd.DataFrame(ext)], ignore_index=True)
        if rows:
            # calibration of the extrapolation where tables were actually solved
            mt = pd.DataFrame(rows)
            ratio = ((mt["solve_core_hours"] * 3600 / mt["states"]).groupby(mt["network"]).median() / per).dropna()
            if len(ratio):
                t["measured_over_extrapolated"] = t["network"].map(ratio).where(t["scenario_id"] == "(extrapolated)")
                rng = (f"{ratio.min():.1f}" if f"{ratio.min():.1f}" == f"{ratio.max():.1f}"
                       else f"{ratio.min():.1f} to {ratio.max():.1f}")
                note = (f" Where tables were solved ({', '.join(ratio.index)}), the measured cost per state was {rng} "
                        "times the extrapolation (cold solves at the reference tolerance vs solves inside the "
                        "heuristic runs), so the extrapolated values are optimistic.")
    except FileNotFoundError:
        pass
    if t.empty:
        return W.done(name, "skipped (no tables)")
    disp = pd.DataFrame({"Network": [net_label(a, b) for a, b in zip(t["network"], t["n"])],
                         "Scenario": t["scenario_id"].map(lambda s: latex_escape(s.replace("TE_", ""))),
                         "States $2^n$": t["states"].map(lambda v: f"{v:.3g}"),
                         "Solve time (core-h)": t["solve_core_hours"].map(lambda v: f"{v:.3g}"),
                         "Heuristic budget (solves)": t.get("heuristic_budget", pd.Series(np.nan, index=t.index)).map(
                             lambda v: fmt_num(v, 0))})
    W.table(t, name, "Cost of the exact approach: all 2^n repair states solved (needed by dynamic programming and "
                     "enumeration), measured for the solved tables and extrapolated with the median cluster solve time "
                     "for the other instance sizes, against the heuristics' exact-solve budgets." + note,
            "reference/*_table.npz, analysis/runs_all.csv", tabular(disp.reset_index(drop=True), align="llrrr",
                                                                    header=list(disp.columns)))
    W.done(name, "written")


def make_all_v2(results_dir: Path, figures_dir: Path, tables_dir: Path, processed_dir: Path, reference_dir: Path):
    """v1 items (equal-budget design E1 + R1, corrected certified rates, both wall-clock studies) + v2 items."""
    status = P.make_all(results_dir, figures_dir, tables_dir, processed_dir, reference_dir)
    fi1 = pd.read_csv(Path(figures_dir) / "figure_index.csv")
    ti1 = pd.read_csv(Path(tables_dir) / "table_index.csv")
    W = Writer(figures_dir, tables_dir)
    D = Data(results_dir, processed_dir, reference_dir)
    items = [fig_lambda_exact_decision, fig_lambda_search, fig_modelling_approaches, fig_equal_wallclock_r5,
             tab_lambda_thresholds, tab_lambda_decision, tab_modelling_approaches, tab_mip_diagnostics, tab_primary,
             tab_proposed_vs_all, tab_regression, tab_exact_cost]
    for it in items:
        try:
            it(W, D)
        except FileNotFoundError as e:
            W.done(it.__name__, "skipped (missing input: "
                   f"{Path(str(e.filename or (e.args[0] if e.args else '?'))).name})")
        except Exception as e:  # noqa: BLE001 - one broken item never blocks the others
            import traceback
            traceback.print_exc()
            W.done(it.__name__, f"error: {type(e).__name__}: {e}")
    # merge the indexes of both writers (the second write_indexes() only knows the v2 items)
    st2 = W.write_indexes()
    fi = pd.concat([fi1, pd.read_csv(Path(figures_dir) / "figure_index.csv")], ignore_index=True)
    ti = pd.concat([ti1, pd.read_csv(Path(tables_dir) / "table_index.csv")], ignore_index=True)
    fi.to_csv(Path(figures_dir) / "figure_index.csv", index=False)
    ti.to_csv(Path(tables_dir) / "table_index.csv", index=False)
    return pd.concat([status, st2], ignore_index=True)
