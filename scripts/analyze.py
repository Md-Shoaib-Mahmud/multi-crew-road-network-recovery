"""v2 analysis: the 14,184 v1 runs and the v2 revision runs together, with the corrected reference values and the
pre-registered stratified tests (docs/PREREGISTRATION_v2.md). Works on partial results.

    python scripts/analyze.py [--v1-runs <v1 results>/runs] [--v2-runs <results>/runs] [--out <results>/analysis]

Inputs
  v1 runs   <UE_PREVIOUS_OUTPUTS>/results/runs, restricted to the v1 plan (plan_full.csv; 14,184 runs)
  v2 runs   <results>/runs, restricted to plan_revision.csv
  certified optima  <results>/reference/certified_optima.csv (v1 Sioux Falls + v2 Anaheim n = 20, K = 1; written by the
            references stage) and <results>/lambda/certified_optima_lambda.csv (exact optima under other penalties)
Outputs (<results>/analysis/), descriptive and inferential statistics only (no conclusions are written):
  runs_all.csv, references.csv, manifest.json, missing_runs_v1.csv, missing_runs_v2.csv
  summary_<design>.csv                    gap statistics per (network, n, K, method[, variant])
  certified_attainment.csv, certified_attainment_by_instance_group.csv   corrected rates (tolerance config.CERT_RTOL)
  primary_hypotheses.csv                  H1-H4, stratified signed-rank across instances, Holm over the family
  secondary_comparisons.csv               proposed (and greedy-seeded proposed) vs every method, same statistics
  tests_equal_budget_per_instance.csv     v1-style Wilcoxon per instance (paired by seed), Holm within network
  ranks_equal_budget.csv, friedman_equal_budget.csv
  modelling_approaches.csv                exact / MIP / rules / greedy / metaheuristics side by side (professor)
  mip_diagnostics.csv                     MIP status, optimality gap, solve time, separable-approximation error
  wallclock_summary.csv, wallclock_tests.csv, wallclock_shared_vs_exclusive.csv
  lambda_search_summary.csv, lambda_rank_stability.csv, lambda_comparisons.csv
  sa_tuning.csv, control_signal.csv, control_summary.csv
  anytime_at.csv, solves_to_target_summary.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ue_recovery import analysis as A  # noqa: E402
from ue_recovery import stats_v2 as S  # noqa: E402
from ue_recovery.config import PREVIOUS_RESULTS, RESULTS_DIR, V1_PROFILE, V1_RUNS_EXPECTED  # noqa: E402
from ue_recovery.plans import (DISCONNECTING_SCENARIOS, MAIN, R1_DETERMINISTIC, R1_STOCHASTIC,  # noqa: E402
                               R2_DETERMINISTIC, R2_STOCHASTIC, R5_METHODS)

PROPOSED = "ga_gnn_adaptive"
PROPOSED_GS = "ga_gnn_adaptive_gs"
EQUAL_BUDGET = ["E1_main", "R1_baselines"]
EB_METHODS = MAIN + R1_STOCHASTIC + R1_DETERMINISTIC
NETS = ["SiouxFalls", "Anaheim", "ChicagoSketch"]
# Pre-registered primary hypotheses (docs/PREREGISTRATION_v2.md). Each is tested per network listed, with the
# stratified signed-rank test on the paired gap differences (instances = strata, seeds = pairs); Holm over all rows.
PRIMARY = [
    ("H1", "proposed vs tuned exact GA at an equal exact-solve budget", EQUAL_BUDGET, NETS, PROPOSED, "ga_exact_p10"),
    ("H2", "proposed vs tuned exact GA at equal wall-clock, exclusive nodes", ["R5_wallclock_exclusive"],
     ["ChicagoSketch"], PROPOSED, "ga_exact_p10"),
    ("H3", "adaptive control + online fine-tuning vs fixed screening without fine-tuning, equal budget",
     EQUAL_BUDGET, ["Anaheim", "ChicagoSketch"], PROPOSED, "ga_gnn_fixed_noft"),
    ("H4", "greedy-seeded proposed vs greedy + SA local search, equal budget", EQUAL_BUDGET,
     ["Anaheim", "ChicagoSketch"], PROPOSED_GS, "greedy_ratio_sa"),
]
APPROACH = {  # modelling approach of every method (professor's feedback: exact MIP/MPEC, priority rules, ...)
    "rule_flow_ratio": "priority rule", "rule_flow": "priority rule", "rule_spt": "priority rule",
    "rule_betweenness": "priority rule", "rule_closed_first_spt": "priority rule",
    "rule_wspt_ue": "separable model: WSPT rule", "mip_wct_ue": "separable model: exact MIP",
    "greedy_dtstt": "greedy (exact UE)", "greedy_ratio": "greedy (exact UE)",
    "greedy_ratio_sa": "greedy + local search (exact UE)", "sa_exact": "metaheuristic (exact UE)",
    "ga_exact": "metaheuristic (exact UE)", "ga_exact_p10": "metaheuristic (exact UE)",
    "ga_exact_p10_gs": "metaheuristic (exact UE), greedy-seeded", "ga_gnn_surrogate_only": "surrogate only",
    "ga_tree_fixed": "surrogate-screened metaheuristic", "ga_gnn_fixed_noft": "surrogate-screened metaheuristic",
    "ga_gnn_adaptive": "surrogate-screened metaheuristic (proposed)",
    "ga_gnn_adaptive_gs": "surrogate-screened metaheuristic (proposed, greedy-seeded)",
}


def select_plan(runs: pd.DataFrame, plan_file: Path, tag: str, out: Path):
    """Keep exactly the runs of a plan; write the planned runs without a result."""
    if not plan_file.exists():
        print(f"note: {plan_file} not found; all {tag} runs are used")
        return runs, None, None
    plan = pd.read_csv(plan_file)
    plan["variant"] = plan["variant"].fillna("") if "variant" in plan else ""
    if "penalty_factor" not in plan:
        plan["penalty_factor"] = np.nan
    key = ["experiment", "network", "scenario_id", "method", "variant", "K", "seed", "budget"]
    for d in (plan, runs):
        d["budget"] = pd.to_numeric(d["budget"], errors="coerce")
    pk = set(map(tuple, plan[key].astype(str).to_numpy()))
    rk = runs[key].astype(str).apply(tuple, axis=1)
    sel = rk.isin(pk)
    missing = plan[~plan[key].astype(str).apply(tuple, axis=1).isin(set(rk[sel]))]
    missing.to_csv(out / f"missing_runs_{tag}.csv", index=False)
    print(f"{tag}: {int(sel.sum())} of {len(runs)} runs in plan {plan_file.name}; {len(missing)} planned runs missing")
    return runs[sel].copy(), len(pk), len(missing)


def load_certified():
    frames = []
    for p in (RESULTS_DIR / "reference" / "certified_optima.csv", RESULTS_DIR / "lambda" / "certified_optima_lambda.csv"):
        if p.exists():
            c = pd.read_csv(p)
            c["certified_source"] = p.name
            frames.append(c)
    return pd.concat(frames, ignore_index=True) if frames else None


def summarize(df, by):
    g = df.groupby(by, dropna=False)
    return g.agg(runs=("gap_pct", "size"), gap_mean=("gap_pct", "mean"), gap_median=("gap_pct", "median"),
                 gap_p90=("gap_pct", lambda x: float(np.quantile(x, 0.9))), gap_max=("gap_pct", "max"),
                 attained=("attained_reference", "mean"), hit_1=("gap_pct", lambda x: float(np.mean(x <= 1.0))),
                 n_exact_mean=("n_exact", "mean"), total_s_mean=("total_s", "mean"),
                 overhead_s_mean=("overhead_s", "mean"), wall_s_mean=("wall_s", "mean")).reset_index()


def comparisons(df, pairs, strata=("network", "scenario_id", "K")):
    rows = []
    for net, g in df.groupby("network"):
        for a, b in pairs:
            if a in set(g["method"]) and b in set(g["method"]):
                r = S.compare(g, a, b, strata=strata)
                rows.append(dict(network=net, **r))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1-runs", default=str(PREVIOUS_RESULTS / "runs"))
    ap.add_argument("--v2-runs", default=str(RESULTS_DIR / "runs"))
    ap.add_argument("--v2-plan", default="revision", help="v2 plan name (plan_<name>.csv); 'revision_smoke' for tests")
    ap.add_argument("--out", default=str(RESULTS_DIR / "analysis"))
    ap.add_argument("--no-v1", action="store_true", help="analyse the v2 runs only")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ load and select
    frames, anyt_frames, ctrl_frames, trace_frames, manifest = [], [], [], [], {}
    if not args.no_v1:
        v1_dir = Path(args.v1_runs)
        if not v1_dir.exists():
            raise SystemExit(f"v1 runs not found at {v1_dir}: set UE_PREVIOUS_OUTPUTS (README step 3) or use --no-v1")
        r1, a1, t1, c1 = A.load_runs(v1_dir, source="v1", experiments={"E1_main", "E2_ablation", "E3_params",
                                                                       "E4_wallclock", "E5_reference"})
        r1, planned1, missing1 = select_plan(r1, v1_dir / f"plan_{V1_PROFILE}.csv", "v1", out)
        manifest.update(v1_runs=int(len(r1)), v1_planned=planned1, v1_missing=missing1,
                        v1_complete=bool(len(r1) == V1_RUNS_EXPECTED))
        frames.append(r1)
        anyt_frames.append(a1)
        ctrl_frames.append(c1)
        trace_frames.append(t1)
    v2_dir = Path(args.v2_runs)
    if v2_dir.exists():
        r2, a2, t2, c2 = A.load_runs(v2_dir, source="v2")
        r2 = r2[r2["experiment"] != "smoke"] if len(r2) else r2
        if len(r2):
            r2, planned2, missing2 = select_plan(r2, v2_dir / f"plan_{args.v2_plan}.csv", "v2", out)
            manifest.update(v2_runs=int(len(r2)), v2_planned=planned2, v2_missing=missing2)
            frames.append(r2)
            anyt_frames.append(a2)
            ctrl_frames.append(c2)
            trace_frames.append(t2)
    if not frames or sum(len(f) for f in frames) == 0:
        print("no runs found")
        return
    runs = pd.concat(frames, ignore_index=True)
    anyt = pd.concat([a for a in anyt_frames if len(a)], ignore_index=True) if any(len(a) for a in anyt_frames) \
        else pd.DataFrame()
    ctrl = pd.concat([c for c in ctrl_frames if len(c)], ignore_index=True) if any(len(c) for c in ctrl_frames) \
        else pd.DataFrame()

    # ------------------------------------------------------------------ references and gaps
    cert = load_certified()
    refs = A.references(runs, cert)
    df = A.add_gaps(runs, refs)
    df["K"] = df["K"].astype(int)
    df["approach"] = df["method"].map(APPROACH).fillna("other / ablation")
    df.to_csv(out / "runs_all.csv", index=False)
    refs.to_csv(out / "references.csv", index=False)
    manifest.update(n_runs=int(len(df)), experiments=df.groupby("experiment").size().to_dict(),
                    certified_instances=int((refs["reference_type"] == "certified_optimum").sum()),
                    best_known_instances=int((refs["reference_type"] == "best_known").sum()),
                    penalty_factors=sorted(float(x) for x in df["penalty_factor"].dropna().unique()))

    eb = df[df["experiment"].isin(EQUAL_BUDGET) & df["method"].isin(EB_METHODS)]
    for name, d, by in [("equal_budget", eb, ["network", "n", "K", "method"]),
                        ("E2_ablation", df[df["experiment"] == "E2_ablation"], ["network", "n", "K", "method"]),
                        ("E3_params", df[df["experiment"] == "E3_params"], ["network", "n", "K", "method", "variant"]),
                        ("E5_reference", df[df["experiment"] == "E5_reference"], ["network", "n", "K", "method"])]:
        if len(d):
            summarize(d, by).to_csv(out / f"summary_{name}.csv", index=False)

    # ------------------------------------------------------------------ certified attainment (corrected)
    cert_runs = eb[eb["reference_type"] == "certified_optimum"]
    if len(cert_runs):
        (cert_runs.groupby("method").agg(runs=("gap_pct", "size"), instances=("scenario_id", "nunique"),
                                        attainment=("attained_reference", "mean"), gap_mean=("gap_pct", "mean"),
                                        gap_max=("gap_pct", "max")).reset_index()
         .sort_values("attainment", ascending=False).to_csv(out / "certified_attainment.csv", index=False))
        (cert_runs.groupby(["network", "n", "K", "method"]).agg(runs=("gap_pct", "size"),
                                                               attainment=("attained_reference", "mean"))
         .reset_index().to_csv(out / "certified_attainment_by_instance_group.csv", index=False))

    # ------------------------------------------------------------------ primary hypotheses
    rows = []
    for hid, desc, exps, nets, a, b in PRIMARY:
        d = df[df["experiment"].isin(exps)]
        for net in nets:
            g = d[d["network"] == net]
            if a in set(g["method"]) and b in set(g["method"]):
                rows.append(dict(hypothesis=hid, description=desc, network=net, **S.compare(g, a, b)))
            else:
                rows.append(dict(hypothesis=hid, description=desc, network=net, method_a=a, method_b=b,
                                 instances=0, z=np.nan, p=np.nan))
    prim = pd.DataFrame(rows)
    prim["p_holm_family"] = S.holm(prim["p"].to_numpy())
    prim["direction"] = np.where(prim["z"] < 0, "a lower gap", np.where(prim["z"] > 0, "a higher gap", "none"))
    # pre-registered decision rule on the Holm-adjusted p and the CI of the probability of superiority
    prim["decision"] = [S.decide(r, p_key="p_holm_family") for r in prim.to_dict("records")]
    prim.to_csv(out / "primary_hypotheses.csv", index=False)

    # ------------------------------------------------------------------ secondary comparisons (equal budget)
    pairs = [(PROPOSED, m) for m in EB_METHODS if m != PROPOSED] + \
            [(PROPOSED_GS, m) for m in EB_METHODS if m not in (PROPOSED_GS,)] + \
            [("ga_exact_p10_gs", "ga_exact_p10"), ("ga_exact_p10", "ga_exact"), ("greedy_ratio_sa", "greedy_ratio"),
             ("mip_wct_ue", "rule_wspt_ue"), ("mip_wct_ue", "greedy_ratio")]
    sec = comparisons(eb, pairs)
    if len(sec):
        sec["p_holm_network"] = np.nan
        for _, idx in sec.groupby("network").groups.items():
            sec.loc[idx, "p_holm_network"] = S.holm(sec.loc[idx, "p"].to_numpy())
        sec["decision"] = [S.decide(r, p_key="p_holm_network") for r in sec.to_dict("records")]
        sec.to_csv(out / "secondary_comparisons.csv", index=False)
    # v1-style per-instance tests and Friedman ranks on the combined equal-budget design
    ebt = eb.assign(experiment="equal_budget")
    others = [m for m in EB_METHODS if m != PROPOSED]
    A.per_instance_tests(ebt, PROPOSED, others, experiment="equal_budget").to_csv(
        out / "tests_equal_budget_per_instance.csv", index=False)
    fr, rk = A.friedman(ebt, [PROPOSED] + others, experiment="equal_budget")
    fr.to_csv(out / "friedman_equal_budget.csv", index=False)
    rk.to_csv(out / "ranks_equal_budget.csv", index=False)
    # v1 ablation (E2) and v1 equal wall-clock (E4): v1-style tests on the corrected references, plus stratified
    from ue_recovery.plans import ABLATION
    for exp, meths in (("E2_ablation", [m for m in ABLATION if m != PROPOSED]), ("E4_wallclock", None)):
        d = df[df["experiment"] == exp]
        if d.empty or PROPOSED not in set(d["method"]):
            continue
        meths = meths or sorted(set(d["method"]) - {PROPOSED})
        A.per_instance_tests(d, PROPOSED, meths, experiment=exp).to_csv(out / f"tests_{exp}_per_instance.csv",
                                                                        index=False)
        A.aggregate_tests(d, PROPOSED, meths, experiment=exp).to_csv(out / f"tests_{exp}_aggregate.csv", index=False)
        comparisons(d, [(PROPOSED, m) for m in meths]).to_csv(out / f"stratified_{exp}.csv", index=False)
        if exp == "E2_ablation":
            fr2, rk2 = A.friedman(d, [PROPOSED] + meths, experiment=exp)
            fr2.to_csv(out / f"friedman_{exp}.csv", index=False)
            rk2.to_csv(out / f"ranks_{exp}.csv", index=False)

    # ------------------------------------------------------------------ modelling approaches (professor)
    ma = eb.groupby(["network", "approach", "method"]).agg(
        instances=("scenario_id", lambda x: x.nunique()), runs=("gap_pct", "size"), gap_mean=("gap_pct", "mean"),
        gap_median=("gap_pct", "median"), attained=("attained_reference", "mean"), n_exact_mean=("n_exact", "mean"),
        total_s_mean=("total_s", "mean")).reset_index()
    ma.to_csv(out / "modelling_approaches.csv", index=False)
    mip = df[df["method"].isin(["mip_wct_ue", "rule_wspt_ue"])]
    if len(mip):
        cols = [c for c in ["experiment", "network", "scenario_id", "n", "K", "penalty_factor", "method", "best_loss",
                            "gap_pct", "n_exact", "overhead_s", "mip_status", "mip_gap", "mip_seconds", "mip_vars",
                            "additivity_error", "n_negative_weights", "separable_objective"] if c in mip]
        mip[cols].to_csv(out / "mip_diagnostics.csv", index=False)

    # ------------------------------------------------------------------ equal wall-clock (v1 shared, v2 exclusive)
    wc = df[df["experiment"].isin(["E4_wallclock", "R5_wallclock_exclusive"])]
    if len(wc):
        summarize(wc, ["experiment", "network", "n", "K", "method"]).to_csv(out / "wallclock_summary.csv",
                                                                           index=False)
        rows = []
        for exp, g in wc.groupby("experiment"):
            ms = set(g["method"])
            for a in (PROPOSED, PROPOSED_GS):
                if a not in ms:
                    continue
                for b in sorted(ms - {a}):
                    for net, gg in g.groupby("network"):
                        if a in set(gg["method"]) and b in set(gg["method"]):
                            rows.append(dict(experiment=exp, network=net, **S.compare(gg, a, b)))
        wt = pd.DataFrame(rows)
        if len(wt):
            wt["p_holm_experiment_network"] = np.nan
            for _, idx in wt.groupby(["experiment", "network"]).groups.items():
                wt.loc[idx, "p_holm_experiment_network"] = S.holm(wt.loc[idx, "p"].to_numpy())
            wt.to_csv(out / "wallclock_tests.csv", index=False)
        both = wc.groupby(["network", "scenario_id", "method", "experiment"])["gap_pct"].mean().unstack("experiment")
        if {"E4_wallclock", "R5_wallclock_exclusive"} <= set(both.columns):
            both.reset_index().to_csv(out / "wallclock_shared_vs_exclusive.csv", index=False)

    # ------------------------------------------------------------------ lambda: search sensitivity (R2)
    lam = df[df["experiment"] == "R2_lambda"]
    if len(lam):
        seeds = {"SiouxFalls": set(range(20)), "Anaheim": set(range(10)), "ChicagoSketch": set(range(10))}
        dis = {s for v in DISCONNECTING_SCENARIOS.values() for s in v}
        base = eb[eb["scenario_id"].isin(dis) & (eb["K"] == 2) & eb["method"].isin(R2_STOCHASTIC + R2_DETERMINISTIC)]
        base = base[[s in seeds[n] or m in R2_DETERMINISTIC for s, n, m in zip(base["seed"], base["network"],
                                                                                 base["method"])]]
        lam_all = pd.concat([lam, base.assign(experiment="R2_lambda", variant="kappa=50")], ignore_index=True)
        summarize(lam_all, ["network", "scenario_id", "penalty_factor", "method"]).to_csv(
            out / "lambda_search_summary.csv", index=False)
        rows = []
        for sid, g in lam_all.groupby("scenario_id"):
            mean_gap = g.groupby(["penalty_factor", "method"])["gap_pct"].mean().unstack("method").dropna(axis=1)
            if mean_gap.shape[0] >= 2 and mean_gap.shape[1] >= 2:
                ranks = mean_gap.rank(axis=1, method="average")
                rows.append(dict(scenario_id=sid, network=g["network"].iloc[0], penalty_factors=mean_gap.shape[0],
                                 methods=mean_gap.shape[1], kendall_w=S.kendall_w(ranks.to_numpy()),
                                 best_method_by_factor=json.dumps({f"{k:g}": v for k, v in
                                                                   mean_gap.idxmin(axis=1).items()})))
        pd.DataFrame(rows).to_csv(out / "lambda_rank_stability.csv", index=False)
        rows = []
        for pf, g in lam_all.groupby("penalty_factor"):
            for b in sorted(set(g["method"]) - {PROPOSED}):
                if PROPOSED in set(g["method"]):
                    rows.append(dict(penalty_factor=pf, **S.compare(g, PROPOSED, b)))
        pd.DataFrame(rows).to_csv(out / "lambda_comparisons.csv", index=False)

    # ------------------------------------------------------------------ R3: SA tuning, control signal
    sat = df[df["experiment"] == "R3_sa_tuning"]
    if len(sat):
        inst = set(zip(sat["scenario_id"], sat["K"]))
        ref = eb[(eb["method"] == "sa_exact") & eb["seed"].isin(range(10))]
        ref = ref[[(s, k) in inst for s, k in zip(ref["scenario_id"], ref["K"])]].assign(variant="default (v1 E1)")
        both = pd.concat([sat, ref], ignore_index=True)
        rows = []
        for v, g in both.groupby("variant"):
            row = dict(variant=v, runs=len(g), gap_mean=g["gap_pct"].mean(), gap_median=g["gap_pct"].median())
            if v != "default (v1 E1)":
                x = pd.concat([g.assign(method="variant"), ref.assign(method="default")])
                row.update(S.compare(x, "variant", "default"))
            rows.append(row)
        pd.DataFrame(rows).to_csv(out / "sa_tuning.csv", index=False)
    cs = df[df["experiment"] == "R3_control_signal"]
    if len(cs):
        e2 = df[(df["experiment"] == "E2_ablation") & df["method"].isin([PROPOSED, "ga_gnn_fixed"])]
        x = pd.concat([cs, e2], ignore_index=True)
        comparisons(x, [("ga_gnn_adaptive_novel", PROPOSED), ("ga_gnn_adaptive_novel", "ga_gnn_fixed")]).to_csv(
            out / "control_signal.csv", index=False)
    if len(ctrl):
        ctrl.to_csv(out / "control_summary.csv", index=False)
    traces = pd.concat([t for t in trace_frames if len(t)], ignore_index=True) if any(len(t) for t in trace_frames) \
        else pd.DataFrame()
    if len(traces):
        traces.to_csv(out / "control_traces.csv.gz", index=False)

    # ------------------------------------------------------------------ anytime (equal budget; R1 shown as E1)
    if len(anyt):
        anyt["budget"] = pd.to_numeric(anyt["budget"], errors="coerce")
        keep = eb[A.RUN_KEY].copy()
        keep["budget"] = pd.to_numeric(keep["budget"], errors="coerce")
        an = anyt.merge(keep.drop_duplicates(), on=A.RUN_KEY, how="inner")
        if len(an):
            # the equal-budget design (E1 + R1, disjoint method sets) is labelled E1_main for the anytime outputs
            an = an.assign(experiment="E1_main")
            eb = eb.assign(experiment="E1_main")
            A.anytime_at(an, eb).to_csv(out / "anytime_at.csv", index=False)
            st = A.solves_to_target(an, eb)
            st.groupby(["experiment", "network", "n", "K", "method", "variant", "target_pct"]).agg(
                reach_rate=("reached", "mean"), n_exact_median=("n_exact", "median"),
                total_s_median=("total_s", "median")).reset_index().to_csv(out / "solves_to_target_summary.csv",
                                                                           index=False)
            an.to_csv(out / "anytime.csv.gz", index=False)

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(json.dumps(manifest, indent=2, default=str))
    print("primary hypotheses:")
    print(prim[["hypothesis", "network", "method_a", "method_b", "instances", "z", "p_holm_family",
                "boot_ps", "boot_ps_ci_low", "boot_ps_ci_high", "boot_mean_diff", "decision"]].to_string(index=False)
          if "boot_mean_diff" in prim else prim.to_string(index=False))


if __name__ == "__main__":
    main()
