"""Collection, reference values, gaps, anytime metrics and statistical tests of the experiment results.

Nothing here interprets results; it produces tables (CSV) that a separate analysis step can discuss.

Reference value of an instance (network, scenario, K):
  * the certified optimum (results/reference/certified_optima.csv, certified_optimal == True) when available;
  * otherwise the best exact loss found by any analysed run of any experiment (best-known, BK); scripts/analyze.py
    analyses the runs of the chosen plan (results/runs/plan_<profile>.csv).
  gap% = 100 * (loss - reference) / reference. The reference type is stored with every gap.

Statistics (all two-sided, alpha chosen by the reader):
  * per instance: Wilcoxon signed-rank test between two stochastic methods paired by seed (common random numbers:
    same initial population per seed); matched-pairs rank-biserial correlation as effect size; Vargha-Delaney A12
    (probability that method A attains a lower loss than method B, ties count one half);
  * across instances: Wilcoxon signed-rank on per-instance median gaps; Friedman test over methods with instances
    as blocks and average ranks; Holm correction within each family of comparisons.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RUN_COLS = ["experiment", "network", "scenario_id", "damage_type", "n", "K", "method", "variant", "seed", "budget",
            "max_seconds", "best_loss", "best_loss_veh_h_days", "n_exact", "charged_solve_s", "overhead_s", "total_s",
            "wall_s", "generations", "n_candidates", "n_exact_schedules", "tstt0", "penalty_factor",
            "penalty_per_trip", "oracle_tol", "loss_congestion", "loss_unmet_penalty", "unmet_trip_days", "makespan",
            "max_state_gap", "role"]
RUN_KEY = ["experiment", "network", "scenario_id", "n", "K", "method", "variant", "seed", "budget"]
# v2: an instance is (network, scenario, K) under one objective (penalty factor); runs under different penalty
# factors (lambda experiment R2) are different instances with their own reference values
INSTANCE = ["network", "scenario_id", "K", "penalty_factor"]
EXTRA_FIELDS = ("final_rho", "n_finetunes", "sur_feature_s", "sur_inference_s", "sur_finetune_s", "n_state_predictions",
                "stopped_idle", "n_exact_construction", "n_exact_init", "additivity_error", "n_negative_weights",
                "separable_objective", "mip_status", "mip_gap", "mip_seconds", "mip_vars")
TRACE_BINS = 40          # control traces: share of the exact-solve budget used, binned
CONTROL_COLS = ["rho", "tau", "u"]


# ---------------------------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------------------------
def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def _run_control(key: dict, gen_log: list, n_bins: int = TRACE_BINS):
    """Per-run control summary and per-run binned control trace (mean of rho, tau, u per bin of n_exact / budget).
    Equivalent to aggregating the full per-generation log, but O(bins) memory per run."""
    if not gen_log:
        return None, []
    gens = np.array([_num(g.get("gen")) for g in gen_log])
    vals = {c: np.array([_num(g.get(c)) for g in gen_log]) for c in CONTROL_COLS}
    nft = np.array([_num(g.get("n_finetunes")) for g in gen_log])
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        summary = dict(key, generations=float(np.nanmax(gens)) if np.isfinite(gens).any() else np.nan,
                       rho_final=float(vals["rho"][-1]), rho_mean=float(np.nanmean(vals["rho"])),
                       tau_mean=float(np.nanmean(vals["tau"])), tau_median=float(np.nanmedian(vals["tau"])),
                       u_median=float(np.nanmedian(vals["u"])),
                       n_finetunes=float(np.nanmax(nft)) if np.isfinite(nft).any() else np.nan)
    trace = []
    budget = _num(key.get("budget"))
    if budget and budget > 0:
        ne = np.array([_num(g.get("n_exact")) for g in gen_log])
        b = np.minimum((np.clip(ne / budget, 0, 1) * n_bins).astype(int), n_bins - 1)
        u = np.minimum(vals["u"], 10.0)
        for k in np.unique(b[np.isfinite(ne)]):
            m = b == k
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                trace.append(dict(key, bin=int(k), rho=float(np.nanmean(vals["rho"][m])),
                                  tau=float(np.nanmean(vals["tau"][m])), u=float(np.nanmean(u[m]))))
    return summary, trace


def load_runs(runs_dir: Path, keep_genlog: bool = False, n_bins: int = TRACE_BINS, return_info: bool = False,
              source: str = "", experiments=None):
    """Read every <runs>/**/*.jsonl file (error logs and folders starting with '_' are skipped).

    Returns (runs, anytime, traces, control[, info]):
      runs     one row per run;
      anytime  best-so-far trace (n_exact, total_s, best) of every run;
      traces   per-run control trace binned by the share of the exact-solve budget used (rho, tau, u);
      control  per-run control summary (generations, final/mean rho, mean/median tau, median u, fine-tunes);
      info     dict(files, duplicates_dropped, genlog=<full per-generation log if keep_genlog else None>).
    Memory grows with the number of runs, not with the number of generations, so the full HPC profile (about 14,000
    runs and millions of generations) is analysed on an ordinary node. A run that was logged twice (only possible
    after an interrupted, overlapping resubmission) is counted once; the number of dropped duplicates is reported.
    """
    rows, any_rows, trace_rows, ctrl_rows, gen_rows = [], [], [], [], []
    n_files = 0
    n_dup = 0
    seen = set()
    runs_dir = Path(runs_dir)
    for p in sorted(runs_dir.rglob("*.jsonl")):
        if p.name.endswith(".errors.jsonl") or any(part.startswith("_") for part in p.relative_to(runs_dir).parts):
            continue      # error logs, progress logs and superseded runs (folders starting with "_") are not results
        if experiments is not None and p.relative_to(runs_dir).parts[0] not in experiments:
            continue      # v2: only the requested experiment folders
        n_files += 1
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue      # a line still being written by a running job
                key = {k: r.get(k) for k in RUN_KEY}
                key["variant"] = key["variant"] or ""
                dkey = tuple(str(key[k]) for k in RUN_KEY) + (str(r.get("max_seconds")),)
                if dkey in seen:
                    n_dup += 1        # logged twice (overlapping resubmission): keep the first record only
                    continue
                seen.add(dkey)
                row = {c: r.get(c) for c in RUN_COLS}
                row["source"] = source
                ex = r.get("extra") or {}
                for k in EXTRA_FIELDS:
                    row[k] = ex.get(k)
                row["best_crews"] = json.dumps(r.get("best_crews"))
                if ex.get("recheck"):
                    row["recheck"] = json.dumps(ex["recheck"])
                rows.append(row)
                kt = tuple(key[k] for k in RUN_KEY)
                for a, t, b in r.get("anytime") or []:
                    any_rows.append(kt + (a, t, b))
                gl = r.get("gen_log") or []
                if gl and "rho" in gl[0]:
                    summ, tr = _run_control(key, gl, n_bins)
                    if summ is not None:
                        ctrl_rows.append(summ)
                    trace_rows.extend(tr)
                if keep_genlog:
                    for g in gl:
                        gen_rows.append(dict(key, **g))
    runs = pd.DataFrame(rows)
    anytime = pd.DataFrame(any_rows, columns=RUN_KEY + ["n_exact", "total_s", "best"])
    traces = pd.DataFrame(trace_rows)
    control = pd.DataFrame(ctrl_rows)
    if len(runs):
        runs["variant"] = runs["variant"].fillna("")
        # v2: several penalty factors may be present (R2); every reference value and gap is computed per penalty
        # factor (INSTANCE), so runs under different objectives are never compared with each other
        runs["penalty_factor"] = pd.to_numeric(runs["penalty_factor"], errors="coerce").round(9)
    if n_dup:
        print(f"WARNING: {n_dup} duplicate run record(s) (same job key) found; the first record of each is kept")
    for d in (anytime, traces, control):
        if len(d):
            d["variant"] = d["variant"].fillna("")
    info = dict(files=n_files, duplicates_dropped=n_dup, genlog=pd.DataFrame(gen_rows) if keep_genlog else None)
    if return_info:
        return runs, anytime, traces, control, info
    return runs, anytime, traces, control


def instance_key(df):
    return list(zip(df["network"], df["scenario_id"], df["K"]))


def references(runs: pd.DataFrame, certified: pd.DataFrame | None, rtol: float | None = None) -> pd.DataFrame:
    """Reference value per instance (network, scenario, K, penalty factor): the certified optimum computed under the
    same penalty if one exists, else the best loss among the analysed runs of that instance (best-known).

    v2 corrections (v1 assessment 2.2):
      * certified optima are matched by penalty (an optimum computed under another penalty is never used);
      * a run is "below" a certified optimum only if it is lower by more than rtol (default config.CERT_RTOL =
        1e-7, two orders of magnitude above the equilibrium precision). v1 used 1e-9 here (and 1e-11 for the
        attainment rate), which flagged runs that had found exactly the optimal schedule as conflicts, because the
        cluster values the same schedule about 1e-9 differently from the laptop that computed the tables. A genuine
        evaluator inconsistency (lower by more than rtol) still raises.
    """
    from .config import CERT_RTOL
    rtol = CERT_RTOL if rtol is None else rtol
    runs = runs.copy()
    if "penalty_factor" not in runs:
        runs["penalty_factor"] = np.nan
    bk = runs.groupby(INSTANCE, dropna=False)["best_loss"].min().rename("best_known").reset_index()
    bk["optimum"] = np.nan
    bk["certified_method"] = ""
    if certified is not None and len(certified):
        c = certified[certified["certified_optimal"].astype(bool)].copy()
        if "penalty_factor" not in c:
            # v1 table (no factor column): computed with the v1 default factor
            from .config import PENALTY_FACTOR
            c["penalty_factor"] = PENALTY_FACTOR
        c["penalty_factor"] = pd.to_numeric(c["penalty_factor"], errors="coerce").round(9)
        if "penalty_per_trip" in c and "penalty_per_trip" in runs:
            # consistency: the same factor must mean the same penalty per trip as in the runs (relative 1e-9)
            pr = runs.groupby(["scenario_id", "penalty_factor"])["penalty_per_trip"].first()
            for r in c.itertuples():
                key = (r.scenario_id, r.penalty_factor)
                if key in pr.index and abs(pr.loc[key] - r.penalty_per_trip) > 1e-9 * abs(r.penalty_per_trip):
                    raise AssertionError(f"certified optimum of {key} computed with another penalty per trip")
        c = c.dropna(subset=["penalty_factor"])
        c = c[["network", "scenario_id", "K", "penalty_factor", "optimum", "method"]].rename(
            columns={"optimum": "opt_c", "method": "method_c"})
        c = c.drop_duplicates(subset=INSTANCE, keep="last")
        bk = bk.merge(c, on=INSTANCE, how="left")
        has = bk["opt_c"].notna()
        bk.loc[has, "optimum"] = bk.loc[has, "opt_c"]
        bk.loc[has, "certified_method"] = bk.loc[has, "method_c"]
        bk = bk.drop(columns=["opt_c", "method_c"])
    bk["reference"] = np.where(bk["optimum"].notna(), bk["optimum"], bk["best_known"])
    bk["reference_type"] = np.where(bk["optimum"].notna(), "certified_optimum", "best_known")
    if bk["optimum"].notna().any():
        bad = bk[bk["optimum"].notna() & (bk["best_known"] < bk["optimum"] * (1 - rtol))]
        if len(bad):
            raise AssertionError(f"a run beat a certified optimum by more than rtol={rtol:g} (evaluator "
                                 f"inconsistency):\n{bad}")
        bk["best_known_minus_optimum_rel"] = (bk["best_known"] - bk["optimum"]) / bk["optimum"]
    return bk


def add_gaps(runs: pd.DataFrame, refs: pd.DataFrame, rtol: float | None = None) -> pd.DataFrame:
    """Gap to the reference in percent. Against a certified optimum, a loss within rtol (relative) of the optimum is
    the optimum (gap 0, 'attained'); v1 used an absolute 1e-9 % here (see references())."""
    from .config import CERT_RTOL
    rtol = CERT_RTOL if rtol is None else rtol
    runs = runs.copy()
    if "penalty_factor" not in runs:
        runs["penalty_factor"] = np.nan
    out = runs.merge(refs[INSTANCE + ["reference", "reference_type"]], on=INSTANCE, how="left")
    out["gap_pct"] = 100.0 * (out["best_loss"] - out["reference"]) / out["reference"]
    cert = out["reference_type"] == "certified_optimum"
    within = (out["best_loss"] - out["reference"]).abs() <= rtol * out["reference"].abs()
    out.loc[cert & within, "gap_pct"] = 0.0
    # best-known references: floating-point summation order differs by ~1e-16 relative
    out.loc[~cert & (out["gap_pct"].abs() < 1e-9), "gap_pct"] = 0.0
    out["attained_reference"] = out["gap_pct"] <= 0.0
    return out


# ---------------------------------------------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------------------------------------------
def summary_table(df: pd.DataFrame, by=("experiment", "network", "n", "K", "method", "variant")) -> pd.DataFrame:
    g = df.groupby(list(by))
    s = g.agg(runs=("gap_pct", "size"), gap_mean=("gap_pct", "mean"), gap_median=("gap_pct", "median"),
              gap_std=("gap_pct", "std"), gap_min=("gap_pct", "min"), gap_max=("gap_pct", "max"),
              hit_0p1=("gap_pct", lambda x: float(np.mean(x <= 0.1))),
              hit_1=("gap_pct", lambda x: float(np.mean(x <= 1.0))),
              n_exact_mean=("n_exact", "mean"), total_s_mean=("total_s", "mean"), overhead_s_mean=("overhead_s", "mean"),
              wall_s_mean=("wall_s", "mean"))
    return s.reset_index()


def anytime_at(anytime: pd.DataFrame, runs_gap: pd.DataFrame, fractions=(0.1, 0.25, 0.5, 0.75, 1.0)) -> pd.DataFrame:
    """Best exact loss found within b = f * budget exact solves (step function), as gap to the reference.
    Valid for every budget-limited method because none of them uses the budget to steer its search (SA cools per
    move, the GAs only stop at the budget). Runs without a budget (time-limited) are skipped."""
    keys = RUN_KEY
    anytime = anytime[anytime["budget"].notna()]
    ref = runs_gap[keys + ["reference"]].drop_duplicates()
    rows = []
    for k, g in anytime.groupby(keys, sort=False):
        g = g.sort_values("n_exact")
        B = k[-1]
        for f in fractions:
            b = f * B
            sub = g[g["n_exact"] <= b]
            rows.append(dict(zip(keys, k), fraction=f, budget_used=b,
                             best=float(sub["best"].min()) if len(sub) else np.nan))
    out = pd.DataFrame(rows).merge(ref, on=keys, how="left")
    out["gap_pct"] = 100 * (out["best"] - out["reference"]) / out["reference"]
    return out


def solves_to_target(anytime: pd.DataFrame, runs_gap: pd.DataFrame, targets=(5.0, 1.0, 0.1)) -> pd.DataFrame:
    """Exact solves (and charged seconds) until the best loss is within target% of the reference; NaN = not reached
    within the budget (right-censored; report the reach rate alongside)."""
    keys = RUN_KEY
    anytime = anytime[anytime["budget"].notna()]
    ref = runs_gap.set_index(keys)["reference"]
    rows = []
    for k, g in anytime.groupby(keys, sort=False):
        r = ref.get(k, np.nan)
        g = g.sort_values("n_exact")
        gap = 100 * (g["best"].to_numpy() - r) / r
        for t in targets:
            idx = np.flatnonzero(gap <= t + 1e-12)
            rows.append(dict(zip(keys, k), target_pct=t, reached=bool(len(idx)),
                             n_exact=float(g["n_exact"].iloc[idx[0]]) if len(idx) else np.nan,
                             total_s=float(g["total_s"].iloc[idx[0]]) if len(idx) else np.nan))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------------------------
def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    order = np.argsort(pv)
    m = len(pv)
    adj = np.empty(m)
    run = 0.0
    for i, idx in enumerate(order):
        run = max(run, (m - i) * pv[idx])
        adj[idx] = min(1.0, run)
    out[ok] = adj
    return out


def a12(x, y) -> float:
    """Vargha-Delaney A12 for minimisation: P(X < Y) + 0.5 P(X = Y)."""
    x, y = np.asarray(x), np.asarray(y)
    if len(x) == 0 or len(y) == 0:
        return np.nan
    lt = (x[:, None] < y[None, :]).sum()
    eq = (x[:, None] == y[None, :]).sum()
    return float((lt + 0.5 * eq) / (len(x) * len(y)))


def wilcoxon_paired(x, y) -> dict:
    """Two-sided Wilcoxon signed-rank on paired samples (Pratt zero handling) + matched-pairs rank-biserial r
    (positive = x lower than y). Consistent with Pratt, zero differences are ranked and enter the denominator of r
    (so ties shrink the effect size towards 0)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x - y
    n = len(d)
    if n < 2 or np.allclose(d, 0):
        return dict(n_pairs=n, n_ties=int((d == 0).sum()), p=np.nan if n < 2 else 1.0,
                    rank_biserial=np.nan if n < 2 else 0.0, median_diff=float(np.median(d)) if n else np.nan)
    try:
        res = stats.wilcoxon(x, y, zero_method="pratt", alternative="two-sided")
        p = float(res.pvalue)
    except ValueError:
        p = np.nan
    ranks = stats.rankdata(np.abs(d))
    r_plus = ranks[d > 0].sum()
    r_minus = ranks[d < 0].sum()
    rb = float((r_minus - r_plus) / ranks.sum()) if ranks.sum() > 0 else 0.0
    return dict(n_pairs=n, n_ties=int((d == 0).sum()), p=p, rank_biserial=rb, median_diff=float(np.median(d)))


def _select(df, experiment, variant=""):
    if experiment is None:
        raise ValueError("choose one experiment (runs of different experiments/budgets must not be pooled)")
    d = df[df["experiment"] == experiment]
    if variant is not None:
        d = d[d["variant"] == variant]
    return d


def per_instance_tests(df: pd.DataFrame, method_a: str, others: list, experiment: str, value="best_loss",
                       variant="", pair_on="seed") -> pd.DataFrame:
    """method_a vs each other method on every instance of one experiment, paired by seed (common random numbers:
    same initial population per seed). Deterministic methods are compared with their single value repeated, i.e. a
    one-sample signed-rank test of method_a's runs against it."""
    d = _select(df, experiment, variant)
    rows = []
    for (net, sid, K, B), g in d.groupby(["network", "scenario_id", "K", "budget"], dropna=False):
        a = g[g["method"] == method_a].set_index(pair_on)[value]
        if a.empty:
            continue
        for m in others:
            b = g[g["method"] == m]
            if b.empty:
                continue
            if a.index.has_duplicates or (len(b) > 1 and b[pair_on].duplicated().any()):
                raise ValueError(f"duplicate {pair_on} values for {net}/{sid}/K{K}: filter the data first")
            if b[pair_on].nunique() == 1 and len(b) == 1:
                bb = pd.Series(b[value].iloc[0], index=a.index)
            else:
                bb = b.set_index(pair_on)[value]
            common = a.index.intersection(bb.index)
            w = wilcoxon_paired(a.loc[common].to_numpy(), bb.loc[common].to_numpy())
            rows.append(dict(experiment=experiment, network=net, scenario_id=sid, K=K, method_a=method_a,
                             method_b=m, **w,
                             a12=a12(a.loc[common], bb.loc[common]), median_a=float(a.median()),
                             median_b=float(bb.loc[common].median())))
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = np.nan
        for _, idx in out.groupby(["network", "method_b"]).groups.items():
            out.loc[idx, "p_holm"] = holm(out.loc[idx, "p"].to_numpy())
    return out


def aggregate_tests(df: pd.DataFrame, method_a: str, others: list, experiment: str, value="gap_pct",
                    variant="") -> pd.DataFrame:
    """Across instances of one experiment: Wilcoxon on per-instance medians (blocks = instances), Holm over the
    compared methods."""
    d = _select(df, experiment, variant)
    med = d.groupby(["network", "scenario_id", "K", "method"])[value].median().unstack("method")
    rows = []
    for net, g in med.groupby(level="network"):
        for m in others:
            if m not in g or method_a not in g:
                continue
            sub = g[[method_a, m]].dropna()
            if len(sub) == 0:
                continue          # method not run on this network
            w = wilcoxon_paired(sub[method_a].to_numpy(), sub[m].to_numpy())
            rows.append(dict(experiment=experiment, network=net, method_a=method_a, method_b=m,
                             n_instances=len(sub), **w,
                             a12_instances=a12(sub[method_a], sub[m])))
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = np.nan
        for _, idx in out.groupby("network").groups.items():
            out.loc[idx, "p_holm"] = holm(out.loc[idx, "p"].to_numpy())
    return out


def friedman(df: pd.DataFrame, methods: list, experiment: str, value="gap_pct", variant="") -> tuple:
    """Friedman test per network with instances (scenario, K) of one experiment as blocks on per-instance mean
    values; average ranks (rank 1 = lowest loss)."""
    res, ranks = [], []
    d = _select(df, experiment, variant)
    for net, g in d[d["method"].isin(methods)].groupby("network"):
        tab = g.groupby(["scenario_id", "K", "method"])[value].mean().unstack("method")
        cols = [m for m in methods if m in tab]
        tab = tab[cols].dropna()
        if len(tab) < 2 or len(cols) < 3:
            continue
        st = stats.friedmanchisquare(*[tab[c].to_numpy() for c in cols])
        rk = tab.rank(axis=1, method="average").mean()
        res.append(dict(experiment=experiment, network=net, n_blocks=len(tab), n_methods=len(cols),
                        chi2=float(st.statistic), p=float(st.pvalue), nemenyi_cd_0p05=nemenyi_cd(len(cols), len(tab))))
        for m, r in rk.items():
            ranks.append(dict(experiment=experiment, network=net, method=m, avg_rank=float(r), n_blocks=len(tab)))
    res_cols = ["experiment", "network", "n_blocks", "n_methods", "chi2", "p", "nemenyi_cd_0p05"]
    rank_cols = ["experiment", "network", "method", "avg_rank", "n_blocks"]
    return pd.DataFrame(res, columns=res_cols), pd.DataFrame(ranks, columns=rank_cols)


def nemenyi_cd(k: int, n_blocks: int, alpha: float = 0.05) -> float:
    """Critical difference of average ranks for the Nemenyi post-hoc test (Demsar 2006),
    q_alpha from the studentized range distribution divided by sqrt(2)."""
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return float(q * np.sqrt(k * (k + 1) / (6.0 * n_blocks)))
