"""Statistics of the revision (v2): stratified paired tests across instances, hierarchical-bootstrap effect sizes,
rank concordance. numpy/scipy only (no new dependency on the cluster).

Why (v1 assessment 2.6): the v1 across-instance Wilcoxon test on instance medians cannot reach significance with 4-8
instances whatever the effect (smallest p 0.0078 with 8 instances, 0.125 with 4). The design pairs runs by seed within
an instance (common random numbers), so the natural primary test is a *stratified* signed-rank test: one signed-rank
statistic per instance (stratum), combined across instances. Each instance gets equal weight (van Elteren-type weights
1/(n_k + 1)), so instances with more seeds do not dominate. Under H0 (no difference within any instance) the
combined statistic is asymptotically standard normal.

Effect sizes come from a two-stage (hierarchical) bootstrap: instances are resampled, then seeds within each
resampled instance, and the statistic is the mean over instances of the per-instance mean paired difference. This
respects the nesting of seeds in instances (Saravanan et al. 2020, hierarchical bootstrap).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _signed_rank_parts(d: np.ndarray):
    """Wilcoxon signed-rank on non-zero differences: (W+, E[W+], Var[W+] with tie correction, n_nonzero)."""
    d = d[np.isfinite(d)]
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 0.0, 0.0, 0.0, 0
    r = stats.rankdata(np.abs(d))
    w_plus = float(r[d > 0].sum())
    mean = n * (n + 1) / 4.0
    _, counts = np.unique(np.abs(d), return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24.0 - float(((counts ** 3) - counts).sum()) / 48.0
    return w_plus, mean, var, n


def stratified_signed_rank(groups: list) -> dict:
    """groups: list of arrays of paired differences (a - b) per stratum. Returns z, two-sided p, and the direction
    (z < 0: a tends to be lower, i.e. better for a minimisation objective)."""
    num, den, n_tot, used = 0.0, 0.0, 0, 0
    for d in groups:
        d = np.asarray(d, float)
        w_plus, mean, var, n = _signed_rank_parts(d)
        if n == 0 or var <= 0:
            continue
        wk = 1.0 / (n + 1.0)
        num += wk * (w_plus - mean)
        den += wk * wk * var
        n_tot += n
        used += 1
    if den <= 0:
        return dict(z=np.nan, p=np.nan, strata_used=used, n_nonzero=n_tot)
    z = num / np.sqrt(den)
    return dict(z=float(z), p=float(2 * stats.norm.sf(abs(z))), strata_used=used, n_nonzero=n_tot)


def _ps(d: np.ndarray) -> float:
    """Paired probability of superiority of a: P(d < 0) + 0.5 P(d = 0), d = a - b (lower is better)."""
    return float(np.mean(d < 0) + 0.5 * np.mean(d == 0))


def hierarchical_bootstrap(groups: list, n_boot: int = 2000, seed: int = 12345, ci: float = 0.95) -> dict:
    """Two effect sizes with two-stage bootstrap CIs (instances resampled, then pairs within instances):
      * mean_diff: mean over instances of the per-instance mean paired difference (practical magnitude, in the
        unit of the value, e.g. percentage points of gap); sensitive to heavy tails;
      * ps: mean over instances of the paired probability of superiority P(a < b) + 0.5 P(a = b) (0.5 = no
        effect); the effect size that matches the signed-rank test and the decision rule of the pre-registration.
    """
    groups = [np.asarray(g, float)[np.isfinite(np.asarray(g, float))] for g in groups]
    groups = [g for g in groups if len(g)]
    if not groups:
        return dict(mean_diff=np.nan, ci_low=np.nan, ci_high=np.nan, ps=np.nan, ps_ci_low=np.nan,
                    ps_ci_high=np.nan, n_instances=0)
    rng = np.random.default_rng(seed)
    point = float(np.mean([g.mean() for g in groups]))
    ps = float(np.mean([_ps(g) for g in groups]))
    m = len(groups)
    boots = np.empty(n_boot)
    boots_ps = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, m, m)
        vals, pss = [], []
        for i in pick:
            g = groups[i]
            s = g[rng.integers(0, len(g), len(g))]
            vals.append(s.mean())
            pss.append(_ps(s))
        boots[b] = np.mean(vals)
        boots_ps[b] = np.mean(pss)
    q = [(1 - ci) / 2, 1 - (1 - ci) / 2]
    lo, hi = np.quantile(boots, q)
    plo, phi = np.quantile(boots_ps, q)
    return dict(mean_diff=point, ci_low=float(lo), ci_high=float(hi), ps=ps, ps_ci_low=float(plo),
                ps_ci_high=float(phi), n_instances=m)


def paired_groups(df: pd.DataFrame, method_a: str, method_b: str, value: str = "gap_pct",
                  strata=("network", "scenario_id", "K"), pair_on: str = "seed") -> list:
    """Per-stratum arrays of paired differences value(a) - value(b). A deterministic comparator (one run per
    instance) is compared with every run of a (its single value repeated)."""
    out = []
    for _, g in df.groupby(list(strata)):
        a = g[g["method"] == method_a].set_index(pair_on)[value]
        b = g[g["method"] == method_b]
        if a.empty or b.empty:
            continue
        if len(b) == 1:
            bb = pd.Series(b[value].iloc[0], index=a.index)
        else:
            bb = b.set_index(pair_on)[value]
        common = a.index.intersection(bb.index)
        if len(common):
            out.append((a.loc[common] - bb.loc[common]).to_numpy(float))
    return out


def compare(df: pd.DataFrame, method_a: str, method_b: str, value: str = "gap_pct", strata=("network", "scenario_id",
            "K"), n_boot: int = 2000, seed: int = 12345) -> dict:
    g = paired_groups(df, method_a, method_b, value, strata)
    t = stratified_signed_rank(g)
    bs = hierarchical_bootstrap(g, n_boot=n_boot, seed=seed)
    inst_better = sum(1 for x in g if np.median(x) < 0)
    inst_worse = sum(1 for x in g if np.median(x) > 0)
    out = dict(method_a=method_a, method_b=method_b, value=value, instances=len(g),
               instances_a_better_median=inst_better, instances_a_worse_median=inst_worse, **t,
               **{f"boot_{k}": v for k, v in bs.items() if k != "n_instances"})
    out["decision"] = decide(out)
    return out


def decide(r: dict, alpha: float = 0.05, p_key: str = "p") -> str:
    """Decision rule of docs/PREREGISTRATION_v2.md for 'a is better than b' (lower values):
      supported     p < alpha and the 95 % CI of the probability of superiority lies above 0.5;
      contradicted  p < alpha and the CI lies below 0.5 (b is better);
      inconclusive  otherwise. (Applied to Holm-adjusted p-values by the callers.)"""
    p, lo, hi = r.get(p_key, np.nan), r.get("boot_ps_ci_low", np.nan), r.get("boot_ps_ci_high", np.nan)
    if not np.isfinite(p):
        return "not tested"
    if p < alpha and np.isfinite(lo) and lo > 0.5:
        return "supported"
    if p < alpha and np.isfinite(hi) and hi < 0.5:
        return "contradicted"
    return "inconclusive"


def holm(p) -> np.ndarray:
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


def kendall_w(rank_matrix: np.ndarray) -> float:
    """Kendall's coefficient of concordance W of m rankings (rows) of k objects (columns); 1 = identical rankings."""
    R = np.asarray(rank_matrix, float)
    m, k = R.shape
    if m < 2 or k < 2:
        return np.nan
    S = ((R.sum(0) - m * (k + 1) / 2.0) ** 2).sum()
    return float(12 * S / (m ** 2 * (k ** 3 - k)))
