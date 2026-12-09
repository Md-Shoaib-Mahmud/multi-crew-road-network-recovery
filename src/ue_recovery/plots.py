"""Figures (matplotlib, saved as PNG and PDF). Descriptive only: no annotation states a conclusion."""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PALETTE = ["#2a6fdb", "#e3622b", "#2ca58d", "#8c5bd6", "#c9a227", "#d6457b", "#5b8c2a", "#7a7a7a", "#1b9aaa",
           "#b5651d", "#3d405b", "#e07a5f", "#81b29a"]


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def color_map(methods):
    return {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(methods)}


def anytime_curves(anytime: pd.DataFrame, refs: pd.DataFrame, methods: list, out: Path, name: str,
                   experiment: str, x="n_exact", group=("network", "n", "K"), n_grid=60, variant=""):
    """Median (line) and inter-quartile band of the best-so-far gap vs exact solves (or charged seconds), over the
    runs (scenario x seed) of ONE experiment and variant. Before a run's first exact result its gap is undefined
    (NaN), after its last improvement the curve stays flat until its stopping point."""
    anytime = anytime[(anytime["experiment"] == experiment) & (anytime["variant"].fillna("") == variant)]
    a = anytime[anytime["method"].isin(methods)].merge(refs[["network", "scenario_id", "K", "reference"]],
                                                       on=["network", "scenario_id", "K"])
    a["gap_pct"] = 100 * (a["best"] - a["reference"]) / a["reference"]
    cmap = color_map(methods)
    keys = sorted(a.groupby(list(group)).groups.keys())
    if not keys:
        return
    ncol = min(3, len(keys))
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.6 * nrow), squeeze=False)
    for ax, k in zip(axes.flat, keys):
        sub = a[np.logical_and.reduce([a[c] == v for c, v in zip(group, k)])]
        xmax = sub[x].max()
        grid = np.linspace(0, xmax, n_grid)
        for m in methods:
            sm = sub[sub["method"] == m]
            if sm.empty:
                continue
            curves = []
            for _, run in sm.groupby(["scenario_id", "seed", "budget"], dropna=False):
                run = run.sort_values(x)
                xs, gs = run[x].to_numpy(), run["gap_pct"].to_numpy()
                idx = np.searchsorted(xs, grid, side="right") - 1
                curves.append(np.where(idx >= 0, gs[np.clip(idx, 0, None)], np.nan))
            C = np.array(curves)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN grid points
                med = np.nanmedian(C, 0)
                lo, hi = np.nanpercentile(C, 25, 0), np.nanpercentile(C, 75, 0)
            ax.plot(grid, med, color=cmap[m], label=m, lw=1.6)
            ax.fill_between(grid, lo, hi, color=cmap[m], alpha=0.15, lw=0)
        ax.set_yscale("symlog", linthresh=0.1)
        ax.set_title(", ".join(f"{c}={v}" for c, v in zip(group, k)), fontsize=9)
        ax.set_xlabel("exact equilibrium solves" if x == "n_exact" else "total seconds (overhead + charged solves)")
        ax.set_ylabel("gap to reference (%)")
        ax.grid(alpha=0.3)
    for ax in axes.flat[len(keys):]:
        ax.axis("off")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=min(5, len(l)), fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    _save(fig, out, name)


def gap_boxplots(df: pd.DataFrame, methods: list, out: Path, name: str, group=("network", "n")):
    keys = sorted(df.groupby(list(group)).groups.keys())
    fig, axes = plt.subplots(len(keys), 1, figsize=(max(8, 0.7 * len(methods)), 3.2 * len(keys)), squeeze=False)
    for ax, k in zip(axes[:, 0], keys):
        sub = df[np.logical_and.reduce([df[c] == v for c, v in zip(group, k)])]
        data = [sub[sub["method"] == m]["gap_pct"].dropna().to_numpy() for m in methods]
        ax.boxplot(data, showfliers=True, flierprops=dict(markersize=2))
        ax.set_xticks(range(1, len(methods) + 1))
        ax.set_xticklabels(methods, rotation=40, ha="right", fontsize=8)
        ax.set_yscale("symlog", linthresh=0.1)
        if all(len(x) == 0 or np.nanmin(x) >= 0 for x in data):
            ax.set_ylim(bottom=0)
        ax.set_ylabel("gap (%)")
        ax.set_title(", ".join(f"{c}={v}" for c, v in zip(group, k)), fontsize=9)
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    _save(fig, out, name)


def control_traces(traces: pd.DataFrame, out: Path, name: str, experiment: str, methods=("ga_gnn_adaptive",),
                   variant="", n_bins=40):
    """rho, Kendall tau and normalised ensemble spread u against the share of the exact-solve budget used
    (n_exact / budget, binned), median and IQR over the runs of one experiment and variant. The budget share is
    comparable across networks, whereas generation counts differ by orders of magnitude.

    traces: per-run binned control traces from analysis.load_runs (one value per run and bin: the mean over the
    generations in that bin; u already clipped at 10)."""
    if traces is None or len(traces) == 0:
        return
    g = traces[(traces["method"].isin(methods)) & (traces["experiment"] == experiment) &
               (traces["variant"].fillna("") == variant)].copy()
    if g.empty:
        return
    run_key = ["scenario_id", "K", "seed"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.4))
    for ax, col, lab in zip(axes, ["rho", "tau", "u"], ["rho (share evaluated exactly)", "Kendall tau (generation)",
                                                        "u = median sd / spread of mu"]):
        for i, (key, sub) in enumerate(g.groupby(["network", "n"])):
            per_run = sub.groupby(run_key + ["bin"])[col].mean().reset_index()
            q = per_run.groupby("bin")[col].quantile([0.25, 0.5, 0.75]).unstack()
            if q.empty:
                continue
            x = (q.index.to_numpy() + 0.5) / n_bins
            ax.plot(x, q[0.5], color=PALETTE[i % len(PALETTE)], label=f"{key[0]} n={key[1]}")
            ax.fill_between(x, q[0.25], q[0.75], color=PALETTE[i % len(PALETTE)], alpha=0.15)
        ax.set_xlabel("share of the exact-solve budget used")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    _save(fig, out, name)


def parity(pred: pd.DataFrame, model_cols: list, tstt0: float, penalty: float, out: Path, name: str, title=""):
    fig, axes = plt.subplots(1, len(model_cols), figsize=(4.2 * len(model_cols), 4), squeeze=False)
    for ax, col in zip(axes[0], model_cols):
        d_hat = tstt0 * pred[f"{col}_y_mean"] + penalty * pred["unmet"]
        d = pred["delta"]
        ax.scatter(d / tstt0, d_hat / tstt0, s=6, alpha=0.5, c=np.where(pred["unmet"] > 0, "#e3622b", "#2a6fdb"))
        lim = [min((d / tstt0).min(), (d_hat / tstt0).min()), max((d / tstt0).max(), (d_hat / tstt0).max())]
        ax.plot(lim, lim, "k--", lw=0.8)
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set_yscale("symlog", linthresh=0.01)
        ax.set_xlabel("exact extra travel time / TSTT0")
        ax.set_ylabel("predicted / TSTT0")
        ax.set_title(f"{title} {col}", fontsize=9)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, out, name)


def recovery_profile(oracle, schedules: dict, out: Path, name: str):
    """Extra travel time over the recovery horizon for several schedules (step functions; area = RL)."""
    from .objective import completion_times, schedule_events
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for i, (lab, crews) in enumerate(schedules.items()):
        C = completion_times(crews, oracle.sc.duration)
        masks, dts, times = schedule_events(C)
        vals = [oracle.delta(m) / oracle.tstt0 for m in masks]
        t = list(times) + [times[-1] + dts[-1]]
        v = vals + [0.0]
        ax.step(t, v, where="post", color=PALETTE[i], label=lab)
    ax.set_xlabel("days since the disaster")
    ax.set_ylabel("extra TSTT / TSTT0")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, out, name)


def gantt(crews: list, durations, out: Path, name: str, labels=None):
    fig, ax = plt.subplots(figsize=(7, 0.5 + 0.45 * len(crews)))
    for k, c in enumerate(crews):
        t = 0
        for j in c:
            ax.barh(k, durations[j], left=t, color=PALETTE[j % len(PALETTE)], edgecolor="white")
            ax.text(t + durations[j] / 2, k, str(j if labels is None else labels[j]), ha="center", va="center",
                    fontsize=7, color="white")
            t += durations[j]
    ax.set_yticks(range(len(crews)))
    ax.set_yticklabels([f"crew {k + 1}" for k in range(len(crews))])
    ax.set_xlabel("days")
    fig.tight_layout()
    _save(fig, out, name)


def param_study(df: pd.DataFrame, out: Path, name: str):
    sub = df[df["experiment"] == "E3_params"].copy()
    if sub.empty:
        return
    sub["label"] = sub["method"] + ":" + sub["variant"]
    order = sub.groupby("label")["gap_pct"].median().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(max(8, 0.45 * len(order)), 4))
    ax.boxplot([sub[sub["label"] == v]["gap_pct"].to_numpy() for v in order], flierprops=dict(markersize=2))
    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels(order, rotation=60, ha="right", fontsize=8)
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_ylabel("gap (%)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    _save(fig, out, name)


def rank_plot(ranks: pd.DataFrame, cd: dict, out: Path, name: str):
    nets = ranks["network"].unique()
    fig, axes = plt.subplots(len(nets), 1, figsize=(8, 0.6 + 0.32 * ranks.groupby("network").size().max() * len(nets)),
                             squeeze=False)
    for ax, net in zip(axes[:, 0], nets):
        r = ranks[ranks["network"] == net].sort_values("avg_rank")
        ax.errorbar(r["avg_rank"], range(len(r)), xerr=cd.get(net, 0) / 2, fmt="o", color="#2a6fdb", capsize=3)
        ax.set_yticks(range(len(r)))
        ax.set_yticklabels(r["method"], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("average rank (bars: Nemenyi CD/2)")
        ax.set_title(net, fontsize=9)
        ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    _save(fig, out, name)
