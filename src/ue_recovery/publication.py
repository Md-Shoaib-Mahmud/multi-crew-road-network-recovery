"""Manuscript-ready figures (PDF, SVG, PNG) and tables (CSV, LaTeX) from the stored analysis outputs.

Rules
  * Figures carry no figure number, caption or title that states a finding. Panel labels only identify the instance
    group (network, damage size). Axis labels state the quantity and its unit. Captions belong in the manuscript;
    outputs/figures/figure_index.csv describes every figure and its data source.
  * Tables are written twice: CSV (full precision) and a LaTeX `tabular` (booktabs rules, formatted numbers, best
    value in bold where a "lower is better" column is compared across methods). Wrap the tabular in your own table
    float with \\caption and \\label; LaTeX needs \\usepackage{booktabs}.
  * Every figure/table is generated from whatever results exist; a missing input skips that item (logged), it never
    fails the step. Nothing here computes a new result: all numbers come from <results>/analysis,
    <results>/evaluation and <results>/surrogate.
"""
from __future__ import annotations

import json
import logging
import re
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# ---------------------------------------------------------------------------------------------------------------
# Names, colours, style
# ---------------------------------------------------------------------------------------------------------------
NET_NAME = {"SiouxFalls": "Sioux Falls", "Anaheim": "Anaheim", "ChicagoSketch": "Chicago-Sketch"}
NET_ORDER = ["SiouxFalls", "Anaheim", "ChicagoSketch"]
PROPOSED = "ga_gnn_adaptive"

METHOD_NAME = {
    "ga_gnn_adaptive": "Proposed (GNN, adaptive ρ)",
    "ga_gnn_fixed_noft": "GNN, fixed ρ, no fine-tuning",
    "ga_gnn_fixed": "GNN, fixed ρ",
    "ga_tree_fixed": "XGBoost, fixed ρ",
    "ga_tree_adaptive": "XGBoost, adaptive ρ",
    "ga_gnn_surrogate_only": "GNN surrogate only",
    "ga_random_prescreen": "Random pre-screening",
    "ga_gnn_adaptive_noft": "Proposed w/o fine-tuning",
    "ga_gnn_adaptive_nounc": "Proposed w/o uncertainty",
    "ga_gnn_adaptive_nols": "Proposed w/o local search",
    "ga_exact": "Exact GA",
    "ga_exact_nols": "Exact GA w/o local search",
    "sa_exact": "Exact SA",
    "greedy_ratio": "Greedy (ΔTSTT per day)",
    "greedy_dtstt": "Greedy (ΔTSTT)",
    "rule_flow_ratio": "Rule: flow × loss / duration",
    "rule_flow": "Rule: flow × loss",
    "rule_spt": "Rule: shortest repair first",
    "rule_betweenness": "Rule: betweenness",
    "rule_closed_first_spt": "Rule: closed first, SPT",
    # v2
    "ga_gnn_adaptive_gs": "Proposed, greedy-seeded",
    "ga_gnn_adaptive_novel": "Proposed, signal on new candidates",
    "ga_exact_p10": "Exact GA, tuned (pop. 10)",
    "ga_exact_p10_gs": "Exact GA, tuned, greedy-seeded",
    "greedy_ratio_sa": "Greedy + SA local search",
    "rule_wspt_ue": "Separable model: WSPT rule",
    "mip_wct_ue": "Separable model: exact MIP",
}
METHOD_TEX = {
    "ga_gnn_adaptive": r"Proposed (GNN, adaptive $\rho$)",
    "ga_gnn_fixed_noft": r"GNN, fixed $\rho$, no fine-tuning",
    "ga_gnn_fixed": r"GNN, fixed $\rho$",
    "ga_tree_fixed": r"XGBoost, fixed $\rho$",
    "ga_tree_adaptive": r"XGBoost, adaptive $\rho$",
    "ga_gnn_surrogate_only": "GNN surrogate only",
    "ga_random_prescreen": "Random pre-screening",
    "ga_gnn_adaptive_noft": "Proposed w/o fine-tuning",
    "ga_gnn_adaptive_nounc": "Proposed w/o uncertainty",
    "ga_gnn_adaptive_nols": "Proposed w/o local search",
    "ga_exact": "Exact GA",
    "ga_exact_nols": "Exact GA w/o local search",
    "sa_exact": "Exact SA",
    "greedy_ratio": r"Greedy ($\Delta$TSTT per day)",
    "greedy_dtstt": r"Greedy ($\Delta$TSTT)",
    "rule_flow_ratio": r"Rule: flow $\times$ loss / duration",
    "rule_flow": r"Rule: flow $\times$ loss",
    "rule_spt": "Rule: shortest repair first",
    "rule_betweenness": "Rule: betweenness",
    "rule_closed_first_spt": "Rule: closed first, SPT",
    "ga_gnn_adaptive_gs": "Proposed, greedy-seeded",
    "ga_gnn_adaptive_novel": "Proposed, signal on new candidates",
    "ga_exact_p10": "Exact GA, tuned (pop.\\ 10)",
    "ga_exact_p10_gs": "Exact GA, tuned, greedy-seeded",
    "greedy_ratio_sa": "Greedy + SA local search",
    "rule_wspt_ue": "Separable model: WSPT rule",
    "mip_wct_ue": "Separable model: exact MIP",
}
# v2: the equal-budget design = v1 E1 methods + the R1 methods (same instances, budgets and seeds)
MAIN_ORDER = ["rule_flow_ratio", "rule_flow", "rule_spt", "rule_betweenness", "rule_closed_first_spt", "rule_wspt_ue",
              "mip_wct_ue", "greedy_dtstt", "greedy_ratio", "greedy_ratio_sa", "sa_exact", "ga_exact", "ga_exact_p10",
              "ga_exact_p10_gs", "ga_gnn_surrogate_only", "ga_tree_fixed", "ga_gnn_fixed_noft", "ga_gnn_adaptive",
              "ga_gnn_adaptive_gs"]
ABLATION_ORDER = ["ga_exact_nols", "ga_exact", "ga_random_prescreen", "ga_gnn_fixed", "ga_gnn_adaptive_noft",
                  "ga_gnn_adaptive_nounc", "ga_gnn_adaptive_nols", "ga_tree_adaptive", "ga_gnn_adaptive"]
SEARCH_METHODS = ["sa_exact", "greedy_ratio_sa", "ga_exact", "ga_exact_p10", "ga_exact_p10_gs", "ga_gnn_surrogate_only",
                  "ga_tree_fixed", "ga_gnn_fixed_noft", "ga_gnn_adaptive", "ga_gnn_adaptive_gs"]
# colour-blind-safe (Okabe-Ito / Tol); the proposed method is always vermillion
COLOR = {
    "ga_gnn_adaptive": "#D55E00", "ga_gnn_fixed_noft": "#E69F00", "ga_gnn_fixed": "#E69F00",
    "ga_tree_fixed": "#009E73", "ga_tree_adaptive": "#009E73", "ga_gnn_surrogate_only": "#CC79A7",
    "ga_exact": "#0072B2", "ga_exact_nols": "#56B4E9", "sa_exact": "#56B4E9", "greedy_ratio": "#8C510A",
    "greedy_dtstt": "#BF812D", "ga_random_prescreen": "#999999", "ga_gnn_adaptive_noft": "#F0E442",
    "ga_gnn_adaptive_nounc": "#882255", "ga_gnn_adaptive_nols": "#44AA99",
    "rule_flow_ratio": "#4D4D4D", "rule_flow": "#6E6E6E", "rule_spt": "#8F8F8F", "rule_betweenness": "#AFAFAF",
    "rule_closed_first_spt": "#CFCFCF",
    # v2
    "ga_gnn_adaptive_gs": "#8B1A00", "ga_gnn_adaptive_novel": "#F08C6A", "ga_exact_p10": "#1B4F8A",
    "ga_exact_p10_gs": "#2E86C1", "greedy_ratio_sa": "#5C3A0A", "rule_wspt_ue": "#7B3294", "mip_wct_ue": "#C2A5CF",
}
GROUP_COLOR = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]

STYLE = {
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "legend.frameon": False, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.4, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "figure.dpi": 100,
}
COL1, COL2 = 3.5, 7.16          # IEEE single- and double-column widths (inches)


def mname(m: str) -> str:
    return METHOD_NAME.get(m, m)


def tname(m: str) -> str:
    return METHOD_TEX.get(m, latex_escape(m))


def net_label(net: str, n=None) -> str:
    return NET_NAME.get(net, net) + (f", n = {int(n)}" if n is not None else "")


# ---------------------------------------------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------------------------------------------
class Writer:
    def __init__(self, figures_dir: Path, tables_dir: Path):
        self.fig_dir, self.tab_dir = Path(figures_dir), Path(tables_dir)
        for sub in ("pdf", "svg", "png"):
            (self.fig_dir / sub).mkdir(parents=True, exist_ok=True)
        for sub in ("csv", "latex"):
            (self.tab_dir / sub).mkdir(parents=True, exist_ok=True)
        self.fig_index, self.tab_index, self.status = [], [], []

    def figure(self, fig, name: str, description: str, source: str):
        for ext in ("pdf", "svg"):
            fig.savefig(self.fig_dir / ext / f"{name}.{ext}")
        fig.savefig(self.fig_dir / "png" / f"{name}.png", dpi=300)
        plt.close(fig)
        self.fig_index.append(dict(figure=name, files=f"figures/{{pdf,svg,png}}/{name}.*", description=description,
                                   source=source))

    def table(self, df: pd.DataFrame, name: str, description: str, source: str, latex: str | None = None):
        df.to_csv(self.tab_dir / "csv" / f"{name}.csv", index=False)
        if latex is not None:
            (self.tab_dir / "latex" / f"{name}.tex").write_text(latex, encoding="utf-8")
        self.tab_index.append(dict(table=name, files=f"tables/{{csv,latex}}/{name}.*", description=description,
                                   source=source))

    def done(self, item: str, status: str):
        self.status.append(dict(item=item, status=status))

    def write_indexes(self):
        pd.DataFrame(self.fig_index, columns=["figure", "files", "description", "source"]).to_csv(
            self.fig_dir / "figure_index.csv", index=False)
        pd.DataFrame(self.tab_index, columns=["table", "files", "description", "source"]).to_csv(
            self.tab_dir / "table_index.csv", index=False)
        return pd.DataFrame(self.status)


# ---------------------------------------------------------------------------------------------------------------
# LaTeX helpers
# ---------------------------------------------------------------------------------------------------------------
def latex_escape(s) -> str:
    s = str(s)
    if "$" in s:                # already LaTeX (display names with math)
        return s
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")]:
        s = s.replace(a, b)
    return s.replace("ρ", r"$\rho$").replace("Δ", r"$\Delta$").replace("×", r"$\times$") \
        .replace("τ", r"$\tau$").replace("≤", r"$\le$")


def fmt_num(v, digits=2) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}".replace(",", "{,}")
    v = float(v)
    if v != 0 and abs(v) < 10 ** (-digits):
        return f"{v:.1e}"
    return f"{v:,.{digits}f}".replace(",", "{,}")


def fmt_p(p) -> str:
    if p is None or not np.isfinite(p):
        return "--"
    return r"$<$0.001" if p < 0.001 else f"{p:.3f}"


def tabular(df: pd.DataFrame, align: str | None = None, bold: dict | None = None, header: list | None = None) -> str:
    """df: already formatted strings. bold: {column: set(row_index)} cells to embolden."""
    bold = bold or {}
    cols = list(df.columns)
    align = align or ("l" + "r" * (len(cols) - 1))
    head = header or [latex_escape(c) for c in cols]
    lines = [r"\begin{tabular}{" + align + "}", r"\toprule", " & ".join(head) + r" \\", r"\midrule"]
    for i, row in df.iterrows():
        cells = []
        for c in cols:
            v = str(row[c])
            cells.append(r"\textbf{" + v + "}" if i in bold.get(c, set()) else v)
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------------------------------------------
class Data:
    def __init__(self, results_dir: Path, processed_dir: Path, reference_dir: Path):
        from .config import PREVIOUS_RESULTS, REFERENCE_DATA_DIR
        self.r = Path(results_dir)
        self.a = self.r / "analysis"
        self.e = self.r / "evaluation"
        # v2 reuses the v1 surrogates unchanged: their training and test outputs come from the v1 results when this
        # results folder has none
        self.s = self.r / "surrogate"
        if not self.s.exists() and (PREVIOUS_RESULTS / "surrogate").exists():
            self.s = PREVIOUS_RESULTS / "surrogate"
        self.processed = Path(processed_dir)
        self.reference = Path(reference_dir)
        # exact state tables: new ones (R4) in <results>/reference, the shipped v1 ones (Sioux Falls) in data/reference
        self.reference_dirs = list(dict.fromkeys([Path(reference_dir), self.r / "reference", Path(REFERENCE_DATA_DIR)]))
        self._cache = {}

    def table_paths(self) -> dict:
        """scenario_id -> path of its exact state table (first folder of `reference_dirs` that has it)."""
        out = {}
        for d in self.reference_dirs:
            if d.exists():
                for f in sorted(d.glob("*_table.npz")):
                    out.setdefault(f.name[: -len("_table.npz")], f)
        return out

    def get(self, rel: str, **kw):
        if rel not in self._cache:
            p = self.r / rel
            if not p.exists():
                raise FileNotFoundError(p)
            kw.setdefault("low_memory", False)
            self._cache[rel] = pd.read_csv(p, **kw)
        return self._cache[rel].copy()

    def runs(self):
        """v2: R1 runs are shown as part of the equal-budget design (same instances, budgets and seeds as v1 E1);
        only default-penalty runs; K as an integer."""
        d = self.get("analysis/runs_all.csv")
        d["variant"] = d["variant"].fillna("")
        d.loc[d["experiment"] == "R1_baselines", "experiment"] = "E1_main"
        if "penalty_factor" in d:
            d = d[np.isclose(d["penalty_factor"].fillna(50.0), 50.0) | (d["experiment"] == "R2_lambda")]
        d["K"] = d["K"].astype(int)
        if "attained_reference" not in d:
            d["attained_reference"] = d["gap_pct"] <= 1e-9
        return d


def groups(df: pd.DataFrame):
    keys = sorted(df.groupby(["network", "n"]).groups.keys(),
                  key=lambda k: (NET_ORDER.index(k[0]) if k[0] in NET_ORDER else 9, k[1]))
    return keys


def grid(n_panels: int, width=COL2, panel_h=1.9, max_cols=2):
    ncol = min(max_cols, n_panels)
    nrow = int(np.ceil(n_panels / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(width, panel_h * nrow + 0.4), squeeze=False)
    for ax in axes.flat[n_panels:]:
        ax.axis("off")
    return fig, axes


def symlog_gap(ax, data_min=0.0):
    ax.set_yscale("symlog", linthresh=0.1, linscale=0.6)
    if data_min >= 0:
        ax.set_ylim(bottom=0)


# ---------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------
def fig_gap_boxplots(W: Writer, D: Data, experiment: str, order: list, name: str, description: str):
    df = D.runs()
    df = df[(df["experiment"] == experiment) & (df["variant"] == "")]
    if df.empty:
        return W.done(name, f"skipped (no {experiment} runs)")
    keys = groups(df)
    fig, axes = grid(len(keys), panel_h=2.3)
    for ax, (net, n) in zip(axes.flat, keys):
        sub = df[(df["network"] == net) & (df["n"] == n)]
        ms = [m for m in order if m in set(sub["method"])]
        data = [sub[sub["method"] == m]["gap_pct"].dropna().to_numpy() for m in ms]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=True,
                        flierprops=dict(markersize=1.5, markeredgewidth=0.3, alpha=0.6),
                        medianprops=dict(color="black", linewidth=0.8), whiskerprops=dict(linewidth=0.6),
                        capprops=dict(linewidth=0.6), boxprops=dict(linewidth=0.6))
        for patch, m in zip(bp["boxes"], ms):
            patch.set_facecolor(COLOR.get(m, "#cccccc"))
            patch.set_alpha(0.85)
        ax.set_xticks(range(1, len(ms) + 1))
        ax.set_xticklabels([mname(m) for m in ms], rotation=50, ha="right", fontsize=6)
        symlog_gap(ax, min((x.min() for x in data if len(x)), default=0))
        ax.set_ylabel("Gap to reference (%)")
        ax.set_title(net_label(net, n))
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    W.figure(fig, name, description, f"analysis/runs_all.csv ({experiment})")
    W.done(name, "written")


def _anytime_curves(any_df, refs, methods, x, n_grid=80):
    a = any_df[any_df["method"].isin(methods)].merge(refs[["network", "scenario_id", "K", "reference"]],
                                                     on=["network", "scenario_id", "K"])
    a["gap_pct"] = (100 * (a["best"] - a["reference"]) / a["reference"]).clip(lower=0)
    out = {}
    for (net, n), sub in a.groupby(["network", "n"]):
        xmax = sub[x].max()
        if not np.isfinite(xmax) or xmax <= 0:
            continue
        grid_x = np.linspace(0, xmax, n_grid)
        for m, sm in sub.groupby("method"):
            curves = []
            for _, run in sm.groupby(["scenario_id", "K", "seed", "budget"], dropna=False):
                run = run.sort_values(x)
                xs, gs = run[x].to_numpy(), run["gap_pct"].to_numpy()
                idx = np.searchsorted(xs, grid_x, side="right") - 1
                curves.append(np.where(idx >= 0, gs[np.clip(idx, 0, None)], np.nan))
            C = np.array(curves)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out[(net, n, m)] = (grid_x, np.nanmedian(C, 0), np.nanpercentile(C, 25, 0),
                                    np.nanpercentile(C, 75, 0), len(C))
    return out


def fig_anytime(W: Writer, D: Data, experiment: str, x: str, name: str, description: str, methods=None):
    try:
        anyt = D.get("analysis/anytime.csv.gz")
    except FileNotFoundError:
        return W.done(name, "skipped (no anytime.csv.gz)")
    refs = D.get("analysis/references.csv")
    anyt["variant"] = anyt["variant"].fillna("")
    anyt = anyt[(anyt["experiment"] == experiment) & (anyt["variant"] == "")]
    methods = methods or SEARCH_METHODS
    if anyt.empty:
        return W.done(name, f"skipped (no {experiment} traces)")
    curves = _anytime_curves(anyt, refs, methods, x)
    keys = sorted({(k[0], k[1]) for k in curves}, key=lambda k: (NET_ORDER.index(k[0]) if k[0] in NET_ORDER else 9,
                                                                 k[1]))
    if not keys:
        return W.done(name, "skipped (no curves)")
    fig, axes = grid(len(keys), panel_h=1.95)
    for ax, (net, n) in zip(axes.flat, keys):
        for m in methods:
            c = curves.get((net, n, m))
            if c is None:
                continue
            gx, med, lo, hi, _ = c
            ax.plot(gx, med, color=COLOR.get(m, "#555"), label=mname(m), lw=1.6 if m == PROPOSED else 1.0)
            ax.fill_between(gx, lo, hi, color=COLOR.get(m, "#555"), alpha=0.12, lw=0)
        ax.set_yscale("symlog", linthresh=0.1, linscale=0.6)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Exact equilibrium solves" if x == "n_exact" else "Computing time (s)")
        ax.set_ylabel("Best gap so far (%)")
        ax.set_title(net_label(net, n))
    h, lab = [], []
    for ax in axes.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    W.figure(fig, name, description, f"analysis/anytime.csv.gz ({experiment}; median and interquartile band over "
                                     "runs)")
    W.done(name, "written")


def fig_certified(W: Writer, D: Data, name="fig_certified_optimum_rate"):
    df = D.runs()
    df = df[(df["experiment"] == "E1_main") & (df["reference_type"] == "certified_optimum")]
    if df.empty:
        return W.done(name, "skipped (no E1 runs on certified instances)")
    ms = [m for m in ["greedy_ratio", "greedy_ratio_sa", "sa_exact", "ga_exact", "ga_exact_p10", "ga_exact_p10_gs",
                      "ga_gnn_surrogate_only", "ga_tree_fixed", "ga_gnn_fixed_noft", "ga_gnn_adaptive",
                      "ga_gnn_adaptive_gs"] if m in set(df["method"])]
    # v2: attainment = within config.CERT_RTOL of the optimum (column attained_reference written by the analysis)
    g = df[df["method"].isin(ms)].groupby(["network", "n", "K", "method"])["attained_reference"].mean() \
        .unstack("method")
    labels = [f"{NET_NAME.get(net, net)}\nn = {int(n)}, K = {int(k)}" for net, n, k in g.index]
    x = np.arange(len(g))
    w = 0.85 / len(ms)
    fig, ax = plt.subplots(figsize=(COL2, 2.6))
    for i, m in enumerate(ms):
        ax.bar(x + (i - (len(ms) - 1) / 2) * w, 100 * g[m].to_numpy(), w, color=COLOR.get(m), label=mname(m))
    ax.set_xticks(x, labels, fontsize=6)
    ax.set_ylabel("Optimum reached (% of runs)")
    ax.set_ylim(0, 105)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.subplots_adjust(left=0.09)
    fig.tight_layout()
    W.figure(fig, name, "Share of runs that reach the certified optimum (within relative 1e-7), instances with "
                        "certified optima (equal exact-solve budget: E1 + R1).",
             "analysis/runs_all.csv (E1 + R1, reference_type = certified_optimum, attained_reference)")
    W.done(name, "written")


def fig_ranks(W: Writer, D: Data, experiment: str, name: str, description: str):
    try:
        rk = D.get(f"analysis/ranks_{experiment}.csv")
        fr = D.get(f"analysis/friedman_{experiment}.csv")
    except FileNotFoundError:
        return W.done(name, f"skipped (no Friedman results for {experiment})")
    if rk.empty:
        return W.done(name, "skipped (empty ranks)")
    nets = [n for n in NET_ORDER if n in set(rk["network"])]
    fig, axes = plt.subplots(len(nets), 1, figsize=(COL1, 0.35 + 0.17 * rk.groupby("network").size().max() *
                                                    len(nets)), squeeze=False)
    for ax, net in zip(axes[:, 0], nets):
        r = rk[rk["network"] == net].sort_values("avg_rank")
        cd = fr.loc[fr["network"] == net, "nemenyi_cd_0p05"]
        cd = float(cd.iloc[0]) if len(cd) else np.nan
        y = np.arange(len(r))
        ax.scatter(r["avg_rank"], y, color=[COLOR.get(m, "#555") for m in r["method"]], s=14, zorder=3)
        best = r["avg_rank"].min()
        if np.isfinite(cd):
            ax.axvspan(best, best + cd, color="#999999", alpha=0.15, lw=0)
        ax.set_yticks(y, [mname(m) for m in r["method"]], fontsize=6)
        ax.invert_yaxis()
        ax.set_xlabel("Average rank (shaded: best rank + Nemenyi critical difference, α = 0.05)")
        ax.set_title(NET_NAME.get(net, net))
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    W.figure(fig, name, description, f"analysis/ranks_{experiment}.csv, analysis/friedman_{experiment}.csv")
    W.done(name, "written")


def fig_sensitivity(W: Writer, D: Data, name="fig_parameter_sensitivity_E3"):
    df = D.runs()
    e3 = df[df["experiment"] == "E3_params"].copy()
    if e3.empty:
        return W.done(name, "skipped (no E3 runs)")
    e3["variant"] = e3["variant"].replace("", "default")
    defaults = {"pop_size": "20", "n_candidates": "40", "p_mutation": "0.4", "p_crossover": "0.9",
                "rho_bounds": "[0.1,0.6]", "tau_weight": "0.5", "lcb_beta": "1", "ensemble": "5", "ft_min_new": "25",
                "rho_fixed": "0.3"}
    labels = {"pop_size": "Population size", "n_candidates": "Offspring per generation", "p_mutation": "Mutation rate",
              "p_crossover": "Crossover rate", "rho_bounds": r"$\rho$ bounds [$\rho_{\min}$, $\rho_{\max}$]",
              "tau_weight": "Weight of rank agreement", "lcb_beta": "LCB β", "ensemble": "Ensemble size",
              "ft_min_new": "New states per fine-tuning", "rho_fixed": "Fixed ρ (fixed-ρ GNN GA)"}
    rows = []
    for (m, v), g in e3.groupby(["method", "variant"]):
        if v == "default":
            continue
        f, lev = v.split("=", 1)
        rows.append((m, f, lev, g["gap_pct"].to_numpy()))
    base = {m: e3[(e3["method"] == m) & (e3["variant"] == "default")]["gap_pct"].to_numpy()
            for m in e3["method"].unique()}
    factors = [f for f in ["pop_size", "n_candidates", "p_mutation", "p_crossover", "rho_bounds", "tau_weight",
                           "lcb_beta", "ensemble", "ft_min_new", "rho_fixed"] if any(r[1] == f for r in rows)]
    fig, axes = grid(len(factors), width=COL2, panel_h=1.55, max_cols=4)
    rng = np.random.default_rng(0)

    def ci(x):
        if len(x) < 2:
            return np.nan, np.nan
        bs = [np.mean(rng.choice(x, len(x))) for _ in range(1000)]
        return np.percentile(bs, 2.5), np.percentile(bs, 97.5)

    for ax, f in zip(axes.flat, factors):
        meth = [m for m in ([PROPOSED, "ga_exact"] if f == "pop_size" else
                            ["ga_gnn_fixed"] if f == "rho_fixed" else [PROPOSED])]
        for m in meth:
            pts = [(lev, x) for (mm, ff, lev, x) in rows if mm == m and ff == f]
            if m in base and len(base[m]):
                pts.append((defaults[f], base[m]))
            if not pts:
                continue

            def keyf(p):
                try:
                    return float(re.sub(r"[^\d.]", "", p[0].split(",")[0]) or 0)
                except ValueError:
                    return 0.0
            pts.sort(key=keyf)
            xs = np.arange(len(pts))
            means = [np.mean(p[1]) for p in pts]
            cis = [ci(p[1]) for p in pts]
            ax.errorbar(xs, means, yerr=[[mu - c[0] for mu, c in zip(means, cis)],
                                         [c[1] - mu for mu, c in zip(means, cis)]],
                        fmt="o-", ms=3, lw=0.9, capsize=2, color=COLOR.get(m, "#555"), label=mname(m))
            for i, p in enumerate(pts):
                if p[0] == defaults[f]:
                    ax.scatter([i], [means[i]], s=40, facecolors="none", edgecolors="black", lw=0.8, zorder=4)
            ax.set_xticks(xs, [p[0] for p in pts], fontsize=6)
        if f == "rho_fixed" and PROPOSED in base and len(base[PROPOSED]):
            ax.axhline(np.mean(base[PROPOSED]), color=COLOR[PROPOSED], lw=0.8, ls="--", label=mname(PROPOSED))
        ax.set_title(labels.get(f, f))
        ax.set_ylabel("Mean gap (%)")
        ax.grid(axis="x", visible=False)
        if f in ("pop_size", "rho_fixed"):
            ax.legend(fontsize=5.5, loc="best")
    fig.tight_layout()
    W.figure(fig, name, "One-factor-at-a-time parameter study (E3): mean gap with 95 % bootstrap interval per level; "
                        "the default level is circled.", "analysis/runs_all.csv (E3)")
    W.done(name, "written")


def fig_control(W: Writer, D: Data, name="fig_controller_traces"):
    try:
        tr = D.get("analysis/control_traces.csv.gz")
    except FileNotFoundError:
        return W.done(name, "skipped (no control traces)")
    tr["variant"] = tr["variant"].fillna("")
    g = tr[(tr["method"] == PROPOSED) & (tr["experiment"] == "E1_main") & (tr["variant"] == "")]
    if g.empty:
        return W.done(name, "skipped (no E1 traces of the proposed method)")
    n_bins = int(g["bin"].max()) + 1 if len(g) else 40
    n_bins = max(n_bins, 40)
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.0))
    labels = {"rho": "ρ (share evaluated exactly)", "tau": "Kendall τ (per generation)",
              "u": "u (ensemble spread / candidate spread)"}
    for ax, col in zip(axes, ["rho", "tau", "u"]):
        for i, (key, sub) in enumerate(sorted(g.groupby(["network", "n"]),
                                              key=lambda kv: (NET_ORDER.index(kv[0][0])
                                                              if kv[0][0] in NET_ORDER else 9, kv[0][1]))):
            per_run = sub.groupby(["scenario_id", "K", "seed", "bin"])[col].mean().reset_index()
            q = per_run.groupby("bin")[col].quantile([0.25, 0.5, 0.75]).unstack()
            if q.empty:
                continue
            x = (q.index.to_numpy() + 0.5) / n_bins
            c = GROUP_COLOR[i % len(GROUP_COLOR)]
            ax.plot(x, q[0.5], color=c, label=net_label(*key))
            ax.fill_between(x, q[0.25], q[0.75], color=c, alpha=0.12, lw=0)
        ax.set_xlabel("Share of the exact-solve budget used")
        ax.set_ylabel(labels[col])
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    W.figure(fig, name, "Adaptive evolution control of the proposed method (E1): ρ, rank agreement τ and "
                        "normalised ensemble spread u against the share of the budget used; median and interquartile "
                        "band over runs.", "analysis/control_traces.csv.gz")
    W.done(name, "written")


def fig_parity(W: Writer, D: Data, name="fig_surrogate_parity"):
    files = sorted(D.s.glob("*_test_predictions.csv"))
    nets = [n for n in NET_ORDER if any(p.name.startswith(n + "_") for p in files)]
    if not nets:
        return W.done(name, "skipped (no surrogate test predictions)")
    models = ["gnn", "tree"]
    fig, axes = plt.subplots(len(nets), 2, figsize=(COL1 + 0.3, 1.7 * len(nets) + 0.3), squeeze=False)
    for r, net in enumerate(nets):
        pred = pd.read_csv(D.s / f"{net}_test_predictions.csv")
        info = json.loads((D.s / f"{net}_train_info.json").read_text())
        for c, mdl in enumerate(models):
            ax = axes[r, c]
            if f"{mdl}_y_mean" not in pred:
                ax.axis("off")
                continue
            t0, pen = info["tstt0"], info["penalty_per_trip"]
            d_hat = (t0 * pred[f"{mdl}_y_mean"] + pen * pred["unmet"]) / t0
            d = pred["delta"] / t0
            disc = pred["unmet"] > 0
            ax.scatter(d[~disc], d_hat[~disc], s=3, alpha=0.5, color="#0072B2", lw=0, label="connected")
            ax.scatter(d[disc], d_hat[disc], s=3, alpha=0.6, color="#D55E00", lw=0, label="disconnected")
            lim = [min(d.min(), d_hat.min()), max(d.max(), d_hat.max())]
            ax.plot(lim, lim, color="black", lw=0.6, ls="--")
            ax.set_xscale("symlog", linthresh=0.01)
            ax.set_yscale("symlog", linthresh=0.01)
            ax.set_xlabel("Exact Δ / TSTT$_0$")
            ax.set_ylabel("Predicted Δ / TSTT$_0$")
            ax.set_title(f"{NET_NAME.get(net, net)}: {'GNN ensemble' if mdl == 'gnn' else 'XGBoost ensemble'}")
    axes[0, 0].legend(fontsize=5.5, markerscale=2, loc="upper left")
    fig.tight_layout()
    W.figure(fig, name, "Surrogate accuracy on the unseen test scenarios: predicted vs exact extra travel time "
                        "(relative to the intact TSTT), symmetric log axes.", "surrogate/*_test_predictions.csv")
    W.done(name, "written")


def fig_cost(W: Writer, D: Data, name="fig_computing_cost_breakdown"):
    df = D.runs()
    e1 = df[(df["experiment"] == "E1_main") & df["method"].isin(SEARCH_METHODS + ["greedy_ratio"])]
    if e1.empty:
        return W.done(name, "skipped (no E1 runs)")
    keys = groups(e1)
    fig, axes = grid(len(keys), panel_h=1.9)
    for ax, (net, n) in zip(axes.flat, keys):
        sub = e1[(e1["network"] == net) & (e1["n"] == n)]
        ms = [m for m in MAIN_ORDER if m in set(sub["method"])]
        g = sub.groupby("method")[["charged_solve_s", "overhead_s"]].mean().reindex(ms)
        x = np.arange(len(ms))
        ax.bar(x, g["charged_solve_s"] / 60, color="#0072B2", label="Exact equilibrium solves")
        ax.bar(x, g["overhead_s"] / 60, bottom=g["charged_solve_s"] / 60, color="#E69F00",
               label="Search and surrogate overhead")
        ax.set_xticks(x, [mname(m) for m in ms], rotation=45, ha="right", fontsize=6)
        ax.set_ylabel("Mean computing time per run (min)")
        ax.set_title(net_label(net, n))
        ax.grid(axis="x", visible=False)
    axes.flat[0].legend(fontsize=6)
    fig.tight_layout()
    W.figure(fig, name, "Mean computing time per run at the equal exact-solve budget (E1), split into charged "
                        "equilibrium-solve time and search/surrogate overhead.", "analysis/runs_all.csv (E1)")
    W.done(name, "written")


def fig_quality_time(W: Writer, D: Data, name="fig_quality_vs_time"):
    df = D.runs()
    e1 = df[(df["experiment"] == "E1_main") & df["method"].isin(MAIN_ORDER)]
    if e1.empty:
        return W.done(name, "skipped (no E1 runs)")
    keys = groups(e1)
    fig, axes = grid(len(keys), panel_h=2.0, max_cols=3)
    for ax, (net, n) in zip(axes.flat, keys):
        sub = e1[(e1["network"] == net) & (e1["n"] == n)]
        g = sub.groupby("method").agg(gap=("gap_pct", "mean"), t=("wall_s", "mean"), tt=("total_s", "mean"))
        for m, r in g.iterrows():
            t = max(r.tt if np.isfinite(r.tt) and r.tt > 0 else r.t, 1e-2)
            ax.scatter(t, max(r.gap, 1e-3), color=COLOR.get(m, "#555"), s=40 if m == PROPOSED else 16,
                       marker="*" if m == PROPOSED else "o", zorder=3, label=mname(m), edgecolors="none")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Mean computing time per run (s)")
        ax.set_ylabel("Mean gap (%)")
        ax.set_title(net_label(net, n))
    h, lab = [], []
    for ax in axes.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), fontsize=6)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    W.figure(fig, name, "Solution quality against computing time per method at the equal exact-solve budget (E1); "
                        "rules take < 0.01 s and are drawn at 0.01 s; gaps below 0.001 % are drawn at 0.001 %.",
             "analysis/runs_all.csv (E1)")
    W.done(name, "written")


def fig_robustness(W: Writer, D: Data, name="fig_robustness_damage_type"):
    df = D.runs()
    e1 = df[(df["experiment"] == "E1_main") & df["method"].isin(SEARCH_METHODS + ["greedy_ratio"])]
    if e1.empty or e1["damage_type"].nunique() < 2:
        return W.done(name, "skipped (need E1 runs with both damage types)")
    nets = [n for n in NET_ORDER if n in set(e1["network"])]
    fig, axes = plt.subplots(len(nets), 1, figsize=(COL2, 1.8 * len(nets) + 0.3), squeeze=False)
    types = sorted(e1["damage_type"].unique())
    for ax, net in zip(axes[:, 0], nets):
        sub = e1[e1["network"] == net]
        ms = [m for m in MAIN_ORDER if m in set(sub["method"])]
        pos, data, cols = [], [], []
        for i, m in enumerate(ms):
            for j, t in enumerate(types):
                pos.append(i * (len(types) + 1) + j)
                data.append(sub[(sub["method"] == m) & (sub["damage_type"] == t)]["gap_pct"].dropna().to_numpy())
                cols.append(COLOR.get(m, "#999"))
        bp = ax.boxplot(data, positions=pos, widths=0.8, patch_artist=True, showfliers=False,
                        medianprops=dict(color="black", lw=0.8), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6),
                        boxprops=dict(lw=0.6))
        for k, (patch, c) in enumerate(zip(bp["boxes"], cols)):
            patch.set_facecolor(c)
            patch.set_alpha(0.85 if k % len(types) == 0 else 0.4)
            if k % len(types) == 1:
                patch.set_hatch("////")
        ax.set_xticks([i * (len(types) + 1) + (len(types) - 1) / 2 for i in range(len(ms))],
                      [mname(m) for m in ms], fontsize=6)
        symlog_gap(ax)
        ax.set_ylabel("Gap (%)")
        ax.set_title(f"{NET_NAME.get(net, net)} (solid: {types[0]} damage; hatched: {types[1]} damage)")
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    W.figure(fig, name, "Robustness across damage patterns: gap per method for random and spatially clustered damage "
                        "scenarios (E1, all crew counts and seeds).", "analysis/runs_all.csv (E1)")
    W.done(name, "written")


def fig_recovery_example(W: Writer, D: Data, name="fig_recovery_profile_example"):
    """Illustration of the objective on one Sioux Falls instance whose exact state table is known: extra travel time
    over the recovery horizon for the best schedules found by three methods (area under each curve = loss)."""
    df = D.runs()
    e1 = df[(df["experiment"] == "E1_main") & (df["network"] == "SiouxFalls") & (df["K"] == 2)]
    if e1.empty:
        e1 = df[(df["network"] == "SiouxFalls")]
    tables = D.table_paths()
    cand = [sid for sid in tables if sid in set(e1["scenario_id"])]
    if not cand:
        return W.done(name, "skipped (no Sioux Falls run on an instance with an exact state table)")
    sid = sorted(cand, key=lambda s: (("_R14_" not in s), s))[0]
    tab = np.load(tables[sid])
    tstt, unmet, mask = tab["tstt"], tab["unmet"], tab["mask"]
    pen = float(e1["penalty_per_trip"].iloc[0])
    tstt0 = float(e1["tstt0"].iloc[0])
    delta = dict(zip(mask.tolist(), (tstt + pen * unmet - tstt0).tolist()))
    scen = json.loads((D.processed / "scenarios" / "SiouxFalls_test.json").read_text())
    sc = next(s for s in scen if s["scenario_id"] == sid)
    dur = np.asarray(sc["duration"], float)
    sub = e1[e1["scenario_id"] == sid]
    K = int(sub["K"].mode().iloc[0])
    sub = sub[sub["K"] == K]
    show = [m for m in ["rule_flow_ratio", "ga_exact", PROPOSED] if m in set(sub["method"])]
    from .objective import completion_times, schedule_events
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.2), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axes[0]
    best_crews = {}
    for m in show:
        r = sub[sub["method"] == m].sort_values("best_loss").iloc[0]
        crews = json.loads(r["best_crews"])
        best_crews[m] = crews
        C = completion_times(crews, dur)
        masks, dts, times = schedule_events(C)
        vals = [delta[int(mm)] / tstt0 for mm in masks]
        t = list(times) + [times[-1] + dts[-1]]
        ax.step(t, vals + [0.0], where="post", color=COLOR.get(m, "#555"), label=mname(m),
                lw=1.6 if m == PROPOSED else 1.0)
    ax.set_xlabel("Days after the disaster")
    ax.set_ylabel("Extra travel time / TSTT$_0$")
    ax.legend(fontsize=6)
    ax = axes[1]
    crews = best_crews.get(PROPOSED) or next(iter(best_crews.values()))
    for k, c in enumerate(crews):
        t = 0.0
        for j in c:
            ax.barh(k, dur[j], left=t, color="#D55E00" if sc["residual"][j] == 0 else "#E69F00",
                    edgecolor="white", lw=0.6)
            ax.text(t + dur[j] / 2, k, str(j + 1), ha="center", va="center", fontsize=5.5, color="white")
            t += dur[j]
    ax.set_yticks(range(len(crews)), [f"Crew {k + 1}" for k in range(len(crews))])
    ax.set_xlabel("Days after the disaster")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    W.figure(fig, name, f"Recovery profile of the best schedules found on instance {sid} (K = {K}; left; the area under "
                        "each curve is the resilience loss) and the crew schedule of the proposed method (right; dark: "
                        "closed segment, light: partially damaged; numbers: repair jobs).",
             f"analysis/runs_all.csv, data/reference/{sid}_table.npz")
    W.done(name, "written")


# ---------------------------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------------------------
def tab_networks(W: Writer, D: Data, name="tab_networks"):
    p = D.processed / "network_catalog.csv"
    if not p.exists():
        return W.done(name, "skipped (no network catalog)")
    c = pd.read_csv(p)
    c = c[c["network"].isin(NET_ORDER)].copy()
    c["order"] = c["network"].map(NET_ORDER.index)
    c = c.sort_values("order")
    cols = [k for k in ["network", "nodes", "links", "zones", "segments", "damage_eligible_segments",
                        "od_pairs_positive", "total_demand", "time_unit"] if k in c]
    out = c[cols].copy()
    W_ = out.copy()
    W_["network"] = W_["network"].map(NET_NAME)
    for k in cols[1:]:
        if k in ("time_unit",):
            continue
        W_[k] = W_[k].map(lambda v: fmt_num(v, 1) if isinstance(v, float) and not float(v).is_integer()
                          else fmt_num(int(v)))
    hdr = ["Network", "Nodes", "Links", "Zones", "Segments", "Damage-eligible", "OD pairs", "Demand (trips)",
           "Time unit"][:len(cols)]
    W.table(out, name, "Benchmark networks (Transportation Networks for Research).", "data/processed/network_catalog.csv",
            tabular(W_.reset_index(drop=True), header=hdr))
    W.done(name, "written")


def tab_methods(W: Writer, D: Data, name="tab_methods"):
    from .experiments import METHODS
    rows = [dict(method=m, name=mname(m), kind=s["kind"], role=s["role"]) for m, s in METHODS.items()]
    df = pd.DataFrame(rows)
    t = pd.DataFrame(dict(Method=[tname(m) for m in df["method"]], Type=df["kind"].map(latex_escape),
                          Role=df["role"].map(latex_escape)))
    W.table(df, name, "Methods compared (identifier, display name, type and role in the study).",
            "src/ue_recovery/experiments.py (METHODS)", tabular(t, align="llp{8cm}"))
    W.done(name, "written")


def _gap_matrix(e: pd.DataFrame, order: list):
    keys = groups(e)
    rows, best = [], {}
    for m in [x for x in order if x in set(e["method"])]:
        row = dict(method=m)
        for net, n in keys:
            s = e[(e["method"] == m) & (e["network"] == net) & (e["n"] == n)]["gap_pct"]
            row[(net, n, "mean")] = s.mean() if len(s) else np.nan
            row[(net, n, "sd")] = s.std() if len(s) > 1 else np.nan
            row[(net, n, "runs")] = len(s)
        rows.append(row)
    return keys, rows


def tab_gap_summary(W: Writer, D: Data, experiment: str, order: list, name: str, description: str):
    df = D.runs()
    e = df[(df["experiment"] == experiment) & (df["variant"] == "")]
    if e.empty:
        return W.done(name, f"skipped (no {experiment} runs)")
    keys, rows = _gap_matrix(e, order)
    csv = pd.DataFrame([{("method" if k == "method" else f"{k[0]}_n{k[1]}_{k[2]}"): v for k, v in r.items()}
                        for r in rows])
    disp = pd.DataFrame(dict(Method=[tname(r["method"]) for r in rows]))
    bold = {}
    for net, n in keys:
        col = f"{NET_NAME.get(net, net)}, $n={n}$"
        means = [r[(net, n, "mean")] for r in rows]
        disp[col] = [f"{fmt_num(r[(net, n, 'mean')])} ({fmt_num(r[(net, n, 'sd')])})" if r[(net, n, "runs")] else "--"
                     for r in rows]
        finite = [v for v in means if np.isfinite(v)]
        if finite:
            mn = min(finite)
            bold[col] = {i for i, v in enumerate(means) if np.isfinite(v) and v <= mn + 1e-12}
    W.table(csv, name, description, f"analysis/runs_all.csv ({experiment})",
            tabular(disp, align="l" + "c" * len(keys), bold=bold))
    W.done(name, "written")


def tab_tests(W: Writer, D: Data, experiment: str, name: str, description: str):
    try:
        t = D.get(f"analysis/tests_{experiment}_aggregate.csv")
    except FileNotFoundError:
        return W.done(name, f"skipped (no aggregate tests for {experiment})")
    if t.empty:
        return W.done(name, "skipped (empty)")
    t["order"] = t["network"].map(lambda n: NET_ORDER.index(n) if n in NET_ORDER else 9)
    t = t.sort_values(["order", "p_holm"]).drop(columns="order")
    disp = pd.DataFrame({"Network": t["network"].map(NET_NAME), "Comparator": [tname(m) for m in t["method_b"]],
                         "Instances": t["n_instances"].map(lambda v: fmt_num(int(v))),
                         r"Median $\Delta$gap (pp)": t["median_diff"].map(lambda v: fmt_num(v, 3)),
                         "$r$": t["rank_biserial"].map(lambda v: fmt_num(v, 2)),
                         "$A_{12}$": t["a12_instances"].map(lambda v: fmt_num(v, 2)),
                         "$p$": t["p"].map(fmt_p), r"$p_{\mathrm{Holm}}$": t["p_holm"].map(fmt_p)})
    W.table(t, name, description, f"analysis/tests_{experiment}_aggregate.csv",
            tabular(disp.reset_index(drop=True), align="llrrrrrr", header=list(disp.columns)))
    W.done(name, "written")


def tab_friedman(W: Writer, D: Data, experiment: str, name: str, description: str):
    try:
        fr = D.get(f"analysis/friedman_{experiment}.csv")
        rk = D.get(f"analysis/ranks_{experiment}.csv")
    except FileNotFoundError:
        return W.done(name, f"skipped (no Friedman results for {experiment})")
    if fr.empty:
        return W.done(name, "skipped (empty)")
    piv = rk.pivot_table(index="method", columns="network", values="avg_rank")
    nets = [n for n in NET_ORDER if n in piv.columns]
    piv = piv[nets]
    piv = piv.loc[piv.mean(axis=1).sort_values().index]
    disp = pd.DataFrame(dict(Method=[tname(m) for m in piv.index]))
    bold = {}
    for n in nets:
        col = NET_NAME[n]
        disp[col] = [fmt_num(v, 2) for v in piv[n]]
        bold[col] = {i for i, v in enumerate(piv[n]) if np.isfinite(v) and v <= piv[n].min() + 1e-12}
    foot = []
    for r in fr.itertuples():
        foot.append(f"{NET_NAME.get(r.network, r.network)}: $\\chi^2={r.chi2:.1f}$, $p={fmt_p(r.p).replace('$', '')}$, "
                    f"blocks $={r.n_blocks}$, CD$_{{0.05}}={r.nemenyi_cd_0p05:.2f}$")
    latex = tabular(disp, align="l" + "c" * len(nets), bold=bold) + "% Friedman tests: " + "; ".join(foot) + "\n"
    W.table(piv.reset_index(), name, description, f"analysis/ranks_{experiment}.csv, friedman_{experiment}.csv", latex)
    W.done(name, "written")


def tab_cost(W: Writer, D: Data, name="tab_computing_cost_E1"):
    df = D.runs()
    e1 = df[df["experiment"] == "E1_main"]
    if e1.empty:
        return W.done(name, "skipped (no E1 runs)")
    g = e1.groupby(["network", "n", "method"]).agg(runs=("total_s", "size"), n_exact=("n_exact", "mean"),
                                                    solve_s=("charged_solve_s", "mean"),
                                                    overhead_s=("overhead_s", "mean"), total_s=("total_s", "mean"),
                                                    wall_s=("wall_s", "mean")).reset_index()
    g = g[g["method"].isin(MAIN_ORDER)]
    g["mo"] = g["method"].map(MAIN_ORDER.index)
    g["no"] = g["network"].map(lambda n: NET_ORDER.index(n) if n in NET_ORDER else 9)
    g = g.sort_values(["no", "n", "mo"]).drop(columns=["mo", "no"])
    disp = pd.DataFrame({"Network": [net_label(a, b) for a, b in zip(g["network"], g["n"])],
                         "Method": [tname(m) for m in g["method"]], "Runs": g["runs"].map(lambda v: fmt_num(int(v))),
                         "Exact solves": g["n_exact"].map(lambda v: fmt_num(v, 0)),
                         "Solve time (s)": g["solve_s"].map(lambda v: fmt_num(v, 1)),
                         "Overhead (s)": g["overhead_s"].map(lambda v: fmt_num(v, 1)),
                         "Total (s)": g["total_s"].map(lambda v: fmt_num(v, 1))})
    W.table(g, name, "Mean computational effort per run at equal exact-solve budget (E1): distinct exact equilibrium "
                     "solves, charged solve time, search/surrogate overhead and their sum.", "analysis/runs_all.csv (E1)",
            tabular(disp.reset_index(drop=True), align="llrrrrr", header=list(disp.columns)))
    W.done(name, "written")


def tab_certified(W: Writer, D: Data, name="tab_certified_optimum_rates"):
    df = D.runs()
    e1 = df[(df["experiment"] == "E1_main") & (df["reference_type"] == "certified_optimum")]
    if e1.empty:
        return W.done(name, "skipped (no certified instances in E1)")
    # v2: attainment within config.CERT_RTOL (relative) of the optimum; networks with certified optima
    e1 = e1.assign(net_short=e1["network"].map({"SiouxFalls": "SF", "Anaheim": "AN", "ChicagoSketch": "CH"}))
    g = e1.groupby(["net_short", "n", "K", "method"])["attained_reference"].mean().mul(100).unstack(
        ["net_short", "n", "K"])
    g = g.reindex([m for m in MAIN_ORDER if m in g.index])
    disp = pd.DataFrame(dict(Method=[tname(m) for m in g.index]))
    bold = {}
    for (net, n, K) in g.columns:
        col = f"{net} $n={int(n)}$, $K={int(K)}$"
        disp[col] = [fmt_num(v, 1) for v in g[(net, n, K)]]
        bold[col] = {i for i, v in enumerate(g[(net, n, K)]) if np.isfinite(v) and v >= g[(net, n, K)].max() - 1e-12}
    csv = g.copy()
    csv.columns = [f"{net}_n{int(n)}_K{int(K)}_percent_at_optimum" for net, n, K in g.columns]
    W.table(csv.reset_index(), name, "Share of runs (%) that reach the certified optimum within relative 1e-7 "
                                     "(equal exact-solve budget, E1 + R1).",
            "analysis/runs_all.csv (E1 + R1, certified instances)", tabular(disp, align="l" + "c" * len(g.columns),
                                                                            bold=bold))
    W.done(name, "written")


def tab_solves_to_target(W: Writer, D: Data, name="tab_solves_to_target_E1"):
    try:
        s = D.get("analysis/solves_to_target_summary.csv")
    except FileNotFoundError:
        return W.done(name, "skipped (no solves-to-target summary)")
    s["variant"] = s["variant"].fillna("")
    s = s[(s["experiment"] == "E1_main") & (s["variant"] == "") & (s["target_pct"].isin([1.0, 0.1]))
          & s["method"].isin(SEARCH_METHODS)]
    if s.empty:
        return W.done(name, "skipped (no E1 rows)")
    g = s.groupby(["network", "n", "method", "target_pct"]).agg(reach=("reach_rate", "mean"),
                                                               solves=("n_exact_median", "median")).reset_index()
    g["no"] = g["network"].map(lambda n: NET_ORDER.index(n) if n in NET_ORDER else 9)
    g["mo"] = g["method"].map(SEARCH_METHODS.index)
    g = g.sort_values(["no", "n", "target_pct", "mo"], ascending=[True, True, False, True])
    disp = pd.DataFrame({"Network": [net_label(a, b) for a, b in zip(g["network"], g["n"])],
                         "Target gap (%)": g["target_pct"].map(lambda v: fmt_num(v, 1)),
                         "Method": [tname(m) for m in g["method"]],
                         "Reach rate (%)": (100 * g["reach"]).map(lambda v: fmt_num(v, 0)),
                         "Median exact solves": g["solves"].map(lambda v: fmt_num(v, 0))})
    W.table(g.drop(columns=["no", "mo"]), name, "Exact equilibrium solves needed to reach a 1 % and 0.1 % gap (E1): "
            "share of runs that reach the target within the budget and median solves among them.",
            "analysis/solves_to_target_summary.csv", tabular(disp.reset_index(drop=True), align="lrlrr",
                                                              header=list(disp.columns)))
    W.done(name, "written")


def tab_e3(W: Writer, D: Data, name="tab_parameter_sensitivity_E3"):
    try:
        t = D.get("evaluation/e3_variants_vs_default.csv")
    except FileNotFoundError:
        return W.done(name, "skipped (no E3 evaluation)")
    if t.empty:
        return W.done(name, "skipped (empty)")
    disp = pd.DataFrame({"Method": [tname(m) for m in t["method"]], "Variant": t["variant"].map(latex_escape),
                         "Pairs": t["pairs"].map(lambda v: fmt_num(int(v))),
                         "Mean gap, variant (%)": t["gap_mean_variant"].map(lambda v: fmt_num(v, 3)),
                         "Mean gap, default (%)": t["gap_mean_default"].map(lambda v: fmt_num(v, 3)),
                         "$r$": t["rank_biserial_variant_better"].map(lambda v: fmt_num(v, 2)),
                         "$p$": t["p"].map(fmt_p), r"$p_{\mathrm{Holm}}$": t["p_holm"].map(fmt_p)})
    W.table(t, name, "Parameter study (E3): each variant against its default configuration, Wilcoxon paired by "
                     "(scenario, seed), Holm-adjusted over all variants; r > 0 means the variant has lower gaps.",
            "evaluation/e3_variants_vs_default.csv", tabular(disp, align="llrrrrrr", header=list(disp.columns)))
    W.done(name, "written")


def tab_e4(W: Writer, D: Data, name="tab_equal_wallclock_E4"):
    """v2: v1 E4 (shared nodes) and R5 (exclusive nodes) side by side (analysis/wallclock_summary.csv)."""
    try:
        s = D.get("analysis/wallclock_summary.csv")
    except FileNotFoundError:
        return W.done(name, "skipped (no equal wall-clock results)")
    s["no"] = s["network"].map(lambda n: NET_ORDER.index(n) if n in NET_ORDER else 9)
    order = ["ga_exact", "ga_exact_p10", "sa_exact", "greedy_ratio", "greedy_ratio_sa", "ga_tree_fixed", "ga_gnn_fixed",
             "ga_gnn_adaptive", "ga_gnn_adaptive_gs"]
    s["mo"] = s["method"].map(lambda m: order.index(m) if m in order else 9)
    s = s.sort_values(["no", "n", "experiment", "mo"])
    exp_name = {"E4_wallclock": "v1 E4 (shared)", "R5_wallclock_exclusive": "v2 R5 (exclusive)"}
    disp = pd.DataFrame({"Network": [net_label(a, b) for a, b in zip(s["network"], s["n"])],
                         "Nodes": s["experiment"].map(exp_name), "Method": [tname(m) for m in s["method"]],
                         "Runs": s["runs"].map(lambda v: fmt_num(int(v))),
                         "Mean gap (%)": s["gap_mean"].map(lambda v: fmt_num(v, 3)),
                         "Median gap (%)": s["gap_median"].map(lambda v: fmt_num(v, 3)),
                         r"Runs $\le$1\,\% (\%)": (100 * s["hit_1"]).map(lambda v: fmt_num(v, 0)),
                         "Exact solves": s["n_exact_mean"].map(lambda v: fmt_num(v, 0))})
    W.table(s.drop(columns=["no", "mo"]), name, "Equal wall-clock comparison: gaps at the same time limit; v1 E4 on "
                                                "shared nodes and the v2 replication R5 on exclusive nodes.",
            "analysis/wallclock_summary.csv", tabular(disp.reset_index(drop=True), align="lllrrrrr",
                                                      header=list(disp.columns)))
    W.done(name, "written")


def tab_surrogate(W: Writer, D: Data, name="tab_surrogate_accuracy"):
    rows = []
    for net in NET_ORDER:
        p = D.s / f"{net}_surrogate_metrics.csv"
        if p.exists():
            m = pd.read_csv(p)
            rows.append(m[(m["split"] == "test") & m["subset"].isin(["all", "config_unseen_in_train"])])
    if not rows:
        return W.done(name, "skipped (no surrogate metrics)")
    t = pd.concat(rows)
    t["no"] = t["network"].map(lambda n: NET_ORDER.index(n) if n in NET_ORDER else 9)
    mo = {"gnn": 0, "tree": 1, "ridge_global": 2}
    t["mo"] = t["model"].map(lambda m: mo.get(m, 9))
    t = t.sort_values(["no", "subset", "mo"])
    mlab = {"gnn": "GNN ensemble", "tree": "XGBoost ensemble", "ridge_global": "Ridge (global features)"}
    disp = pd.DataFrame({"Network": t["network"].map(NET_NAME),
                         "Test states": t["subset"].map({"all": "all", "config_unseen_in_train": "unseen configurations"}),
                         "Model": t["model"].map(lambda m: mlab.get(m, m)),
                         "States": t["n_states"].map(lambda v: fmt_num(int(v))),
                         r"$R^2$ (asinh $y$)": t["r2_asinh_y"].map(lambda v: fmt_num(v, 3)),
                         "Median rel. error": t["median_rel_err_delta"].map(lambda v: fmt_num(v, 3)),
                         r"Kendall $\tau$": t["mean_within_scenario_kendall"].map(lambda v: fmt_num(v, 3)),
                         r"$\pm2\sigma$ coverage": t["coverage_2sd"].map(lambda v: fmt_num(v, 2))})
    W.table(t.drop(columns=["no", "mo"]), name, "Offline surrogate accuracy on the unseen test scenarios (all test "
            "states and the states whose damage configuration never occurs in training).",
            "surrogate/*_surrogate_metrics.csv", tabular(disp.reset_index(drop=True), align="lllrrrrr",
                                                         header=list(disp.columns)))
    W.done(name, "written")


def tab_robustness(W: Writer, D: Data, name="tab_robustness_E1"):
    df = D.runs()
    e1 = df[(df["experiment"] == "E1_main") & df["method"].isin(SEARCH_METHODS + ["greedy_ratio"])]
    if e1.empty:
        return W.done(name, "skipped (no E1 runs)")
    g = e1.groupby(["network", "damage_type", "method"]).agg(
        runs=("gap_pct", "size"), mean=("gap_pct", "mean"), median=("gap_pct", "median"),
        p90=("gap_pct", lambda x: float(np.quantile(x, 0.9))), worst=("gap_pct", "max")).reset_index()
    g["no"] = g["network"].map(lambda n: NET_ORDER.index(n) if n in NET_ORDER else 9)
    g["mo"] = g["method"].map(lambda m: MAIN_ORDER.index(m) if m in MAIN_ORDER else 99)
    g = g.sort_values(["no", "damage_type", "mo"])
    disp = pd.DataFrame({"Network": g["network"].map(NET_NAME), "Damage": g["damage_type"].map(latex_escape),
                         "Method": [tname(m) for m in g["method"]], "Runs": g["runs"].map(lambda v: fmt_num(int(v))),
                         "Mean (%)": g["mean"].map(lambda v: fmt_num(v, 3)),
                         "Median (%)": g["median"].map(lambda v: fmt_num(v, 3)),
                         "90th pct. (%)": g["p90"].map(lambda v: fmt_num(v, 3)),
                         "Worst (%)": g["worst"].map(lambda v: fmt_num(v, 2))})
    W.table(g.drop(columns=["no", "mo"]), name, "Robustness (E1): gap distribution per damage pattern (random vs "
            "spatially clustered) over all instances, crew counts and seeds.", "analysis/runs_all.csv (E1)",
            tabular(disp.reset_index(drop=True), align="lllrrrrr", header=list(disp.columns)))
    W.done(name, "written")


def tab_controller(W: Writer, D: Data, name="tab_controller_behaviour"):
    try:
        c = D.get("evaluation/controller_behaviour.csv")
    except FileNotFoundError:
        return W.done(name, "skipped (no controller summary)")
    if c.empty:
        return W.done(name, "skipped (empty)")
    c["no"] = c["network"].map(lambda n: NET_ORDER.index(n) if n in NET_ORDER else 9)
    c = c.sort_values(["no", "n", "K"]).drop(columns="no")
    disp = pd.DataFrame({"Network": [net_label(a, b) for a, b in zip(c["network"], c["n"])],
                         "$K$": c["K"].map(lambda v: fmt_num(int(v))),
                         r"Mean $\rho$": c["rho_mean"].map(lambda v: fmt_num(v, 3)),
                         r"Final $\rho$": c["rho_final"].map(lambda v: fmt_num(v, 3)),
                         r"Mean $\tau$": c["tau_mean"].map(lambda v: fmt_num(v, 3)),
                         "Median $u$": c["u_median"].map(lambda v: fmt_num(v, 3)),
                         "Fine-tunings": c["n_finetunes"].map(lambda v: fmt_num(v, 0)),
                         "Generations": c["generations"].map(lambda v: fmt_num(v, 0))})
    W.table(c, name, "Behaviour of the adaptive evolution control (E1, proposed method; medians over runs).",
            "evaluation/controller_behaviour.csv", tabular(disp.reset_index(drop=True), align="lrrrrrrr",
                                                           header=list(disp.columns)))
    W.done(name, "written")


def tab_references(W: Writer, D: Data, name="tab_reference_values"):
    try:
        r = D.get("analysis/references.csv")
    except FileNotFoundError:
        return W.done(name, "skipped (no references)")
    r["no"] = r["network"].map(lambda n: NET_ORDER.index(n) if n in NET_ORDER else 9)
    r = r.sort_values(["no", "scenario_id", "K"]).drop(columns="no")
    disp = pd.DataFrame({"Network": r["network"].map(NET_NAME), "Instance": r["scenario_id"].map(latex_escape),
                         "$K$": r["K"].map(lambda v: fmt_num(int(v))),
                         "Reference": r["reference_type"].map({"certified_optimum": "certified optimum",
                                                               "best_known": "best known"}),
                         "Value": r["reference"].map(lambda v: f"{v:.6e}")})
    W.table(r, name, "Reference value of every instance (certified optimum where available, otherwise the best loss "
                     "found by any analysed run).", "analysis/references.csv",
            tabular(disp.reset_index(drop=True), align="lllll", header=list(disp.columns)))
    W.done(name, "written")


# ---------------------------------------------------------------------------------------------------------------
def make_all(results_dir: Path, figures_dir: Path, tables_dir: Path, processed_dir: Path, reference_dir: Path):
    plt.rcParams.update(STYLE)
    W = Writer(figures_dir, tables_dir)
    D = Data(results_dir, processed_dir, reference_dir)
    items = [
        lambda: fig_gap_boxplots(W, D, "E1_main", MAIN_ORDER, "fig_gap_distribution_E1",
                                 "Gap to the reference value per method at equal exact-solve budget (E1); boxes over "
                                 "scenarios, crew counts and seeds."),
        lambda: fig_anytime(W, D, "E1_main", "n_exact", "fig_convergence_solves_E1",
                            "Convergence: best gap found so far against exact equilibrium solves (E1). The GNN "
                            "surrogate-only GA is omitted: it solves exact equilibria only to re-check its final "
                            "schedules.", methods=[m for m in SEARCH_METHODS if m != "ga_gnn_surrogate_only"]),
        lambda: fig_anytime(W, D, "E1_main", "total_s", "fig_convergence_time_E1",
                            "Convergence: best gap found so far against computing time (overhead + charged solve "
                            "time) (E1)."),
        lambda: fig_certified(W, D),
        lambda: fig_ranks(W, D, "equal_budget", "fig_average_ranks_E1",
                          "Average Friedman ranks per network at an equal exact-solve budget (E1 + R1) with the "
                          "Nemenyi critical difference."),
        lambda: fig_gap_boxplots(W, D, "E2_ablation", ABLATION_ORDER, "fig_ablation_E2",
                                 "Ablation study (E2): gap of the proposed method and its variants."),
        lambda: fig_ranks(W, D, "E2_ablation", "fig_average_ranks_E2", "Average Friedman ranks of the ablation "
                                                                        "variants (E2)."),
        lambda: fig_sensitivity(W, D),
        lambda: fig_gap_boxplots(W, D, "E4_wallclock", ["ga_exact", "sa_exact", "ga_gnn_fixed", "ga_gnn_adaptive"],
                                 "fig_equal_wallclock_E4", "Equal wall-clock comparison (E4): gap at the same time "
                                                           "limit."),
        lambda: fig_control(W, D),
        lambda: fig_parity(W, D),
        lambda: fig_cost(W, D),
        lambda: fig_quality_time(W, D),
        lambda: fig_robustness(W, D),
        lambda: fig_recovery_example(W, D),
        lambda: tab_networks(W, D),
        lambda: tab_methods(W, D),
        lambda: tab_gap_summary(W, D, "E1_main", MAIN_ORDER, "tab_gap_summary_E1",
                                "Mean (standard deviation) gap in % per method and instance group at equal exact-solve "
                                "budget (E1); lowest mean in bold."),
        lambda: tab_friedman(W, D, "equal_budget", "tab_friedman_ranks_E1", "Average Friedman ranks at an equal "
                             "exact-solve budget (E1 + R1); lowest in bold; Friedman statistics in the trailing comment."),
        lambda: tab_certified(W, D),
        lambda: tab_cost(W, D),
        lambda: tab_solves_to_target(W, D),
        lambda: tab_gap_summary(W, D, "E2_ablation", ABLATION_ORDER, "tab_ablation_E2",
                                "Ablation study (E2): mean (standard deviation) gap in %."),
        lambda: tab_tests(W, D, "E2_ablation", "tab_statistical_tests_E2", "Proposed method vs each ablation variant "
                                                                           "across instances (E2)."),
        lambda: tab_e3(W, D),
        lambda: tab_e4(W, D),
        lambda: tab_tests(W, D, "E4_wallclock", "tab_statistical_tests_E4", "Proposed method vs each comparator at "
                                                                             "equal wall-clock time (E4)."),
        lambda: tab_surrogate(W, D),
        lambda: tab_robustness(W, D),
        lambda: tab_controller(W, D),
        lambda: tab_references(W, D),
    ]
    for it in items:
        try:
            it()
        except FileNotFoundError as e:
            W.done(getattr(it, "__name__", "item"), f"skipped (missing input: {Path(str(e.filename)).name})")
        except Exception as e:  # noqa: BLE001 - one broken item never blocks the others
            import traceback
            traceback.print_exc()
            W.done("item", f"error: {type(e).__name__}: {e}")
    return W.write_indexes()
