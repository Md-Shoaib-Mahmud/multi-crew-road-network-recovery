"""Figures of the research notebook that complement the two figures of the manuscript.

Every function draws one figure from data that the repository ships or that the notebook has already loaded (the
archived per-run records and analysis tables of the HPC study, the downloaded TNTP networks, the shipped damage
scenarios and surrogate training records) and returns ``(figure, values)``: ``values`` is a DataFrame with the plotted
numbers, so every figure can be checked against a table. No function runs an experiment or solves an equilibrium.

The style is the pipeline's figure style (serif fonts, colour-blind-safe colours, the proposed method in vermillion;
ue_recovery.publication) at notebook size, with line styles and markers that keep the figures readable in grayscale.
``show`` saves a figure under outputs/figures/ (PDF and PNG) and displays it.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ue_recovery.config import MODELS_DIR, OUTPUT_DIR, PROCESSED_DIR, RAW_DIR

from . import archive as A
from . import manuscript as M
from .present import instance as _instance

FIG_DIR = OUTPUT_DIR / "figures"
NETS = M.NETS
NET_NAME = {"SiouxFalls": "Sioux Falls", "Anaheim": "Anaheim", "ChicagoSketch": "Chicago-Sketch"}
NET_MARKER = {"SiouxFalls": "o", "Anaheim": "s", "ChicagoSketch": "^"}
NET_COLOR = {"SiouxFalls": "#0072B2", "Anaheim": "#D55E00", "ChicagoSketch": "#009E73"}
PROPOSED, PROPOSED_GS = M.PROPOSED, M.PROPOSED_GS
#: the 12 methods of the manuscript's Table III, in its order, with its names
TABLE3 = [k for k, _ in M.TABLE2]
#: search methods (they use the exact-solve budget progressively; the other methods are constructive)
SEARCH = ["sa_exact", "greedy_ratio_sa", "ga_exact_p10", "ga_exact_p10_gs", "ga_gnn_surrogate_only", "ga_tree_fixed",
          "ga_gnn_fixed_noft", PROPOSED, PROPOSED_GS]
#: line styles that separate the methods in grayscale
LINESTYLE = {"sa_exact": (0, (1, 1.2)), "greedy_ratio_sa": (0, (5, 1.5, 1, 1.5)), "ga_exact_p10": (0, (4, 1.6)),
             "ga_exact_p10_gs": (0, (6, 1.5)), "ga_gnn_surrogate_only": (0, (2, 2)), "ga_tree_fixed": (0, (3, 1, 1, 1)),
             "ga_gnn_fixed_noft": (0, (1, 2)), PROPOSED: "-", PROPOSED_GS: "-"}
MARKER = {"sa_exact": "v", "greedy_ratio_sa": "D", "ga_exact_p10": "s", "ga_exact_p10_gs": "P",
          "ga_gnn_surrogate_only": "X", "ga_tree_fixed": "^", "ga_gnn_fixed_noft": "<", PROPOSED: "o",
          PROPOSED_GS: "*", "rule_wspt_ue": "p", "mip_wct_ue": "h", "greedy_ratio": "d"}
#: residual capacity of a damaged segment -> (colour, line style, label)
RESIDUAL_STYLE = {0.0: ("#000000", "-", "closed"), 0.25: ("#D55E00", (0, (4, 1.5)), "25 % capacity"),
                  0.5: ("#E69F00", (0, (2, 1.2)), "50 % capacity"), 0.75: ("#56B4E9", (0, (1, 1)), "75 % capacity")}
EXAMPLE_SCENARIOS = ("TE_SiouxFalls_R10_s900000", "TE_Anaheim_C20_s900001")
EXPERIMENT_ORDER = ["E1_main", "R1_baselines", "E2_ablation", "E3_params", "E4_wallclock", "R5_wallclock_exclusive",
                    "E5_reference", "R2_lambda", "R3_control_signal", "R3_sa_tuning", "R0_regression"]
RC = {"font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
      "legend.fontsize": 9, "lines.linewidth": 1.5, "figure.dpi": 100}
#: resolution (dots per inch) at which figures are displayed in the notebook. Figures are drawn at their size in
#: inches with the font sizes of RC, so the text keeps a readable size at the notebook's width; figures that show a
#: main result of the study are displayed larger than supporting figures.
DISPLAY_DPI = {"key": 96, "supporting": 84}
#: groups of the search methods (legends of the anytime figure)
SEARCH_GROUPS = [("Proposed method", [PROPOSED, PROPOSED_GS]),
                 ("Exact-evaluation search", ["sa_exact", "greedy_ratio_sa", "ga_exact_p10", "ga_exact_p10_gs"]),
                 ("Other surrogate-assisted GAs", ["ga_tree_fixed", "ga_gnn_fixed_noft", "ga_gnn_surrogate_only"])]


def setup():
    """Apply the notebook figure style (the pipeline's style at notebook size) and return the pipeline's
    publication module, which holds the method names and colours of the study."""
    import matplotlib.pyplot as plt
    P = M._pipeline_style()
    plt.rcParams.update(RC)
    return P


def name(method: str) -> str:
    """Display name of a method: the manuscript's name (Table III) where it has one, else the pipeline's name."""
    from ue_recovery import publication as P
    return dict(M.TABLE2).get(method, P.METHOD_NAME.get(method, method))


def color(method: str) -> str:
    from ue_recovery import publication as P
    return P.COLOR.get(method, "#555555")


def show(fig, name: str | None = None, dpi: int | None = None, save: bool = True, key: bool = False):
    """Save `fig` as outputs/figures/<name>.pdf and .png (200 dpi; when `name` is given and `save` is true), then
    display it as a PNG image and close it. The display resolution is `dpi`, by default DISPLAY_DPI["key"] for a main
    result (key=True) and DISPLAY_DPI["supporting"] otherwise."""
    if name and save:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG_DIR / f"{name}.pdf")
        fig.savefig(FIG_DIR / f"{name}.png", dpi=200)
    M.show_figure(fig, dpi=dpi or DISPLAY_DPI["key" if key else "supporting"])


def _grouped_legend(fig, handles: dict, groups, **kw):
    """Figure legend with one column per group of methods; the first entry of a column is the group's name in bold.
    `handles`: {method: artist}. Matplotlib fills a legend column by column, so blank entries pad short groups."""
    from matplotlib.lines import Line2D
    blank = Line2D([], [], lw=0, alpha=0)
    present = [(g, [m for m in ms if m in handles]) for g, ms in groups]
    present = [(g, ms) for g, ms in present if ms]
    rows = max(len(ms) for _, ms in present) + 1
    hs, labels, bold = [], [], []
    for g, ms in present:
        col = [(blank, g, True)] + [(handles[m], name(m), False) for m in ms]
        col += [(blank, " ", False)] * (rows - len(col))
        for h, lab, b in col:
            hs.append(h)
            labels.append(lab)
            bold.append(b)
    leg = fig.legend(hs, labels, ncol=len(present), **kw)
    for t, b in zip(leg.get_texts(), bold):
        if b:
            t.set_fontweight("bold")
    return leg


def _symlog_gap(ax, axis="y", linthresh=0.01):
    """Symmetric-log scale for gaps in %, which are often exactly 0 (certified optimum reached)."""
    from matplotlib.ticker import FixedLocator, NullFormatter
    (ax.set_yscale if axis == "y" else ax.set_xscale)("symlog", linthresh=linthresh, linscale=0.5)
    ticks = [0, 0.01, 0.1, 1, 10, 100]
    loc = ax.yaxis if axis == "y" else ax.xaxis
    loc.set_major_locator(FixedLocator(ticks))
    loc.set_minor_formatter(NullFormatter())
    (ax.set_yticklabels if axis == "y" else ax.set_xticklabels)(["0", "0.01", "0.1", "1", "10", "100"])


# ---------------------------------------------------------------------------------------------------- diagrams
def _box(ax, x, y, w, h, text, fc="white", ec="#333333", fs=8.2, lw=0.9, weight="normal"):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, weight=weight, linespacing=1.3, zorder=3)


def _arrow(ax, p, q, color="#333333", ls="-", lw=1.0):
    ax.annotate("", xy=q, xytext=p, zorder=1,
                arrowprops=dict(arrowstyle="-|>", lw=lw, color=color, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=9))


def workflow_diagram():
    """The computational study, stage by stage, and what this notebook does with each stage (with the stage's
    provenance tag). The proposed algorithm itself is not drawn: it is given once, as Algorithm 1. No data."""
    import matplotlib.pyplot as plt
    setup()
    stages = [("TNTP networks: Sioux Falls, Anaheim,\nChicago-Sketch (pinned commit)", "downloaded,\nSHA-256 verified",
               "COMPUTED"),
              ("Damage scenarios: 1,020 training,\n20 test (random / clustered)", "test scenarios regenerated\n"
               "from their seeds", "COMPUTED"),
              ("Exact UE states → GNN deep ensembles\n(5 members per network, GPU)", "trained models\nloaded and verified",
               "PRECOMPUTED-INPUT"),
              ("Certified optima of 24 instances\n(dynamic programming, enumeration)", "loaded as\nreference values",
               "HPC-ARCHIVED"),
              ("HPC campaigns: 19 methods, 72 instances,\n23,314 runs, 1,571.5 core-hours", "17 runs re-executed,\n"
               "compared with their records", "DEMO"),
              ("Analysis: gaps, Friedman ranks,\nstratified tests, bootstrap", "re-run on the\narchived run records",
               "RECOMPUTED"),
              ("Paper: Tables II–V, Figs. 1–2,\n345 printed values", "regenerated, every\nprinted value checked",
               "RECOMPUTED")]
    fig, ax = plt.subplots(figsize=(10.0, 6.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ys = np.linspace(0.875, 0.065, len(stages))
    h = 0.092
    ax.text(0.29, 0.985, "The study (HPC campaigns)", ha="center", va="top", fontsize=11.5, weight="bold")
    ax.text(0.795, 0.985, "What this notebook does", ha="center", va="top", fontsize=11.5, weight="bold")
    for i, (y, (txt, nb, lab)) in enumerate(zip(ys, stages)):
        _box(ax, 0.29, y, 0.56, h, txt, fc="#F2F2F2", fs=10.5)
        col = A._COLORS[lab]
        _box(ax, 0.795, y, 0.37, h, "", fc="white", ec=col, lw=1.8)
        ax.text(0.795, y + 0.014, nb, ha="center", va="center", fontsize=9.8, linespacing=1.25, zorder=3)
        ax.text(0.795, y - 0.032, lab, ha="center", va="center", fontsize=8.6, weight="bold", color=col, zorder=3)
        _arrow(ax, (0.575, y), (0.605, y), color=col, ls=(0, (2, 1.5)), lw=1.3)
        if i < len(stages) - 1:
            _arrow(ax, (0.29, y - h / 2), (0.29, ys[i + 1] + h / 2))
    fig.tight_layout(pad=0.4)
    return fig, pd.DataFrame(dict(stage=[s[0].replace("\n", " ") for s in stages], notebook=[s[2] for s in stages]))


# ---------------------------------------------------------------------------------------------------- data
def _link_segments(net):
    xy = net.node_xy
    return np.stack([xy[net.init], xy[net.term]], axis=1)


def _best_known_volume(net):
    from ue_recovery import tntp
    fl = tntp.read_flow(RAW_DIR / net.spec.folder / net.spec.flow_file)
    key = {(a, b): k for k, (a, b) in enumerate(zip(net.init + 1, net.term + 1))}
    vol = np.zeros(net.n_links)
    for a, b, v, _ in fl.itertuples(index=False):
        vol[key[(a, b)]] = v
    return vol


def network_maps(names=tuple(NETS)):
    """The test networks drawn from the downloaded node coordinates; every link is coloured by its volume/capacity
    ratio in the best-known user equilibrium of the intact network published with the data (COMPUTED)."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    from ue_recovery.network import load_network
    setup()
    fig, axes = plt.subplots(1, len(names), figsize=(11, 4.1))
    norm, cmap = Normalize(0, 1.5), plt.get_cmap("cividis")
    rows = []
    for ax, nm in zip(np.atleast_1d(axes), names):
        net = load_network(RAW_DIR, nm)
        segs = _link_segments(net)
        vc = _best_known_volume(net) / net.capacity
        ok = np.isfinite(segs).all(axis=(1, 2))
        order = np.argsort(vc[ok])                      # congested links on top
        lw = {"SiouxFalls": 2.2, "Anaheim": 0.9, "ChicagoSketch": 0.55}.get(nm, 0.8)
        ax.add_collection(LineCollection(segs[ok][order], array=vc[ok][order], cmap=cmap, norm=norm, linewidths=lw))
        zones = net.node_xy[: net.n_zones]
        ax.scatter(zones[:, 0], zones[:, 1], s=6 if nm == "SiouxFalls" else 1.2, c="#C00000", zorder=3, lw=0)
        ax.autoscale()
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{NET_NAME[nm]}\n{net.n_nodes} nodes, {net.n_links} links, {net.n_zones} zones")
        rows.append(dict(network=nm, nodes=net.n_nodes, links=net.n_links, zones=net.n_zones,
                         links_with_coordinates=int(ok.sum()), total_demand=net.total_demand,
                         vc_mean=float(vc.mean()), vc_p95=float(np.quantile(vc, 0.95)),
                         links_vc_above_1=int((vc > 1).sum())))
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=0.05, pad=0.04, aspect=45, extend="max")
    cb.set_label("volume / capacity in the best-known UE of the intact network (red dots: zone centroids)")
    return fig, pd.DataFrame(rows)


def damage_maps(scenario_ids=EXAMPLE_SCENARIOS, label_max_jobs: int = 14):
    """Damaged segments of test scenarios on their network: closed segments solid black, partially damaged ones
    dashed by residual capacity; job numbers (as in Fig. 1) for scenarios with at most `label_max_jobs` jobs; the
    epicentre of a clustered scenario as a star (PRECOMPUTED-INPUT scenarios on the downloaded networks)."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from ue_recovery.network import load_network
    from .demo import load_test_scenario
    setup()
    fig, axes = plt.subplots(1, len(scenario_ids), figsize=(11, 5.0))
    rows = []
    for ax, sid in zip(np.atleast_1d(axes), scenario_ids):
        sc = load_test_scenario(sid)
        net = load_network(RAW_DIR, sc.network)
        segs = _link_segments(net)
        ok = np.isfinite(segs).all(axis=(1, 2))
        ax.add_collection(LineCollection(segs[ok], colors="#C8C8C8", linewidths=0.7 if sc.n <= 14 else 0.45,
                                         zorder=1))
        for j, links in enumerate(sc.link_jobs(net)):
            r = float(sc.residual[j])
            col, ls, _ = RESIDUAL_STYLE[r]
            ax.add_collection(LineCollection(segs[links], colors=col, linestyles=[ls],
                                             linewidths=3.0 if sc.n <= 14 else 2.2, zorder=3))
            mid = segs[links].reshape(-1, 2).mean(axis=0)
            if sc.n <= label_max_jobs:
                ax.text(mid[0], mid[1], str(j + 1), ha="center", va="center", fontsize=8.5, zorder=4,
                        bbox=dict(boxstyle="circle,pad=0.18", fc="white", ec=col, lw=1.0))
            rows.append(dict(scenario_id=sid, job=j + 1, residual=r, duration_days=int(sc.duration[j]),
                             directed_links=len(links)))
        if sc.epicenter is not None:
            ax.plot(*sc.epicenter, marker="*", ms=16, color="#CC0000", mec="black", mew=0.6, zorder=5)
        ax.autoscale()
        ax.set_aspect("equal")
        ax.axis("off")
        closed = int((sc.residual == 0).sum())
        ax.set_title(f"{sid}\n{NET_NAME[sc.network]}, {sc.config.damage_type} damage: n = {sc.n} jobs, "
                     f"{closed} closed")
    handles = [Line2D([], [], color=c, ls=ls, lw=2.6, label=lab) for c, ls, lab in RESIDUAL_STYLE.values()]
    handles.append(Line2D([], [], color="#CC0000", marker="*", ms=12, mec="black", ls="", label="epicentre"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig, pd.DataFrame(rows)


def scenario_statistics():
    """The damage scenarios of the study (shipped files, PRECOMPUTED-INPUT): (a) residual capacity of the damaged
    segments by network and damage type, (b) repair durations, (c) total repair work per scenario."""
    import matplotlib.pyplot as plt
    from ue_recovery.datagen import load_scenarios
    setup()
    rows = []
    for net in NETS:
        for split in ("train", "test"):
            for s in load_scenarios(PROCESSED_DIR / "scenarios" / f"{net}_{split}.json"):
                for r, d in zip(s.residual, s.duration):
                    rows.append(dict(network=net, set=split, scenario_id=s.scenario_id, n=s.n,
                                     damage=s.config.damage_type, residual=float(r), duration=int(d)))
    jobs = pd.DataFrame(rows)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw=dict(width_ratios=[1.15, 1, 1.15]))
    # (a) composition
    comp = (jobs.groupby(["network", "damage"]).residual.value_counts(normalize=True).unstack(fill_value=0)
            .reindex(columns=sorted(RESIDUAL_STYLE)))
    comp = comp.reindex([(n, d) for n in NETS for d in ("random", "clustered") if (n, d) in comp.index])
    left = np.zeros(len(comp))
    yl = [f"{NET_NAME[n]}, {d}" for n, d in comp.index]
    hatch = {0.0: "", 0.25: "////", 0.5: "...", 0.75: ""}
    for r in comp.columns:
        c, _, lab = RESIDUAL_STYLE[r]
        ax[0].barh(yl, comp[r], left=left, color=c, hatch=hatch[r], edgecolor="white", lw=0.4, label=lab)
        left += comp[r].to_numpy()
    ax[0].invert_yaxis()
    ax[0].set_xlabel("share of damaged segments")
    ax[0].set_title("(a) residual capacity")
    ax[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.12), ncol=2, fontsize=8.5)
    ax[0].grid(False)
    # (b) durations
    for closed, c, lab in ((True, "#000000", "closed (residual 0)"), (False, "#E69F00", "partially damaged")):
        d = jobs[(jobs.residual == 0) == closed].duration
        cnt = d.value_counts(normalize=True).sort_index()
        ax[1].bar(cnt.index + (-0.2 if closed else 0.2), cnt.values, width=0.4, color=c, label=lab)
    ax[1].set_xlabel("repair duration $p_j$ (days)")
    ax[1].set_ylabel("share of segments")
    ax[1].set_title("(b) repair durations")
    ax[1].legend(fontsize=8.5)
    # (c) total work per scenario
    sc = jobs.groupby(["network", "scenario_id", "n"]).duration.sum().reset_index()
    groups = [(net, n) for net in NETS for n in M.SIZES[net]]
    data = [sc[(sc.network == net) & (sc.n == n)].duration.to_numpy() for net, n in groups]
    bp = ax[2].boxplot(data, orientation="vertical", patch_artist=True, widths=0.6, showfliers=False)
    for patch, (net, _) in zip(bp["boxes"], groups):
        patch.set(facecolor=NET_COLOR[net], alpha=0.35, edgecolor=NET_COLOR[net])
    ax[2].set_xticks(range(1, len(groups) + 1), [f"{M.SHORT[n]}\nn = {k}" for n, k in groups], fontsize=8.5)
    ax[2].set_ylabel("total repair work $\\Sigma_j\\,p_j$ (days)")
    ax[2].set_title("(c) total repair work per scenario")
    fig.tight_layout()
    summary = (jobs.groupby(["network", "set", "damage"])
               .agg(scenarios=("scenario_id", "nunique"), damaged_segments=("residual", "size"),
                    share_closed=("residual", lambda r: float((r == 0).mean())),
                    mean_days_closed=("duration", lambda d: float(d[jobs.loc[d.index, "residual"] == 0].mean())),
                    mean_days_partial=("duration", lambda d: float(d[jobs.loc[d.index, "residual"] > 0].mean())))
               .reset_index())
    return fig, summary


def training_curves():
    """Training of the shipped GNN ensembles (PRECOMPUTED-INPUT, models/training_records): loss on the validation
    states (MSE of the standardized target z) per epoch for each member, and training loss (dashed)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    setup()
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), sharey=False)
    rows = []
    for ax, net in zip(axes, NETS):
        h = pd.read_csv(MODELS_DIR / "training_records" / f"{net}_gnn_history.csv")
        info = json.loads((MODELS_DIR / "training_records" / f"{net}_train_info.json").read_text(encoding="utf-8"))
        for m, g in h.groupby("member"):
            c = plt.get_cmap("viridis")(m / max(1, h.member.max()))
            # a member whose best validation loss exceeds 3 x the median of the members is retrained from a new
            # initialisation, and the best attempt is kept (gnn.GNNEnsemble.repair_outliers); the epoch counter
            # restarts with every attempt. Discarded attempts are drawn thin and grey.
            ep = g.epoch.to_numpy()
            attempt = np.r_[0, np.cumsum(ep[1:] <= ep[:-1])]
            best_attempt = int(g.groupby(attempt).val_z_mse.min().idxmin())
            for a in range(int(attempt.max()) + 1):
                ga, kept_a = g[attempt == a], a == best_attempt
                ax.plot(ga.epoch, ga.val_z_mse, color=c if kept_a else "#9A9A9A", lw=1.3 if kept_a else 0.8,
                        ls="-" if kept_a else (0, (1, 1)), label=f"member {m + 1}" if kept_a else None)
                if kept_a:
                    ax.plot(ga.epoch, ga.train_loss, color=c, lw=0.8, ls=(0, (2, 1.5)), alpha=0.8)
            kept = g[attempt == best_attempt]
            rows.append(dict(network=net, member=m + 1, attempts=int(attempt.max()) + 1,
                             epochs=int(kept.epoch.max() + 1), best_val_z_mse=float(kept.val_z_mse.min()),
                             last_train_loss=float(kept.train_loss.iloc[-1])))
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.set_title(f"{NET_NAME[net]}", weight="bold", pad=17)
        ax.text(0.5, 1.015, f"H = {info['gnn_hidden']}, {info['gnn_layers']} layers, "
                f"{info['gnn_train_seconds'] / 3600:.2f} h of training", transform=ax.transAxes, ha="center",
                va="bottom", fontsize=9, color="#555555")
    axes[0].set_ylabel("loss (MSE of the standardized target)")
    cmap = plt.get_cmap("viridis")
    members = sorted({r["member"] for r in rows})
    hs = [Line2D([], [], color=cmap((m - 1) / max(1, max(members) - 1)), lw=1.6) for m in members]
    hs += [Line2D([], [], color="#333333", lw=1.0, ls=(0, (2, 1.5))),
           Line2D([], [], color="#9A9A9A", lw=1.0, ls=(0, (1, 1)))]
    labels = [f"member {m}" for m in members] + ["training loss (dashed)", "discarded attempt (retrained member)"]
    fig.legend(hs, labels, loc="upper center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 1.0),
               title="validation loss of each ensemble member (solid)", title_fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.80), w_pad=1.4)
    return fig, pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------- results
def compute_cost(runs: pd.DataFrame):
    """Computing cost of the study: sum of the wall-clock times of the single-threaded runs (core-hours) by
    experiment and network (RECOMPUTED from the run records)."""
    import matplotlib.pyplot as plt
    setup()
    ch = (runs.groupby(["experiment", "network"]).wall_s.sum().unstack(fill_value=0.0) / 3600).reindex(columns=NETS)
    ch = ch.reindex([e for e in EXPERIMENT_ORDER if e in ch.index] + [e for e in ch.index if e not in EXPERIMENT_ORDER])
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    left = np.zeros(len(ch))
    hatch = {"SiouxFalls": "", "Anaheim": "////", "ChicagoSketch": ""}
    for net in NETS:
        ax.barh(ch.index, ch[net], left=left, color=NET_COLOR[net], hatch=hatch[net], edgecolor="white", lw=0.4,
                label=NET_NAME[net], alpha=0.9)
        left += ch[net].to_numpy()
    for y, tot in enumerate(left):
        ax.text(tot + 5, y, f"{tot:,.1f}", va="center", fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("core-hours (sum of run wall-clock times)")
    ax.set_title(f"Computing cost of the study: {ch.to_numpy().sum():,.1f} core-hours in {len(runs):,} runs")
    ax.legend(loc="lower right")
    ax.set_xlim(0, left.max() * 1.15)
    fig.tight_layout()
    out = ch.assign(total=ch.sum(axis=1), runs=runs.groupby("experiment").size().reindex(ch.index))
    return fig, out


def gap_distributions(runs: pd.DataFrame, methods=tuple(TABLE3)):
    """Distribution of the per-run gaps at the equal exact-solve budget (E1 + R1; both scenario sizes of a network
    pooled): box = quartiles, whiskers = 1.5 IQR, diamond = mean (RECOMPUTED)."""
    import matplotlib.pyplot as plt
    setup()
    eb = M.equal_budget(runs)
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True)
    rows = []
    for ax, net in zip(axes, NETS):
        data = [eb[(eb.network == net) & (eb.method == m)].gap_pct.to_numpy() for m in methods]
        bp = ax.boxplot(data, orientation="horizontal", patch_artist=True, widths=0.62, whis=1.5,
                        flierprops=dict(marker=".", ms=2, alpha=0.4, mec="#666666"),
                        medianprops=dict(color="black", lw=1.1))
        for patch, m in zip(bp["boxes"], methods):
            patch.set(facecolor=color(m), alpha=0.55 if m not in (PROPOSED, PROPOSED_GS) else 0.9, edgecolor="#333333")
        for i, (d, m) in enumerate(zip(data, methods), start=1):
            ax.plot(d.mean(), i, marker="D", ms=3.5, color="white", mec="black", mew=0.7, zorder=4)
            rows.append(dict(network=net, method=m, runs=len(d), mean=d.mean(), median=np.median(d),
                             p90=np.quantile(d, 0.9), max=d.max(), share_at_reference=float((d <= 1e-9).mean())))
        _symlog_gap(ax, "x")
        ax.set_xlim(-0.002, 1000)
        ax.set_xlabel("gap to the reference (%)")
        ax.set_title(NET_NAME[net])
    axes[0].set_yticks(range(1, len(methods) + 1), [name(m) for m in methods])
    axes[0].invert_yaxis()
    fig.tight_layout()
    return fig, pd.DataFrame(rows)


def convergence(methods=tuple(SEARCH)):
    """Anytime performance at the equal exact-solve budget: mean gap after 10, 25, 50, 75 and 100 % of the budget
    (pipeline table results/analysis/anytime_at.csv, computed from the archived convergence traces)."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator
    setup()
    a = A.read_csv("results/analysis/anytime_at.csv")
    g = a[a.method.isin(methods)].groupby(["network", "n", "method", "fraction"]).gap_pct.mean().rename("gap_mean")
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.4), sharex=True, sharey=True)
    handles = {}
    for j, net in enumerate(NETS):
        for i, n in enumerate(M.SIZES[net]):
            ax = axes[i, j]
            for m in methods:
                if (net, n, m) not in g.index.droplevel(3):
                    continue
                s = g.loc[(net, n, m)]
                main = m in (PROPOSED, PROPOSED_GS)
                handles[m], = ax.plot(s.index, s.values, color=color(m), ls=LINESTYLE.get(m, "-"),
                                      marker=MARKER.get(m, "o"), ms=(11 if m == PROPOSED_GS else 7.5) if main else 5,
                                      lw=2.8 if main else 1.3, zorder=4 if main else 2,
                                      mfc="white" if m in ("ga_exact_p10", "sa_exact") else color(m), label=name(m))
            _symlog_gap(ax, "y")
            ax.set_ylim(-0.001, 150)
            ax.set_title(f"{NET_NAME[net]}, n = {n}", fontsize=11, weight="bold")
            ax.xaxis.set_major_locator(FixedLocator([0.1, 0.25, 0.5, 0.75, 1.0]))
            ax.set_xticklabels(["10 %", "25 %", "50 %", "75 %", "100 %"])
            if i == 1:
                ax.set_xlabel("share of the exact-solve budget used")
            if j == 0:
                ax.set_ylabel("mean gap (%)")
    _grouped_legend(fig, handles, SEARCH_GROUPS, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False,
                    fontsize=9.5, handlelength=3.2, columnspacing=2.2)
    fig.tight_layout(rect=(0, 0, 1, 0.84), h_pad=1.6)
    return fig, g.unstack("fraction").reset_index()


def ranks_attainment(t2: pd.DataFrame):
    """Average Friedman rank among the 19 methods per network and share of runs reaching the certified optimum
    (24 instances), from the recomputed Table III (`manuscript.table_main`)."""
    import matplotlib.pyplot as plt
    setup()
    t = t2.set_index("key").reindex(TABLE3)
    y = np.arange(len(t))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True, gridspec_kw=dict(width_ratios=[1.3, 1]))
    for k, net in enumerate(NETS):
        col = f"rank {M.SHORT[net]}"
        ax1.scatter(t[col], y + (k - 1) * 0.18, marker=NET_MARKER[net], s=30, color=NET_COLOR[net],
                    label=NET_NAME[net], zorder=3, edgecolor="black", lw=0.4)
    ax1.set_xlim(0.5, 19.5)
    ax1.set_xticks([1, 5, 10, 15, 19])
    ax1.set_xlabel("average Friedman rank among 19 methods (1 = best)")
    ax1.legend(loc="lower right")
    ax1.set_yticks(y, [name(m) for m in t.index])
    ax1.invert_yaxis()
    att = t["Optimum reached (%)"]
    ax2.barh(y, att, color=[color(m) for m in t.index], edgecolor="#333333", lw=0.5)
    for yy, v in zip(y, att):
        ax2.text(v + 1, yy, f"{v:.1f}", va="center", fontsize=8.5)
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("runs reaching the certified optimum (%)")
    fig.tight_layout()
    return fig, t[[c for c in t.columns if c.startswith("rank") or c.startswith("Optimum")]].reset_index()


def hypothesis_forest(t3: pd.DataFrame):
    """The eight pre-specified tests (recomputed Table IV): probability of superiority (PS) and mean gap difference
    with 95 % bootstrap CIs. Filled marker: supported (p_Holm < 0.05 and CI of PS above 0.5)."""
    import matplotlib.pyplot as plt
    setup()
    t = t3.copy()
    if "decision" not in t:
        t["decision"] = [M.decide(r) for r in t.itertuples()]
    lab = [f"{h}, {M.SHORT[n]}" for h, n in zip(t.hypothesis, t.network)]
    y = np.arange(len(t))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for yy, r in zip(y, t.itertuples()):
        sup = r.decision == "supported"
        c = NET_COLOR[r.network]
        ax1.errorbar(r.boot_ps, yy, xerr=[[r.boot_ps - r.boot_ps_ci_low], [r.boot_ps_ci_high - r.boot_ps]], fmt="o",
                     color=c, mfc=c if sup else "white", ms=6, capsize=3, lw=1.2)
        ax2.errorbar(r.boot_mean_diff, yy, xerr=[[r.boot_mean_diff - r.boot_ci_low], [r.boot_ci_high - r.boot_mean_diff]],
                     fmt="s", color=c, mfc=c if sup else "white", ms=5.5, capsize=3, lw=1.2)
    ax1.axvline(0.5, color="#666666", ls="--", lw=0.9)
    ax1.set_xlim(0.3, 1.02)
    ax1.set_xlabel("probability of superiority (0.5 = no effect)")
    ax1.set_yticks(y, lab)
    ax1.invert_yaxis()
    from matplotlib.ticker import FixedLocator, NullFormatter
    ax2.axvline(0, color="#666666", ls="--", lw=0.9)
    ax2.set_xscale("symlog", linthresh=0.3, linscale=0.6)
    ticks = [-10, -3, -1, -0.3, 0, 0.3]
    ax2.xaxis.set_major_locator(FixedLocator(ticks))
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.set_xticklabels([f"{t:g}" for t in ticks])
    ax2.set_xlim(-17, 0.6)
    ax2.set_xlabel("mean gap difference (percentage points; < 0 favours the first method)")
    fig.tight_layout()
    return fig, t[["hypothesis", "network", "boot_ps", "boot_ps_ci_low", "boot_ps_ci_high", "boot_mean_diff",
                   "boot_ci_low", "boot_ci_high", "decision"]]


def controller(signals=("rho", "tau", "u")):
    """The controller signals of the proposed method at notebook size (E1, equal budget; archived control traces):
    (a) the exactly evaluated share ρ and (b) the rank agreement τ are the two panels of the paper's Fig. 2; (c) the
    spread ratio u is added by this notebook (shaded panel). Median and interquartile band over runs per network and
    n, against the share of the exact-solve budget used. Same data as manuscript.figure_controller (the paper's
    figure). Returns the figure and the number of runs behind each curve."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    P = setup()
    curves = M.controller_quantiles(signals)
    fig, axes = plt.subplots(1, len(signals), figsize=(10.5, 3.9))
    axes = np.atleast_1d(axes)
    title = {"rho": "(a) Share evaluated exactly, ρ", "tau": "(b) Rank agreement, Kendall τ",
             "u": "(c) Spread ratio, u"}
    origin = {"rho": "as in the paper's Fig. 2", "tau": "as in the paper's Fig. 2", "u": "added in this notebook"}
    handles, summary = {}, []
    for k, (ax, col) in enumerate(zip(axes, signals)):
        for d in (d for d in curves if d["signal"] == col):
            c = P.GROUP_COLOR[d["group"] % len(P.GROUP_COLOR)]
            small = d["n"] == min(M.SIZES[d["network"]])
            handles[(d["network"], d["n"])], = ax.plot(
                d["x"], d["q50"], color=c, ls=M.NET_LINESTYLE.get(d["network"], "-"), lw=1.7,
                marker="o" if small else "^", ms=5.5, mfc="white" if small else c, mew=1.1,
                markevery=max(1, len(d["x"]) // 6), label=P.net_label(d["network"], d["n"]))
            ax.fill_between(d["x"], d["q25"], d["q75"], color=c, alpha=0.12, lw=0)
            summary.append(dict(network=d["network"], n=d["n"], runs=d["runs"]))
        added = origin[col].startswith("added")
        if added:
            ax.set_facecolor("#F1F1F1")
        ax.set_title(title[col], loc="left", weight="bold", pad=17)
        ax.text(0.0, 1.015, origin[col], transform=ax.transAxes, ha="left", va="bottom", fontsize=9.2,
                style="italic", color="#B3261E" if added else "#555555")
        ax.set_xlabel("share of the exact-solve budget used")
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0, symbol=" %"))
        ax.set_xlim(0, 1)
    labels = [P.net_label(*key) for key in handles]
    fig.legend(list(handles.values()), labels, loc="upper center", ncol=3, frameon=False, fontsize=9.5,
               handlelength=3.0, columnspacing=2.4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.83), w_pad=1.6)
    return fig, pd.DataFrame(summary).drop_duplicates(["network", "n"]).reset_index(drop=True)


def efficiency(runs: pd.DataFrame, methods=tuple(TABLE3)):
    """Solution quality against computing time at the equal exact-solve budget: mean gap and mean computing time per
    run (overhead plus the recorded time of every charged UE solve) per method and network (RECOMPUTED)."""
    import matplotlib.pyplot as plt
    setup()
    eb = M.equal_budget(runs)
    s = (eb[eb.method.isin(methods)].groupby(["network", "method"])
         .agg(gap_mean=("gap_pct", "mean"), total_s_mean=("total_s", "mean"), n_exact_mean=("n_exact", "mean"))
         .reset_index())
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    for ax, net in zip(axes, NETS):
        d = s[s.network == net]
        for r in d.itertuples():
            ax.scatter(max(r.total_s_mean, 1e-3), r.gap_mean, marker=MARKER.get(r.method, "o"), color=color(r.method),
                       s=70 if r.method in (PROPOSED, PROPOSED_GS) else 38, edgecolor="black", lw=0.4, zorder=3,
                       label=name(r.method))
        ax.set_xscale("log")
        _symlog_gap(ax, "y")
        ax.set_ylim(-0.002, 60)
        ax.set_xlabel("mean computing time per run (s)")
        ax.set_title(NET_NAME[net])
    axes[0].set_ylabel("mean gap (%)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    return fig, s


def scalability(runs: pd.DataFrame):
    """Cost of one exact UE solve and the surrogate's overhead per exact solve (medians over the E1 runs of the exact
    GA and of the proposed method; the definitions of Section V-D of the manuscript), per network (RECOMPUTED)."""
    import matplotlib.pyplot as plt
    setup()
    e1 = runs[runs.experiment == "E1_main"]
    rows = []
    for net in NETS:
        ex = e1[(e1.network == net) & (e1.method == "ga_exact") & (e1.n_exact > 0)]
        pr = e1[(e1.network == net) & (e1.method == PROPOSED) & (e1.n_exact > 0)]
        solve = float((1000 * ex.charged_solve_s / ex.n_exact).median())
        over = float((1000 * pr.overhead_s / pr.n_exact).median())
        rows.append(dict(network=net, solve_ms=solve, overhead_ms_per_exact_solve=over, ratio=over / solve))
    d = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    x = np.arange(len(d))
    ax.bar(x - 0.19, d.solve_ms, 0.38, color="#0072B2", label="one exact UE solve")
    ax.bar(x + 0.19, d.overhead_ms_per_exact_solve, 0.38, color="#D55E00", hatch="////", edgecolor="white",
           label="surrogate overhead per exact solve")
    for xx, r in zip(x, d.itertuples()):
        ax.text(xx, max(r.solve_ms, r.overhead_ms_per_exact_solve) * 1.35, f"ratio {r.ratio:.2f}", ha="center",
                fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim(1, 5000)
    ax.set_xticks(x, [NET_NAME[n] for n in d.network])
    ax.set_ylabel("milliseconds (median)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig, d


def ablation():
    """Ablation study E2 (four instances each, K = 2): probability of superiority of the proposed method over each
    variant with its 95 % bootstrap CI (pipeline table stratified_E2_ablation.csv); filled: supported."""
    import matplotlib.pyplot as plt
    setup()
    t = A.read_csv("results/analysis/stratified_E2_ablation.csv")
    s = A.read_csv("results/analysis/summary_E2_ablation.csv")
    gm = (s.assign(w=s.gap_mean * s.runs).groupby(["network", "method"]).agg(w=("w", "sum"), runs=("runs", "sum")))
    gm = (gm.w / gm.runs).rename("gap_mean")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=False)
    out = []
    for ax, net in zip(axes, ["Anaheim", "SiouxFalls"]):
        d = t[t.network == net].sort_values("boot_ps")
        y = np.arange(len(d))
        for yy, r in zip(y, d.itertuples()):
            sup = r.decision == "supported"
            ax.errorbar(r.boot_ps, yy, xerr=[[r.boot_ps - r.boot_ps_ci_low], [r.boot_ps_ci_high - r.boot_ps]],
                        fmt="o", color=color(r.method_b), mfc=color(r.method_b) if sup else "white", mec="black",
                        ms=6, capsize=3, ecolor="#555555", lw=1.1)
            out.append(dict(network=net, variant=r.method_b, boot_ps=r.boot_ps, ci_low=r.boot_ps_ci_low,
                            ci_high=r.boot_ps_ci_high, decision=r.decision,
                            gap_mean_variant=gm.get((net, r.method_b), np.nan),
                            gap_mean_proposed=gm.get((net, PROPOSED), np.nan)))
        ax.axvline(0.5, color="#666666", ls="--", lw=0.9)
        ax.set_yticks(y, [f"{name(m)} ({gm.get((net, m), np.nan):.2f} %)" for m in d.method_b], fontsize=9)
        ax.set_xlim(0.3, 1.02)
        n = 40 if net == "Anaheim" else 14
        ax.set_title(f"{NET_NAME[net]}, n = {n}: proposed ({gm.get((net, PROPOSED), np.nan):.2f} %) vs. variant")
        ax.set_xlabel("probability of superiority of the proposed method")
    fig.tight_layout(w_pad=2)
    return fig, pd.DataFrame(out)


#: readable names of the parameters varied in the parameter study E3 (ga.GAConfig, ga.ControlConfig, the ensemble)
PARAM_NAME = {"ensemble": "ensemble size", "ft_min_new": "fine-tuning interval (new exact states)",
              "lcb_beta": "LCB weight β", "n_candidates": "offspring per generation",
              "p_crossover": "crossover probability", "p_mutation": "mutation probability",
              "pop_size": "population size", "rho_bounds": "bounds of ρ", "rho_fixed": "fixed share ρ",
              "tau_weight": "weight of τ in Eq. (6)"}


def param_label(variant: str) -> str:
    """'pop_size=10' -> 'population size = 10'; 'rho_bounds=[0.05,0.3]' -> 'bounds of ρ = [0.05, 0.3]'."""
    k, _, v = variant.partition("=")
    return f"{PARAM_NAME.get(k, k)} = {v.replace(',', ', ')}" if v else variant


def parameter_sensitivity():
    """One-factor-at-a-time parameter study E3 on Sioux Falls (pipeline table tab_parameter_sensitivity_E3.csv):
    mean gap with each changed level minus the mean gap with the default, and Holm-adjusted p-value."""
    import matplotlib.pyplot as plt
    setup()
    e3 = A.read_csv("tables/csv/tab_parameter_sensitivity_E3.csv")
    e3 = e3.assign(diff=e3.gap_mean_variant - e3.gap_mean_default, level=[param_label(v) for v in e3.variant])
    fig, ax = plt.subplots(figsize=(9.0, 6.6))
    y = np.arange(len(e3))
    cols = [color(m) for m in e3.method]
    ax.barh(y, e3["diff"], color=cols, edgecolor="#333333", lw=0.5,
            hatch=["" if m == PROPOSED else "////" for m in e3.method])
    for yy, r in zip(y, e3.itertuples()):
        ax.text(max(r.diff, 0) + 0.015, yy, f"$p_\\mathrm{{Holm}}$ = {r.p_holm:.2g}", va="center", ha="left",
                fontsize=8.5)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y, [f"{name(m)}: {v}" for m, v in zip(e3.method, e3.level)], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(-0.9, 0.5)
    ax.set_xlabel("mean gap with the changed level minus mean gap with the default (percentage points)")
    fig.tight_layout()
    return fig, e3


def penalty_sensitivity():
    """Sensitivity to the unserved-demand penalty (pipeline tables): (a) Kendall's W of the method rankings at
    kappa = 10, 50 and 250 on the six scenarios with disconnected demand; (b) regret of the single-crew optimum for
    kappa = 50 when the true penalty factor is different (certified optima of three scenarios)."""
    import matplotlib.pyplot as plt
    setup()
    rs = A.read_csv("results/analysis/lambda_rank_stability.csv")
    ds = A.read_csv("results/lambda/exact_decision_sensitivity.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.4), gridspec_kw=dict(width_ratios=[1, 1.15]))
    best = [", ".join(sorted({name(v) for v in json.loads(b).values()})) for b in rs.best_method_by_factor]
    y = np.arange(len(rs))
    ax1.barh(y, rs.kendall_w, color=[NET_COLOR[n] for n in rs.network], edgecolor="#333333", lw=0.5, height=0.6)
    for yy, w in zip(y, rs.kendall_w):
        ax1.text(w - 0.002, yy, f"{w:.3f}", va="center", ha="right", fontsize=8.5, color="white", weight="bold")
    ax1.set_xlim(0.9, 1.0)
    ax1.set_yticks(y, [f"{_instance(s)} ({s.rsplit('_', 1)[1]})\nbest at every κ: {b}" for s, b in zip(rs.scenario_id, best)],
                   fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Kendall's W of the rankings of 10 methods at κ = 10, 50, 250")
    ax1.set_title("(a) agreement of the method rankings")
    styles = iter([("s", "-"), ("D", (0, (4, 1.5))), ("o", "-"), ("^", (0, (1, 1)))])
    for sid, g in ds.groupby("scenario_id"):
        net = sid.split("_")[1]
        mk, ls = next(styles)
        ax2.plot(g.penalty_factor, g.regret_of_kappa50_order_pct.clip(lower=0), marker=mk, ls=ls,
                 color=NET_COLOR[net], mfc="white" if ls != "-" else NET_COLOR[net], label=f"{_instance(sid, K=1)}")
    ax2.axvline(50, color="#666666", ls="--", lw=0.9)
    ax2.set_xscale("log")
    ax2.set_xlabel("penalty factor κ (default 50, dashed)")
    ax2.set_ylabel("regret of the κ = 50 optimum (%)")
    ax2.set_title("(b) value of the κ = 50 schedule under another κ")
    ax2.legend(fontsize=8.5)
    fig.tight_layout()
    return fig, ds[["scenario_id", "K", "penalty_factor", "regret_of_kappa50_order_pct", "same_order_as_kappa50"]]
