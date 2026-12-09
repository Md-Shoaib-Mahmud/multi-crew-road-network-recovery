"""Surrogate input features for a partially repaired network state.

A state is (network, damage scenario, bitmask of repaired jobs). Everything the surrogate sees is computable
without solving the equilibrium:

static (per network; identical for every state)
  node:  is_zone, is_thru, log1p(production), log1p(attraction), normalized coordinates
  link:  log free-flow time, log capacity, log length, connector flag, link-type one-hot,
         intact-network UE volume/capacity and congested/free-flow time ratio (from the intact UE, which is solved
         once per network and is not a label of any damaged state)
state (per state; cheap)
  link:  residual capacity factor, damaged-now flag, closed flag, free-flow all-or-nothing (AON) load of the
         damaged network / capacity, change of that load w.r.t. the intact AON load
  graph: share of demand disconnected (exact), relative change of free-flow shortest-path travel cost,
         share of intact capacity lost weighted by intact UE flow, number of open damaged jobs / n

Labels: congestion part of the extra travel time, y = (TSTT_served(S) - TSTT_0) / TSTT_0, and the UE link flows
divided by capacity (auxiliary target). The disconnection penalty is *not* learned: unmet demand is computed
exactly from connectivity and added by the objective layer, which removes the error source the idea document
flags ("surrogate error grows when damage disconnects the network").
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .network import Network
from .scenarios import DamageScenario
from .ue import aon_freeflow


@dataclass
class StaticGraph:
    """Network-level tensors shared by all states of one network."""
    name: str
    n_nodes: int
    n_links: int
    src: np.ndarray            # int64 [L]
    dst: np.ndarray            # int64 [L]
    node_x: np.ndarray         # float32 [N, Fn]
    link_x: np.ndarray         # float32 [L, Fs]
    capacity: np.ndarray       # float64 [L]
    base_flow: np.ndarray      # float64 [L] intact UE flows
    base_aon: np.ndarray       # float64 [L] intact free-flow AON loads
    base_sptt_ff: float
    tstt0: float
    total_demand: float
    eligible_segments: np.ndarray   # segment ids that can be damaged (for tree-model features)
    node_feature_names: list = field(default_factory=list)
    link_feature_names: list = field(default_factory=list)


STATE_LINK_FEATURES = ["residual", "damaged_now", "closed_now", "aon_vc", "aon_delta_vc"]
GLOBAL_FEATURES = ["unmet_share", "sptt_ff_rel_change", "lost_cap_flow_weighted", "open_jobs_share",
                   "closed_jobs_share"]


def build_static_graph(net: Network, base_ue) -> StaticGraph:
    N, L = net.n_nodes, net.n_links
    prod = np.zeros(N)
    attr = np.zeros(N)
    prod[: net.n_zones] = net.od.sum(1)
    attr[: net.n_zones] = net.od.sum(0)
    is_zone = (np.arange(N) < net.n_zones).astype(float)
    if net.node_xy is not None and not np.isnan(net.node_xy).any():
        xy = net.node_xy
        xy = (xy - xy.mean(0)) / (xy.std(0) + 1e-12)
    else:
        xy = np.zeros((N, 2))
    node_x = np.column_stack([is_zone, net.is_thru.astype(float), np.log1p(prod) / 10.0, np.log1p(attr) / 10.0,
                              xy]).astype(np.float32)
    types = np.unique(net.link_type)
    onehot = (net.link_type[:, None] == types[None, :]).astype(float) if len(types) > 1 else np.zeros((L, 0))
    zone_lim = net.first_thru_node - 1
    connector = np.zeros(L)
    if zone_lim > 0:
        connector = ((net.init < zone_lim) | (net.term < zone_lim)).astype(float)
    if net.spec is not None and net.spec.connector_link_types:
        connector = np.maximum(connector, np.isin(net.link_type, net.spec.connector_link_types).astype(float))
    fft = net.fft
    vc0 = base_ue.flow / net.capacity
    tratio = np.where(fft > 0, base_ue.travel_time / np.where(fft > 0, fft, 1.0), 1.0)
    link_x = np.column_stack([np.log1p(fft / (fft[fft > 0].mean() if (fft > 0).any() else 1.0)),
                              np.log(net.capacity / net.capacity.mean()), np.log1p(net.length / net.length.mean()),
                              connector, vc0, np.log(tratio), onehot]).astype(np.float32)
    aon0, sptt0, _, _ = aon_freeflow(net)
    return StaticGraph(name=net.name, n_nodes=N, n_links=L, src=net.init.copy(), dst=net.term.copy(), node_x=node_x,
                       link_x=link_x, capacity=net.capacity.copy(), base_flow=base_ue.flow.copy(), base_aon=aon0,
                       base_sptt_ff=sptt0, tstt0=float(base_ue.tstt), total_demand=float(net.od.sum()),
                       eligible_segments=np.flatnonzero(net.damage_eligible_segment),
                       node_feature_names=["is_zone", "is_thru", "log_prod", "log_attr", "x", "y"],
                       link_feature_names=["log_fft", "log_cap", "log_len", "connector", "vc0", "log_tratio0"] +
                       [f"type_{t}" for t in types] * (len(types) > 1))


@dataclass
class StateFeatures:
    link_state: np.ndarray     # float32 [L, len(STATE_LINK_FEATURES)]
    glob: np.ndarray           # float32 [len(GLOBAL_FEATURES)]
    unmet: float               # exact unmet demand of the state
    seg_residual: np.ndarray   # float32 [n_eligible_segments] residual capacity per eligible segment (tree model)


def state_features(net: Network, sg: StaticGraph, sc: DamageScenario, mask: int) -> StateFeatures:
    n = sc.n
    repaired = np.array([(mask >> j) & 1 for j in range(n)], dtype=bool)
    cf = sc.cap_factor(net, repaired)
    damaged_now = np.zeros(net.n_links)
    closed_now = np.zeros(net.n_links)
    open_jobs = 0
    closed_jobs = 0
    for j, s in enumerate(sc.segments):
        if not repaired[j]:
            open_jobs += 1
            closed_jobs += int(sc.residual[j] == 0.0)
            for a in net.segments[s]:
                damaged_now[a] = 1.0
                closed_now[a] = float(sc.residual[j] == 0.0)
    aon, sptt, unmet, _ = aon_freeflow(net, cf)
    aon_vc = aon / sg.capacity
    d_vc = (aon - sg.base_aon) / sg.capacity
    link_state = np.column_stack([cf, damaged_now, closed_now, aon_vc, d_vc]).astype(np.float32)
    lost = float(np.dot(sg.base_flow, 1.0 - cf) / max(sg.base_flow.sum(), 1e-12))
    glob = np.array([unmet / sg.total_demand, (sptt - sg.base_sptt_ff) / sg.base_sptt_ff, lost,
                     open_jobs / max(n, 1), closed_jobs / max(n, 1)], dtype=np.float32)
    seg_res = np.ones(len(sg.eligible_segments), dtype=np.float32)
    pos = {int(s): i for i, s in enumerate(sg.eligible_segments)}
    for j, s in enumerate(sc.segments):
        if not repaired[j] and int(s) in pos:
            seg_res[pos[int(s)]] = sc.residual[j]
    return StateFeatures(link_state=link_state, glob=glob, unmet=float(unmet), seg_residual=seg_res)


def tree_features(sf: StateFeatures) -> np.ndarray:
    """Flat feature vector for the tree-model (XGBoost) surrogate: residual capacity of every damage-eligible
    segment (scenario-independent coordinates, so the model transfers across scenarios) + global features."""
    return np.concatenate([sf.seg_residual, sf.glob]).astype(np.float32)
