"""Constructive baselines: priority rules and greedy equilibrium-based rules (Idea 2, section E: "greedy rules
(largest immediate TSTT reduction, betweenness ranking)").

Every rule produces a priority order of the jobs; ``list_schedule`` turns an order into K crew lists by giving the
next job to the crew that becomes free first (ties: lowest crew index). This is the standard list-scheduling
decoder for identical parallel machines; with crews that work without idle time it reproduces any non-delay
schedule whose jobs start in the given order.
"""
from __future__ import annotations

import heapq

import networkx as nx
import numpy as np

from .objective import RunArchive


def list_schedule(order, durations, n_crews: int) -> list:
    crews = [[] for _ in range(n_crews)]
    heap = [(0.0, k) for k in range(n_crews)]
    heapq.heapify(heap)
    for j in order:
        t, k = heapq.heappop(heap)
        crews[k].append(int(j))
        heapq.heappush(heap, (t + float(durations[j]), k))
    return crews


def encoding_from_crews(crews: list, n: int, durations=None) -> tuple[np.ndarray, np.ndarray]:
    """(perm, assign) encoding of crew lists. perm lists the jobs by start time (ties: crew index); without
    durations, by position within the crew. Decoding only uses the order within each crew, so both reproduce
    the crews exactly."""
    starts = []
    for k, c in enumerate(crews):
        t = 0.0
        for pos, j in enumerate(c):
            starts.append(((t if durations is not None else pos), k, j))
            if durations is not None:
                t += float(durations[j])
    starts.sort()
    perm = np.array([j for _, _, j in starts], dtype=np.int64)
    assign = np.zeros(n, dtype=np.int64)
    for k, c in enumerate(crews):
        for j in c:
            assign[j] = k
    return perm, assign


# ---------------------------------------------------------------------------------------------------------------
# Priority rules that need no equilibrium solve
# ---------------------------------------------------------------------------------------------------------------
def segment_betweenness(net, scenario) -> np.ndarray:
    """Edge betweenness (free-flow time weights, intact network, through-node restrictions ignored) summed over the
    directed links of each damaged segment."""
    G = nx.DiGraph()
    for a in range(net.n_links):
        G.add_edge(int(net.init[a]), int(net.term[a]), w=float(net.fft[a] + net.gc_const[a]) + 1e-9, a=a)
    eb = nx.edge_betweenness_centrality(G, weight="w", normalized=True)
    link_eb = np.zeros(net.n_links)
    for (u, v), val in eb.items():
        link_eb[G[u][v]["a"]] = val
    return np.array([link_eb[list(net.segments[s])].sum() for s in scenario.segments])


def rule_scores(rule: str, net, scenario, base_flow: np.ndarray) -> np.ndarray:
    """Higher score = repaired earlier."""
    p = scenario.duration.astype(float)
    loss = 1.0 - scenario.residual
    seg_flow = np.array([base_flow[list(net.segments[s])].sum() for s in scenario.segments])
    if rule == "betweenness":
        return segment_betweenness(net, scenario)
    if rule == "flow":                 # intact UE volume x lost capacity share
        return seg_flow * loss
    if rule == "flow_ratio":           # WSPT-like: (volume x lost capacity share) / duration
        return seg_flow * loss / p
    if rule == "spt":                  # shortest repair first
        return -p
    if rule == "closed_first_spt":     # closed segments first, shortest first within each class
        return (scenario.residual == 0) * 1e6 - p
    raise ValueError(rule)


def rule_order(rule: str, net, scenario, base_flow) -> np.ndarray:
    s = rule_scores(rule, net, scenario, base_flow)
    return np.lexsort((np.arange(len(s)), -s))     # descending score, ties by job index


# ---------------------------------------------------------------------------------------------------------------
# Separable (additive) approximation of the objective -- the model behind priority rules and scheduling MIPs
# ---------------------------------------------------------------------------------------------------------------
def additive_weights(archive: RunArchive) -> dict:
    """First-order separable approximation  Delta(S) ~ sum_{j not in S} w_j  of the extra travel time, from exact states.

    If the repairs did not interact, the extra travel time of a state would be the sum of the effects of the jobs still
    damaged, and the resilience loss would reduce to sum_j w_j C_j (the identical-parallel-machine problem behind the
    NP-hardness proof, docs/v1/A2 formulation). Two natural single-job estimates exist:
      first-repair benefit  b_j = Delta(empty) - Delta({j})          (repair j first, all else still damaged)
      last-repair damage    d_j = Delta(J - {j}) - Delta(J) = Delta(J - {j})   (j is the only damaged job)
    They coincide when repairs do not interact. w_j = (b_j + d_j) / 2 is used: the mean of the two one-sided estimates
    (a two-point, Shapley-style marginal contribution). Needs 2n + 1 exact states (charged to ``archive``).
    """
    sc = archive.oracle.sc
    n = sc.n
    full = (1 << n) - 1
    d0 = archive.delta(0)
    first = np.array([d0 - archive.delta(1 << j) for j in range(n)])
    last = np.array([archive.delta(full ^ (1 << j)) for j in range(n)])
    w = 0.5 * (first + last)
    return dict(w=w, first_repair_benefit=first, last_repair_damage=last, delta_empty=float(d0),
                additivity_error=float(abs(w.sum() - d0) / max(abs(d0), 1e-12)))


def wspt_order(weights, durations) -> np.ndarray:
    """Smith's rule (weighted shortest processing time): descending w_j / p_j, ties by job index. Optimal for one crew
    when the objective is separable (1 || sum w_j C_j); the list-scheduling heuristic of choice for K crews."""
    ratio = np.asarray(weights, float) / np.asarray(durations, float)
    return np.lexsort((np.arange(len(ratio)), -ratio))


# ---------------------------------------------------------------------------------------------------------------
# Greedy rules that use exact equilibrium solves (charged to the archive)
# ---------------------------------------------------------------------------------------------------------------
def greedy_order(archive: RunArchive, kind: str = "dtstt") -> np.ndarray:
    """Myopic greedy: repeatedly append the job whose repair gives the largest immediate reduction of the extra travel
    time from the set of jobs already ordered ("dtstt"), or the largest reduction per day of repair ("ratio").
    Needs n + (n-1) + ... + 1 equilibrium states (charged to ``archive``)."""
    sc = archive.oracle.sc
    n = sc.n
    mask = 0
    order = []
    remaining = list(range(n))
    cur = archive.delta(mask)
    while remaining:
        best, best_j, best_val = None, None, None
        for j in remaining:
            d = archive.delta(mask | (1 << j))
            score = (cur - d) if kind == "dtstt" else (cur - d) / float(sc.duration[j])
            if best is None or score > best + 1e-12:
                best, best_j, best_val = score, j, d
        order.append(best_j)
        remaining.remove(best_j)
        mask |= 1 << best_j
        cur = best_val
    return np.array(order, dtype=np.int64)
