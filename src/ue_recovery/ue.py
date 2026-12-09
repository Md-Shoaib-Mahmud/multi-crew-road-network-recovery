"""Static deterministic user-equilibrium (UE) traffic assignment.

Lower level of the recovery problem: for a network state (some links closed or with reduced capacity) solve the
Beckmann program

    min_x  sum_a  int_0^{x_a} c_a(w) dw,    c_a(w) = fft_a (1 + B_a (w / cap_a)^{p_a}) + g_a

over feasible link flows, where g_a is the constant generalized-cost term (toll/distance weights of the network
README). Solvers: Frank-Wolfe (FW), conjugate FW (CFW) and bi-conjugate FW (BFW) of Mitradjieva & Lindberg (2013,
Transportation Science 47(2):280-293). All three use the same exact line search (bisection on the directional
derivative), the same all-or-nothing (AON) loading and the same stopping rule, so their solution quality is
certified identically by the relative gap

    gap = (sum_a x_a c_a(x_a) - sum_od d_od * SP_od(c(x))) / sum_a x_a c_a(x_a).

Disconnected demand: OD pairs without any path in the damaged network cannot be assigned. Their demand is
reported as ``unmet_demand`` (it is constant for a given set of open links) and charged by the objective layer
(see objective.py), never silently dropped.

Everything heavy is compiled with numba (single thread; parallelism is across processes).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from numba import njit

INF = 1.0e300
METHODS = {"fw": 0, "cfw": 1, "bfw": 2}


# ---------------------------------------------------------------------------------------------------------------
# Shortest paths and all-or-nothing loading
# ---------------------------------------------------------------------------------------------------------------
@njit(cache=True)
def _heap_push(hk, hv, size, key, val):
    i = size
    hk[i] = key
    hv[i] = val
    while i > 0:
        p = (i - 1) >> 1
        if hk[p] <= hk[i]:
            break
        tk = hk[p]; hk[p] = hk[i]; hk[i] = tk
        tv = hv[p]; hv[p] = hv[i]; hv[i] = tv
        i = p
    return size + 1


@njit(cache=True)
def _heap_pop(hk, hv, size):
    key = hk[0]
    val = hv[0]
    size -= 1
    if size > 0:
        hk[0] = hk[size]
        hv[0] = hv[size]
        i = 0
        while True:
            l = 2 * i + 1
            r = l + 1
            m = i
            if l < size and hk[l] < hk[m]:
                m = l
            if r < size and hk[r] < hk[m]:
                m = r
            if m == i:
                break
            tk = hk[m]; hk[m] = hk[i]; hk[i] = tk
            tv = hv[m]; hv[m] = hv[i]; hv[i] = tv
            i = m
    return key, val, size


@njit(cache=True)
def _dijkstra(origin, fs_start, fs_link, term, cost, active, is_thru, dist, pred, order, hk, hv):
    """Label-setting shortest-path tree from ``origin``. Returns the number of settled nodes (stored in ``order``).
    Zones that are not through nodes are settled but not expanded (unless they are the origin)."""
    n = dist.shape[0]
    for i in range(n):
        dist[i] = INF
        pred[i] = -1
    dist[origin] = 0.0
    size = _heap_push(hk, hv, 0, 0.0, origin)
    ns = 0
    while size > 0:
        d, u, size = _heap_pop(hk, hv, size)
        if d > dist[u]:
            continue
        order[ns] = u
        ns += 1
        if u != origin and not is_thru[u]:
            continue
        for k in range(fs_start[u], fs_start[u + 1]):
            a = fs_link[k]
            if not active[a]:
                continue
            v = term[a]
            nd = d + cost[a]
            if nd < dist[v]:
                dist[v] = nd
                pred[v] = a
                size = _heap_push(hk, hv, size, nd, v)
    return ns


@njit(cache=True)
def _aon(fs_start, fs_link, init, term, cost, active, is_thru, od, flow, dist, pred, order, node_flow, hk, hv):
    """All-or-nothing assignment of ``od`` on costs ``cost``. Writes link loads to ``flow``.
    Returns (sum_od d_od * SP_od, unmet demand, number of disconnected OD pairs with positive demand)."""
    n_zones = od.shape[0]
    flow[:] = 0.0
    sptt = 0.0
    unmet = 0.0
    n_disc = 0
    for o in range(n_zones):
        row_total = 0.0
        for d in range(n_zones):
            row_total += od[o, d]
        if row_total <= 0.0:
            continue
        ns = _dijkstra(o, fs_start, fs_link, term, cost, active, is_thru, dist, pred, order, hk, hv)
        for i in range(ns):
            node_flow[order[i]] = 0.0
        for d in range(n_zones):
            q = od[o, d]
            if q <= 0.0 or d == o:
                continue
            if dist[d] >= INF:
                unmet += q
                n_disc += 1
            else:
                node_flow[d] += q
                sptt += q * dist[d]
        for i in range(ns - 1, 0, -1):
            v = order[i]
            q = node_flow[v]
            if q != 0.0:
                a = pred[v]
                flow[a] += q
                node_flow[init[a]] += q
    return sptt, unmet, n_disc


# ---------------------------------------------------------------------------------------------------------------
# BPR helpers
# ---------------------------------------------------------------------------------------------------------------
@njit(cache=True)
def _bpr_cost(x, fft, b, power, cap, gc, active, out):
    for a in range(x.shape[0]):
        if active[a]:
            out[a] = fft[a] * (1.0 + b[a] * (x[a] / cap[a]) ** power[a]) + gc[a]
        else:
            out[a] = INF


@njit(cache=True)
def _bpr_deriv(x, fft, b, power, cap, active, out):
    for a in range(x.shape[0]):
        if not active[a]:
            out[a] = 0.0
        elif x[a] > 0.0:
            out[a] = fft[a] * b[a] * power[a] * x[a] ** (power[a] - 1.0) / cap[a] ** power[a]
        elif power[a] == 1.0:
            out[a] = fft[a] * b[a] / cap[a]
        else:
            out[a] = 0.0


@njit(cache=True)
def _dir_deriv(tau, x, d, fft, b, power, cap, gc, active):
    g = 0.0
    for a in range(x.shape[0]):
        if active[a] and d[a] != 0.0:
            xa = x[a] + tau * d[a]
            if xa < 0.0:
                xa = 0.0
            g += (fft[a] * (1.0 + b[a] * (xa / cap[a]) ** power[a]) + gc[a]) * d[a]
    return g


@njit(cache=True)
def _line_search(x, d, fft, b, power, cap, gc, active, n_bisect):
    g0 = _dir_deriv(0.0, x, d, fft, b, power, cap, gc, active)
    if g0 >= 0.0:
        return 0.0
    g1 = _dir_deriv(1.0, x, d, fft, b, power, cap, gc, active)
    if g1 <= 0.0:
        return 1.0
    lo = 0.0
    hi = 1.0
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        if _dir_deriv(mid, x, d, fft, b, power, cap, gc, active) < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@njit(cache=True)
def _beckmann(x, fft, b, power, cap, gc, active):
    z = 0.0
    for a in range(x.shape[0]):
        if active[a]:
            xa = x[a]
            z += fft[a] * xa + fft[a] * b[a] * xa ** (power[a] + 1.0) / ((power[a] + 1.0) * cap[a] ** power[a]) \
                + gc[a] * xa
    return z


# ---------------------------------------------------------------------------------------------------------------
# Frank-Wolfe family
# ---------------------------------------------------------------------------------------------------------------
@njit(cache=True)
def _solve_core(fs_start, fs_link, init, term, fft, b, power, cap, gc, active, is_thru, od, tol, max_iter, method,
                n_bisect, x, gap_hist):
    L = x.shape[0]
    N = is_thru.shape[0]
    dist = np.empty(N)
    pred = np.empty(N, dtype=np.int64)
    order = np.empty(N, dtype=np.int64)
    node_flow = np.zeros(N)
    hk = np.empty(L + N + 1)
    hv = np.empty(L + N + 1, dtype=np.int64)
    cost = np.empty(L)
    der = np.empty(L)
    y = np.empty(L)
    s1 = np.empty(L)
    s2 = np.empty(L)
    sk = np.empty(L)
    d = np.empty(L)

    # initial solution: AON on free-flow generalized costs
    zero = np.zeros(L)
    _bpr_cost(zero, fft, b, power, cap, gc, active, cost)
    sptt, unmet, n_disc = _aon(fs_start, fs_link, init, term, cost, active, is_thru, od, x, dist, pred, order,
                               node_flow, hk, hv)
    total_assigned = 0.0
    for o in range(od.shape[0]):
        for dd in range(od.shape[1]):
            if o != dd:
                total_assigned += od[o, dd]
    total_assigned -= unmet
    if total_assigned <= 0.0:
        gap_hist[0] = 0.0
        return 0, 0.0, 0.0, unmet, n_disc

    gap = 1.0
    it = 0
    k_dir = 0          # number of consecutive conjugate steps available
    tau_prev = 0.0
    while it < max_iter:
        _bpr_cost(x, fft, b, power, cap, gc, active, cost)
        sptt, unmet, n_disc = _aon(fs_start, fs_link, init, term, cost, active, is_thru, od, y, dist, pred, order,
                                   node_flow, hk, hv)
        tsgc = 0.0
        for a in range(L):
            if active[a]:
                tsgc += x[a] * cost[a]
        gap = (tsgc - sptt) / tsgc if tsgc > 0.0 else 0.0
        if gap < 0.0:
            gap = 0.0
        if it < gap_hist.shape[0]:
            gap_hist[it] = gap
        if gap <= tol:
            break

        # ---- search direction --------------------------------------------------------------------------------
        use_fw = True
        if method >= 1 and k_dir >= 1:
            _bpr_deriv(x, fft, b, power, cap, active, der)
            if method == 2 and k_dir >= 2 and tau_prev < 1.0 - 1e-12:
                # bi-conjugate direction
                mu_n = 0.0; mu_d = 0.0; nu_n = 0.0; nu_d = 0.0
                for a in range(L):
                    h = der[a]
                    if h == 0.0:
                        continue
                    dbar2 = tau_prev * s1[a] + (1.0 - tau_prev) * s2[a] - x[a]
                    dbar1 = s1[a] - x[a]
                    yx = y[a] - x[a]
                    mu_n += h * dbar2 * yx
                    mu_d += h * dbar2 * (s2[a] - s1[a])
                    nu_n += h * dbar1 * yx
                    nu_d += h * dbar1 * dbar1
                if mu_d != 0.0 and nu_d != 0.0:
                    mu = -mu_n / mu_d
                    if mu < 0.0:
                        mu = 0.0
                    nu = -nu_n / nu_d + mu * tau_prev / (1.0 - tau_prev)
                    if nu < 0.0:
                        nu = 0.0
                    b0 = 1.0 / (1.0 + mu + nu)
                    b1 = nu * b0
                    b2 = mu * b0
                    for a in range(L):
                        sk[a] = b0 * y[a] + b1 * s1[a] + b2 * s2[a]
                    use_fw = False
            if use_fw:
                # conjugate direction (CFW)
                num = 0.0; den = 0.0
                for a in range(L):
                    h = der[a]
                    if h == 0.0:
                        continue
                    dbar1 = s1[a] - x[a]
                    num += h * dbar1 * (y[a] - x[a])
                    den += h * dbar1 * (y[a] - s1[a])
                if den != 0.0:
                    alpha = num / den
                    if alpha > 1.0 - 1e-6:
                        alpha = 1.0 - 1e-6
                    if alpha < 0.0:
                        alpha = 0.0
                    for a in range(L):
                        sk[a] = alpha * s1[a] + (1.0 - alpha) * y[a]
                    use_fw = False
        if use_fw:
            for a in range(L):
                sk[a] = y[a]
        for a in range(L):
            d[a] = sk[a] - x[a]
        # descent safeguard: the conjugate direction must be a descent direction, otherwise restart with FW
        slope = 0.0
        for a in range(L):
            if active[a]:
                slope += cost[a] * d[a]
        if slope >= 0.0 and not use_fw:
            for a in range(L):
                sk[a] = y[a]
                d[a] = y[a] - x[a]
            k_dir = 0
        tau = _line_search(x, d, fft, b, power, cap, gc, active, n_bisect)
        for a in range(L):
            x[a] += tau * d[a]
            if x[a] < 0.0:
                x[a] = 0.0
        # keep the last two auxiliary points for the conjugate directions
        for a in range(L):
            s2[a] = s1[a]
            s1[a] = sk[a]
        if tau <= 0.0:
            k_dir = 0
        else:
            k_dir += 1
        tau_prev = tau
        it += 1
    if gap > tol:
        # max_iter reached: certify the flows actually returned (the last gap refers to the previous iterate)
        _bpr_cost(x, fft, b, power, cap, gc, active, cost)
        sptt, unmet, n_disc = _aon(fs_start, fs_link, init, term, cost, active, is_thru, od, y, dist, pred, order,
                                   node_flow, hk, hv)
        tsgc = 0.0
        for a in range(L):
            if active[a]:
                tsgc += x[a] * cost[a]
        gap = (tsgc - sptt) / tsgc if tsgc > 0.0 else 0.0
        if gap < 0.0:
            gap = 0.0
        if it < gap_hist.shape[0]:
            gap_hist[it] = gap
    return it, gap, sptt, unmet, n_disc


# ---------------------------------------------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class UEResult:
    flow: np.ndarray
    cost: np.ndarray            # generalized cost at the solution (inf on closed links)
    travel_time: np.ndarray     # BPR travel time (0 on closed links)
    tstt: float                 # sum_a x_a t_a(x_a)  (travel time only; assigned demand)
    tsgc: float                 # sum_a x_a c_a(x_a)  (generalized cost)
    sptt: float                 # sum_od d_od SP_od at the solution costs
    beckmann: float
    gap: float
    iterations: int
    unmet_demand: float
    n_disconnected_od: int
    seconds: float
    gap_history: np.ndarray = field(repr=False, default=None)


def solve_ue(net, cap_factor: np.ndarray | None = None, tol: float = 1e-5, max_iter: int = 2000,
             method: str = "bfw", n_bisect: int = 40, keep_history: bool = False) -> UEResult:
    """Solve the UE for ``net`` with link capacities ``capacity * cap_factor``; cap_factor == 0 closes a link.

    Returns a UEResult whose ``gap`` certifies the solution quality (``gap <= tol`` unless ``max_iter`` was hit).
    """
    t0 = time.perf_counter()
    L = net.n_links
    cf = np.ones(L) if cap_factor is None else np.asarray(cap_factor, dtype=np.float64)
    if cf.shape != (L,):
        raise ValueError("cap_factor must have one entry per link")
    if np.any(cf < 0) or np.any(cf > 1.0 + 1e-12):
        raise ValueError("cap_factor must lie in [0, 1]")
    active = cf > 0.0
    cap = np.where(active, net.capacity * cf, 1.0)
    x = np.zeros(L)
    hist = np.full(max_iter + 1, np.nan)
    it, gap, sptt, unmet, n_disc = _solve_core(net.fs_start, net.fs_link, net.init, net.term, net.fft, net.b,
                                               net.power, cap, net.gc_const, active, net.is_thru, net.od, float(tol),
                                               int(max_iter), METHODS[method], int(n_bisect), x, hist)
    tt = np.where(active, net.fft * (1.0 + net.b * (x / cap) ** net.power), 0.0)
    cost = np.where(active, tt + net.gc_const, np.inf)
    tstt = float(np.dot(x, tt))
    tsgc = float(np.dot(x[active], cost[active]))
    bk = float(_beckmann(x, net.fft, net.b, net.power, cap, net.gc_const, active))
    res = UEResult(flow=x, cost=cost, travel_time=tt, tstt=tstt, tsgc=tsgc, sptt=float(sptt), beckmann=bk,
                   gap=float(gap), iterations=int(it), unmet_demand=float(unmet), n_disconnected_od=int(n_disc),
                   seconds=time.perf_counter() - t0, gap_history=hist[: it + 1] if keep_history else None)
    return res


def aon_freeflow(net, cap_factor: np.ndarray | None = None):
    """All-or-nothing loading on free-flow generalized costs of the (damaged) network.

    Cheap (one shortest-path tree per origin). Returns (link loads, sum_od d*SP_ff, unmet demand, #disconnected OD).
    Used for exact disconnection accounting and as physics-informed surrogate features.
    """
    L, N = net.n_links, net.n_nodes
    cf = np.ones(L) if cap_factor is None else np.asarray(cap_factor, dtype=np.float64)
    active = cf > 0.0
    cost = np.where(active, net.fft + net.gc_const, INF)
    flow = np.zeros(L)
    dist = np.empty(N)
    pred = np.empty(N, dtype=np.int64)
    order = np.empty(N, dtype=np.int64)
    node_flow = np.zeros(N)
    hk = np.empty(L + N + 1)
    hv = np.empty(L + N + 1, dtype=np.int64)
    sptt, unmet, n_disc = _aon(net.fs_start, net.fs_link, net.init, net.term, cost, active, net.is_thru, net.od, flow,
                               dist, pred, order, node_flow, hk, hv)
    return flow, float(sptt), float(unmet), int(n_disc)


def shortest_path_costs(net, cost: np.ndarray, active: np.ndarray | None = None) -> np.ndarray:
    """Zone-to-zone shortest-path cost matrix for given link costs (inf where disconnected)."""
    L, N, Z = net.n_links, net.n_nodes, net.n_zones
    act = np.ones(L, dtype=np.bool_) if active is None else active
    dist = np.empty(N)
    pred = np.empty(N, dtype=np.int64)
    order = np.empty(N, dtype=np.int64)
    hk = np.empty(L + N + 1)
    hv = np.empty(L + N + 1, dtype=np.int64)
    out = np.full((Z, Z), np.inf)
    c = np.where(act, cost, INF)
    for o in range(Z):
        _dijkstra(o, net.fs_start, net.fs_link, net.term, c, act, net.is_thru, dist, pred, order, hk, hv)
        dz = dist[:Z].copy()
        dz[dz >= INF] = np.inf
        out[o] = dz
    return out
