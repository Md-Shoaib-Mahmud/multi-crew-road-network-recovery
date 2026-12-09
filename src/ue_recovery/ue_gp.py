"""Path-based gradient projection (GP) for static user equilibrium.

Jayakrishnan, Tsai, Prashker & Rajadhyaksha (1994, Transportation Research Record 1443) with column generation:
for every origin a shortest-path tree is built on the current link costs; for every OD pair the current shortest
path is added to its path set and flow is shifted from every costlier path p to the cheapest path s by the
Newton step  min(f_p, (c_p - c_s) / sum_{a in p (+) s} t'_a)  (Gauss-Seidel over OD pairs, link costs updated
immediately). Paths that lose all flow are dropped.

Convergence certificate: at the start of every iteration the shortest-path trees of the column-generation phase are
built on the *current* link costs, and new paths enter with zero flow, so these trees give the exact relative gap of
the current flows (gap = (sum_a x_a c_a - sum_od d_od SP_od) / sum_a x_a c_a) at no extra cost. When that is not
possible (first iteration, a full path set forced a replacement, or max_iter was reached) the gap is recomputed by a
separate all-or-nothing loading of the returned flows. The Frank-Wolfe family (ue.py) shares only the Dijkstra/AON
code with this solver, so their agreement on damaged states is a cross-check (tests/test_data_and_solvers.py).
"""
from __future__ import annotations

import time

import numpy as np
from numba import njit

from .ue import INF, UEResult, _aon, _beckmann, _dijkstra


@njit(cache=True)
def _link_update(a, x, fft, b, power, cap, gc, cost, der):
    xa = x[a]
    if xa < 0.0:
        xa = 0.0
        x[a] = 0.0
    r = xa / cap[a]
    cost[a] = fft[a] * (1.0 + b[a] * r ** power[a]) + gc[a]
    if xa > 0.0:
        der[a] = fft[a] * b[a] * power[a] * r ** (power[a] - 1.0) / cap[a]
    elif power[a] == 1.0:
        der[a] = fft[a] * b[a] / cap[a]
    else:
        der[a] = 0.0


@njit(cache=True)
def _compact(pool, path_off, path_len, path_flow, od_path, od_np, counters):
    """Rebuild the path pool from the live paths only (paths dropped from every path set are discarded)."""
    n_od = od_np.shape[0]
    used = counters[1]
    new_pool = pool[:used].copy()
    old_off = path_off.copy()
    old_len = path_len.copy()
    old_flow = path_flow.copy()
    np_ = 0
    pu = 0
    for k in range(n_od):
        for j in range(od_np[k]):
            p = od_path[k, j]
            l = old_len[p]
            o = old_off[p]
            for t in range(l):
                pool[pu + t] = new_pool[o + t]
            path_off[np_] = pu
            path_len[np_] = l
            path_flow[np_] = old_flow[p]
            od_path[k, j] = np_
            np_ += 1
            pu += l
    counters[0] = np_
    counters[1] = pu


@njit(cache=True)
def _gp_core(fs_start, fs_link, init, term, fft, b, power, cap, gc, active, is_thru, od, od_o, od_d, od_q,
             orig_start, orig_list, tol, max_iter, inner_sweeps, x, pool, path_off, path_len, path_flow, od_path,
             od_np, pmax, counters, gap_hist, resume, it0):
    """counters[0] = paths used, counters[1] = pool entries used. Returns (status, iterations, gap).
    status: 0 = finished (converged or max_iter), -1 = path pool exhausted even after compaction (the state is
    consistent; the caller enlarges the arrays and resumes with resume=True, it0=iterations)."""
    L = x.shape[0]
    N = is_thru.shape[0]
    n_od = od_o.shape[0]
    dist = np.empty(N)
    pred = np.empty(N, dtype=np.int64)
    order = np.empty(N, dtype=np.int64)
    node_flow = np.zeros(N)
    hk = np.empty(L + N + 1)
    hv = np.empty(L + N + 1, dtype=np.int64)
    cost = np.empty(L)
    der = np.zeros(L)
    stamp = np.zeros(L, dtype=np.int64)
    stamp_id = 0
    stamp2 = np.zeros(L, dtype=np.int64)
    stamp2_id = 0
    sp_buf = np.empty(N, dtype=np.int64)
    pcost = np.empty(pmax + 1)
    y = np.empty(L)

    for a in range(L):
        if not resume:
            x[a] = 0.0
        if active[a]:
            _link_update(a, x, fft, b, power, cap, gc, cost, der)
        else:
            cost[a] = INF
            der[a] = 0.0

    gap = 1.0
    it = it0
    certified = False
    while True:
        # ---------------- column generation on frozen link costs ------------------------------------------------
        # Costs do not change during this phase (new paths enter with zero flow), except in the first iteration
        # (initial loading) and when a full path set forces a replacement. Otherwise the shortest-path costs
        # computed here certify the relative gap of the current flows exactly, with no extra AON.
        certified = it > 0
        tsgc0 = 0.0
        for a in range(L):
            if active[a]:
                tsgc0 += x[a] * cost[a]
        sptt_cg = 0.0
        for oi in range(orig_list.shape[0]):
            o = orig_list[oi]
            _dijkstra(o, fs_start, fs_link, term, cost, active, is_thru, dist, pred, order, hk, hv)
            for k in range(orig_start[oi], orig_start[oi + 1]):
                d = od_d[k]
                # trace the shortest path (reverse order)
                nl = 0
                v = d
                while v != o:
                    a = pred[v]
                    sp_buf[nl] = a
                    nl += 1
                    v = init[a]
                sptt_cg += od_q[k] * dist[d]
                # is it already in the path set?
                found = -1
                for j in range(od_np[k]):
                    p = od_path[k, j]
                    if path_len[p] != nl:
                        continue
                    same = True
                    off = path_off[p]
                    for t in range(nl):
                        if pool[off + t] != sp_buf[t]:
                            same = False
                            break
                    if same:
                        found = j
                        break
                if found < 0:
                    if counters[1] + nl > pool.shape[0] or counters[0] >= path_off.shape[0]:
                        _compact(pool, path_off, path_len, path_flow, od_path, od_np, counters)
                        if counters[1] + nl > pool.shape[0] or counters[0] >= path_off.shape[0]:
                            return -1, it, gap
                    if od_np[k] >= pmax:
                        # path set full: drop the path with the smallest flow after moving its flow to the new path
                        certified = False
                        jmin = 0
                        for j in range(1, od_np[k]):
                            if path_flow[od_path[k, j]] < path_flow[od_path[k, jmin]]:
                                jmin = j
                        pdrop = od_path[k, jmin]
                        fdrop = path_flow[pdrop]
                        off = path_off[pdrop]
                        for t in range(path_len[pdrop]):
                            a = pool[off + t]
                            x[a] -= fdrop
                            _link_update(a, x, fft, b, power, cap, gc, cost, der)
                        for t in range(nl):
                            a = sp_buf[t]
                            x[a] += fdrop
                            _link_update(a, x, fft, b, power, cap, gc, cost, der)
                        newp = counters[0]
                        counters[0] += 1
                        path_off[newp] = counters[1]
                        path_len[newp] = nl
                        for t in range(nl):
                            pool[counters[1] + t] = sp_buf[t]
                        counters[1] += nl
                        path_flow[newp] = fdrop
                        od_path[k, jmin] = newp
                    else:
                        newp = counters[0]
                        counters[0] += 1
                        path_off[newp] = counters[1]
                        path_len[newp] = nl
                        for t in range(nl):
                            pool[counters[1] + t] = sp_buf[t]
                        counters[1] += nl
                        if od_np[k] == 0:
                            path_flow[newp] = od_q[k]
                            for t in range(nl):
                                a = sp_buf[t]
                                x[a] += od_q[k]
                                _link_update(a, x, fft, b, power, cap, gc, cost, der)
                        else:
                            path_flow[newp] = 0.0
                        od_path[k, od_np[k]] = newp
                        od_np[k] += 1
        if certified:
            gap = (tsgc0 - sptt_cg) / tsgc0 if tsgc0 > 0.0 else 0.0
            if gap < 0.0:
                gap = 0.0
            if it - 1 < gap_hist.shape[0]:
                gap_hist[it - 1] = gap
            if gap <= tol:
                break
        if it >= max_iter:
            certified = False
            break
        # ---------------- equilibrate path sets (first sweep right after generation, then inner sweeps) ----------
        for sweep in range(1 + inner_sweeps):
            for k in range(n_od):
                npk = od_np[k]
                if npk <= 1:
                    continue
                cmin = INF
                jbest = 0
                for j in range(npk):
                    p = od_path[k, j]
                    c = 0.0
                    off = path_off[p]
                    for t in range(path_len[p]):
                        c += cost[pool[off + t]]
                    pcost[j] = c
                    if c < cmin:
                        cmin = c
                        jbest = j
                s = od_path[k, jbest]
                stamp_id += 1
                offs = path_off[s]
                for t in range(path_len[s]):
                    stamp[pool[offs + t]] = stamp_id
                for j in range(npk):
                    if j == jbest:
                        continue
                    p = od_path[k, j]
                    fp = path_flow[p]
                    if fp <= 0.0:
                        continue
                    # recompute both costs (links may have changed during this OD's shifts)
                    cp = 0.0
                    cs = 0.0
                    dsum = 0.0
                    offp = path_off[p]
                    for t in range(path_len[s]):
                        cs += cost[pool[offs + t]]
                    stamp2_id += 1
                    for t in range(path_len[p]):
                        a = pool[offp + t]
                        cp += cost[a]
                        stamp2[a] = stamp2_id
                        if stamp[a] != stamp_id:      # link on p but not on s
                            dsum += der[a]
                    if cp <= cs:
                        continue
                    for t in range(path_len[s]):
                        a = pool[offs + t]
                        if stamp2[a] != stamp2_id:    # link on s but not on p
                            dsum += der[a]
                    if dsum > 0.0:
                        delta = (cp - cs) / dsum
                        if delta > fp:
                            delta = fp
                    else:
                        delta = fp
                    path_flow[p] = fp - delta
                    path_flow[s] += delta
                    for t in range(path_len[p]):
                        a = pool[offp + t]
                        x[a] -= delta
                    for t in range(path_len[s]):
                        a = pool[offs + t]
                        x[a] += delta
                    for t in range(path_len[p]):
                        _link_update(pool[offp + t], x, fft, b, power, cap, gc, cost, der)
                    for t in range(path_len[s]):
                        _link_update(pool[offs + t], x, fft, b, power, cap, gc, cost, der)
                # drop paths without flow (keep at least the best one)
                j = 0
                while j < od_np[k]:
                    p = od_path[k, j]
                    if path_flow[p] <= 1e-12 * od_q[k] and od_path[k, j] != s:
                        if path_flow[p] > 0.0:
                            fp = path_flow[p]
                            path_flow[s] += fp
                            offp = path_off[p]
                            for t in range(path_len[p]):
                                a = pool[offp + t]
                                x[a] -= fp
                                _link_update(a, x, fft, b, power, cap, gc, cost, der)
                            for t in range(path_len[s]):
                                a = pool[offs + t]
                                x[a] += fp
                                _link_update(a, x, fft, b, power, cap, gc, cost, der)
                        path_flow[p] = 0.0
                        od_np[k] -= 1
                        od_path[k, j] = od_path[k, od_np[k]]
                        od_path[k, od_np[k]] = -1
                    else:
                        j += 1
        it += 1
    if not certified:
        sptt, unmet, n_disc = _aon(fs_start, fs_link, init, term, cost, active, is_thru, od, y, dist, pred, order,
                                   node_flow, hk, hv)
        tsgc = 0.0
        for a in range(L):
            if active[a]:
                tsgc += x[a] * cost[a]
        gap = (tsgc - sptt) / tsgc if tsgc > 0.0 else 0.0
        if gap < 0.0:
            gap = 0.0
    return 0, it, gap


def solve_ue_gp(net, cap_factor: np.ndarray | None = None, tol: float = 1e-8, max_iter: int = 500,
                inner_sweeps: int = 2, pmax: int = 16, keep_history: bool = False) -> UEResult:
    """Path-based gradient-projection UE solve. Same interface and result type as ue.solve_ue."""
    t0 = time.perf_counter()
    L, N = net.n_links, net.n_nodes
    cf = np.ones(L) if cap_factor is None else np.asarray(cap_factor, dtype=np.float64)
    if cf.shape != (L,) or np.any(cf < 0) or np.any(cf > 1 + 1e-12):
        raise ValueError("cap_factor must have one entry in [0, 1] per link")
    active = cf > 0.0
    cap = np.where(active, net.capacity * cf, 1.0)
    # connectivity: OD pairs reachable in the damaged network (free-flow AON)
    from .ue import aon_freeflow, shortest_path_costs
    ffc = np.where(active, net.fft + net.gc_const, INF)
    spc = shortest_path_costs(net, ffc, active)
    od = net.od
    oo, dd = np.nonzero(od > 0)
    keep = (oo != dd) & np.isfinite(spc[oo, dd])
    unmet = float(od[oo[~keep], dd[~keep]].sum())
    n_disc = int((~keep & (oo != dd)).sum())
    oo, dd = oo[keep], dd[keep]
    q = od[oo, dd].astype(np.float64)
    order = np.lexsort((dd, oo))
    oo, dd, q = oo[order].astype(np.int64), dd[order].astype(np.int64), q[order]
    origins, starts = np.unique(oo, return_index=True)
    orig_start = np.append(starts, len(oo)).astype(np.int64)
    od_connected = np.zeros_like(od)
    od_connected[oo, dd] = q
    n_od = len(q)
    est_len = max(8, int(2 * np.sqrt(N)))
    pool_cap = max(200_000, n_od * est_len)      # grows in place when needed (live paths are compacted first)
    path_cap = max(50_000, n_od * 3)
    hist = np.full(max_iter + 1, np.nan)
    x = np.zeros(L)
    pool = np.empty(pool_cap, dtype=np.int32)     # link ids
    path_off = np.empty(path_cap, dtype=np.int64)
    path_len = np.empty(path_cap, dtype=np.int64)
    path_flow = np.zeros(path_cap)
    od_path = -np.ones((max(n_od, 1), pmax), dtype=np.int64)
    od_np = np.zeros(max(n_od, 1), dtype=np.int64)
    counters = np.zeros(2, dtype=np.int64)
    resume, it = False, 0
    while True:
        if n_od == 0:
            status, it, gap = 0, 0, 0.0
            break
        status, it, gap = _gp_core(net.fs_start, net.fs_link, net.init, net.term, net.fft, net.b, net.power, cap,
                                   net.gc_const, active, net.is_thru, od_connected, oo, dd, q, orig_start,
                                   origins.astype(np.int64), float(tol), int(max_iter), int(inner_sweeps), x, pool,
                                   path_off, path_len, path_flow, od_path, od_np, int(pmax), counters, hist,
                                   resume, int(it))
        if status == 0:
            break
        # live paths do not fit even after compaction: enlarge in place and resume (no restart)
        pool = np.concatenate([pool, np.empty(len(pool), dtype=np.int32)])
        path_off = np.concatenate([path_off, np.empty(len(path_off), dtype=np.int64)])
        path_len = np.concatenate([path_len, np.empty(len(path_len), dtype=np.int64)])
        path_flow = np.concatenate([path_flow, np.zeros(len(path_flow))])
        resume = True
    tt = np.where(active, net.fft * (1.0 + net.b * (x / cap) ** net.power), 0.0)
    cost = np.where(active, tt + net.gc_const, np.inf)
    tstt = float(np.dot(x, tt))
    tsgc = float(np.dot(x[active], cost[active]))
    from .ue import shortest_path_costs as _spc
    sp = _spc(net, np.where(active, cost, INF), active)
    sptt = float(np.nansum(np.where(np.isfinite(sp), sp, 0.0) * od_connected))
    bk = float(_beckmann(x, net.fft, net.b, net.power, cap, net.gc_const, active))
    return UEResult(flow=x, cost=cost, travel_time=tt, tstt=tstt, tsgc=tsgc, sptt=sptt, beckmann=bk, gap=float(gap),
                    iterations=int(it), unmet_demand=unmet, n_disconnected_od=n_disc,
                    seconds=time.perf_counter() - t0, gap_history=hist[:it] if keep_history else None)
