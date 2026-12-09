"""Exact mixed-integer programme for the separable approximation of the problem (professor's feedback: "alternative
modeling approaches (exact MIP/MPEC ...)").

With a separable state cost, Delta(S) = sum_{j not in S} w_j, the resilience loss of a schedule equals sum_j w_j C_j,
so the crew-scheduling part becomes the classical identical-parallel-machine problem P_K || sum w_j C_j (strongly
NP-hard for K >= 2; the special case used in the NP-hardness proof of the formulation). This module solves it exactly
with a time-indexed formulation (Sousa & Wolsey 1992; strong LP relaxation for weighted completion time) and HiGHS
(scipy.optimize.milp):

    min   sum_j sum_s w_j (s + p_j) x_{js}
    s.t.  sum_s x_{js} = 1                                   for every job j
          sum_j sum_{s = t - p_j + 1 .. t} x_{js} <= K       for every period t      (at most K crews busy)
          x_{js} in {0, 1},  s = 0 .. T - p_j

Durations are integers (days, docs/v1/DATASET_REPORT.md), so the time grid is exact. Horizon T = ceil(sum p / K) +
max p: every non-delay schedule ends by then (Graham's list-scheduling bound), and with non-negative weights an
optimal schedule that never idles exists, so the horizon loses no optimal solution. Negative weights (repairs whose
expected effect is to increase travel time) are set to zero: the recovery model forbids deliberate idle time
(docs/v1/A2 assumption iv), so such jobs cannot be postponed beyond the end of the schedule anyway.

One crew: Smith's rule is optimal (Smith 1956), so no MIP is solved for K = 1.

The schedule is returned as K crew lists (start-time order; jobs assigned to the crew that becomes free first, which
is always possible because at most K jobs overlap). Its exact resilience loss is then evaluated with the equilibrium
oracle (experiments.run_one); the MIP optimum itself is only optimal for the separable approximation.
"""
from __future__ import annotations

import heapq
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .heuristics import list_schedule, wspt_order


def wct_objective(crews: list, weights, durations) -> float:
    """sum_j w_j C_j of crew lists (no idle time)."""
    tot = 0.0
    for c in crews:
        t = 0.0
        for j in c:
            t += float(durations[j])
            tot += float(weights[j]) * t
    return tot


def _crews_from_starts(starts: np.ndarray, durations: np.ndarray, K: int) -> list:
    order = np.lexsort((np.arange(len(starts)), starts))
    free = [(0.0, k) for k in range(K)]          # (time the crew becomes free, crew)
    heapq.heapify(free)
    crews = [[] for _ in range(K)]
    for j in order:
        t_free, k = heapq.heappop(free)
        crews[k].append(int(j))
        heapq.heappush(free, (max(t_free, float(starts[j])) + float(durations[j]), k))
    return crews


def solve_wct(weights, durations, K: int, time_limit: float = 120.0, mip_rel_gap: float = 1e-6) -> dict:
    """Exact P_K || sum w_j C_j (time-indexed MIP, HiGHS). Returns dict(crews, objective, bound, gap, status,
    seconds, n_vars, n_cons, method)."""
    t0 = time.perf_counter()
    p = np.asarray(durations, dtype=np.int64)
    if np.any(p != np.asarray(durations, float)) or np.any(p <= 0):
        raise ValueError("the time-indexed MIP needs positive integer durations")
    w = np.maximum(np.asarray(weights, float), 0.0)
    n = len(p)
    K = int(K)
    wspt_crews = list_schedule(wspt_order(w, p), p, K)
    if K == 1 or n <= K:
        obj = wct_objective(wspt_crews, w, p)
        return dict(crews=wspt_crews, objective=obj, bound=obj, gap=0.0,
                    status="optimal (Smith's rule)" if K == 1 else "optimal (n <= K)", seconds=time.perf_counter() - t0,
                    n_vars=0, n_cons=0, method="wspt")
    T = int(np.ceil(p.sum() / K) + p.max())
    cols_j, cols_s = [], []
    for j in range(n):
        s = np.arange(0, T - p[j] + 1)
        cols_j.append(np.full(len(s), j))
        cols_s.append(s)
    cj = np.concatenate(cols_j)
    cs = np.concatenate(cols_s)
    nv = len(cj)
    c = w[cj] * (cs + p[cj])
    # assignment: each job starts exactly once
    A_eq = coo_matrix((np.ones(nv), (cj, np.arange(nv))), shape=(n, nv)).tocsr()
    # capacity: variable (j, s) occupies periods s .. s + p_j - 1
    rows, cols = [], []
    for v in range(nv):
        r = np.arange(cs[v], cs[v] + p[cj[v]])
        rows.append(r)
        cols.append(np.full(len(r), v))
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    A_cap = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(T, nv)).tocsr()
    res = milp(c, constraints=[LinearConstraint(A_eq, 1, 1), LinearConstraint(A_cap, 0, K)],
               integrality=np.ones(nv), bounds=Bounds(0, 1),
               options=dict(time_limit=float(time_limit), mip_rel_gap=float(mip_rel_gap), disp=False))
    secs = time.perf_counter() - t0
    if res.x is None:
        # no integer solution within the time limit: fall back to Smith's rule list schedule (recorded)
        obj = wct_objective(wspt_crews, w, p)
        return dict(crews=wspt_crews, objective=obj, bound=float(getattr(res, "mip_dual_bound", np.nan) or np.nan),
                    gap=np.nan, status=f"no solution ({res.message}); WSPT fallback", seconds=secs, n_vars=nv,
                    n_cons=n + T, method="wspt_fallback")
    x = res.x > 0.5
    starts = np.full(n, -1)
    starts[cj[x]] = cs[x]
    if np.any(starts < 0):
        raise RuntimeError("MIP solution does not start every job")
    crews = _crews_from_starts(starts, p, K)
    obj = wct_objective(crews, w, p)
    bound = getattr(res, "mip_dual_bound", None)
    gap = getattr(res, "mip_gap", None)
    return dict(crews=crews, objective=obj, mip_objective=float(res.fun),
                bound=float(bound) if bound is not None else np.nan,
                gap=float(gap) if gap is not None else np.nan, status=str(res.message), seconds=secs, n_vars=nv,
                n_cons=n + T, method="time-indexed MIP (HiGHS)")
