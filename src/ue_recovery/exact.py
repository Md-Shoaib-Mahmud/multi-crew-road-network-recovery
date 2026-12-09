"""Exact optima for small instances (certified reference values).

With n jobs there are 2^n repair states. For small n every state can be solved by the equilibrium oracle, and then
  * single crew: dynamic programming over subsets is exact over all repair sequences,
        V(S) = min_{j not in S} [ Delta(S) * p_j + V(S + j) ],   V(all) = 0;
  * K identical crews (no deliberate idle time), n <= 10: exhaustive enumeration of the whole solution space
    (every permutation cut into at most K consecutive crew sequences; Lah-number many schedules), exact for any
    objective, monotone or not;
  * list-scheduling enumeration (all orders, earliest-free crew): exact only when Delta is non-increasing in S
    (``is_regular``), kept as a cross-check.
These references certify the optimality gaps reported for small instances.
"""
from __future__ import annotations

import itertools

import numpy as np
from numba import njit


def full_delta_table(oracle, n_jobs=None, progress=None) -> np.ndarray:
    n = oracle.n if n_jobs is None else n_jobs
    tab = np.zeros(1 << n)
    for m in range(1 << n):
        tab[m] = oracle.delta(m)
        if progress is not None and (m + 1) % 256 == 0:
            progress(m + 1, 1 << n)
    return tab


def is_regular(tab: np.ndarray, n: int, tol: float = 0.0) -> tuple[bool, float]:
    """True if Delta(S + j) <= Delta(S) + tol for all S, j. Returns (flag, largest violation)."""
    worst = 0.0
    for j in range(n):
        bit = 1 << j
        m = np.arange(1 << n)
        without = m[(m & bit) == 0]
        v = tab[without | bit] - tab[without]
        worst = max(worst, float(v.max()))
    return worst <= tol, worst


@njit(cache=True)
def _dp_single(tab, p, n):
    full = (1 << n) - 1
    V = np.zeros(1 << n)
    nxt = -np.ones(1 << n, dtype=np.int64)
    for S in range(full - 1, -1, -1):
        best = 1e300
        bj = -1
        for j in range(n):
            if (S >> j) & 1:
                continue
            v = tab[S] * p[j] + V[S | (1 << j)]
            if v < best:
                best = v
                bj = j
        V[S] = best
        nxt[S] = bj
    return V, nxt


def single_crew_optimum(tab: np.ndarray, durations: np.ndarray):
    n = len(durations)
    V, nxt = _dp_single(tab, durations.astype(np.float64), n)
    order, S = [], 0
    while S != (1 << n) - 1:
        j = int(nxt[S])
        order.append(j)
        S |= 1 << j
    return float(V[0]), order


@njit(cache=True)
def _list_loss(order, p, K, tab):
    n = order.shape[0]
    free = np.zeros(K)
    C = np.empty(n)
    for i in range(n):
        j = order[i]
        k = 0
        for kk in range(1, K):
            if free[kk] < free[k]:
                k = kk
        free[k] += p[j]
        C[j] = free[k]
    idx = np.argsort(C, kind="mergesort")
    loss = 0.0
    mask = 0
    t_prev = 0.0
    i = 0
    while i < n:
        t = C[idx[i]]
        if t > t_prev:
            loss += tab[mask] * (t - t_prev)
        while i < n and C[idx[i]] == t:
            mask |= 1 << idx[i]
            i += 1
        t_prev = t
    return loss


@njit(cache=True)
def _enumerate_perms(tab, p, K, n):
    """Heap's algorithm over all n! orders; returns best loss and order."""
    a = np.arange(n)
    c = np.zeros(n, dtype=np.int64)
    best = _list_loss(a, p, K, tab)
    best_order = a.copy()
    i = 0
    while i < n:
        if c[i] < i:
            if i % 2 == 0:
                t = a[0]; a[0] = a[i]; a[i] = t
            else:
                t = a[c[i]]; a[c[i]] = a[i]; a[i] = t
            v = _list_loss(a, p, K, tab)
            if v < best:
                best = v
                best_order = a.copy()
            c[i] += 1
            i = 0
        else:
            c[i] = 0
            i += 1
    return best, best_order


@njit(cache=True)
def _loss_from_C(C, tab):
    n = C.shape[0]
    idx = np.argsort(C, kind="mergesort")
    loss = 0.0
    mask = 0
    t_prev = 0.0
    i = 0
    while i < n:
        t = C[idx[i]]
        if t > t_prev:
            loss += tab[mask] * (t - t_prev)
        while i < n and C[idx[i]] == t:
            mask |= 1 << idx[i]
            i += 1
        t_prev = t
    return loss


@njit(cache=True)
def _cuts_best(a, p, K, tab, C, best, best_a, best_cut, cut):
    """All ways to cut permutation a into k <= K consecutive crew sequences."""
    n = a.shape[0]
    for k in range(1, K + 1):
        m = k - 1
        # combinations of m cut positions from 1..n-1 (cut[i] = start index of piece i+1)
        for i in range(m):
            cut[i] = i + 1
        while True:
            start = 0
            for piece in range(k):
                end = n if piece == m else cut[piece]
                t = 0.0
                for q in range(start, end):
                    t += p[a[q]]
                    C[a[q]] = t
                start = end
            v = _loss_from_C(C, tab)
            if v < best[0]:
                best[0] = v
                best_a[:] = a
                best_cut[:] = -1
                best_cut[:m] = cut[:m]
            # next combination
            if m == 0:
                break
            i = m - 1
            while i >= 0 and cut[i] == n - m + i:
                i -= 1
            if i < 0:
                break
            cut[i] += 1
            for j in range(i + 1, m):
                cut[j] = cut[j - 1] + 1


@njit(cache=True)
def _enumerate_full(tab, p, K, n):
    a = np.arange(n)
    c = np.zeros(n, dtype=np.int64)
    C = np.empty(n)
    best = np.array([1e300])
    best_a = a.copy()
    best_cut = -np.ones(max(K - 1, 1), dtype=np.int64)
    cut = np.zeros(max(K - 1, 1), dtype=np.int64)
    _cuts_best(a, p, K, tab, C, best, best_a, best_cut, cut)
    i = 0
    while i < n:
        if c[i] < i:
            if i % 2 == 0:
                t = a[0]; a[0] = a[i]; a[i] = t
            else:
                t = a[c[i]]; a[c[i]] = a[i]; a[i] = t
            _cuts_best(a, p, K, tab, C, best, best_a, best_cut, cut)
            c[i] += 1
            i = 0
        else:
            c[i] = 0
            i += 1
    return best[0], best_a, best_cut


def full_encoding_optimum(tab: np.ndarray, durations: np.ndarray, n_crews: int):
    """Exact optimum over all no-idle K-crew schedules (n <= 10 recommended). Returns (value, crews)."""
    n = len(durations)
    if n > 11:
        raise ValueError("full enumeration is limited to n <= 11 jobs")
    v, a, cuts = _enumerate_full(tab, durations.astype(np.float64), int(n_crews), n)
    bounds = [0] + [int(c) for c in cuts if c >= 0] + [n]
    crews = [[int(x) for x in a[bounds[i]:bounds[i + 1]]] for i in range(len(bounds) - 1)]
    crews += [[] for _ in range(n_crews - len(crews))]
    return float(v), crews


def multi_crew_list_optimum(tab: np.ndarray, durations: np.ndarray, n_crews: int):
    n = len(durations)
    if n > 11:
        raise ValueError("exhaustive enumeration is limited to n <= 11 jobs")
    best, order = _enumerate_perms(tab, durations.astype(np.float64), int(n_crews), n)
    return float(best), [int(x) for x in order]


def brute_force_encoding_optimum(tab, durations, n_crews):
    """Exhaustive search over the full encoding space (all crew assignments x all orders); tiny n only (tests)."""
    n = len(durations)
    from .objective import completion_times, schedule_events
    best = np.inf
    for assign in itertools.product(range(n_crews), repeat=n):
        for perm in itertools.permutations(range(n)):
            crews = [[] for _ in range(n_crews)]
            for j in perm:
                crews[assign[j]].append(j)
            C = completion_times(crews, durations)
            masks, dts, _ = schedule_events(C)
            v = float(np.dot(dts, tab[masks]))
            best = min(best, v)
    return best
