"""Simulated annealing with exact evaluation (course-algorithm comparator, Idea 2 section D: "GA ... with SA or tabu
local search"; SA is also the local search of the memetic GA).

Same encoding and neighbourhood (swap, insert, crew-reassign) as the GA mutations. The temperature is relative to
the current loss and decreases geometrically per move within cycles of ``cycle_moves`` moves (reheating to T0 at the
start of each cycle): T = T0 * (Tend/T0)^((moves mod cycle_moves)/cycle_moves). The schedule does not depend on the
budget, so the best value after b exact solves of a run with budget B equals that of a run with budget b (anytime
curves are valid). Restarts from the best schedule after ``restart_after`` non-improving moves. A neighbour is
evaluated only if its unsolved states fit into the remaining budget (n_exact <= B).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from .ga import Individual, RunResult
from .heuristics import encoding_from_crews, list_schedule
from .objective import RunArchive, canonical_key, crews_from_encoding


@dataclass
class SAConfig:
    T0: float = 0.05
    Tend: float = 0.001
    cycle_moves: int = 2000
    restart_after: int = 300
    max_moves: int = 10_000_000
    max_idle_moves: int = 3000       # stop after this many moves without a new exact state or improvement


def run_sa(oracle, n_crews: int, cfg: SAConfig, budget: int, seed: int = 0, init_crews: list | None = None,
           max_seconds: float | None = None, archive: RunArchive | None = None, t0: float | None = None,
           solve0: float | None = None, method_name: str = "sa_exact") -> RunResult:
    """archive, t0, solve0 (v2): continue from a construction step that belongs to the run (greedy + SA local search):
    its exact states stay charged to the run's budget and its time counts towards the run's time."""
    t0 = time.perf_counter() if t0 is None else t0
    solve0 = oracle.solve_seconds if solve0 is None else solve0
    rng = np.random.default_rng(seed)
    n, K, p = oracle.n, int(n_crews), oracle.sc.duration
    if archive is not None and archive.budget != budget:
        raise ValueError("the given archive has a different budget")
    arch = archive if archive is not None else RunArchive(oracle, budget)
    cache = {}

    def make(perm, assign):
        crews = crews_from_encoding(perm, assign, K)
        return Individual(perm, assign, crews, canonical_key(crews))

    def elapsed():
        wall = time.perf_counter() - t0
        return max(wall - (oracle.solve_seconds - solve0), 0.0), arch.charged_seconds

    def f(ind):
        v = cache.get(ind.key)
        if v is None:
            if budget is not None and arch.n_exact + arch.missing(ind.crews) > budget:
                return None
            v = arch.evaluate(ind.crews)
            cache[ind.key] = v
        ind.fitness = v
        return v

    def neighbour(ind):
        perm, assign = ind.perm.copy(), ind.assign.copy()
        ops = ["swap", "insert"] + (["reassign"] if K > 1 else [])
        op = ops[rng.integers(len(ops))]
        if op == "swap":
            i, j = rng.choice(n, 2, replace=False)
            perm[i], perm[j] = perm[j], perm[i]
        elif op == "insert":
            i, j = rng.choice(n, 2, replace=False)
            g = perm[i]
            perm = np.insert(np.delete(perm, i), j, g)
        else:
            j = rng.integers(n)
            assign[j] = (assign[j] + rng.integers(1, K)) % K
        return make(perm, assign)

    if init_crews is None:
        init_crews = list_schedule(rng.permutation(n), p, K)
    perm, assign = encoding_from_crews(init_crews, n)
    cur = make(perm, assign)
    f(cur)
    best = cur
    anytime = [(arch.n_exact, sum(elapsed()), cur.fitness)]
    since = 0
    moves = 0
    idle = 0
    while not arch.exhausted() and moves < cfg.max_moves and idle < cfg.max_idle_moves:
        n_before = arch.n_exact
        if max_seconds is not None and sum(elapsed()) >= max_seconds:
            break
        moves += 1
        frac = (moves % cfg.cycle_moves) / cfg.cycle_moves
        T = cfg.T0 * (cfg.Tend / cfg.T0) ** frac
        nb = neighbour(cur)
        if nb.key == cur.key:
            continue
        fv = f(nb)
        if fv is None:
            break
        rel = (fv - cur.fitness) / max(abs(cur.fitness), 1e-12)
        if rel < 0 or rng.random() < math.exp(-rel / T):
            cur = nb
        if cur.fitness < best.fitness - 1e-12:
            best = cur
            since = 0
            idle = 0
            anytime.append((arch.n_exact, sum(elapsed()), best.fitness))
        else:
            idle = 0 if arch.n_exact > n_before else idle + 1
            since += 1
            if since >= cfg.restart_after:
                cur, since = best, 0
    ov, ch = elapsed()
    return RunResult(method=method_name, best_loss=float(best.fitness), best_crews=best.crews, n_exact=arch.n_exact,
                     charged_solve_seconds=ch, overhead_seconds=ov, wall_seconds=time.perf_counter() - t0,
                     generations=moves, n_candidates=moves, n_exact_schedules=len(cache), anytime=anytime,
                     gen_log=[], extra={})
