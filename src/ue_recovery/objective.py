"""Resilience-loss objective, schedule decoding and the exact (user-equilibrium) state oracle.

Formal problem (Idea 2, section C)
----------------------------------
Jobs j = 1..n (damaged segments) with repair durations p_j; K identical crews that start at t = 0, work without
deliberate idle time and repair one job at a time. A solution assigns every job to exactly one crew and orders each
crew's jobs (a permutation split into K crew lists); this fixes the completion times C_j. Let
0 = t_0 < t_1 < ... < t_m be the distinct completion times and S_i the set of jobs completed by t_i. Then

    RL(schedule) = sum_{i=1..m} ( TSTT(S_{i-1}) - TSTT_0 ) * (t_i - t_{i-1})

where TSTT(S) is the total system travel time of the user equilibrium of the network in which the jobs outside S
are still damaged, TSTT_0 the intact-network value, and unserved demand (OD pairs disconnected in state S) is
charged ``penalty_per_trip`` time units per trip. TSTT(S) depends only on the set S, never on the repair order,
so exact values are cached by the bitmask of S (Idea 2, section E: "TSTT of a repaired set does not depend on repair
order"). Units: TSTT in network time units per assignment period (converted to vehicle-hours with
``time_unit_hours``), durations in days; RL is reported in vehicle-hours x days.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from numba import njit

from .network import Network
from .scenarios import DamageScenario
from .ue import aon_freeflow, shortest_path_costs, solve_ue
from .ue_gp import solve_ue_gp

# Hours per network time unit (network README "Units"; Sioux Falls: free-flow times in 0.01 h).
TIME_UNIT_HOURS = {"SiouxFalls": 0.01, "Anaheim": 1.0 / 60.0, "ChicagoSketch": 1.0 / 60.0,
                   "EasternMassachusetts": 1.0, "Braess": 1.0}


# ---------------------------------------------------------------------------------------------------------------
# Schedules
# ---------------------------------------------------------------------------------------------------------------
def crews_from_encoding(perm: np.ndarray, assign: np.ndarray, n_crews: int) -> list:
    """Crew-split permutation: crew k processes the jobs with assign[j] == k in the order they appear in perm."""
    crews = [[] for _ in range(n_crews)]
    for j in perm:
        crews[int(assign[j])].append(int(j))
    return crews


def completion_times(crews: list, durations: np.ndarray) -> np.ndarray:
    n = int(sum(len(c) for c in crews))
    C = np.zeros(n, dtype=np.float64)
    for c in crews:
        t = 0.0
        for j in c:
            t += float(durations[j])
            C[j] = t
    return C


def schedule_events(C: np.ndarray):
    """States visited by a schedule with completion times C.

    Returns (masks, dts, times): masks[i] is the bitmask of jobs repaired during the i-th interval, dts[i] > 0 its
    length. The final all-repaired state (zero extra travel time) is not listed.
    """
    order = np.argsort(C, kind="stable")
    masks, dts, times = [], [], []
    mask = 0
    t_prev = 0.0
    i = 0
    n = len(C)
    while i < n:
        t = C[order[i]]
        if t > t_prev:
            masks.append(mask)
            dts.append(t - t_prev)
            times.append(t_prev)
        while i < n and C[order[i]] == t:
            mask |= 1 << int(order[i])
            i += 1
        t_prev = t
    return masks, dts, times


@njit(cache=True)
def _events_nb(seq, ptr, p, n):
    """Numba version of completion_times + schedule_events for crews given as a concatenated job sequence `seq`
    with crew offsets `ptr`. Returns (masks int64[m], dts float64[m])."""
    C = np.zeros(n)
    for k in range(ptr.shape[0] - 1):
        t = 0.0
        for i in range(ptr[k], ptr[k + 1]):
            t += p[seq[i]]
            C[seq[i]] = t
    order = np.argsort(C, kind="mergesort")
    masks = np.empty(n, dtype=np.int64)
    dts = np.empty(n)
    m = 0
    mask = 0
    t_prev = 0.0
    i = 0
    while i < n:
        t = C[order[i]]
        if t > t_prev:
            masks[m] = mask
            dts[m] = t - t_prev
            m += 1
        while i < n and C[order[i]] == t:
            mask |= 1 << order[i]
            i += 1
        t_prev = t
    return masks[:m], dts[:m]


def events_of(crews: list, durations: np.ndarray):
    """(masks, dts) of the states a schedule visits (same result as schedule_events(completion_times(...)),
    computed in numba). masks are Python ints, dts floats."""
    seq = np.fromiter((j for c in crews for j in c), dtype=np.int64)
    ptr = np.zeros(len(crews) + 1, dtype=np.int64)
    np.cumsum([len(c) for c in crews], out=ptr[1:])
    m, d = _events_nb(seq, ptr, np.asarray(durations, dtype=np.float64), len(seq))
    return m.tolist(), d.tolist()


def loss_from_deltas(dts, deltas) -> float:
    return float(np.dot(np.asarray(dts, dtype=np.float64), np.asarray(deltas, dtype=np.float64)))


def canonical_key(crews: list) -> tuple:
    """Crews are identical, so a schedule is a set of crew sequences; empty crews are irrelevant."""
    return tuple(sorted(tuple(c) for c in crews if c))


def mask_to_bool(mask: int, n: int) -> np.ndarray:
    return np.array([(mask >> j) & 1 for j in range(n)], dtype=bool)


# ---------------------------------------------------------------------------------------------------------------
# Exact state oracle
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class StateRecord:
    delta: float          # TSTT(S) + penalty*unmet(S) - TSTT_0   (network time units)
    tstt: float           # assigned-demand TSTT
    unmet: float
    seconds: float        # wall-clock of the UE solve (charged to runs that request this state)
    gap: float
    iterations: int


@dataclass
class OracleConfig:
    solver: str = "gp"            # "gp" (path-based, default) | "bfw"
    tol: float = 1e-8
    max_iter: int = 20000
    max_accept_gap: float = 1e-5  # after the retry, a gap in (tol, max_accept_gap] is accepted, recorded and counted
    penalty_factor: float = 50.0  # penalty per unserved trip = penalty_factor * max intact free-flow OD travel time


class ExactOracle:
    """Exact TSTT(S) for one damage scenario, with a global cache.

    The cache is shared by every run on the scenario only to save computer time. Each optimization run keeps its
    own ``RunArchive`` and is charged for every state it requests that is not in *its own* archive, at the recorded
    solve time of that state. Runs therefore never see each other's exact results, and their cost accounting does
    not depend on which run happened to solve a state first.
    """

    def __init__(self, net: Network, scenario: DamageScenario, cfg: OracleConfig = OracleConfig(),
                 baseline=None):
        self.net, self.sc, self.cfg = net, scenario, cfg
        self.n = scenario.n
        if self.n > 62:
            raise ValueError("bitmask states support at most 62 jobs")
        self.full_mask = (1 << self.n) - 1
        self.cache: dict[int, StateRecord] = {}
        self.n_solves = 0
        self.n_unconverged = 0
        self.solve_seconds = 0.0
        if baseline is None:
            baseline = self._solve(np.ones(net.n_links))
        self.base = baseline
        self.tstt0 = float(baseline.tstt)
        ffc = net.fft.copy()
        sp = shortest_path_costs(net, ffc)
        pos = net.od > 0
        self.max_ff_od_time = float(np.max(sp[pos & np.isfinite(sp)]))
        self.penalty_per_trip = cfg.penalty_factor * self.max_ff_od_time
        self.time_unit_hours = TIME_UNIT_HOURS.get(net.name, 1.0)
        self.cache[self.full_mask] = StateRecord(0.0, self.tstt0, 0.0, 0.0, float(baseline.gap),
                                                 int(baseline.iterations))

    def _solve(self, cf):
        if self.cfg.solver == "gp":
            return solve_ue_gp(self.net, cf, tol=self.cfg.tol, max_iter=self.cfg.max_iter)
        return solve_ue(self.net, cf, tol=self.cfg.tol, max_iter=self.cfg.max_iter, method=self.cfg.solver)

    def cap_factor(self, mask: int) -> np.ndarray:
        return self.sc.cap_factor(self.net, mask_to_bool(mask, self.n))

    def solve_checked(self, cf, label=""):
        """Solve with the single acceptance policy used everywhere (oracle states and surrogate labels): target gap
        tol; one retry with a 5x larger iteration limit (time of both attempts charged); a gap in
        (tol, max_accept_gap] is accepted but counted in n_unconverged; anything larger raises."""
        r = self._solve(cf)
        if r.gap > self.cfg.tol * 1.000001:
            secs = r.seconds
            if self.cfg.solver == "gp":
                r = solve_ue_gp(self.net, cf, tol=self.cfg.tol, max_iter=5 * self.cfg.max_iter)
            else:
                r = solve_ue(self.net, cf, tol=self.cfg.tol, max_iter=5 * self.cfg.max_iter, method=self.cfg.solver)
            r.seconds += secs
            if r.gap > self.cfg.tol * 1.000001:
                self.n_unconverged += 1
                if r.gap > self.cfg.max_accept_gap:
                    raise RuntimeError(f"UE did not converge {label} (gap {r.gap:.2e})")
        return r

    def state(self, mask: int) -> StateRecord:
        rec = self.cache.get(mask)
        if rec is None:
            r = self.solve_checked(self.cap_factor(mask), label=f"for state {mask}")
            delta = r.tstt + self.penalty_per_trip * r.unmet_demand - self.tstt0
            rec = StateRecord(float(delta), float(r.tstt), float(r.unmet_demand), float(r.seconds), float(r.gap),
                              int(r.iterations))
            self.cache[mask] = rec
            self.n_solves += 1
            self.solve_seconds += r.seconds
        return rec

    def delta(self, mask: int) -> float:
        return self.state(mask).delta

    def evaluate(self, crews: list) -> float:
        masks, dts = events_of(crews, self.sc.duration)
        return loss_from_deltas(dts, [self.delta(m) for m in masks])

    def decompose(self, crews: list) -> dict:
        """Loss components of a schedule: congestion part, unserved-demand penalty part, unserved trip-days,
        makespan and the largest equilibrium gap among its states."""
        C = completion_times(crews, self.sc.duration)
        masks, dts, _ = schedule_events(C)
        recs = [self.state(m) for m in masks]
        dts = np.asarray(dts, dtype=float)
        unmet = np.array([r.unmet for r in recs])
        cong = np.array([r.tstt - self.tstt0 for r in recs])
        return dict(loss=float(dts @ (cong + self.penalty_per_trip * unmet)), loss_congestion=float(dts @ cong),
                    loss_unmet_penalty=float(self.penalty_per_trip * (dts @ unmet)),
                    unmet_trip_days=float(dts @ unmet), makespan=float(C.max()) if len(C) else 0.0,
                    max_state_gap=float(max(r.gap for r in recs)) if recs else 0.0)

    def to_vehicle_hour_days(self, rl: float) -> float:
        return rl * self.time_unit_hours

    # persistence ---------------------------------------------------------------------------------------------
    def export_cache(self, masks=None) -> dict:
        """All cached states, or only `masks` (v2: shards store only the states they solved themselves)."""
        if masks is None:
            keys = np.array(list(self.cache.keys()), dtype=np.int64)
            recs = list(self.cache.values())
        else:
            keys = np.array([m for m in masks if m in self.cache], dtype=np.int64)
            recs = [self.cache[int(m)] for m in keys]
        return dict(mask=keys, delta=np.array([r.delta for r in recs]), tstt=np.array([r.tstt for r in recs]),
                    unmet=np.array([r.unmet for r in recs]), seconds=np.array([r.seconds for r in recs]),
                    gap=np.array([r.gap for r in recs]), iterations=np.array([r.iterations for r in recs]))

    def import_cache(self, d: dict):
        """Import solved states. Delta is recomputed from the stored TSTT and unmet demand with *this* oracle's
        baseline and penalty, so caches stay valid when the penalty factor changes."""
        for i in range(len(d["mask"])):
            m = int(d["mask"][i])
            if m not in self.cache:
                tstt, unmet = float(d["tstt"][i]), float(d["unmet"][i])
                delta = 0.0 if m == self.full_mask else tstt + self.penalty_per_trip * unmet - self.tstt0
                self.cache[m] = StateRecord(delta, tstt, unmet, float(d["seconds"][i]), float(d["gap"][i]),
                                            int(d["iterations"][i]))

    def signature(self) -> dict:
        """What a cached state depends on: scenario content, network/demand and solver tolerance."""
        from .scenarios import scenario_hash
        return dict(scenario_hash=scenario_hash(self.sc), network=self.net.fingerprint(), tol=float(self.cfg.tol),
                    solver=self.cfg.solver)

    def save(self, path, masks=None):
        sig = self.signature()
        np.savez_compressed(path, **self.export_cache(masks), tstt0=self.tstt0, penalty=self.penalty_per_trip,
                            sig_scenario=sig["scenario_hash"], sig_network=sig["network"], sig_tol=sig["tol"],
                            sig_solver=sig["solver"])

    def load(self, path):
        d = dict(np.load(path))
        if abs(float(d["tstt0"]) - self.tstt0) > 1e-6 * abs(self.tstt0):
            raise ValueError("cached oracle file was produced for a different baseline")
        if "sig_scenario" in d:
            sig = self.signature()
            if (str(d["sig_scenario"]) != sig["scenario_hash"] or str(d["sig_network"]) != sig["network"]
                    or float(d["sig_tol"]) > sig["tol"] * 1.000001 or str(d["sig_solver"]) != sig["solver"]):
                raise ValueError("cached oracle file was produced for a different scenario/network/tolerance")
        self.import_cache(d)

    def delta_from(self, tstt, unmet):
        """Extra travel time of a state from its raw equilibrium results (vectorised)."""
        return np.asarray(tstt) + self.penalty_per_trip * np.asarray(unmet) - self.tstt0


class PenaltyView:
    """The same exact oracle under another unserved-demand penalty factor (v2, lambda-sensitivity experiment R2).

    The user equilibrium of a state, its served-demand TSTT and its unmet demand do not depend on the penalty; only
    Delta(S) = TSTT(S) + penalty * unmet(S) - TSTT_0 does. The view therefore shares the base oracle's solver and
    cache (a state solved under any penalty is solved once) and recomputes Delta with its own penalty. Everything a
    run needs (state, delta, evaluate, decompose, solve_seconds, ...) behaves as for an ExactOracle built with that
    penalty factor."""

    def __init__(self, base: ExactOracle, penalty_factor: float):
        from dataclasses import replace
        self.base = base
        self.cfg = replace(base.cfg, penalty_factor=float(penalty_factor))
        self.penalty_per_trip = float(penalty_factor) * base.max_ff_od_time

    def __getattr__(self, name):          # n, sc, full_mask, tstt0, net, solve_seconds, n_solves, cap_factor, ...
        return getattr(self.base, name)

    def state(self, mask: int) -> StateRecord:
        r = self.base.state(mask)
        delta = 0.0 if mask == self.base.full_mask else r.tstt + self.penalty_per_trip * r.unmet - self.base.tstt0
        return StateRecord(float(delta), r.tstt, r.unmet, r.seconds, r.gap, r.iterations)

    def delta(self, mask: int) -> float:
        return self.state(mask).delta

    def evaluate(self, crews: list) -> float:
        masks, dts = events_of(crews, self.base.sc.duration)
        return loss_from_deltas(dts, [self.delta(m) for m in masks])

    def decompose(self, crews: list) -> dict:
        C = completion_times(crews, self.base.sc.duration)
        masks, dts, _ = schedule_events(C)
        recs = [self.base.state(m) for m in masks]
        dts = np.asarray(dts, dtype=float)
        unmet = np.array([r.unmet for r in recs])
        cong = np.array([r.tstt - self.base.tstt0 for r in recs])
        return dict(loss=float(dts @ (cong + self.penalty_per_trip * unmet)), loss_congestion=float(dts @ cong),
                    loss_unmet_penalty=float(self.penalty_per_trip * (dts @ unmet)),
                    unmet_trip_days=float(dts @ unmet), makespan=float(C.max()) if len(C) else 0.0,
                    max_state_gap=float(max(r.gap for r in recs)) if recs else 0.0)

    def delta_from(self, tstt, unmet):
        return np.asarray(tstt) + self.penalty_per_trip * np.asarray(unmet) - self.base.tstt0


class RunArchive:
    """Exact results known to one optimization run (and the exact-solve budget it has spent)."""

    def __init__(self, oracle: ExactOracle, budget: int | None = None):
        self.oracle = oracle
        self.known: dict[int, float] = {oracle.full_mask: 0.0}
        self.n_exact = 0             # distinct UE states this run paid for
        self.charged_seconds = 0.0   # their recorded solve time
        self.budget = budget
        self.new_masks: list = []    # states added since the last surrogate fine-tuning

    def has(self, mask: int) -> bool:
        return mask in self.known

    def exhausted(self) -> bool:
        return self.budget is not None and self.n_exact >= self.budget

    def delta(self, mask: int) -> float:
        v = self.known.get(mask)
        if v is None:
            rec = self.oracle.state(mask)
            v = rec.delta
            self.known[mask] = v
            self.n_exact += 1
            self.charged_seconds += rec.seconds
            self.new_masks.append(mask)
        return v

    def evaluate(self, crews: list) -> float:
        masks, dts = events_of(crews, self.oracle.sc.duration)
        return loss_from_deltas(dts, [self.delta(m) for m in masks])

    def missing(self, crews: list) -> int:
        masks, _ = events_of(crews, self.oracle.sc.duration)
        return sum(1 for m in set(masks) if m not in self.known)
