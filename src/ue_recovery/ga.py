"""Memetic genetic algorithm with surrogate evolution control (Idea 2, section E).

Encoding: crew-split permutation (perm over the n jobs, assign[j] in {0..K-1}); crew k repairs the jobs assigned to
it in the order of perm. Operators: OX or PMX crossover on perm with job-wise uniform crossover of assign; swap,
insert and crew-reassign mutations; simulated-annealing (SA) local search on the elites (memetic step).
The SA samples ls_batch neighbours per step, moves to the best of them with Metropolis acceptance, and evaluates them together (one batched surrogate call
in the surrogate modes; one after the other in exact mode).

Evaluation modes (``ControlConfig.mode``):
  exact           every candidate is evaluated with the exact equilibrium oracle (state cache) -- reference GA
  adaptive        PROPOSED: the surrogate pre-screens the candidate pool; a share rho of it is evaluated exactly,
                  chosen by the lower confidence bound mu - beta*sigma plus a small random audit sample; rho adapts
                  to the measured rank agreement (Kendall tau between surrogate and exact values) and to the
                  ensemble spread, within [rho_min, rho_max]; the surrogate is fine-tuned online on exact results
  fixed           as adaptive but rho is constant (ablation of the adaptive rule)
  random          a constant share rho chosen uniformly at random (ablation: is the surrogate ranking useful?);
                  everything else (fine-tuning, surrogate-guided local search) as in ``fixed``
  surrogate_only  fitness = surrogate mean only, no exact solves in the loop, final exact re-check of the top-k
                  (fixed-surrogate GA, Madadi & de Almeida Correia 2024 style)
Only exactly evaluated schedules enter the population in the exact/adaptive/fixed/random modes, so every reported
schedule is exact-verified.

Initial population (identical individuals for every mode and seed: the rule seeds plus seeded random schedules).
The exact mode evaluates all of them. The surrogate modes evaluate the rule seeds and a share rho_init of the random
individuals exactly, chosen by the same pre-screening rule as in the generations (random choice in ``random`` mode);
the population then grows to pop_size through the (mu + lambda) replacement.

Budget: a schedule is evaluated exactly only if its missing states fit into the remaining exact-solve budget, so a
run never exceeds B (``n_exact <= B``) and the returned schedule is always within budget.

Adaptive rule (one update per generation g):
  tau_g   = Kendall tau-b between surrogate means and exact losses of the candidates evaluated exactly in g
  tbar_g  = (1 - eta) * tbar_{g-1} + eta * tau_g                              (EMA, eta = tau_ema)
  u_g     = median_i sigma_i / s_mu,  s_mu = IQR(mu over the candidate pool) / 1.349
  r_g     = w * (1 - max(tbar_g, 0)) + (1 - w) * min(1, u_g / u_ref)          (unreliability in [0, 1])
  rho_g+1 = clip((1 - a) * rho_g + a * (rho_min + (rho_max - rho_min) * r_g), rho_min, rho_max)
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.stats import kendalltau

from .heuristics import encoding_from_crews, list_schedule
from .objective import RunArchive, canonical_key, crews_from_encoding


@dataclass
class GAConfig:
    pop_size: int = 20
    n_candidates: int = 40          # offspring (candidate pool) per generation
    p_crossover: float = 0.9
    crossover: str = "ox"           # "ox" | "pmx"
    p_mutation: float = 0.4
    tournament_k: int = 2
    memetic: bool = True
    ls_elites: int = 2              # elites improved by SA local search every ls_every generations
    ls_every: int = 1
    ls_steps: int = 8               # SA steps; each step samples ls_batch neighbours and moves to the best of them
    ls_batch: int = 3               # (Metropolis acceptance), i.e. 24 neighbour evaluations per local search
    ls_T0: float = 0.02             # SA temperature, relative to the current loss
    ls_Tend: float = 0.002
    random_init_share: float = 0.5  # share of random (unbalanced) encodings among non-seeded initial individuals
    max_generations: int = 100000
    max_dup_retries: int = 20
    max_idle_generations: int = 100   # stop after this many generations without a new exact state or improvement


@dataclass
class ControlConfig:
    mode: str = "adaptive"          # exact | adaptive | fixed | random | surrogate_only
    rho_init: float = 0.3
    rho_min: float = 0.1
    rho_max: float = 0.6
    rho_fixed: float = 0.3
    k_min: int = 2
    audit_frac: float = 0.2
    lcb_beta: float = 1.0
    use_uncertainty: bool = True
    tau_ema: float = 0.3
    tau_weight: float = 0.5
    u_ref: float = 1.0
    adapt_rate: float = 0.5
    finetune: bool = True
    ft_min_new: int = 25
    final_recheck_k: int = 5
    surrogate_generations: int = 150   # surrogate_only: number of generations
    # v2: which candidates feed the control signals tau and u.
    #   "all"   (v1, default): every candidate of the pool (u) and every exactly evaluated candidate (tau). Candidates
    #           whose states are all in the run's archive get their exact value from the cache-aware surrogate
    #           (sigma = 0), which inflates tau and deflates u (v1 assessment 2.7: rho sat at rho_min on Sioux Falls).
    #   "novel" : only candidates with at least one state outside the run's archive at selection time, i.e. the
    #           candidates whose prediction actually comes from the surrogate.
    signal: str = "all"


@dataclass
class Individual:
    perm: np.ndarray
    assign: np.ndarray
    crews: list
    key: tuple
    fitness: float | None = None      # exact loss (or surrogate mean in surrogate_only mode)
    mu: float | None = None
    sigma: float | None = None
    origin: str = ""


@dataclass
class RunResult:
    method: str
    best_loss: float
    best_crews: list
    n_exact: int
    charged_solve_seconds: float
    overhead_seconds: float
    wall_seconds: float
    generations: int
    n_candidates: int
    n_exact_schedules: int
    anytime: list = field(default_factory=list)       # (n_exact, total_seconds, best_loss)
    gen_log: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    @property
    def total_seconds(self) -> float:
        return self.overhead_seconds + self.charged_solve_seconds


class MemeticGA:
    def __init__(self, oracle, n_crews: int, ga: GAConfig, ctrl: ControlConfig, surrogate=None,
                 budget: int | None = None, seed: int = 0, init_seed_crews: list | None = None,
                 max_seconds: float | None = None, method_name: str | None = None, archive: RunArchive | None = None):
        """archive (v2): an existing RunArchive whose states this run has already paid for (greedy-seeded variants:
        the greedy construction is charged to the run's exact-solve budget and time)."""
        if ctrl.mode != "exact" and surrogate is None:
            raise ValueError(f"mode {ctrl.mode!r} needs a surrogate")
        if ctrl.signal not in ("all", "novel"):
            raise ValueError(f"unknown control signal {ctrl.signal!r}")
        self.oracle, self.K, self.ga, self.ctrl, self.sur = oracle, int(n_crews), ga, ctrl, surrogate
        self.n = oracle.n
        self.p = oracle.sc.duration
        self.rng = np.random.default_rng(seed)
        if archive is not None and archive.budget != budget:
            raise ValueError("the given archive has a different budget")
        self.archive = archive if archive is not None else RunArchive(oracle, budget)
        self.budget = budget
        self.max_seconds = max_seconds
        self.method = method_name or ctrl.mode
        self.init_seed_crews = init_seed_crews or []
        self.sched_exact: dict[tuple, float] = {}
        self.best: Individual | None = None
        self.anytime = []
        self.gen_log = []
        self.rho = ctrl.rho_fixed if ctrl.mode in ("fixed", "random") else ctrl.rho_init
        self.tau_ema = None
        self.n_candidates = 0
        self._budget_blocked = False
        self.n_exact_init = 0
        if ctrl.mode == "surrogate_only" and ctrl.final_recheck_k < 1:
            raise ValueError("surrogate_only needs final_recheck_k >= 1")
        self._t0 = None
        self._solve0 = 0.0

    # ------------------------------------------------------------------------------------------------ encoding
    def _make(self, perm, assign, origin="") -> Individual:
        crews = crews_from_encoding(perm, assign, self.K)
        return Individual(perm, assign, crews, canonical_key(crews), origin=origin)

    def _random_individual(self) -> Individual:
        perm = self.rng.permutation(self.n)
        if self.rng.random() < self.ga.random_init_share:
            assign = self.rng.integers(0, self.K, self.n)
            return self._make(perm, assign, "random")
        crews = list_schedule(perm, self.p, self.K)
        perm2, assign = encoding_from_crews(crews, self.n, self.p)
        return self._make(perm2, assign, "random_list")

    def _ox(self, a, b):
        n = len(a)
        i, j = sorted(self.rng.choice(n + 1, 2, replace=False))
        child = -np.ones(n, dtype=np.int64)
        child[i:j] = a[i:j]
        used = set(a[i:j].tolist())
        fill = [g for g in np.concatenate([b[j:], b[:j]]) if g not in used]
        pos = list(range(j, n)) + list(range(0, i))
        for p_, g in zip(pos, fill):
            child[p_] = g
        return child

    def _pmx(self, a, b):
        n = len(a)
        i, j = sorted(self.rng.choice(n + 1, 2, replace=False))
        child = -np.ones(n, dtype=np.int64)
        child[i:j] = a[i:j]
        pos_in_b = {int(g): k for k, g in enumerate(b)}
        for k in range(i, j):
            g = b[k]
            if g in child[i:j]:
                continue
            pos = k
            while i <= pos < j:
                pos = pos_in_b[int(a[pos])]
            child[pos] = g
        for k in range(n):
            if child[k] < 0:
                child[k] = b[k]
        return child

    def _mutate(self, perm, assign):
        perm, assign = perm.copy(), assign.copy()
        ops = ["swap", "insert"] + (["reassign"] if self.K > 1 else [])
        op = ops[self.rng.integers(len(ops))]
        n = self.n
        if op in ("swap", "insert") and n < 2:
            return perm, assign
        if op == "swap":
            i = int(self.rng.integers(n))
            j = int(self.rng.integers(n - 1))
            j += j >= i
            perm[i], perm[j] = perm[j], perm[i]
        elif op == "insert":
            i = int(self.rng.integers(n))
            j = int(self.rng.integers(n - 1))
            j += j >= i
            lst = perm.tolist()
            g = lst.pop(i)
            lst.insert(j, g)
            perm = np.array(lst, dtype=perm.dtype)
        else:
            j = self.rng.integers(n)
            assign[j] = (assign[j] + self.rng.integers(1, self.K)) % self.K
        return perm, assign

    def _tournament(self, pop):
        idx = self.rng.choice(len(pop), size=min(self.ga.tournament_k, len(pop)), replace=False)
        return min((pop[i] for i in idx), key=lambda x: x.fitness)

    def _offspring(self, pop, seen: set) -> Individual:
        p1, p2 = self._tournament(pop), self._tournament(pop)
        if self.rng.random() < self.ga.p_crossover:
            perm = self._ox(p1.perm, p2.perm) if self.ga.crossover == "ox" else self._pmx(p1.perm, p2.perm)
            mix = self.rng.random(self.n) < 0.5
            assign = np.where(mix, p1.assign, p2.assign)
        else:
            perm, assign = p1.perm.copy(), p1.assign.copy()
        if self.rng.random() < self.ga.p_mutation:
            perm, assign = self._mutate(perm, assign)
        ind = self._make(perm, assign, "offspring")
        tries = 0
        while ind.key in seen and tries < self.ga.max_dup_retries:
            perm, assign = self._mutate(ind.perm, ind.assign)
            ind = self._make(perm, assign, "offspring")
            tries += 1
        return ind

    # ------------------------------------------------------------------------------------------------ fitness
    def _elapsed(self) -> tuple[float, float]:
        """(overhead seconds, charged solve seconds) so far. Overhead = wall time minus solves done in-process."""
        wall = time.perf_counter() - self._t0
        solved_here = self.oracle.solve_seconds - self._solve0
        return max(wall - solved_here, 0.0), self.archive.charged_seconds

    def _record_best(self, ind: Individual):
        if self.best is None or ind.fitness < self.best.fitness - 1e-12:
            self.best = ind
            ov, ch = self._elapsed()
            self.anytime.append((self.archive.n_exact, ov + ch, float(ind.fitness)))

    def _exact(self, ind: Individual) -> float | None:
        """Exact loss of a schedule, or None if its unsolved states do not fit into the remaining budget."""
        f = self.sched_exact.get(ind.key)
        if f is None:
            if self.budget is not None and self.archive.n_exact + self.archive.missing(ind.crews) > self.budget:
                self._budget_blocked = True
                return None
            f = self.archive.evaluate(ind.crews)
            self.sched_exact[ind.key] = f
        ind.fitness = f
        self._record_best(ind)
        return f

    def _surrogate_values(self, inds):
        mu, sd, _ = self.sur.schedule_predictions([x.crews for x in inds], self.archive.known)
        for x, m, s in zip(inds, mu, sd):
            x.mu, x.sigma = float(m), float(s)
        return mu, sd

    def _stop(self) -> bool:
        if self.ctrl.mode != "surrogate_only" and (self.archive.exhausted() or self._budget_blocked):
            return True
        return self._timeout()

    def _timeout(self) -> bool:
        if self.max_seconds is not None:
            ov, ch = self._elapsed()
            if ov + ch >= self.max_seconds:
                return True
        return False

    # ------------------------------------------------------------------------------------------------ local search
    def _ls_fitness(self, inds: list) -> np.ndarray:
        """Exact losses (exact mode; inf if the budget cannot take a schedule) or surrogate means (one batch)."""
        if self.ctrl.mode == "exact":
            out = []
            for ind in inds:
                f = self._exact(ind)
                out.append(math.inf if f is None else f)
            return np.array(out)
        mu, _ = self._surrogate_values(inds)
        return np.asarray(mu, dtype=float)

    def _local_search(self, start: Individual) -> Individual | None:
        g = self.ga
        cur = start
        if self.ctrl.mode in ("exact", "surrogate_only"):
            f_cur = start.fitness
        else:
            f_cur = float(self._ls_fitness([start])[0])
        best, f_best = cur, f_cur
        T = g.ls_T0
        cool = (g.ls_Tend / g.ls_T0) ** (1.0 / max(g.ls_steps - 1, 1))
        for _ in range(g.ls_steps):
            if self._stop():
                break
            nbs, keys = [], {cur.key}
            for _q in range(g.ls_batch):
                perm, assign = self._mutate(cur.perm, cur.assign)
                nb = self._make(perm, assign, "ls")
                if nb.key not in keys:
                    keys.add(nb.key)
                    nbs.append(nb)
            if not nbs:
                continue
            fs = self._ls_fitness(nbs)
            i = int(np.argmin(fs))
            nb, f_nb = nbs[i], float(fs[i])
            if not math.isfinite(f_nb):
                break
            rel = (f_nb - f_cur) / max(abs(f_cur), 1e-12)
            if rel < 0 or self.rng.random() < math.exp(-rel / T):
                cur, f_cur = nb, f_nb
                if f_cur < f_best:
                    best, f_best = cur, f_cur
            T *= cool
        return None if best.key == start.key else best

    # ------------------------------------------------------------------------------------------------ control
    def _update_rho(self, mu_all, sd_all, mu_ev, f_ev):
        """v1 control rule (unchanged). With ctrl.signal == "novel" the caller passes only the novel candidates."""
        c = self.ctrl
        tau = None
        if len(f_ev) >= 3 and np.ptp(f_ev) > 0 and np.ptp(mu_ev) > 0:
            tau = float(kendalltau(mu_ev, f_ev).statistic)
            if not np.isfinite(tau):
                tau = None
        if tau is not None:
            self.tau_ema = tau if self.tau_ema is None else (1 - c.tau_ema) * self.tau_ema + c.tau_ema * tau
        q75, q25 = np.percentile(mu_all, [75, 25])
        s_mu = (q75 - q25) / 1.349
        u = float(np.median(sd_all) / s_mu) if s_mu > 0 else float("inf")
        if c.mode == "adaptive":
            tb = 0.0 if self.tau_ema is None else max(self.tau_ema, 0.0)
            if c.use_uncertainty:
                r = c.tau_weight * (1 - tb) + (1 - c.tau_weight) * min(1.0, u / c.u_ref)
            else:
                r = 1 - tb
            target = c.rho_min + (c.rho_max - c.rho_min) * r
            self.rho = float(np.clip((1 - c.adapt_rate) * self.rho + c.adapt_rate * target, c.rho_min, c.rho_max))
        return tau, u

    def _select_exact(self, cands, mu, sd):
        c = self.ctrl
        k = int(min(len(cands), max(c.k_min, round(self.rho * len(cands)))))
        if c.mode == "random":
            return list(self.rng.choice(len(cands), size=k, replace=False))
        beta = c.lcb_beta if c.use_uncertainty else 0.0
        acq = mu - beta * sd
        ranked = list(np.argsort(acq, kind="stable"))
        n_audit = int(round(c.audit_frac * k)) if k >= 3 else 0
        n_audit = min(n_audit, len(cands) - (k - n_audit))
        top = ranked[: k - n_audit]
        rest = ranked[k - n_audit:]
        audit = list(self.rng.choice(rest, size=n_audit, replace=False)) if n_audit > 0 else []
        return top + audit

    # ------------------------------------------------------------------------------------------------ main loop
    def run(self, t0: float | None = None, solve0: float | None = None) -> RunResult:
        """t0, solve0 (v2): perf_counter time and oracle.solve_seconds at the start of a construction step that belongs
        to this run (greedy seeding), so that its overhead counts towards the run's time (and time limit)."""
        self._t0 = time.perf_counter() if t0 is None else t0
        self._solve0 = self.oracle.solve_seconds if solve0 is None else solve0
        c, g = self.ctrl, self.ga
        sur_only = c.mode == "surrogate_only"

        # ---- initial population (same for every method and seed: heuristic seeds + random individuals) ----
        init = []
        seen = set()
        for crews in self.init_seed_crews:
            perm, assign = encoding_from_crews(crews, self.n, self.p)
            ind = self._make(perm, assign, "seed")
            if ind.key not in seen:
                init.append(ind)
                seen.add(ind.key)
        tries = 0
        while len(init) < g.pop_size and tries < 100 * g.pop_size:
            ind = self._random_individual()
            tries += 1
            if ind.key not in seen:
                init.append(ind)
                seen.add(ind.key)
        n_seed = sum(1 for x in init if x.origin == "seed")
        if sur_only:
            mu, sd = self._surrogate_values(init)
            for x in init:
                x.fitness = x.mu
        elif c.mode == "exact":
            for x in init:
                if self._stop():
                    break
                self._exact(x)
            init = [x for x in init if x.fitness is not None]
        else:
            seeds, rand = init[:n_seed], init[n_seed:]
            to_eval = list(seeds)
            if rand:
                k0 = int(min(len(rand), max(c.k_min, math.ceil(self.rho * len(rand)))))
                if c.mode == "random":
                    pick = list(self.rng.choice(len(rand), size=k0, replace=False))
                else:
                    mu, sd = self._surrogate_values(rand)
                    beta = c.lcb_beta if c.use_uncertainty else 0.0
                    pick = list(np.argsort(mu - beta * sd, kind="stable")[:k0])
                to_eval += [rand[i] for i in pick]
            for x in to_eval:
                if self._stop():
                    break
                self._exact(x)
            init = [x for x in to_eval if x.fitness is not None]
        self.n_exact_init = self.archive.n_exact
        pop = sorted(init, key=lambda x: x.fitness)[: g.pop_size]
        seen_eval = {x.key for x in pop}

        gen = 0
        idle = 0
        while gen < g.max_generations and not self._stop() and idle < g.max_idle_generations:
            n_exact_before = self.archive.n_exact
            best_before = self.best.fitness if self.best is not None else None
            if sur_only and gen >= c.surrogate_generations:
                break
            gen += 1
            # ---- candidate pool ----
            seen = set(seen_eval) | {x.key for x in pop}
            cands = []
            attempts = 0
            while len(cands) < g.n_candidates and attempts < 50 * g.n_candidates:
                attempts += 1
                ind = self._offspring(pop, seen)
                if ind.key in seen:
                    continue
                seen.add(ind.key)
                cands.append(ind)
            if not cands:
                break      # the (tiny) solution space is exhausted
            if g.memetic and gen % g.ls_every == 0:
                for el in pop[: g.ls_elites]:
                    if self._stop():
                        break
                    imp = self._local_search(el)
                    if imp is not None and imp.key not in seen:
                        seen.add(imp.key)
                        imp.origin = "ls"
                        if c.mode == "exact" and imp.fitness is None:
                            self._exact(imp)
                        cands.append(imp)
            self.n_candidates += len(cands)
            tau = u = None
            k_exact = 0
            if c.mode == "exact":
                evaluated = []
                for x in cands:
                    if x.fitness is None:
                        if self.archive.exhausted() or self._timeout():
                            break
                        if self._exact(x) is None:
                            continue
                    evaluated.append(x)
                k_exact = len(evaluated)
            elif sur_only:
                mu, sd = self._surrogate_values(cands)
                for x in cands:
                    x.fitness = x.mu
                evaluated = cands
            else:
                mu, sd = self._surrogate_values(cands)
                novel = None
                if c.signal == "novel":
                    # before any exact evaluation of this generation: does the candidate need a state the run does
                    # not know yet (i.e. is its prediction really a surrogate prediction)?
                    novel = np.array([self.archive.missing(x.crews) > 0 for x in cands], dtype=bool)
                chosen = self._select_exact(cands, mu, sd)
                evaluated = []
                ev_idx = []
                for i in chosen:
                    if self.archive.exhausted() or self._timeout():
                        break
                    if self._exact(cands[i]) is None:
                        continue
                    evaluated.append(cands[i])
                    ev_idx.append(i)
                k_exact = len(evaluated)
                if evaluated:
                    mu_ev = np.array([x.mu for x in evaluated])
                    f_ev = np.array([x.fitness for x in evaluated])
                    if novel is None:
                        tau, u = self._update_rho(mu, sd, mu_ev, f_ev)
                    elif novel.sum() >= 2:
                        nev = novel[np.asarray(ev_idx, dtype=int)]
                        tau, u = self._update_rho(np.asarray(mu)[novel], np.asarray(sd)[novel], mu_ev[nev], f_ev[nev])
                    # else: no candidate needed the surrogate in this generation -> no information, rho unchanged
                if c.finetune and c.mode in ("adaptive", "fixed", "random") and \
                        len(self.archive.new_masks) >= c.ft_min_new:
                    self.sur.fine_tune(self.archive.known, self.archive.new_masks)
                    self.archive.new_masks.clear()
            if c.mode != "exact" and not sur_only and not c.finetune:
                self.archive.new_masks.clear()
            if c.mode == "exact":
                self.archive.new_masks.clear()
            for x in evaluated:
                seen_eval.add(x.key)
            # ---- (mu + lambda) replacement on exact fitness ----
            pool = {x.key: x for x in pop}
            for x in evaluated:
                if x.fitness is not None and x.key not in pool:
                    pool[x.key] = x
            pop = sorted(pool.values(), key=lambda x: x.fitness)[: g.pop_size]
            if sur_only:
                idle = 0
            elif self.archive.n_exact == n_exact_before and (self.best is None or best_before is None or
                                                           self.best.fitness >= best_before):
                idle += 1
            else:
                idle = 0
            ov, ch = self._elapsed()
            self.gen_log.append(dict(gen=gen, n_exact=self.archive.n_exact, overhead_s=ov, charged_s=ch,
                                     best=float(pop[0].fitness) if not sur_only else float("nan"),
                                     best_exact=float(self.best.fitness) if self.best is not None else float("nan"),
                                     pop_mean=float(np.mean([x.fitness for x in pop])), rho=self.rho,
                                     tau=tau, tau_ema=self.tau_ema, u=u, k_exact=k_exact, n_cands=len(cands),
                                     n_finetunes=getattr(self.sur, "n_finetunes", 0) if self.sur else 0))

        extra = {}
        if sur_only:
            # final exact re-check of the top-k distinct schedules by surrogate value
            top = sorted(pop, key=lambda x: x.fitness)[: max(1, c.final_recheck_k)]
            rechecked = []
            for x in top:
                f_sur = x.fitness
                f = self.archive.evaluate(x.crews)
                self.sched_exact[x.key] = f
                rechecked.append((f_sur, f))
                y = Individual(x.perm, x.assign, x.crews, x.key, fitness=f, mu=x.mu, sigma=x.sigma, origin="recheck")
                self._record_best(y)
            extra["recheck"] = rechecked
        ov, ch = self._elapsed()
        if self.sur is not None:
            extra.update(sur_feature_s=self.sur.feature_seconds, sur_inference_s=self.sur.inference_seconds,
                         sur_finetune_s=self.sur.finetune_seconds, n_finetunes=self.sur.n_finetunes,
                         n_state_predictions=self.sur.n_state_predictions)
        extra["final_rho"] = self.rho
        extra["n_exact_init"] = self.n_exact_init
        extra["stopped_idle"] = bool(idle >= g.max_idle_generations)
        return RunResult(method=self.method, best_loss=float(self.best.fitness), best_crews=self.best.crews,
                         n_exact=self.archive.n_exact, charged_solve_seconds=ch, overhead_seconds=ov,
                         wall_seconds=time.perf_counter() - self._t0, generations=gen,
                         n_candidates=self.n_candidates, n_exact_schedules=len(self.sched_exact),
                         anytime=self.anytime, gen_log=self.gen_log, extra=extra)
