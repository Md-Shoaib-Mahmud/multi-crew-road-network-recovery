"""Experiment framework: method registry, per-scenario workers, resumable JSONL logging.

Unit of parallelism: one damage scenario per worker process (or, for the slow networks, one (scenario, seed) shard
per worker). A worker reads every cache file of its scenario (results/oracle_cache/<scenario>*.npz), writes only
its own shard file, runs its jobs sequentially and appends one JSON line per run to its own JSONL file. Each run has its own RunArchive, so it is charged for every state it requests that
it has not itself paid for -- at the recorded solve time -- regardless of whether another run already filled the
shared cache (the cache only saves computer time; it never leaks information between runs).

Common random numbers: for a given (scenario, K, seed) all GA variants start from the identical initial population
(rule-seeded + seeded random individuals), SA starts from the same rule schedule.
"""
from __future__ import annotations

import json
import os
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .config import MODELS_DIR, NETWORKS, PROCESSED_DIR, RESULTS_DIR, RUN_SEED_BASE
from .ga import ControlConfig, GAConfig, MemeticGA
from .heuristics import additive_weights, greedy_order, list_schedule, rule_order, wspt_order
from .objective import PenaltyView, RunArchive, TIME_UNIT_HOURS
from .sa import SAConfig, run_sa

RULES = ["flow_ratio", "flow", "spt", "betweenness", "closed_first_spt"]

# ---------------------------------------------------------------------------------------------------------------
# Method registry. kind: rule | greedy | sa | ga.  For ga: mode (ControlConfig.mode), surrogate (gnn|tree|None),
# ga / ctrl overrides. "role" documents where the method appears in the study.
# ---------------------------------------------------------------------------------------------------------------
METHODS = {
    **{f"rule_{r}": dict(kind="rule", rule=r, role="baseline: priority rule") for r in RULES},
    "greedy_dtstt": dict(kind="greedy", greedy="dtstt", role="baseline: myopic largest TSTT reduction"),
    "greedy_ratio": dict(kind="greedy", greedy="ratio", role="baseline: myopic TSTT reduction per repair day"),
    "sa_exact": dict(kind="sa", role="baseline: simulated annealing, exact evaluation (course algorithm)"),
    "ga_exact": dict(kind="ga", mode="exact", surrogate=None, role="reference: memetic GA, exact evaluation + cache"),
    "ga_exact_nols": dict(kind="ga", mode="exact", surrogate=None, ga=dict(memetic=False),
                          role="ablation: exact GA without SA local search"),
    "ga_gnn_surrogate_only": dict(kind="ga", mode="surrogate_only", surrogate="gnn",
                                  role="baseline: fixed GNN surrogate, no exact solves in the loop (Madadi-style)"),
    "ga_tree_fixed": dict(kind="ga", mode="fixed", surrogate="tree", ctrl=dict(finetune=False),
                          role="baseline: XGBoost pre-screening, fixed rho, no adaptation (Bosch-style model)"),
    "ga_tree_adaptive": dict(kind="ga", mode="adaptive", surrogate="tree",
                             role="ablation: proposed control with an XGBoost ensemble instead of the GNN"),
    "ga_gnn_fixed": dict(kind="ga", mode="fixed", surrogate="gnn", role="ablation: fixed rho (no adaptive rule)"),
    "ga_gnn_fixed_noft": dict(kind="ga", mode="fixed", surrogate="gnn", ctrl=dict(finetune=False),
                              role="baseline: fixed GNN pre-screening, fixed rho, no fine-tuning"),
    "ga_gnn_adaptive": dict(kind="ga", mode="adaptive", surrogate="gnn", role="PROPOSED"),
    "ga_gnn_adaptive_noft": dict(kind="ga", mode="adaptive", surrogate="gnn", ctrl=dict(finetune=False),
                                 role="ablation: no online fine-tuning"),
    "ga_gnn_adaptive_nounc": dict(kind="ga", mode="adaptive", surrogate="gnn", ctrl=dict(use_uncertainty=False),
                                  role="ablation: rank agreement only (no ensemble spread, mean-based screening)"),
    "ga_gnn_adaptive_nols": dict(kind="ga", mode="adaptive", surrogate="gnn", ga=dict(memetic=False),
                                 role="ablation: no memetic SA local search"),
    "ga_random_prescreen": dict(kind="ga", mode="random", surrogate="gnn",
                                role="ablation: random choice of the exactly evaluated share (rho fixed)"),
    # ----------------------------------------------------------------------------------------------- v2 additions
    # Stronger and fairer baselines (v1 assessment 2.4, section 8 items 4 and 6)
    "ga_exact_p10": dict(kind="ga", mode="exact", surrogate=None, ga=dict(pop_size=10),
                         role="baseline (v2): exact GA, tuned population 10 (best exact-GA setting of v1 E3)"),
    "ga_exact_p10_gs": dict(kind="ga", mode="exact", surrogate=None, ga=dict(pop_size=10), seed_greedy="ratio",
                            role="baseline (v2): tuned exact GA seeded with the greedy-ratio schedule"),
    "greedy_ratio_sa": dict(kind="greedy_sa", greedy="ratio", sa=dict(T0=0.01),
                            role="baseline (v2): greedy ratio + exact SA local search on the remaining budget"),
    # Pre-specified variant of the proposed method (hypothesis H4, docs/PREREGISTRATION_v2.md)
    "ga_gnn_adaptive_gs": dict(kind="ga", mode="adaptive", surrogate="gnn", seed_greedy="ratio",
                               role="variant (v2, H4): proposed method seeded with the greedy-ratio schedule"),
    # Exploratory variant: control signal on non-archived candidates (v1 assessment 2.7)
    "ga_gnn_adaptive_novel": dict(kind="ga", mode="adaptive", surrogate="gnn", ctrl=dict(signal="novel"),
                                  role="variant (v2, exploratory): tau and u from non-archived candidates only"),
    # Alternative modelling approaches (professor's feedback): the separable approximation behind priority rules and
    # scheduling MIPs, solved by Smith's rule and exactly by a time-indexed MIP
    "rule_wspt_ue": dict(kind="additive", solver="wspt",
                         role="baseline (v2): priority rule, WSPT on equilibrium-based separable weights"),
    "mip_wct_ue": dict(kind="additive", solver="mip", time_limit=120.0,
                       role="baseline (v2): exact time-indexed MIP on the separable approximation (HiGHS)"),
}


def method_table():
    import pandas as pd
    return pd.DataFrame([dict(method=k, **{kk: (json.dumps(v) if isinstance(v, dict) else v)
                                          for kk, v in s.items()}) for k, s in METHODS.items()])


# ---------------------------------------------------------------------------------------------------------------
# Worker context (one per process and scenario)
# ---------------------------------------------------------------------------------------------------------------
class WorkerContext:
    def __init__(self, network: str, scenario, device: str = "cpu", load_models=True, cache_dir=None,
                 shard: str = "main", extra_cache_dirs=()):
        """extra_cache_dirs (v2): read-only folders whose cache files of this scenario are also loaded (the
        consolidated v1 oracle cache). They only save computer time: every run is still charged for every state it
        uses that it has not paid for itself, at the recorded solve time."""
        import torch
        torch.set_num_threads(1)
        from .datagen import make_oracle, network_and_baseline
        self.network = network
        self.net, self.base, self.sg = network_and_baseline(network)
        self.sc = scenario
        self.oracle = make_oracle(network, scenario)
        self.cache_dir = Path(cache_dir or RESULTS_DIR / "oracle_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        sid = scenario.scenario_id
        self.cache_path = self.cache_dir / (f"{sid}.npz" if shard == "main" else f"{sid}__{shard}.npz")
        for d in [self.cache_dir] + [Path(x) for x in (extra_cache_dirs or ()) if x]:
            if not d.exists():
                continue
            for cp in sorted(d.glob(f"{sid}*.npz")):
                if cp.name.endswith(".tmp.npz") or not (cp.stem == sid or cp.stem.startswith(sid + "__")):
                    continue
                try:
                    self.oracle.load(cp)
                except Exception as e:  # noqa: BLE001 - stale (other scenario/baseline/tolerance) or unreadable cache
                    # a cache only saves computer time; a file that cannot be used is skipped, never trusted
                    print(f"[{sid}] ignoring cache {cp.name}: {type(e).__name__}: {e}")
        self._n_saved = len(self.oracle.cache)
        self._preloaded = set(self.oracle.cache.keys())     # states read at start-up: never written again
        self._views = {}
        self.gnn = self.tree = self.tree_replay = None
        self.device = device
        if load_models:
            self._load_models()
        self.seed_crews_cache = {}

    def _load_models(self):
        from .gnn import GNNEnsemble, get_device
        p = MODELS_DIR / f"{self.network}_gnn.pt"
        if p.exists():
            self.gnn = GNNEnsemble.load(p, self.sg, device=get_device(self.device))
        tp = MODELS_DIR / f"{self.network}_tree_meta.json"
        if tp.exists():
            from .tree_surrogate import TreeEnsemble
            self.tree = TreeEnsemble.load(str(MODELS_DIR / f"{self.network}_tree"))
            self.tree_replay = load_tree_replay(self.network, self.sg)

    def save_cache(self, force=False):
        if force or len(self.oracle.cache) > self._n_saved:
            # process-unique temporary name + atomic rename: concurrent workers (HPC array tasks) never write the
            # same temporary file, and readers never see a partially written cache. v2: the shard holds only the
            # states this worker solved (the v1 cache and the other shards are not duplicated).
            new = [m for m in self.oracle.cache if m not in self._preloaded]
            tmp = self.cache_path.with_name(f"{self.cache_path.stem}.{os.getpid()}.tmp.npz")
            self.oracle.save(tmp, masks=new)
            os.replace(tmp, self.cache_path)
            self._n_saved = len(self.oracle.cache)

    def seed_crews(self, K: int) -> list:
        if K not in self.seed_crews_cache:
            self.seed_crews_cache[K] = [list_schedule(rule_order(r, self.net, self.sc, self.base.flow),
                                                      self.sc.duration, K) for r in ("flow_ratio", "spt")]
        return self.seed_crews_cache[K]

    def oracle_for(self, penalty_factor=None):
        """The scenario's oracle under the given penalty factor (v2). The default factor returns the base oracle
        itself, so every v1 method runs exactly as in v1."""
        if penalty_factor is None or abs(float(penalty_factor) - self.oracle.cfg.penalty_factor) < 1e-12:
            return self.oracle
        pf = float(penalty_factor)
        if pf not in self._views:
            self._views[pf] = PenaltyView(self.oracle, pf)
        return self._views[pf]

    def surrogate(self, kind: str, seed: int, ensemble_size: int | None = None, oracle=None):
        """oracle (v2): the (penalty-specific) oracle the surrogate predicts for; default the base oracle."""
        from .surrogate import SurrogateEvaluator
        orc = oracle if oracle is not None else self.oracle
        if kind == "gnn":
            if self.gnn is None:
                raise FileNotFoundError(f"no trained GNN for {self.network} (run scripts/train_surrogates.py)")
            model = self.gnn.clone()
            if ensemble_size is not None:
                model.members = model.members[:ensemble_size]
                if model.replay_emb is not None:
                    model.replay_emb = model.replay_emb[:ensemble_size]
            return SurrogateEvaluator("gnn", model, self.net, self.sg, self.sc, orc, seed=seed)
        if self.tree is None:
            raise FileNotFoundError(f"no trained tree model for {self.network}")
        model = self.tree.clone()
        if ensemble_size is not None:
            model.models = model.models[:ensemble_size]
        return SurrogateEvaluator("tree", model, self.net, self.sg, self.sc, orc, replay=self.tree_replay,
                                  seed=seed)


def load_tree_replay(network: str, sg, n: int = 1024, seed: int = 5):
    from .datagen import load_dataset, load_scenarios
    d, meta = load_dataset(PROCESSED_DIR / "surrogate_data" / f"{network}_train")
    scen = {s.scenario_id: s for s in load_scenarios(PROCESSED_DIR / "scenarios" / f"{network}_train.json")}
    idx = np.flatnonzero(meta["split"].to_numpy() == "train")
    idx = np.random.default_rng(seed).choice(idx, size=min(n, len(idx)), replace=False)
    X = tree_matrix(meta.iloc[idx], sg, scen, d["glob"][idx])
    return dict(X=X, y=d["y"][idx])


def tree_matrix(meta, sg, scen_by_id, glob):
    pos = {int(s): i for i, s in enumerate(sg.eligible_segments)}
    X = np.ones((len(meta), len(sg.eligible_segments)), dtype=np.float32)
    for r, (sid, mask) in enumerate(zip(meta["scenario_id"], meta["mask"])):
        sc = scen_by_id[sid]
        for j, s in enumerate(sc.segments):
            if not (int(mask) >> j) & 1:
                X[r, pos[int(s)]] = sc.residual[j]
    return np.concatenate([X, np.asarray(glob, dtype=np.float32)], 1)


# ---------------------------------------------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------------------------------------------
def run_one(ctx: WorkerContext, method: str, K: int, seed: int, budget: int, ga_over: dict | None = None,
            ctrl_over: dict | None = None, ensemble_size: int | None = None, max_seconds: float | None = None,
            variant: str = "", penalty_factor: float | None = None, sa_over: dict | None = None) -> dict:
    """One run. penalty_factor (v2): run under another unserved-demand penalty (lambda experiment R2); None = the
    network default. sa_over (v2): SAConfig overrides (SA tuning, R3)."""
    spec = METHODS[method]
    sc = ctx.sc
    orc = ctx.oracle_for(penalty_factor)
    rs = RUN_SEED_BASE + seed
    t0 = time.perf_counter()
    solve0 = orc.solve_seconds
    row = dict(network=ctx.network, scenario_id=sc.scenario_id, damage_type=sc.config.damage_type, n=sc.n, K=K,
               method=method, variant=variant, seed=seed, budget=budget, role=spec["role"])
    # Constructive baselines are charged for the equilibrium solves of their *construction* (rules: none; greedy:
    # the states it compares; separable models: the 2n + 1 states of their weights); the final evaluation of the
    # returned schedule is for reporting only and is charged to no method (it is never used to choose a schedule).
    if spec["kind"] == "rule":
        crews = list_schedule(rule_order(spec["rule"], ctx.net, sc, ctx.base.flow), sc.duration, K)
        ov = time.perf_counter() - t0
        best = orc.evaluate(crews)
        row.update(best_loss=best, best_crews=crews, n_exact=0, charged_solve_s=0.0, overhead_s=ov, generations=0,
                   n_candidates=1, anytime=[(0, ov, best)], gen_log=[], extra={})
    elif spec["kind"] == "greedy":
        arch = RunArchive(orc, None)
        order = greedy_order(arch, spec["greedy"])
        crews = list_schedule(order, sc.duration, K)
        ov = max(time.perf_counter() - t0 - (orc.solve_seconds - solve0), 0.0)
        best = orc.evaluate(crews)
        row.update(best_loss=best, best_crews=crews, n_exact=arch.n_exact, charged_solve_s=arch.charged_seconds,
                   overhead_s=ov, generations=0, n_candidates=1,
                   anytime=[(arch.n_exact, ov + arch.charged_seconds, best)], gen_log=[],
                   extra=dict(n_exact_construction=arch.n_exact))
    elif spec["kind"] == "additive":
        from .mip import solve_wct, wct_objective
        arch = RunArchive(orc, None)
        aw = additive_weights(arch)
        w = aw["w"]
        info = {}
        if spec["solver"] == "wspt":
            crews = list_schedule(wspt_order(w, sc.duration), sc.duration, K)
        else:
            info = solve_wct(w, sc.duration, K, time_limit=spec.get("time_limit", 120.0))
            crews = info["crews"]
        ov = max(time.perf_counter() - t0 - (orc.solve_seconds - solve0), 0.0)
        best = orc.evaluate(crews)
        extra = dict(n_exact_construction=arch.n_exact, additivity_error=aw["additivity_error"],
                     n_negative_weights=int((w < 0).sum()),
                     separable_objective=wct_objective(crews, w, sc.duration))
        if info:
            extra.update(mip_status=info["status"], mip_method=info["method"], mip_gap=info["gap"],
                         mip_seconds=info["seconds"], mip_objective=info["objective"], mip_bound=info["bound"],
                         mip_vars=info["n_vars"], mip_cons=info["n_cons"])
        row.update(best_loss=best, best_crews=crews, n_exact=arch.n_exact, charged_solve_s=arch.charged_seconds,
                   overhead_s=ov, generations=0, n_candidates=1,
                   anytime=[(arch.n_exact, ov + arch.charged_seconds, best)], gen_log=[], extra=extra)
    elif spec["kind"] == "sa":
        init = ctx.seed_crews(K)[0]
        cfg = replace(SAConfig(), **(sa_over or {}))
        r = run_sa(orc, K, cfg, budget=budget, seed=rs, init_crews=init, max_seconds=max_seconds)
        row.update(_result_fields(r))
        if sa_over:
            row["sa_config"] = asdict(cfg)
    elif spec["kind"] == "greedy_sa":
        # greedy construction first (charged to this run's budget and time), then SA local search from its schedule
        arch = RunArchive(orc, budget)
        order = greedy_order(arch, spec["greedy"])
        init = list_schedule(order, sc.duration, K)
        n_constr = arch.n_exact
        cfg = replace(SAConfig(), **spec.get("sa", {}), **(sa_over or {}))
        r = run_sa(orc, K, cfg, budget=budget, seed=rs, init_crews=init, max_seconds=max_seconds, archive=arch,
                   t0=t0, solve0=solve0, method_name=method)
        row.update(_result_fields(r))
        row["extra"]["n_exact_construction"] = n_constr
        row["sa_config"] = asdict(cfg)
    else:
        ga = replace(GAConfig(), **spec.get("ga", {}), **(ga_over or {}))
        ctrl = replace(ControlConfig(mode=spec["mode"]), **spec.get("ctrl", {}), **(ctrl_over or {}))
        sur = ctx.surrogate(spec["surrogate"], rs, ensemble_size, oracle=orc) if spec["surrogate"] else None
        seeds = ctx.seed_crews(K)
        arch, t_run, s_run, n_constr = None, None, None, 0
        if spec.get("seed_greedy"):
            # greedy-seeded variants: the greedy construction belongs to the run (budget, time, time limit)
            t_run, s_run = time.perf_counter(), orc.solve_seconds
            arch = RunArchive(orc, budget)
            g_crews = list_schedule(greedy_order(arch, spec["seed_greedy"]), sc.duration, K)
            n_constr = arch.n_exact
            seeds = [g_crews] + list(seeds)
        alg = MemeticGA(orc, K, ga, ctrl, surrogate=sur, budget=budget, seed=rs, init_seed_crews=seeds,
                        max_seconds=max_seconds, method_name=method, archive=arch)
        r = alg.run(t0=t_run, solve0=s_run)
        row.update(_result_fields(r))
        if n_constr:
            row["extra"]["n_exact_construction"] = n_constr
        row["ga_config"] = asdict(ga)
        row["ctrl_config"] = asdict(ctrl)
    row["total_s"] = row["overhead_s"] + row["charged_solve_s"]
    row["wall_s"] = time.perf_counter() - t0
    row["tstt0"] = orc.tstt0
    row["penalty_per_trip"] = orc.penalty_per_trip
    row["penalty_factor"] = orc.cfg.penalty_factor
    row["oracle_tol"] = orc.cfg.tol
    row.update(orc.decompose(row["best_crews"]))
    assert abs(row["loss"] - row["best_loss"]) <= 1e-9 * max(1.0, abs(row["best_loss"]))
    del row["loss"]
    row["best_loss_veh_h_days"] = row["best_loss"] * TIME_UNIT_HOURS.get(ctx.network, 1.0)
    row["best_crews"] = [[int(j) for j in c] for c in row["best_crews"]]
    return row


def _result_fields(r) -> dict:
    return dict(best_loss=r.best_loss, best_crews=r.best_crews, n_exact=r.n_exact,
                charged_solve_s=r.charged_solve_seconds, overhead_s=r.overhead_seconds, generations=r.generations,
                n_candidates=r.n_candidates, n_exact_schedules=r.n_exact_schedules,
                anytime=[(int(a), float(b), float(c)) for a, b, c in r.anytime],
                gen_log=[{k: (None if v is None else (float(v) if isinstance(v, (float, np.floating)) else v))
                          for k, v in g.items()} for g in r.gen_log],
                extra={k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in r.extra.items()})


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def job_key(j: dict) -> str:
    """Resume key. Includes the objective signature (penalty factor) and the time limit, so runs made under a
    different objective or limit are never mistaken for completed jobs."""
    pf = j.get("penalty_factor", NETWORKS[j["network"]].penalty_factor)
    return (f"{j['method']}|{j.get('variant', '')}|K{j['K']}|s{j['seed']}|B{j['budget']}|"
            f"T{j.get('max_seconds')}|P{float(pf):g}")


def completed_keys(out_dir: Path, scenario_id: str) -> set:
    """Job keys already logged for one scenario of one experiment, over ALL its log files (any grouping or shard), so
    that a resubmission with a different grouping never repeats a completed run."""
    done = set()
    for p in sorted(Path(out_dir).glob(f"{scenario_id}*.jsonl")):
        if p.name.endswith(".errors.jsonl") or not (p.stem == scenario_id or p.stem.startswith(scenario_id + "__")):
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(job_key(json.loads(line)))
                except Exception:  # noqa: BLE001 - a line being written by another process
                    pass
    return done


def _progress_path(out: Path) -> Path:
    """Small per-group progress log (one short line per finished run) for cheap monitoring of long HPC runs.
    It lives under runs/_progress/ (folders starting with '_' are not results)."""
    runs_root = out.parents[2]
    return runs_root / "_progress" / out.parent.parent.name / out.parent.name / (out.stem + ".done.jsonl")


def run_scenario_jobs(network: str, scenario_dict: dict, jobs: list, out_path: str, device: str = "cpu",
                      save_every: int = 5, shard: str = "main", cache_dir: str | None = None,
                      extra_cache_dirs=()) -> dict:
    """Worker entry point: run all jobs of one scenario group, skipping jobs already logged (resumable)."""
    from .scenarios import DamageScenario
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = completed_keys(out.parent, scenario_dict["scenario_id"])
    todo = [j for j in jobs if job_key(j) not in done]
    if not todo:
        return dict(scenario=scenario_dict["scenario_id"], ran=0, skipped=len(jobs))
    prog = _progress_path(out)
    prog.parent.mkdir(parents=True, exist_ok=True)
    sc = DamageScenario.from_dict(scenario_dict)
    needs_models = any(METHODS[j["method"]].get("surrogate") for j in todo)
    ctx = WorkerContext(network, sc, device=device, load_models=needs_models, shard=shard, cache_dir=cache_dir,
                        extra_cache_dirs=extra_cache_dirs)
    ran = 0
    errors = []
    for j in todo:
        try:
            row = run_one(ctx, j["method"], j["K"], j["seed"], j["budget"], j.get("ga_over"), j.get("ctrl_over"),
                          j.get("ensemble_size"), j.get("max_seconds"), j.get("variant", ""),
                          penalty_factor=j.get("penalty_factor"), sa_over=j.get("sa_over"))
            row["experiment"] = j.get("experiment", "")
            row["max_seconds"] = j.get("max_seconds")
            row["job"] = {k: v for k, v in j.items() if k not in ("experiment",)}
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, default=_json_default) + "\n")
                f.flush()
                os.fsync(f.fileno())
            with open(prog, "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(key=job_key(j), experiment=row["experiment"], network=network,
                                        scenario_id=sc.scenario_id, total_s=row["total_s"], wall_s=row["wall_s"],
                                        finished=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
            ran += 1
        except Exception as e:  # noqa: BLE001 - log and continue with the other jobs
            errors.append(dict(job=j, error=repr(e), trace=traceback.format_exc(),
                               time=time.strftime("%Y-%m-%d %H:%M:%S")))
            with open(out.with_suffix(".errors.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(errors[-1], default=_json_default) + "\n")
        if ran % save_every == 0:
            ctx.save_cache()
    ctx.save_cache()
    return dict(scenario=sc.scenario_id, ran=ran, skipped=len(jobs) - len(todo), errors=len(errors),
                oracle_states=len(ctx.oracle.cache), oracle_solve_s=ctx.oracle.solve_seconds)
