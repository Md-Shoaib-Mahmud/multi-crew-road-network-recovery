"""HPC support: run-cost estimates, deterministic grouping and task assignment, progress monitoring, environment
report and numba warm-up.

Nothing here changes what an experiment computes. The cost model only decides which HPC array task runs which
group of jobs (load balancing) and prints resource estimates; it is fitted on the measured per-run times of the local
core run (data/cost_model/core_run_costs.csv) and is never used as a result.

Grouping. A *group* is a list of jobs run one after the other by one worker process that keeps the network, the
oracle cache and the surrogate models in memory. Groups are keyed by (experiment, network, scenario, shard). The
shard name always contains the experiment and the seed, so two concurrently running groups never write the same
oracle-cache or log file. Networks whose runs take hours (Chicago-Sketch) are split into one group per run.
"""
from __future__ import annotations

import json
import os
import platform
import re
import socket
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .config import COST_MODEL_DIR, NETWORKS, RESULTS_DIR, ROOT

DEFAULT_SPLIT_BY_RUN = ("ChicagoSketch",)
RULES = {"rule_flow_ratio", "rule_flow", "rule_spt", "rule_betweenness", "rule_closed_first_spt"}
GREEDY = {"greedy_dtstt", "greedy_ratio"}


# ---------------------------------------------------------------------------------------------------------------
# Grouping
# ---------------------------------------------------------------------------------------------------------------
def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9.+-]+", "-", str(s)).strip("-")


_EXP_TAG = {"R3_sa_tuning": "R3sa", "R3_control_signal": "R3ctl", "R5_wallclock_exclusive": "R5"}


def exp_tag(experiment: str) -> str:
    """Short, unique tag of an experiment (names oracle-cache shards; two experiments must never share a tag)."""
    if not experiment:
        return "X"
    return _EXP_TAG.get(experiment, experiment.split("_")[0])


def group_key(job: dict, split_by_run=DEFAULT_SPLIT_BY_RUN) -> tuple:
    """(experiment, network, scenario_id, shard). The shard name is unique per experiment and seed (and per run for
    the networks in split_by_run); it names the group's log file and oracle-cache shard."""
    shard = f"{exp_tag(job['experiment'])}_s{job['seed']}"
    if job["network"] in split_by_run:
        shard += f"_K{job['K']}_{job['method']}"
        if job.get("variant"):
            shard += f"_{_safe(job['variant'])}"
        if job.get("budget") not in (None, "") and job.get("experiment") == "E5_reference":
            shard += f"_B{job['budget']}"
    return (job["experiment"], job["network"], job["scenario_id"], shard)


def make_groups(plan: list, split_by_run=DEFAULT_SPLIT_BY_RUN) -> dict:
    groups = defaultdict(list)
    for j in plan:
        groups[group_key(j, split_by_run)].append(j)
    return dict(groups)


def group_log_file(runs_root: Path, key: tuple) -> Path:
    exp, net, sid, shard = key
    return Path(runs_root) / exp / net / f"{sid}__{shard}.jsonl"


# ---------------------------------------------------------------------------------------------------------------
# Cost model (load balancing and resource estimates only)
# ---------------------------------------------------------------------------------------------------------------
class CostModel:
    """Estimated compute seconds of one run on the hardware of the local core run.

    Measured (network, n, method, variant) medians are used where they exist. Missing combinations are estimated:
      * K is ignored (it changes run times little in the measurements);
      * budget-limited runs scale linearly with their budget (E5 runs use 2-4 x B);
      * time-limited runs (E4) cost their time limit;
      * methods not measured on a network: exact-evaluation methods = exact GA; greedy = n(n+1)/2 exact solves at the
        exact GA's time per solve; rules = the measured rules; surrogate-screened methods = exact GA + r x (proposed -
        exact GA), with r measured on the reference network (Anaheim at the same n, else Sioux Falls n = 14);
      * a damage size not measured on a network (Chicago-Sketch n = 40) scales the smaller size by the per-method
        factor measured between the two sizes on Anaheim (both sizes double n and B there as well).
    """

    def __init__(self, path: Path = COST_MODEL_DIR / "core_run_costs_v1_laptop.csv"):
        t = pd.read_csv(path)
        t["variant"] = t["variant"].fillna("")
        # budget-limited measurements at the default budget B only (E5 reference runs use 3-4 x B)
        t = t[t["max_seconds"].isna() & t["experiment"].isin(["E1_main", "E2_ablation", "E3_params"])]
        self.budget = t[t["variant"] == ""].groupby(["network", "n", "method"])["budget"].median().to_dict()
        self.base = t[t["variant"] == ""].groupby(["network", "n", "method"])["run_s_median"].median().to_dict()
        self.variant = t[t["variant"] != ""].groupby(["network", "n", "method", "variant"])["run_s_median"].median() \
            .to_dict()
        self._cache = {}

    def _measured(self, net, n, m):
        return self.base.get((net, n, m))

    def _per_solve(self, net, n):
        e, b = self._measured(net, n, "ga_exact"), self.budget.get((net, n, "ga_exact"))
        return e / b if e and b else None

    def _ratio(self, m, n):
        """Overhead ratio (m - exact) / (proposed - exact) on a reference network."""
        for net, nn in (("Anaheim", n), ("Anaheim", 20), ("SiouxFalls", 14)):
            e, a, x = (self._measured(net, nn, k) for k in ("ga_exact", "ga_gnn_adaptive", m))
            if e and a and x and a > e:
                return max(0.0, (x - e) / (a - e))
        return 1.0

    def per_run(self, net: str, n: int, method: str, variant: str = "") -> float:
        key = (net, n, method, variant)
        if key in self._cache:
            return self._cache[key]
        v = self.variant.get(key) if variant else None
        if v is None:
            v = self._measured(net, n, method)
        if v is None:
            e = self._measured(net, n, "ga_exact")
            if e is not None:
                if method in RULES:
                    rules = [self._measured(net, n, r) for r in RULES if self._measured(net, n, r) is not None]
                    v = float(np.mean(rules)) if rules else 0.02 * e
                elif method in GREEDY:
                    v = n * (n + 1) / 2 * (self._per_solve(net, n) or 0.05)
                elif method in ("sa_exact", "ga_exact_nols"):
                    v = e
                else:
                    a = self._measured(net, n, "ga_gnn_adaptive")
                    v = e + self._ratio(method, n) * ((a or 2 * e) - e)
            else:
                # unmeasured size on this network: scale the closest measured size by the Anaheim size factor
                sizes = sorted({k[1] for k in self.base if k[0] == net})
                if sizes:
                    n0 = min(sizes, key=lambda s: abs(s - n))
                    v0 = self.per_run(net, n0, method, variant)
                    a_small, a_big = self._measured("Anaheim", 20, method), self._measured("Anaheim", 40, method)
                    f = (a_big / a_small) if (a_small and a_big) else (n / n0) ** 1.3
                    v = v0 * (f if n > n0 else 1 / f)
                else:
                    v = 60.0
        self._cache[key] = float(v)
        return float(v)

    # generations of the fixed-surrogate GA in the measured (core) runs; its run time is proportional to them
    MEASURED_SURROGATE_GENERATIONS = {"Anaheim": 50}

    def estimate(self, job: dict, n: int) -> float:
        if job.get("max_seconds") not in (None, "") and not pd.isna(job.get("max_seconds")):
            return float(job["max_seconds"]) * 1.05 + 30.0
        v = self.per_run(job["network"], n, job["method"], job.get("variant") or "")
        b0 = self.budget.get((job["network"], n, job["method"]))
        b = job.get("budget")
        if b0 and b and job["method"] not in RULES | GREEDY:
            v *= float(b) / float(b0)
        if job["method"] == "ga_gnn_surrogate_only":
            over = job.get("ctrl_over") or {}
            if isinstance(over, str):
                over = json.loads(over)
            gens = over.get("surrogate_generations", 150)
            v *= gens / self.MEASURED_SURROGATE_GENERATIONS.get(job["network"], 150)
        return v + 5.0                                   # worker start-up and logging


class HPCCostModel(CostModel):
    """v2 cost model: per-run wall-clock measured on the KFUPM cluster in the v1 study
    (data_v2/cost_model/hpc_v1_run_costs.csv; 14,184 runs). Used for load balancing and resource estimates only.

    Lookup order for a run: the measured median of the same (network, n, K, method) in E1 (scaled by the budget), else
    the median over K, else the v1 method it is closest to (_ANALOGUE), else the v1 CostModel rules. Time-limited runs
    cost their limit. Constructive methods that solve 2n + 1 states (separable weights) are charged like greedy-ratio
    at the same size. The estimate ignores warm v1 caches (an upper bound on the solve time)."""

    _ANALOGUE = {"ga_exact_p10": "ga_exact", "ga_exact_p10_gs": "ga_exact", "ga_gnn_adaptive_gs": "ga_gnn_adaptive",
                 "ga_gnn_adaptive_novel": "ga_gnn_adaptive", "greedy_ratio_sa": "sa_exact",
                 "rule_wspt_ue": "greedy_ratio", "mip_wct_ue": "greedy_ratio"}

    def __init__(self, path: Path = COST_MODEL_DIR / "hpc_v1_run_costs.csv"):
        t = pd.read_csv(path)
        t["variant"] = t["variant"].fillna("")
        t = t[t["max_seconds"].isna()]
        e1 = t[(t["experiment"] == "E1_main") & (t["variant"] == "")]
        self.by_k = e1.groupby(["network", "n", "K", "method"])["wall_s_median"].median().to_dict()
        self.by_n = e1.groupby(["network", "n", "method"])["wall_s_median"].median().to_dict()
        self.budget = e1.groupby(["network", "n", "method"])["budget"].median().to_dict()
        self.variant = t[t["variant"] != ""].groupby(["network", "n", "method", "variant"])["wall_s_median"] \
            .median().to_dict()
        self._cache = {}

    def _lookup(self, net, n, K, method):
        m = self._ANALOGUE.get(method, method)
        v = self.by_k.get((net, n, float(K), m))
        if v is None:
            v = self.by_n.get((net, n, m))
        return v, self.budget.get((net, n, m))

    def estimate(self, job: dict, n: int) -> float:
        if job.get("max_seconds") not in (None, "") and not pd.isna(job.get("max_seconds")):
            return float(job["max_seconds"]) * 1.05 + 30.0
        v, b0 = self._lookup(job["network"], n, job.get("K", 2), job["method"])
        if v is None:
            return CostModel.estimate(self, job, n) if hasattr(self, "base") else 60.0
        if job.get("method") == "mip_wct_ue":
            v += 5.0                                     # MIP solve (measured 1-3 s for n = 40)
        b = job.get("budget")
        if b0 and b and not pd.isna(b) and job["method"] not in RULES | GREEDY | {"rule_wspt_ue", "mip_wct_ue"}:
            v *= float(b) / float(b0)
        return float(v) + 5.0


def assign_groups(group_cost: dict, n_tasks: int) -> dict:
    """Longest-processing-time-first assignment of groups to tasks (deterministic: ties broken by the group key).
    Every array task computes the same assignment from the same plan."""
    loads = [0.0] * n_tasks
    out = {}
    for k, c in sorted(group_cost.items(), key=lambda kv: (-kv[1], str(kv[0]))):
        i = min(range(n_tasks), key=lambda t: (loads[t], t))
        out[k] = i
        loads[i] += c
    return out


def plan_costs(plan: list, n_by_scenario: dict, split_by_run=DEFAULT_SPLIT_BY_RUN, model: CostModel | None = None):
    """Per-job and per-group estimated seconds."""
    model = model or HPCCostModel()
    jobs = []
    for j in plan:
        jobs.append(dict(j, n=n_by_scenario[j["scenario_id"]],
                         est_s=model.estimate(j, n_by_scenario[j["scenario_id"]]),
                         group=str(group_key(j, split_by_run))))
    df = pd.DataFrame(jobs)
    return df


def resource_summary(cost_df: pd.DataFrame, cores_per_task: int, n_tasks: int, n_runs: int | None = None) -> dict:
    """Total estimated core-hours and the makespan bound of a given array layout (estimates, not measurements).
    cost_df: one row per job or per group with columns 'group' and 'est_s'."""
    total_h = cost_df["est_s"].sum() / 3600
    g = cost_df.groupby("group")["est_s"].sum()
    longest_h = g.max() / 3600 if len(g) else 0.0
    assign = assign_groups(g.to_dict(), n_tasks)
    loads = pd.Series(g.values, index=g.index).groupby(pd.Series(assign)).sum() / 3600
    per_task_h = (loads / max(1, cores_per_task)).max() if len(loads) else 0.0
    return dict(runs=int(n_runs if n_runs is not None else len(cost_df)), groups=int(len(g)),
                est_core_hours=round(float(total_h), 1),
                longest_group_hours=round(float(longest_h), 2),
                est_task_hours_upper=round(float(max(per_task_h, longest_h)), 2),
                cores_per_task=cores_per_task, n_tasks=n_tasks)


# ---------------------------------------------------------------------------------------------------------------
# Progress
# ---------------------------------------------------------------------------------------------------------------
def progress_snapshot(runs_root: Path = None, plan_csv: Path | None = None) -> pd.DataFrame:
    """Completed runs per experiment and network from the small progress logs (cheap; safe to call while jobs run),
    compared with the plan when given. Errors are counted from the *.errors.jsonl files."""
    runs_root = Path(runs_root or RESULTS_DIR / "runs")
    rows = []
    prog = runs_root / "_progress"
    if prog.exists():
        for p in prog.rglob("*.done.jsonl"):
            exp, net = p.parent.parent.name, p.parent.name
            with open(p, "rb") as f:
                rows.append(dict(experiment=exp, network=net, done=sum(1 for _ in f)))
    done = pd.DataFrame(rows, columns=["experiment", "network", "done"]).groupby(["experiment", "network"])["done"] \
        .sum()
    err = defaultdict(int)
    for p in runs_root.rglob("*.errors.jsonl"):
        if any(part.startswith("_") for part in p.relative_to(runs_root).parts):
            continue
        with open(p, "rb") as f:
            err[(p.parent.parent.name, p.parent.name)] += sum(1 for _ in f)
    errors = pd.Series(err, dtype=float)
    if plan_csv is not None and Path(plan_csv).exists():
        plan = pd.read_csv(plan_csv, usecols=["experiment", "network"])
        planned = plan.groupby(["experiment", "network"]).size()
        out = pd.DataFrame(dict(planned=planned)).join(done, how="left")
    else:
        out = pd.DataFrame(dict(done=done))
        out["planned"] = np.nan
    out["done"] = out["done"].fillna(0).astype(int)
    out["error_lines"] = [int(errors.get(k, 0)) for k in out.index]
    out["percent"] = (100 * out["done"] / out["planned"]).round(1)
    return out.reset_index()


# ---------------------------------------------------------------------------------------------------------------
# Environment report
# ---------------------------------------------------------------------------------------------------------------
def _cmd(args, timeout=20):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def environment_report() -> dict:
    """Software and hardware of the current process (works on Linux HPC nodes, macOS and Windows)."""
    import importlib
    pkgs = {}
    for m in ["numpy", "scipy", "pandas", "numba", "torch", "xgboost", "sklearn", "networkx", "joblib", "matplotlib",
              "papermill", "nbformat", "nbclient", "ipykernel"]:
        try:
            pkgs[m] = importlib.import_module(m).__version__
        except Exception as e:  # noqa: BLE001
            pkgs[m] = f"missing ({type(e).__name__})"
    cpu_model, mem_gb = platform.processor(), None
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    if Path("/proc/meminfo").exists():
        for line in Path("/proc/meminfo").read_text(errors="ignore").splitlines():
            if line.startswith("MemTotal"):
                mem_gb = round(int(line.split()[1]) / 1024 ** 2, 1)
                break
    try:
        usable = len(os.sched_getaffinity(0))
    except Exception:  # noqa: BLE001
        usable = os.cpu_count()
    torch_info = {}
    try:
        import torch
        torch_info = dict(cuda_available=bool(torch.cuda.is_available()),
                          cuda_devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                          if torch.cuda.is_available() else [])
    except Exception:  # noqa: BLE001
        pass
    scheduler = {k: v for k, v in os.environ.items() if k.startswith(("SLURM_", "PBS_"))
                 and k in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_ARRAY_TASK_COUNT",
                           "SLURM_CPUS_PER_TASK", "SLURM_JOB_PARTITION", "SLURM_JOB_NODELIST", "SLURM_MEM_PER_CPU",
                           "SLURM_MEM_PER_NODE", "SLURM_JOB_NAME", "PBS_JOBID", "PBS_ARRAYID", "PBS_QUEUE",
                           "PBS_NODEFILE", "PBS_ARRAY_INDEX")}
    return dict(time=time.strftime("%Y-%m-%d %H:%M:%S %Z"), hostname=socket.gethostname(),
                platform=platform.platform(), python=sys.version.split()[0], executable=sys.executable,
                libc=" ".join(platform.libc_ver()), cpu_model=cpu_model, cpu_count=os.cpu_count(),
                usable_cpus=usable, memory_gb=mem_gb, gpu=_cmd(["nvidia-smi", "--query-gpu=name,memory.total",
                                                                 "--format=csv,noheader"]),
                torch=torch_info, packages=pkgs, scheduler=scheduler, package_root=str(ROOT),
                thread_env={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                           "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS",
                                                           "NUMBA_CACHE_DIR")})


def write_environment(path: Path) -> dict:
    rep = environment_report()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------------------------------------------
# Numba warm-up (compile once before many workers start, so that they load the compiled code from the cache)
# ---------------------------------------------------------------------------------------------------------------
def warmup() -> float:
    t0 = time.perf_counter()
    from .datagen import load_scenarios, make_oracle
    from .config import PROCESSED_DIR
    from .objective import completion_times, schedule_events
    sc = load_scenarios(PROCESSED_DIR / "scenarios" / "SiouxFalls_test.json")[0]
    orc = make_oracle("SiouxFalls", sc)
    orc.state(0)
    C = completion_times([list(range(sc.n))], sc.duration)
    schedule_events(C)
    try:
        from .objective import events_of
        events_of([list(range(sc.n))], sc.duration)
    except Exception:  # noqa: BLE001
        pass
    return time.perf_counter() - t0
