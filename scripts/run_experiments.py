"""Run an experiment profile (resumable; single node or one task of an HPC job array).

    python scripts/run_experiments.py --profile smoke --jobs 4
    python scripts/run_experiments.py --profile full --dry-run --task-count 20      # plan + cost estimate only
    python scripts/run_experiments.py --profile full --task-index 3 --task-count 20 --jobs 28 --exclude-experiments E4_wallclock
    python scripts/run_experiments.py --profile full --experiments E4_wallclock --task-index 0 --task-count 4 --jobs 28

Results: <results>/runs/<experiment>/<network>/<scenario_id>__<shard>.jsonl (one JSON object per run; re-running
skips every completed run, whatever grouping produced it), errors next to them in *.errors.jsonl, one short line per
finished run in <results>/runs/_progress/ (for monitoring), the plan in <results>/runs/plan_<profile>.csv and the
task assignment in <results>/runs/_assignments/.

Task assignment: the plan is split into groups (one worker keeps one scenario's network, oracle cache and models in
memory and runs the group's jobs one after the other); groups are assigned to array tasks by
longest-processing-time-first on estimated run times (src/ue_recovery/hpc.py). Every task computes the same
assignment, so the tasks of one array never run the same group. E4 (equal wall-clock) groups use their own,
initially empty equilibrium cache (<results>/oracle_cache_e4) and are run after all other groups of an invocation,
so that their timings are not taken while other experiments of the same invocation load the node.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ue_recovery.config import NETWORKS, PROCESSED_DIR, RESULTS_DIR  # noqa: E402
from ue_recovery.datagen import load_scenarios  # noqa: E402
from ue_recovery.experiments import completed_keys, job_key, run_scenario_jobs  # noqa: E402
from ue_recovery.hpc import (DEFAULT_SPLIT_BY_RUN, HPCCostModel, assign_groups, group_log_file,  # noqa: E402
                             make_groups, resource_summary)
from ue_recovery.plans import EXCLUSIVE_EXPERIMENTS, build_plan  # noqa: E402

PROFILES = ["smoke", "core", "full", "revision", "revision_smoke"]


def cache_dirs(experiment: str) -> tuple:
    """(writable cache folder, read-only folders) of an experiment. Timed experiments (equal wall-clock) start from
    their own, initially empty cache, so that every recorded solve time was measured live in that batch; all other
    experiments also read the consolidated v1 cache (outputs/results/oracle_cache_v1, written by
    scripts/consolidate_v1_cache.py) unless UE_REUSE_V1_CACHE=0. The caches only save computer time: runs are charged
    for every state they use, at its recorded solve time."""
    if experiment == "E4_wallclock":
        return str(RESULTS_DIR / "oracle_cache_e4"), ()
    if experiment in EXCLUSIVE_EXPERIMENTS:
        return str(RESULTS_DIR / "oracle_cache_r5"), ()
    extra = ()
    if os.environ.get("UE_REUSE_V1_CACHE", "1") != "0" and (RESULTS_DIR / "oracle_cache_v1").exists():
        extra = (str(RESULTS_DIR / "oracle_cache_v1"),)
    return str(RESULTS_DIR / "oracle_cache"), extra


def _atomic_csv(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _plan_frame(plan: list) -> pd.DataFrame:
    return pd.DataFrame([{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in j.items()} for j in plan])


def _env_int(*names, default=None):
    for n in names:
        v = os.environ.get(n)
        if v not in (None, ""):
            try:
                return int(v)
            except ValueError:
                pass
    return default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="revision_smoke", choices=PROFILES)
    ap.add_argument("--experiments", nargs="*", default=None, help="only these experiments")
    ap.add_argument("--exclude-experiments", nargs="*", default=None, help="skip these experiments (e.g. E4_wallclock)")
    ap.add_argument("--networks", nargs="*", default=None)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--jobs", type=int, default=0, help="worker processes (0 = all usable CPUs of this task)")
    ap.add_argument("--dry-run", action="store_true", help="write the plan, the cost estimate and the assignment only")
    ap.add_argument("--task-index", type=int, default=None, help="index of this array task (default: SLURM/PBS array "
                    "index, else 0)")
    ap.add_argument("--task-count", type=int, default=None, help="number of array tasks (default: SLURM array size, "
                    "else 1)")
    ap.add_argument("--split-by-run", nargs="*", default=list(DEFAULT_SPLIT_BY_RUN),
                    help="networks whose runs form one group each (long runs; better load balance)")
    ap.add_argument("--max-retries", type=int, default=2,
                    help="re-run the remaining groups after a worker process died (e.g. out of memory)")
    args = ap.parse_args()

    task_count = args.task_count or _env_int("UE_TASK_COUNT", "SLURM_ARRAY_TASK_COUNT", default=1)
    task_index = args.task_index if args.task_index is not None else _env_int(
        "UE_TASK_INDEX", "SLURM_ARRAY_TASK_ID", "PBS_ARRAY_INDEX", "PBS_ARRAYID", default=0)
    if not 0 <= task_index < task_count:
        raise SystemExit(f"task index {task_index} outside 0..{task_count - 1}")
    usable = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    jobs_n = args.jobs or _env_int("SLURM_CPUS_PER_TASK", "PBS_NCPUS", "NCPUS", default=None) or usable

    nets = args.networks or list(NETWORKS)
    scen = {}
    for n in nets:
        p = PROCESSED_DIR / "scenarios" / f"{n}_test.json"
        if p.exists():
            scen[n] = load_scenarios(p)
    full_plan = build_plan(args.profile, scen)
    runs_root = RESULTS_DIR / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    if args.networks is None or set(args.networks) >= set(NETWORKS):
        # the complete plan of the profile (used by scripts/analyze.py to select the planned runs); identical in every
        # task, written atomically
        _atomic_csv(_plan_frame(full_plan), runs_root / f"plan_{args.profile}.csv")
    plan = [j for j in full_plan if j["network"] in scen]
    if args.experiments:
        plan = [j for j in plan if j["experiment"] in args.experiments]
    if args.exclude_experiments:
        plan = [j for j in plan if j["experiment"] not in args.exclude_experiments]
    if args.methods:
        plan = [j for j in plan if j["method"] in args.methods]
    sc_by_id = {s.scenario_id: s for scs in scen.values() for s in scs}
    n_by = {sid: s.n for sid, s in sc_by_id.items()}

    groups = make_groups(plan, tuple(args.split_by_run))
    model = HPCCostModel()
    cost = {k: sum(model.estimate(j, n_by[k[2]]) for j in js) for k, js in groups.items()}
    assignment = assign_groups(cost, task_count)
    tag = f"{args.profile}_{'-'.join(args.experiments) if args.experiments else 'all'}" + \
          (f"_no-{'-'.join(args.exclude_experiments)}" if args.exclude_experiments else "")
    asg = pd.DataFrame([dict(experiment=k[0], network=k[1], scenario_id=k[2], shard=k[3], runs=len(groups[k]),
                             est_hours=round(cost[k] / 3600, 3), task=assignment[k]) for k in groups])
    if len(asg):
        _atomic_csv(asg.sort_values(["task", "est_hours"], ascending=[True, False]),
                    runs_root / "_assignments" / f"assignment_{tag}_{task_count}tasks.csv")

    print(f"profile {args.profile}: {len(plan)} runs in {len(groups)} groups; array of {task_count} task(s); "
          f"this task {task_index}; {jobs_n} worker process(es)")
    if len(plan):
        print(pd.DataFrame(plan).groupby(["experiment", "network"]).size().rename("runs").to_string())
        est = pd.DataFrame([dict(group=str(k), est_s=c) for k, c in cost.items()])
        print("estimate (from run times measured on the cluster in v1; not a result):",
              json.dumps(resource_summary(est, jobs_n, task_count, n_runs=len(plan))))
    if args.dry_run:
        return

    my = [k for k in groups if assignment[k] == task_index]
    # skip groups that are already complete (cheap check of the logs)
    todo = []
    for k in my:
        done = completed_keys(runs_root / k[0] / k[1], k[2])
        if any(job_key(j) not in done for j in groups[k]):
            todo.append(k)
    print(f"task {task_index}: {len(my)} groups assigned, {len(todo)} with runs still to do "
          f"({sum(len(groups[k]) for k in my)} runs assigned)")
    if not todo:
        return

    from joblib import Parallel, delayed
    timed = EXCLUSIVE_EXPERIMENTS
    phases = [("main", [k for k in todo if k[0] not in timed]), ("timed", [k for k in todo if k[0] in timed])]
    failures = 0
    for phase, keys in phases:
        if not keys:
            continue
        keys.sort(key=lambda k: (-cost[k], str(k)))            # longest first
        for attempt in range(args.max_retries + 1):
            t0 = time.time()
            try:
                res = Parallel(n_jobs=min(jobs_n, len(keys)), verbose=5)(
                    delayed(run_scenario_jobs)(
                        k[1], sc_by_id[k[2]].to_dict(), groups[k], str(group_log_file(runs_root, k)), shard=k[3],
                        cache_dir=cache_dirs(k[0])[0], extra_cache_dirs=cache_dirs(k[0])[1])
                    for k in keys)
                print(f"== phase {phase}: {len(keys)} groups finished in {time.time() - t0:.0f}s")
                errs = sum(r.get("errors", 0) for r in res)
                if errs:
                    print(f"   {errs} run(s) raised an error; see the *.errors.jsonl files")
                    failures += errs
                break
            except Exception as e:  # noqa: BLE001 - a worker died (memory, node issue): retry the remaining groups
                print(f"!! phase {phase} attempt {attempt + 1} failed: {type(e).__name__}: {e}")
                if attempt == args.max_retries:
                    raise
                keys = [k for k in keys if any(job_key(j) not in completed_keys(runs_root / k[0] / k[1], k[2])
                                               for j in groups[k])]
                print(f"   retrying {len(keys)} incomplete group(s)")
                if not keys:
                    break
    if failures:
        sys.exit(3)


if __name__ == "__main__":
    main()
