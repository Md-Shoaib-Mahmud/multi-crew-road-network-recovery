"""HPC support: plan size, grouping, task assignment, cost estimates, resumability, duplicate handling, progress and
the login-node guard. Cheap (no equilibrium solves)."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT


@pytest.fixture(scope="module")
def full_plan():
    from ue_recovery.config import NETWORKS, PROCESSED_DIR
    from ue_recovery.datagen import load_scenarios
    from ue_recovery.plans import build_plan
    scen = {n: load_scenarios(PROCESSED_DIR / "scenarios" / f"{n}_test.json") for n in NETWORKS}
    n_by = {s.scenario_id: s.n for scs in scen.values() for s in scs}
    return build_plan("full", scen), n_by


def test_full_plan_size_and_unique_jobs(full_plan):
    from ue_recovery.experiments import job_key
    plan, _ = full_plan
    df = pd.DataFrame(plan)
    assert len(df) == 14184
    assert (df["experiment"] == "E4_wallclock").sum() == 640
    keys = [(j["experiment"], j["network"], j["scenario_id"], job_key(j)) for j in plan]
    assert len(set(keys)) == len(keys)


def test_groups_partition_the_plan_and_never_share_files(full_plan, tmp_path):
    from ue_recovery.hpc import group_log_file, make_groups
    plan, _ = full_plan
    groups = make_groups(plan)
    assert sum(len(v) for v in groups.values()) == len(plan)
    files = [group_log_file(tmp_path, k) for k in groups]
    assert len(set(files)) == len(files)                       # one log file per group
    assert len({(k[2], k[3]) for k in groups}) == len(groups)  # one oracle-cache shard per group
    for k, js in groups.items():
        assert len({j["seed"] for j in js}) == 1
        if k[1] == "ChicagoSketch":
            assert len(js) == 1                                # long runs: one run per group


def test_assignment_is_deterministic_and_balanced(full_plan):
    from ue_recovery.hpc import CostModel, assign_groups, make_groups
    plan, n_by = full_plan
    groups = make_groups([j for j in plan if j["experiment"] != "E4_wallclock"])
    m = CostModel()
    cost = {k: sum(m.estimate(j, n_by[k[2]]) for j in js) for k, js in groups.items()}
    a1 = assign_groups(cost, 20)
    a2 = assign_groups(dict(reversed(list(cost.items()))), 20)
    assert a1 == a2
    assert set(a1.values()) == set(range(20))
    loads = pd.Series(cost).groupby(pd.Series(a1)).sum()
    assert loads.max() <= loads.sum() / 20 + max(cost.values()) + 1e-6


def test_cost_estimates_positive_and_e4_bounded_below(full_plan):
    from ue_recovery.hpc import plan_costs
    plan, n_by = full_plan
    c = plan_costs(plan, n_by)
    assert np.isfinite(c["est_s"]).all() and (c["est_s"] > 0).all()
    e4 = c[c["experiment"] == "E4_wallclock"]
    assert (e4["est_s"] >= e4["max_seconds"]).all()


def test_completed_keys_cover_every_shard_of_the_scenario_only(tmp_path):
    from ue_recovery.experiments import completed_keys, job_key
    j1 = dict(network="SiouxFalls", method="ga_exact", variant="", K=2, seed=0, budget=200)
    j2 = dict(j1, seed=1)
    (tmp_path / "SC1__E1_s0.jsonl").write_text(json.dumps(j1) + "\n")
    (tmp_path / "SC1__E1_s1.jsonl").write_text(json.dumps(j2) + "\n" + '{"method": "unfinished')
    (tmp_path / "SC10__E1_s0.jsonl").write_text(json.dumps(dict(j1, seed=5)) + "\n")    # other scenario
    (tmp_path / "SC1__E1_s0.errors.jsonl").write_text(json.dumps(dict(j1, seed=9)) + "\n")
    assert completed_keys(tmp_path, "SC1") == {job_key(j1), job_key(j2)}


def test_loader_counts_a_run_logged_twice_once(tmp_path):
    from ue_recovery.analysis import load_runs
    rec = dict(experiment="E1_main", network="SiouxFalls", scenario_id="SC1", n=4, K=1, method="ga_exact", variant="",
               seed=0, budget=100, best_loss=1.0, penalty_factor=50.0, anytime=[[1, 0.1, 2.0], [2, 0.2, 1.0]])
    d = tmp_path / "E1_main" / "SiouxFalls"
    d.mkdir(parents=True)
    (d / "SC1__E1_s0.jsonl").write_text(json.dumps(rec) + "\n")
    (d / "SC1__E1_s0_again.jsonl").write_text(json.dumps(rec) + "\n" + json.dumps(dict(rec, seed=1)) + "\n")
    (tmp_path / "_progress").mkdir()
    (tmp_path / "_progress" / "SC1.done.jsonl").write_text(json.dumps(rec) + "\n")          # not a result
    runs, anytime, traces, control, info = load_runs(tmp_path, return_info=True)
    assert len(runs) == 2 and info["duplicates_dropped"] == 1
    assert len(anytime) == 4


def test_progress_snapshot_against_plan(tmp_path):
    from ue_recovery.hpc import progress_snapshot
    p = tmp_path / "_progress" / "E1_main" / "SiouxFalls"
    p.mkdir(parents=True)
    (p / "SC1__E1_s0.done.jsonl").write_text("{}\n{}\n")
    plan = tmp_path / "plan_x.csv"
    pd.DataFrame(dict(experiment=["E1_main"] * 3 + ["E2_ablation"], network=["SiouxFalls"] * 4)).to_csv(plan,
                                                                                                    index=False)
    s = progress_snapshot(tmp_path, plan).set_index(["experiment", "network"])
    assert s.loc[("E1_main", "SiouxFalls"), "done"] == 2
    assert s.loc[("E1_main", "SiouxFalls"), "planned"] == 3
    assert s.loc[("E2_ablation", "SiouxFalls"), "done"] == 0


def test_login_node_guard_and_task_resolution(monkeypatch, tmp_path):
    from ue_recovery.pipeline import Pipeline, Settings
    saved = dict(os.environ)
    try:
        for k in ("SLURM_JOB_ID", "PBS_JOBID", "SLURM_ARRAY_TASK_ID", "SLURM_ARRAY_TASK_COUNT", "PBS_ARRAY_INDEX"):
            monkeypatch.delenv(k, raising=False)
        monkeypatch.setenv("UE_OUTPUT_DIR", str(tmp_path / "out"))
        P = Pipeline(Settings(profile="full", stages=["setup"]), ROOT)
        with pytest.raises(RuntimeError):
            P.heavy_guard("experiments")                 # full profile on a login node: refused
        P.s.profile = "smoke"
        P.heavy_guard("experiments")                     # smoke test: allowed
        monkeypatch.setenv("SLURM_JOB_ID", "1")
        P.s.profile = "full"
        P.heavy_guard("experiments")                     # inside a batch job: allowed
        monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "3")
        monkeypatch.setenv("SLURM_ARRAY_TASK_COUNT", "20")
        assert Settings().resolved_task() == (3, 20)
        assert Settings(task_index=1, task_count=4).resolved_task() == (1, 4)
    finally:
        os.environ.clear()
        os.environ.update(saved)
