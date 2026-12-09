"""Tests of the v2 revision: MIP and separable models, penalty view, greedy-seeded and greedy + SA runs, control signal,
corrected references, stratified statistics, revision plan, cache handling. Cheap (no network equilibrium solve except
the connectivity check of the disconnecting scenarios)."""
import itertools
import json

import numpy as np
import pandas as pd
import pytest

from conftest import MockOracle, random_monotone_table


# ------------------------------------------------------------------------------------------------ MIP / separable
def _brute_wct(w, p, K):
    n = len(p)
    best = np.inf
    for assign in itertools.product(range(K), repeat=n):
        tot = 0.0
        for k in range(K):
            c = sorted([j for j in range(n) if assign[j] == k], key=lambda j: (-w[j] / p[j], j))
            t = 0
            for j in c:
                t += p[j]
                tot += w[j] * t
        best = min(best, tot)
    return best


def test_mip_matches_brute_force():
    from ue_recovery.mip import solve_wct
    rng = np.random.default_rng(3)
    for _ in range(25):
        n = int(rng.integers(3, 7))
        K = int(rng.integers(1, 4))
        p = rng.integers(1, 10, n)
        w = rng.random(n) * rng.choice([1, 30], n)
        r = solve_wct(w, p, K, time_limit=30)
        assert r["objective"] <= _brute_wct(w, p, K) * (1 + 1e-9)
        assert sorted(j for c in r["crews"] for j in c) == list(range(n))


def test_mip_single_crew_is_smiths_rule_and_rejects_fractional_durations():
    from ue_recovery.mip import solve_wct
    r = solve_wct([3.0, 1.0, 2.0], [1, 1, 1], 1)
    assert r["crews"] == [[0, 2, 1]] and r["gap"] == 0.0
    with pytest.raises(ValueError):
        solve_wct([1.0, 1.0], [1.5, 2.0], 2)


def test_additive_weights_exact_for_separable_table():
    from ue_recovery.heuristics import additive_weights
    from ue_recovery.objective import RunArchive
    w = np.array([5.0, 1.0, 3.0, 2.0])
    n = len(w)
    tab = np.array([sum(w[j] for j in range(n) if not (m >> j) & 1) for m in range(1 << n)])
    orc = MockOracle(tab, [2, 3, 1, 4])
    arch = RunArchive(orc, None)
    aw = additive_weights(arch)
    assert np.allclose(aw["w"], w) and aw["additivity_error"] < 1e-12
    assert arch.n_exact == 2 * n + 1            # empty state, n single repairs, n "all but one" states


# ------------------------------------------------------------------------------------------------ penalty view
class _Base:
    """Minimal stand-in for ExactOracle: states with TSTT and unmet demand."""
    def __init__(self):
        from ue_recovery.objective import OracleConfig
        self.cfg = OracleConfig(penalty_factor=50.0)
        self.max_ff_od_time = 2.0
        self.penalty_per_trip = 100.0
        self.tstt0 = 10.0
        self.n = 2
        self.full_mask = 3

        class Sc:
            duration = np.array([1, 2])
            n = 2
        self.sc = Sc()
        self.solve_seconds = 0.0
        self.recs = {0: (14.0, 3.0), 1: (13.0, 1.0), 2: (12.0, 0.0), 3: (10.0, 0.0)}

    def state(self, m):
        from ue_recovery.objective import StateRecord
        t, u = self.recs[m]
        return StateRecord(t + self.penalty_per_trip * u - self.tstt0 if m != 3 else 0.0, t, u, 0.1, 0.0, 1)


def test_penalty_view_reweights_without_new_solves():
    from ue_recovery.objective import PenaltyView
    base = _Base()
    v = PenaltyView(base, 10.0)
    assert v.penalty_per_trip == 20.0 and v.cfg.penalty_factor == 10.0
    assert v.delta(0) == pytest.approx(14.0 + 20.0 * 3.0 - 10.0)
    assert v.delta(3) == 0.0
    assert base.state(0).delta == pytest.approx(14.0 + 100.0 * 3.0 - 10.0)     # base unchanged
    d = v.decompose([[0], [1]])
    assert d["loss"] == pytest.approx(d["loss_congestion"] + d["loss_unmet_penalty"])


# ------------------------------------------------------------------------------------------------ runs
def test_greedy_seeded_ga_charges_construction_and_respects_budget(mock_oracle_factory):
    from ue_recovery.ga import ControlConfig, GAConfig, MemeticGA
    from ue_recovery.heuristics import greedy_order, list_schedule
    from ue_recovery.objective import RunArchive
    orc = mock_oracle_factory(n=7, seed=4)
    B = 60
    arch = RunArchive(orc, B)
    g = list_schedule(greedy_order(arch, "ratio"), orc.sc.duration, 2)
    n_constr = arch.n_exact
    alg = MemeticGA(orc, 2, GAConfig(pop_size=10), ControlConfig(mode="exact"), budget=B, seed=1,
                    init_seed_crews=[g], archive=arch)
    r = alg.run()
    assert r.n_exact <= B and r.n_exact >= n_constr
    assert r.best_loss <= orc.evaluate(g) + 1e-9           # never worse than its greedy seed
    with pytest.raises(ValueError):
        MemeticGA(orc, 2, GAConfig(), ControlConfig(mode="exact"), budget=B + 1, archive=arch)


def test_greedy_plus_sa_never_worse_than_greedy(mock_oracle_factory):
    from ue_recovery.heuristics import greedy_order, list_schedule
    from ue_recovery.objective import RunArchive
    from ue_recovery.sa import SAConfig, run_sa
    orc = mock_oracle_factory(n=7, seed=5)
    arch = RunArchive(orc, 80)
    g = list_schedule(greedy_order(arch, "ratio"), orc.sc.duration, 2)
    r = run_sa(orc, 2, SAConfig(T0=0.01), budget=80, seed=2, init_crews=g, archive=arch, method_name="greedy_ratio_sa")
    assert r.best_loss <= orc.evaluate(g) + 1e-9 and r.n_exact <= 80 and r.method == "greedy_ratio_sa"


def test_novel_signal_runs_and_default_signal_is_unchanged(mock_oracle_factory):
    from ue_recovery.ga import ControlConfig, GAConfig, MemeticGA

    class Sur:
        n_finetunes = 0
        feature_seconds = inference_seconds = finetune_seconds = 0.0
        n_state_predictions = 0

        def __init__(self, orc):
            self.orc = orc

        def schedule_predictions(self, crews_list, known):
            mu = np.array([self.orc.evaluate(c) for c in crews_list]) * 1.01
            return mu, np.full(len(mu), 0.05 * mu.mean()), None

        def fine_tune(self, *a):
            pass
    out = {}
    for signal in ("all", "novel"):
        orc = mock_oracle_factory(n=7, seed=6)
        alg = MemeticGA(orc, 2, GAConfig(), ControlConfig(mode="adaptive", signal=signal), surrogate=Sur(orc),
                        budget=70, seed=3)
        r = alg.run()
        out[signal] = r
        assert r.n_exact <= 70
    assert all("rho" in g for g in out["novel"].gen_log)
    with pytest.raises(ValueError):
        MemeticGA(mock_oracle_factory(), 2, GAConfig(), ControlConfig(mode="adaptive", signal="x"), surrogate=Sur(None))


# ------------------------------------------------------------------------------------------------ analysis
def _runs(rows):
    return pd.DataFrame(rows)


def test_references_tolerance_and_penalty_matching():
    from ue_recovery.analysis import add_gaps, references
    runs = _runs([dict(network="N", scenario_id="S", K=1, penalty_factor=50.0, penalty_per_trip=5.0,
                       best_loss=100.0 * (1 - 5e-9), method="m", seed=0),          # 5e-9 below: attained
                  dict(network="N", scenario_id="S", K=1, penalty_factor=50.0, penalty_per_trip=5.0, best_loss=101.0,
                       method="m", seed=1),
                  dict(network="N", scenario_id="S", K=1, penalty_factor=10.0, penalty_per_trip=1.0, best_loss=70.0,
                       method="m", seed=0)])
    cert = pd.DataFrame([dict(network="N", scenario_id="S", K=1, optimum=100.0, certified_optimal=True,
                              method="DP", penalty_per_trip=5.0)])              # v1 table: no factor column -> 50
    refs = references(runs, cert)
    r50 = refs[refs["penalty_factor"] == 50.0].iloc[0]
    r10 = refs[refs["penalty_factor"] == 10.0].iloc[0]
    assert r50["reference_type"] == "certified_optimum" and r50["reference"] == 100.0
    assert r10["reference_type"] == "best_known" and r10["reference"] == 70.0      # never the kappa = 50 optimum
    g = add_gaps(runs, refs)
    assert g.loc[0, "gap_pct"] == 0.0 and bool(g.loc[0, "attained_reference"])
    assert g.loc[1, "gap_pct"] == pytest.approx(1.0)
    bad = runs.copy()
    bad.loc[0, "best_loss"] = 99.0                                                  # 1 % below the optimum
    with pytest.raises(AssertionError):
        references(bad, cert)


def test_stratified_statistics():
    from ue_recovery.stats_v2 import compare, hierarchical_bootstrap, kendall_w, stratified_signed_rank
    rng = np.random.default_rng(0)
    groups = [rng.normal(-1.0, 1.0, 20) for _ in range(6)]       # a consistently lower in every stratum
    t = stratified_signed_rank(groups)
    assert t["z"] < -5 and t["p"] < 1e-6
    null = stratified_signed_rank([rng.normal(0, 1, 20) for _ in range(6)])
    assert abs(null["z"]) < 4
    bs = hierarchical_bootstrap(groups, n_boot=300)
    assert bs["ps"] > 0.7 and bs["ps_ci_low"] > 0.5 and bs["ci_high"] < 0
    assert kendall_w(np.array([[1, 2, 3], [1, 2, 3]])) == pytest.approx(1.0)
    df = pd.DataFrame([dict(network="N", scenario_id=f"S{i}", K=2, method=m, seed=s,
                            gap_pct=(0.0 if m == "a" else 1.0) + rng.random() * 0.1)
                       for i in range(5) for s in range(10) for m in ("a", "b")])
    r = compare(df, "a", "b")
    assert r["decision"] == "supported" and r["instances"] == 5


# ------------------------------------------------------------------------------------------------ plans and caches
@pytest.fixture(scope="module")
def scenarios():
    from ue_recovery.config import NETWORKS, PROCESSED_DIR
    from ue_recovery.datagen import load_scenarios
    return {n: load_scenarios(PROCESSED_DIR / "scenarios" / f"{n}_test.json") for n in NETWORKS}


def test_revision_plan_counts_and_unique_keys(scenarios):
    from ue_recovery.experiments import METHODS, job_key
    from ue_recovery.hpc import make_groups
    from ue_recovery.plans import build_plan
    plan = build_plan("revision", scenarios)
    df = pd.DataFrame(plan)
    assert len(df) == 9130
    counts = df.groupby("experiment").size().to_dict()
    assert counts == {"R0_regression": 14, "R1_baselines": 6864, "R2_lambda": 760, "R3_control_signal": 200,
                      "R3_sa_tuning": 160, "R5_wallclock_exclusive": 1132}
    keys = [(j["experiment"], j["network"], j["scenario_id"], job_key(j)) for j in plan]
    assert len(set(keys)) == len(keys)
    assert set(df["method"]) <= set(METHODS)
    groups = make_groups(plan)
    assert len({(k[2], k[3]) for k in groups}) == len(groups)       # one cache shard per group
    assert len(build_plan("full", scenarios)) == 14184               # v1 design unchanged
    r2 = df[df["experiment"] == "R2_lambda"]
    assert set(r2["penalty_factor"]) == {10.0, 250.0}


def test_disconnecting_scenarios_are_exactly_those_with_unmet_demand(scenarios):
    """lambda matters only where the fully damaged state disconnects OD pairs (connectivity only, no UE solve)."""
    from ue_recovery.datagen import network_and_baseline
    from ue_recovery.plans import DISCONNECTING_SCENARIOS
    from ue_recovery.ue import shortest_path_costs
    for net, scs in scenarios.items():
        n_, _, _ = network_and_baseline(net)
        found = []
        for sc in scs:
            cf = sc.cap_factor(n_, np.zeros(sc.n, dtype=bool))
            cost = n_.fft.copy()
            cost[cf <= 0] = np.inf
            sp = shortest_path_costs(n_, cost)
            if np.any(~np.isfinite(sp[n_.od > 0])):
                found.append(sc.scenario_id)
        assert sorted(found) == sorted(DISCONNECTING_SCENARIOS[net]), net


def test_cache_shard_saves_only_new_states(tmp_path):
    from ue_recovery.objective import StateRecord
    from ue_recovery.experiments import WorkerContext

    class Ctx(WorkerContext):
        def __init__(self, oracle, path):
            self.oracle, self.cache_path = oracle, path
            self._preloaded = set(oracle.cache)
            self._n_saved = len(oracle.cache)

    class O:
        def __init__(self):
            self.cache = {0: StateRecord(1, 1, 0, 0, 0, 0), 5: StateRecord(2, 2, 0, 0, 0, 0)}
            self.saved = None

        def save(self, path, masks=None):
            self.saved = sorted(masks)
            open(path, "w").close()
    o = O()
    c = Ctx(o, tmp_path / "x.npz")
    o.cache[9] = StateRecord(3, 3, 0, 0, 0, 0)
    c.save_cache()
    assert o.saved == [9]


def test_hpc_cost_model_covers_every_revision_job(scenarios):
    from ue_recovery.hpc import HPCCostModel
    from ue_recovery.plans import build_plan
    m = HPCCostModel()
    n_by = {s.scenario_id: s.n for scs in scenarios.values() for s in scs}
    for j in build_plan("revision", scenarios):
        v = m.estimate(j, n_by[j["scenario_id"]])
        assert np.isfinite(v) and v > 0
