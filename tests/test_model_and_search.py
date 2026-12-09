"""Objective, encoding, exact references, GA/SA invariants, scenarios, features, surrogates and statistics."""
import numpy as np
import pytest

from ue_recovery.exact import (brute_force_encoding_optimum, is_regular, multi_crew_list_optimum,
                               single_crew_optimum)
from ue_recovery.ga import ControlConfig, GAConfig, MemeticGA
from ue_recovery.heuristics import encoding_from_crews, list_schedule
from ue_recovery.objective import (RunArchive, canonical_key, completion_times, crews_from_encoding,
                                   loss_from_deltas, schedule_events)
from ue_recovery.sa import SAConfig, run_sa

from conftest import MockOracle, random_monotone_table


# ---------------------------------------------------------------------------------------------------------------
def test_schedule_events_and_loss():
    # two crews; crew 0: job0 (2 days) then job2 (3 days); crew 1: job1 (2 days)
    crews = [[0, 2], [1]]
    p = np.array([2, 2, 3])
    C = completion_times(crews, p)
    assert list(C) == [2, 2, 5]
    masks, dts, times = schedule_events(C)
    assert masks == [0, 0b011] and dts == [2, 3] and times == [0, 2]
    delta = {0: 10.0, 0b011: 4.0}
    assert loss_from_deltas(dts, [delta[m] for m in masks]) == 10 * 2 + 4 * 3


def test_encoding_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(50):
        n, K = 9, 3
        perm = rng.permutation(n)
        assign = rng.integers(0, K, n)
        crews = crews_from_encoding(perm, assign, K)
        p2, a2 = encoding_from_crews(crews, n)
        assert crews_from_encoding(p2, a2, K) == crews
    assert canonical_key([[1, 2], [0]]) == canonical_key([[0], [1, 2], []])


def test_list_schedule():
    crews = list_schedule([0, 1, 2, 3], np.array([5, 1, 1, 1]), 2)
    assert crews == [[0], [1, 2, 3]]


def test_exact_methods_match_bruteforce():
    rng = np.random.default_rng(2)
    for _ in range(12):
        n = int(rng.integers(3, 6))
        tab = random_monotone_table(n, rng)
        p = rng.integers(1, 9, n)
        assert is_regular(tab, n)[0]
        v1, order = single_crew_optimum(tab, p)
        assert abs(v1 - brute_force_encoding_optimum(tab, p, 1)) < 1e-9
        v2, _ = multi_crew_list_optimum(tab, p, 2)
        assert abs(v2 - brute_force_encoding_optimum(tab, p, 2)) < 1e-9


# ---------------------------------------------------------------------------------------------------------------
def test_run_archive_charges_each_run(mock_oracle_factory):
    orc = mock_oracle_factory(6)
    a1, a2 = RunArchive(orc, 100), RunArchive(orc, 100)
    crews = [[0, 1, 2, 3, 4, 5]]
    v1 = a1.evaluate(crews)
    solves = orc.n_solves
    v2 = a2.evaluate(crews)
    assert v1 == v2 and orc.n_solves == solves          # shared cache saves compute ...
    assert a1.n_exact == a2.n_exact == 6                  # ... but both runs are charged


def test_exact_ga_reaches_optimum_and_respects_budget(mock_oracle_factory):
    orc = mock_oracle_factory(7, seed=4)
    opt, _ = single_crew_optimum(orc.table, orc.sc.duration)
    r = MemeticGA(orc, 1, GAConfig(pop_size=12, n_candidates=24), ControlConfig(mode="exact"), budget=127,
                  seed=0).run()
    assert r.best_loss >= opt - 1e-9
    assert abs(r.best_loss - opt) / opt < 1e-9           # 7 jobs, whole state space affordable
    assert r.n_exact <= 127


class NoisySurrogate:
    """Surrogate stub: exact loss times log-normal noise; ensemble of 4 'members'."""

    def __init__(self, oracle, noise=0.05, seed=0):
        self.o, self.noise, self.rng = oracle, noise, np.random.default_rng(seed)
        self.n_finetunes = 0
        self.feature_seconds = self.inference_seconds = self.finetune_seconds = 0.0
        self.n_state_predictions = 0

    def schedule_predictions(self, crews_list, known):
        vals = np.array([self.o.evaluate(c) for c in crews_list])
        out = vals[None, :] * np.exp(self.rng.normal(0, self.noise, (4, len(vals))))
        return out.mean(0), out.std(0, ddof=1), out

    def fine_tune(self, known, new):
        self.n_finetunes += 1


@pytest.mark.parametrize("mode", ["adaptive", "fixed", "random", "surrogate_only"])
def test_surrogate_modes_only_admit_exact_individuals(mock_oracle_factory, mode):
    orc = mock_oracle_factory(8, seed=5)
    shadow = MockOracle(orc.table, orc.sc.duration)      # the stub must not consume the run's budget
    sur = NoisySurrogate(shadow)
    B = 150
    alg = MemeticGA(orc, 2, GAConfig(pop_size=10, n_candidates=30, ls_steps=5),
                    ControlConfig(mode=mode, surrogate_generations=20), surrogate=sur, budget=B, seed=1)
    r = alg.run()
    assert np.isfinite(r.best_loss)
    # the returned loss is exact
    assert abs(r.best_loss - orc.evaluate(r.best_crews)) < 1e-9
    if mode != "surrogate_only":
        assert r.n_exact <= B                             # budget is a hard limit
        rhos = [g["rho"] for g in r.gen_log]
        assert all(0.0 < x <= 1.0 for x in rhos)
        if mode == "adaptive":
            c = ControlConfig()
            assert all(c.rho_min - 1e-12 <= x <= c.rho_max + 1e-12 for x in rhos)


def test_sa_runs(mock_oracle_factory):
    orc = mock_oracle_factory(6, seed=8)
    r = run_sa(orc, 2, SAConfig(), budget=63, seed=0)
    assert r.n_exact <= 63 and abs(r.best_loss - orc.evaluate(r.best_crews)) < 1e-9


# ---------------------------------------------------------------------------------------------------------------
def test_scenarios_deterministic_and_valid(sioux):
    from ue_recovery.scenarios import ScenarioConfig, generate_scenario
    for dt in ("random", "clustered"):
        a = generate_scenario(sioux, ScenarioConfig(damage_type=dt, n_damaged=8), seed=5)
        b = generate_scenario(sioux, ScenarioConfig(damage_type=dt, n_damaged=8), seed=5)
        assert a.to_dict() == b.to_dict()
        assert len(set(a.segments.tolist())) == 8
        assert np.all((a.residual >= 0) & (a.residual < 1))
        assert np.all(a.duration >= 3)
        cf = a.cap_factor(sioux, np.zeros(8, bool))
        assert np.sum(cf < 1) == sum(len(sioux.segments[s]) for s in a.segments)


def test_state_features(sioux):
    from ue_recovery.features import build_static_graph, state_features
    from ue_recovery.scenarios import ScenarioConfig, generate_scenario
    from ue_recovery.ue_gp import solve_ue_gp
    base = solve_ue_gp(sioux, tol=1e-8)
    sg = build_static_graph(sioux, base)
    sc = generate_scenario(sioux, ScenarioConfig(n_damaged=6), seed=2)
    f0 = state_features(sioux, sg, sc, 0)
    ffull = state_features(sioux, sg, sc, (1 << 6) - 1)
    assert f0.link_state.shape == (sioux.n_links, 5)
    assert np.allclose(ffull.link_state[:, 0], 1.0) and ffull.glob[3] == 0.0   # nothing open when all repaired
    assert f0.glob[3] == 1.0


def test_gnn_roundtrip_and_head_finetune(sioux, tmp_path):
    torch = pytest.importorskip("torch")
    from ue_recovery.features import GLOBAL_FEATURES, STATE_LINK_FEATURES, build_static_graph
    from ue_recovery.gnn import GNNConfig, GNNEnsemble
    from ue_recovery.ue_gp import solve_ue_gp
    base = solve_ue_gp(sioux, tol=1e-8)
    sg = build_static_graph(sioux, base)
    rng = np.random.default_rng(0)
    S = 40
    data = dict(link_state=rng.random((S, sioux.n_links, 5)).astype(np.float32),
                glob=rng.random((S, 5)).astype(np.float32), y=rng.random(S), vc=rng.random((S, sioux.n_links)))
    ens = GNNEnsemble(sg, GNNConfig(hidden=16, layers=2, epochs=2, ensemble_size=2, n_replay=16),
                      len(STATE_LINK_FEATURES), len(GLOBAL_FEATURES), device=torch.device("cpu"))
    ens.fit(data, np.arange(30), np.arange(30, 40), log=lambda *a: None)
    p1 = ens.predict_y(data["link_state"][:5], data["glob"][:5])
    ens.save(tmp_path / "m.pt")
    ens2 = GNNEnsemble.load(tmp_path / "m.pt", sg, device=torch.device("cpu"))
    assert np.allclose(p1, ens2.predict_y(data["link_state"][:5], data["glob"][:5]), atol=1e-6)
    c = ens2.clone()
    emb = c.embed(data["link_state"][:10], data["glob"][:10])
    c.fine_tune_heads(emb, np.full(10, 3.0), rng)
    assert not np.allclose(c.head_y(emb), ens2.head_y(emb))          # clone changed ...
    assert np.allclose(p1, ens2.predict_y(data["link_state"][:5], data["glob"][:5]), atol=1e-6)  # ... original not


# ---------------------------------------------------------------------------------------------------------------
def test_statistics_helpers():
    from ue_recovery.analysis import a12, holm, wilcoxon_paired
    assert np.allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])
    assert a12([1, 2], [3, 4]) == 1.0 and a12([1], [1]) == 0.5
    w = wilcoxon_paired(np.arange(10.0), np.arange(10.0) + 1)
    assert w["rank_biserial"] == 1.0 and w["p"] < 0.01


def test_full_enumeration_matches_bruteforce_nonmonotone():
    from ue_recovery.exact import full_encoding_optimum
    rng = np.random.default_rng(11)
    for _ in range(10):
        n = int(rng.integers(3, 6))
        K = int(rng.integers(2, 4))
        tab = rng.random(1 << n) * 10          # arbitrary (non-monotone) set function
        tab[-1] = 0.0
        p = rng.integers(1, 6, n)
        v, crews = full_encoding_optimum(tab, p, K)
        assert abs(v - brute_force_encoding_optimum(tab, p, K)) < 1e-9
        orc = MockOracle(tab, p)
        assert abs(orc.evaluate(crews) - v) < 1e-9


def test_events_numba_matches_python():
    from ue_recovery.objective import events_of
    rng = np.random.default_rng(5)
    for _ in range(200):
        n, K = int(rng.integers(1, 15)), int(rng.integers(1, 5))
        p = rng.integers(1, 6, n)
        perm = rng.permutation(n)
        assign = rng.integers(0, K, n)
        crews = crews_from_encoding(perm, assign, K)
        m1, d1, _ = schedule_events(completion_times(crews, p))
        m2, d2 = events_of(crews, p)
        assert m1 == m2 and np.allclose(d1, d2)


def test_adaptive_rule_math(mock_oracle_factory):
    """rho moves towards rho_min under perfect agreement and no spread, towards rho_max under no agreement and large
    spread, and follows the documented smoothed mapping exactly."""
    orc = mock_oracle_factory(6, seed=3)
    c = ControlConfig(mode="adaptive")
    alg = MemeticGA(orc, 2, GAConfig(), c, surrogate=NoisySurrogate(orc), budget=50, seed=0)
    mu = np.linspace(1, 2, 20)
    alg.rho = 0.3
    tau, u = alg._update_rho(mu, np.zeros(20), mu[:5], mu[:5] * 10)          # perfect ranking, zero spread
    assert abs(tau - 1.0) < 1e-12 and u == 0.0
    assert abs(alg.rho - (0.5 * 0.3 + 0.5 * c.rho_min)) < 1e-12
    alg2 = MemeticGA(orc, 2, GAConfig(), c, surrogate=NoisySurrogate(orc), budget=50, seed=0)
    alg2.rho = 0.3
    alg2._update_rho(mu, np.full(20, 10.0), mu[:5], mu[:5][::-1])               # reversed ranking, huge spread
    assert abs(alg2.rho - (0.5 * 0.3 + 0.5 * c.rho_max)) < 1e-12
    for _ in range(50):
        alg2._update_rho(mu, np.full(20, 10.0), mu[:5], mu[:5][::-1])
    assert c.rho_min <= alg2.rho <= c.rho_max


def test_surrogate_mode_initialisation_is_prescreened(mock_oracle_factory):
    orc = mock_oracle_factory(8, seed=6)
    shadow = MockOracle(orc.table, orc.sc.duration)
    ga = GAConfig(pop_size=20)
    r_ex = MemeticGA(orc, 2, ga, ControlConfig(mode="exact"), budget=10_000, seed=4).run()
    orc2 = MockOracle(orc.table, orc.sc.duration)
    r_ad = MemeticGA(orc2, 2, ga, ControlConfig(mode="adaptive"), surrogate=NoisySurrogate(shadow), budget=10_000,
                     seed=4).run()
    assert r_ad.extra["n_exact_init"] < r_ex.extra["n_exact_init"]


def test_job_key_contains_objective_signature():
    from ue_recovery.experiments import job_key
    j = dict(network="SiouxFalls", method="ga_exact", K=2, seed=0, budget=100)
    assert job_key(j) != job_key(dict(j, penalty_factor=5.0))
    assert job_key(j) != job_key(dict(j, max_seconds=60))
