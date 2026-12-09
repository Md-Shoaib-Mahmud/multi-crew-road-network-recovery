"""Scenario sets and exact-equilibrium training/evaluation data for the surrogates.

* Training scenarios (seeds TRAIN_SEED_BASE + i) and test scenarios (seeds TEST_SEED_BASE + i) are disjoint; a
  check rejects any test scenario whose damaged set coincides with a training one.
* For every scenario, repair states are sampled as uniform random subsets of a uniformly drawn size
  (0 .. n-1 repaired jobs), which is the distribution of the intermediate states of a random schedule; the fully
  damaged state (mask 0) is always included.
* Labels: exact UE (certified gap) -> y = (TSTT_served - TSTT_0) / TSTT_0, link volume/capacity, unmet demand.
Workers are processes (joblib); each worker keeps its own copy of the network and of the intact-network UE.
"""
from __future__ import annotations

import json
import zlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import NETWORKS, RAW_DIR, TEST_SEED_BASE, TRAIN_SEED_BASE, NetworkSettings
from .features import GLOBAL_FEATURES, STATE_LINK_FEATURES, build_static_graph, state_features
from .network import load_network
from .objective import ExactOracle, OracleConfig, mask_to_bool
from .scenarios import DamageScenario, ScenarioConfig, generate_scenario

_WORKER = {}


def network_and_baseline(name: str, raw_dir=RAW_DIR):
    """Per-process cache: (network, intact UE result, static graph)."""
    key = (name, str(raw_dir))
    if key not in _WORKER:
        st = NETWORKS[name]
        net = load_network(raw_dir, name, demand_multiplier=st.demand_multiplier)
        from .ue_gp import solve_ue_gp
        base = solve_ue_gp(net, None, tol=min(st.oracle_tol, 1e-8), max_iter=5000)
        sg = build_static_graph(net, base)
        _WORKER[key] = (net, base, sg)
    return _WORKER[key]


def make_oracle(name: str, scenario: DamageScenario, raw_dir=RAW_DIR, tol: float | None = None) -> ExactOracle:
    """Exact oracle of a scenario; tol defaults to the optimisation tolerance of the network (oracle_tol)."""
    net, base, _ = network_and_baseline(name, raw_dir)
    st = NETWORKS[name]
    return ExactOracle(net, scenario, OracleConfig(tol=st.oracle_tol if tol is None else tol,
                                                   penalty_factor=st.penalty_factor), baseline=base)


# ---------------------------------------------------------------------------------------------------------------
# Scenario sets
# ---------------------------------------------------------------------------------------------------------------
def train_scenarios(name: str, st: NetworkSettings | None = None) -> list:
    st = st or NETWORKS[name]
    net, _, _ = network_and_baseline(name)
    rng = np.random.default_rng(TRAIN_SEED_BASE + zlib.crc32(name.encode()) % 1000)
    out = []
    for i in range(st.n_train_scenarios):
        dtype = "random" if i % 2 == 0 else "clustered"
        n = int(rng.integers(st.train_n_range[0], st.train_n_range[1] + 1))
        sc = generate_scenario(net, ScenarioConfig(damage_type=dtype, n_damaged=n), seed=TRAIN_SEED_BASE + i,
                               split="train", prefix="TR_")
        out.append(sc)
    # scenario-level validation split (deterministic)
    n_val = int(round(st.val_share * len(out)))
    vrng = np.random.default_rng(12345)
    val_ids = set(vrng.choice(len(out), size=n_val, replace=False).tolist())
    for i, sc in enumerate(out):
        sc.split = "val" if i in val_ids else "train"
    return out


def test_scenarios(name: str, st: NetworkSettings | None = None) -> list:
    st = st or NETWORKS[name]
    net, _, _ = network_and_baseline(name)
    out = []
    k = 0
    for n in st.test_sizes:
        for i in range(st.n_test_scenarios_per_size):
            dtype = "random" if i % 2 == 0 else "clustered"
            sc = generate_scenario(net, ScenarioConfig(damage_type=dtype, n_damaged=n), seed=TEST_SEED_BASE + k,
                                   split="test", prefix="TE_")
            out.append(sc)
            k += 1
    train_sets = {tuple(s.segments.tolist()) for s in train_scenarios(name, st)}
    for sc in out:
        if tuple(sc.segments.tolist()) in train_sets:
            raise AssertionError(f"test scenario {sc.scenario_id} duplicates a training scenario")
    return out


def sample_masks(n: int, k: int, rng: np.random.Generator) -> list:
    full = (1 << n) - 1
    masks = [0]
    seen = {0, full}
    tries = 0
    while len(masks) < k and tries < 50 * k:
        tries += 1
        size = int(rng.integers(0, n))       # repaired jobs: 0..n-1
        idx = rng.choice(n, size=size, replace=False)
        m = int(sum(1 << int(j) for j in idx))
        if m not in seen:
            seen.add(m)
            masks.append(m)
    return masks


# ---------------------------------------------------------------------------------------------------------------
# Labelled states
# ---------------------------------------------------------------------------------------------------------------
def label_states(name: str, sc_dict: dict, masks: list) -> dict:
    """Exact UE + features for a list of states of one scenario (runs inside a worker process)."""
    net, base, sg = network_and_baseline(name)
    sc = DamageScenario.from_dict(sc_dict)
    oracle = make_oracle(name, sc, tol=NETWORKS[name].label_tol)   # labels use the label tolerance
    rows, ls, gl, vc = [], [], [], []
    for m in masks:
        cf = oracle.cap_factor(m)
        r = oracle.solve_checked(cf, label=f"{sc.scenario_id} state {m}")
        f = state_features(net, sg, sc, m)
        if abs(f.unmet - r.unmet_demand) > 1e-6 * max(1.0, r.unmet_demand):
            raise AssertionError("connectivity of features and equilibrium disagree")
        y = (r.tstt - oracle.tstt0) / oracle.tstt0
        delta = r.tstt + oracle.penalty_per_trip * r.unmet_demand - oracle.tstt0
        rows.append(dict(scenario_id=sc.scenario_id, split=sc.split, damage_type=sc.config.damage_type, n=sc.n,
                         mask=int(m), n_repaired=bin(m).count("1"), tstt=r.tstt, unmet=r.unmet_demand,
                         n_disconnected_od=r.n_disconnected_od, y=y, delta=delta, gap=r.gap,
                         iterations=r.iterations, solve_seconds=r.seconds))
        ls.append(f.link_state)
        gl.append(f.glob)
        vc.append((r.flow / net.capacity).astype(np.float32))
    return dict(rows=rows, link_state=np.stack(ls), glob=np.stack(gl), vc=np.stack(vc))


def build_dataset(name: str, scenarios: list, states_per_scenario: int, seed: int, n_jobs: int = 6,
                  log=print) -> tuple[dict, pd.DataFrame]:
    from joblib import Parallel, delayed
    rng = np.random.default_rng(seed)
    tasks = [(sc.to_dict(), sample_masks(sc.n, states_per_scenario, rng)) for sc in scenarios]
    t0 = time.time()
    res = Parallel(n_jobs=n_jobs, verbose=0)(delayed(label_states)(name, d, m) for d, m in tasks)
    log(f"{name}: labelled {sum(len(r['rows']) for r in res)} states in {time.time() - t0:.1f}s")
    meta = pd.DataFrame([row for r in res for row in r["rows"]])
    data = dict(link_state=np.concatenate([r["link_state"] for r in res]),
                glob=np.concatenate([r["glob"] for r in res]),
                vc=np.concatenate([r["vc"] for r in res]),
                y=meta["y"].to_numpy(np.float64), unmet=meta["unmet"].to_numpy(np.float64))
    return data, meta


def save_dataset(path: Path, data: dict, meta: pd.DataFrame):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix(".npz"), **data,
                        link_state_features=np.array(STATE_LINK_FEATURES), global_features=np.array(GLOBAL_FEATURES))
    meta.to_csv(path.with_suffix(".csv"), index=False)


def load_dataset(path: Path) -> tuple[dict, pd.DataFrame]:
    d = dict(np.load(path.with_suffix(".npz")))
    meta = pd.read_csv(path.with_suffix(".csv"))
    return d, meta


def save_scenarios(path: Path, scenarios: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([s.to_dict() for s in scenarios], indent=1))


def load_scenarios(path: Path) -> list:
    return [DamageScenario.from_dict(d) for d in json.loads(Path(path).read_text())]
