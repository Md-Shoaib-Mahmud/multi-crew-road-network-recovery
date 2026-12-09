import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ue_recovery.config import RAW_DIR  # noqa: E402  (v2: the raw data are read from the v1 package)

RAW = RAW_DIR


@pytest.fixture(scope="session")
def raw_dir():
    return RAW


@pytest.fixture(scope="session")
def sioux(raw_dir):
    from ue_recovery.network import load_network
    return load_network(raw_dir, "SiouxFalls")


class _Rec:
    def __init__(self, delta):
        self.delta, self.seconds, self.tstt, self.unmet, self.gap, self.iterations = delta, 0.001, 0.0, 0.0, 0.0, 0


class _Sc:
    def __init__(self, dur):
        self.duration = np.asarray(dur)
        self.n = len(dur)


class MockOracle:
    """Table-based oracle with the ExactOracle interface used by RunArchive / MemeticGA / run_sa."""

    def __init__(self, table, durations):
        self.table = np.asarray(table, float)
        self.n = len(durations)
        self.sc = _Sc(durations)
        self.full_mask = (1 << self.n) - 1
        self.solve_seconds = 0.0
        self.n_solves = 0
        self.tstt0 = 1.0
        self.penalty_per_trip = 0.0
        self.cache = {}

    def state(self, mask):
        if mask not in self.cache:
            self.n_solves += 1
            self.solve_seconds += 0.001
            self.cache[mask] = _Rec(float(self.table[mask]))
        return self.cache[mask]

    def delta(self, mask):
        return self.state(mask).delta

    def evaluate(self, crews):
        from ue_recovery.objective import completion_times, loss_from_deltas, schedule_events
        C = completion_times(crews, self.sc.duration)
        m, d, _ = schedule_events(C)
        return loss_from_deltas(d, [self.delta(x) for x in m])


def random_monotone_table(n, rng):
    w = rng.random(n) * rng.choice([1, 10], n)
    inter = rng.random((n, n)) * 0.5
    tab = np.zeros(1 << n)
    for m in range(1 << n):
        op = [j for j in range(n) if not (m >> j) & 1]
        tab[m] = sum(w[j] for j in op) + sum(inter[a, b] for a in op for b in op if a < b)
    return tab


@pytest.fixture
def mock_oracle_factory():
    def make(n=7, seed=0):
        rng = np.random.default_rng(seed)
        return MockOracle(random_monotone_table(n, rng), rng.integers(1, 9, n))
    return make
