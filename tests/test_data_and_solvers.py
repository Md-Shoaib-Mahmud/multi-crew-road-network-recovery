"""Parser, network and equilibrium-solver checks against the repository's published reference solutions."""
import numpy as np
import pytest

from ue_recovery import tntp
from ue_recovery.network import load_network
from ue_recovery.ue import _beckmann, aon_freeflow, solve_ue
from ue_recovery.ue_gp import solve_ue_gp


def test_tntp_counts(raw_dir):
    for name, links, nodes, zones in [("SiouxFalls", 76, 24, 24), ("Anaheim", 914, 416, 38),
                                      ("ChicagoSketch", 2950, 933, 387)]:
        net = load_network(raw_dir, name)
        assert (net.n_links, net.n_nodes, net.n_zones) == (links, nodes, zones)
        assert np.all(net.capacity > 0) and np.all(net.fft >= 0)
        # every segment is one link or a link with its reverse
        for s in net.segments:
            assert len(s) in (1, 2)
            if len(s) == 2:
                a, b = s
                assert net.init[a] == net.term[b] and net.term[a] == net.init[b]


def test_trip_totals(raw_dir):
    od, meta = tntp.read_trips(raw_dir / "SiouxFalls" / "SiouxFalls_trips.tntp")
    assert abs(sum(od.values()) - 360600.0) < 1e-6


def test_braess_analytic(raw_dir):
    net = load_network(raw_dir, "Braess")
    for r in (solve_ue_gp(net, tol=1e-12), solve_ue(net, tol=1e-12, method="bfw")):
        assert np.allclose(r.flow, [4, 2, 2, 2, 4], atol=1e-6)
        assert abs(r.sptt / 6.0 - 92.0) < 1e-6


@pytest.mark.parametrize("name", ["SiouxFalls", "Anaheim"])
def test_best_known_flows(raw_dir, name):
    net = load_network(raw_dir, name)
    fl = tntp.read_flow(raw_dir / net.spec.folder / net.spec.flow_file)
    key = {(a, b): k for k, (a, b) in enumerate(zip(net.init + 1, net.term + 1))}
    x = np.zeros(net.n_links)
    for a, b, v, _ in fl.itertuples(index=False):
        x[key[(a, b)]] = v
    bk = _beckmann(x, net.fft, net.b, net.power, net.capacity, net.gc_const, np.ones(net.n_links, bool))
    r = solve_ue_gp(net, tol=1e-9)
    assert r.gap <= 1e-9
    assert abs(r.beckmann - bk) / bk < 1e-7
    assert np.abs(r.flow - x).sum() / x.sum() < 1e-5
    if net.spec.readme_objective and name == "SiouxFalls":
        assert abs(r.beckmann / 1e5 - net.spec.readme_objective) / net.spec.readme_objective < 1e-7


def test_solvers_agree_on_damaged_states(sioux):
    rng = np.random.default_rng(3)
    for _ in range(4):
        cf = np.ones(sioux.n_links)
        idx = rng.choice(sioux.n_links, 10, replace=False)
        cf[idx] = rng.choice([0.0, 0.25, 0.5], 10)
        a = solve_ue_gp(sioux, cf, tol=1e-10, max_iter=20000)
        b = solve_ue(sioux, cf, tol=1e-7, max_iter=200000, method="bfw")
        assert a.unmet_demand == b.unmet_demand
        assert abs(a.tstt - b.tstt) / a.tstt < 2e-5
        assert np.all(a.flow[cf == 0] == 0)


def test_disconnected_demand(sioux):
    # close every link touching node 1 (index 0): its trips become unmet
    cf = np.ones(sioux.n_links)
    cf[(sioux.init == 0) | (sioux.term == 0)] = 0.0
    r = solve_ue_gp(sioux, cf, tol=1e-8)
    expected = sioux.od[0, :].sum() + sioux.od[:, 0].sum()
    assert abs(r.unmet_demand - expected) < 1e-6
    _, _, unmet, _ = aon_freeflow(sioux, cf)
    assert abs(unmet - expected) < 1e-6
