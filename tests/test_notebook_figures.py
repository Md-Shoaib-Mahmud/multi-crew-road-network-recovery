"""The figure functions of the research notebook (src/ise571_repro/figures.py) on the shipped data.

Every function returns (figure, values); the values must agree with the tables that the notebook regenerates, so a
figure cannot show numbers that differ from the checked tables. The two map figures need the downloaded TNTP files
and are skipped without them.
"""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from ise571_repro import archive as A  # noqa: E402
from ise571_repro import figures as F  # noqa: E402
from ise571_repro import manuscript as M  # noqa: E402
from ue_recovery.config import CERT_RTOL, RAW_DIR  # noqa: E402


@pytest.fixture(scope="module")
def runs():
    return A.runs()


@pytest.fixture(scope="module")
def table3(runs):
    return M.table_main(runs)[0].set_index("key")


def _values(result):
    """Close the figure and return the plotted values, after checking that both exist."""
    fig, values = result
    assert isinstance(fig, matplotlib.figure.Figure) and len(values) > 0
    plt.close(fig)
    return values


def test_figures_from_shipped_inputs():
    assert len(_values(F.workflow_diagram())) == 7
    assert _values(F.scenario_statistics()).scenarios.sum() == 1040      # 1,020 training + 20 test scenarios
    training = _values(F.training_curves())
    assert len(training) == 15 and (training.attempts > 1).sum() == 1   # one retrained Anaheim member
    _values(F.ablation())
    _values(F.parameter_sensitivity())
    _values(F.penalty_sensitivity())


def test_figure_values_agree_with_recomputed_tables(runs, table3):
    eb = M.equal_budget(runs)
    gaps = _values(F.gap_distributions(runs))
    eff = _values(F.efficiency(runs))
    for net in M.NETS:
        mean = eb[eb.network == net].groupby("method").gap_pct.mean()
        for values, col in ((gaps, "mean"), (eff, "gap_mean")):
            v = values[values.network == net].set_index("method")[col]
            assert np.allclose(v, mean.reindex(v.index), rtol=1e-12, atol=0)
    ranks = _values(F.ranks_attainment(table3.reset_index()))
    for net in M.NETS:
        col = f"rank {M.SHORT[net]}"
        assert np.allclose(ranks.set_index("key")[col], table3[col].reindex(ranks.key), rtol=1e-12, atol=0)
    assert int(_values(F.compute_cost(runs)).runs.sum()) == len(runs) == 23314
    _values(F.scalability(runs))


def test_convergence_at_full_budget_matches_table_iii(table3):
    """At the full budget the anytime curves end at the mean gaps of Table III. The run records count a run within a
    relative CERT_RTOL of a certified optimum as gap 0, while the anytime table keeps the raw difference (which can be
    marginally negative: equilibrium values carry the solver's tolerance), so the two means agree to within
    100 * CERT_RTOL percentage points."""
    conv = _values(F.convergence())
    assert len(conv) == len(F.SEARCH) * sum(len(M.SIZES[net]) for net in M.NETS)
    for _, r in conv.iterrows():
        ref = table3.loc[r["method"], f"{M.SHORT[r['network']]} {r['n']}"]
        assert abs(r[1.0] - ref) <= 100 * CERT_RTOL


def test_controller_figure_extends_fig_2_of_the_paper():
    # Figure 8.8 of the notebook adds the spread ratio u to the two signals of the paper's Fig. 2, from the same runs
    runs = _values(F.controller())
    assert list(runs.runs) == [480, 480, 320, 320, 40, 40]
    paper = {(q["network"], q["n"]): q["runs"] for q in M.controller_quantiles(("rho", "tau")) if q["signal"] == "rho"}
    assert all(paper[(r.network, r.n)] == r.runs for r in runs.itertuples())

@pytest.mark.skipif(not (RAW_DIR / "SiouxFalls").is_dir(), reason="TNTP files not downloaded")
def test_map_figures_from_downloaded_files():
    assert list(_values(F.network_maps()).links) == [76, 914, 2950]
    _values(F.damage_maps())
