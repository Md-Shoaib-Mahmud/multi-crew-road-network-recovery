"""Number formats and table layout of the research notebook (src/ise571_repro/present.py).

The notebook prints its values at the precision of the paper; these tests pin the formats that the comparison with
the paper relies on, and the plain-text output that replaces the HTML tables outside a notebook.
"""
import pandas as pd

from ise571_repro import present as P


def test_number_formats_follow_the_paper():
    # Table III: three significant digits, at most three decimals; Table II: solve times with at most one decimal
    assert [P.sig(v) for v in (5.2213, 19.04, 0.6811, 0.0843, 563.2)] == ["5.22", "19.0", "0.681", "0.084", "563"]
    assert [P.sig(v, 3, 1) for v in (6.2899, 16.63, 990.4)] == ["6.3", "16.6", "990"]
    assert (P.pval(0.0123), P.pval(1e-120), P.sci(1.2e-7)) == ("0.012", "< 10⁻¹⁰⁰", "1.2 × 10⁻⁷")
    assert [P.fmt(v) for v in (True, False, float("nan"), 12345, 3.0)] == ["✓", "✗", "–", "12,345", "3"]
    assert P.fmt(0.5, "pct") == "50.0 %"


def test_readable_instance_names():
    assert P.instance("TE_SiouxFalls_R10_s900000", K=2, seed=0) == "Sioux Falls, n = 10, random, K = 2, seed 0"
    assert P.instance("TE_Anaheim_C40_s900003") == "Anaheim, n = 40, clustered"


def test_table_and_verdict_as_plain_text_outside_a_notebook(capsys):
    df = pd.DataFrame(dict(method=["a", "b"], gap=[0.08432, 19.04], ok=[True, False]))
    P.table(df, {"method": "Method", "gap": "Gap (%)", "ok": "Check"}, formats={"gap": P.sig}, best={"gap": "min"})
    P.verdict(False, "1 of 2 values match")
    out = capsys.readouterr().out
    assert all(s in out for s in ("Gap (%)", "0.084", "19.0", "✓", "✗", "1 of 2 values match"))
