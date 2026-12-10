"""Regenerate the result values printed in the manuscript (Tables II-V, the note of Table III and the quantities
quoted in the text; reproducibility/manuscript_reported_values.csv lists them) and compare each with the manuscript at
the printed precision.

    python scripts/verify_manuscript_numbers.py                          # from the archived HPC results
    python scripts/verify_manuscript_numbers.py --source outputs/full_reproduction   # from a Full Reproduction

Table II's network sizes are measured on the downloaded TNTP files when they are present (scripts/download_data.py).
Exit code 0 when no regenerated value differs from the manuscript, 2 when at least one differs (1 means the script
itself failed).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=None, help="Full Reproduction output folder (default: hpc_results/)")
    ap.add_argument("--out", default=None, help="CSV report (default: outputs/manuscript_values_<source>.csv)")
    a = ap.parse_args()
    from ise571_repro import archive as A
    from ise571_repro import manuscript as M
    if a.source:
        A.set_source(a.source)
    from ise571_repro import data_access as D
    sizes = None
    if all(r["verified"] for r in D.verify(D.STUDY_NETWORKS)):
        from ise571_repro.demo import network_summary
        ns = network_summary(M.NETS)
        sizes = {r.network: (int(r.nodes), int(r.links)) for r in ns.itertuples()}
    vals = M.computed_values(A.runs(), sizes)
    cmp = M.compare_with_manuscript(vals)
    cmp.insert(0, "source", A.source_label())
    out = Path(a.out) if a.out else ROOT / "outputs" / f"manuscript_values_{A.source_label().lower()}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmp.to_csv(out, index=False)
    print(cmp["agreement"].value_counts().to_string())
    diff = cmp[cmp["agreement"] == "DIFF"]
    if len(diff):
        print(diff[["table", "row", "column", "reported", "regenerated", "location"]].to_string(index=False))
    print(f"report: {out}")
    sys.exit(2 if len(diff) else 0)


if __name__ == "__main__":
    main()
