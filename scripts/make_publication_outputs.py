"""Manuscript-ready figures and tables from the stored v2 analysis outputs.

    python scripts/make_publication_outputs.py

Reads <results>/analysis, evaluation, lambda, regression, reference and surrogate (run scripts/analyze.py,
scripts/lambda_analysis.py and scripts/evaluate_results.py first). Writes
  outputs/figures/{pdf,svg,png}/<name>.*   (no figure numbers or captions inside the figures)
  outputs/figures/figure_index.csv         what each figure shows and its data source (use it to write captions)
  outputs/tables/{csv,latex}/<name>.*      CSV with full precision; LaTeX booktabs tabular
  outputs/tables/table_index.csv
  outputs/logs/publication_status.csv      which items were written or skipped (and why)
The v1 items show the combined equal-budget design (v1 E1 + v2 R1) with the corrected certified-optimum attainment;
the v2 items (src/ue_recovery/publication_v2.py) add the penalty, modelling-approach, hypothesis and exclusive-node
wall-clock results.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ue_recovery.config import FIGURES_DIR, LOGS_DIR, PROCESSED_DIR, REFERENCE_DATA_DIR, RESULTS_DIR, TABLES_DIR  # noqa
from ue_recovery.publication_v2 import make_all_v2  # noqa: E402


def main():
    ref = RESULTS_DIR / "reference" if (RESULTS_DIR / "reference").exists() else REFERENCE_DATA_DIR
    status = make_all_v2(RESULTS_DIR, FIGURES_DIR, TABLES_DIR, PROCESSED_DIR, ref)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    status.to_csv(LOGS_DIR / "publication_status.csv", index=False)
    print(status.to_string(index=False))
    n_fig = len(list((FIGURES_DIR / "pdf").glob("*.pdf")))
    n_tab = len(list((TABLES_DIR / "csv").glob("*.csv")))
    print(f"{n_fig} figures in {FIGURES_DIR}, {n_tab} tables in {TABLES_DIR}")


if __name__ == "__main__":
    main()
