# Documentation

| file | content |
|---|---|
| `REPRODUCIBILITY.md` | how to reproduce the study, compute requirements, expected differences, what was verified |
| `METHODOLOGY_v2.md` | methodology of the revision (objective, penalty, baselines, statistics, decision rule) |
| `PREREGISTRATION_v2.md` | hypotheses H1–H4 and the analysis plan, written before the revision's runs |
| `REVISION_REPORT.md` | what the revision changed relative to the first campaign and why |
| `v1/METHODOLOGY.md`, `v1/DATASET_REPORT.md` | methodology and dataset report of the first campaign |
| `v1/MANIFEST_v1_inputs.sha256.csv` | SHA-256 of every input file the study read (raw data, processed data, models) |
| `images/` | the two figures of the main README, saved by the notebook's verification run (`workflow.png`: Figure 5.1 of the notebook; `recovery_example.png`: Figure 8.5 of the notebook, Fig. 1 of the paper) |

Cross-references in these documents use the campaign packages' paths: `reports/METHODOLOGY.md` and
`reports/DATASET_REPORT.md` are `v1/METHODOLOGY.md` and `v1/DATASET_REPORT.md` here. The internal assessment documents
they mention (`Research_Audit.md`, `RESEARCH_ASSESSMENT*.md`) were working notes of the campaigns and are not included.
Their conclusions that matter for the results are stated in `REVISION_REPORT.md` and `METHODOLOGY_v2.md`.
