# Reproducing the study

## Levels of reproduction

| level | how | compute | what it establishes |
|---|---|---|---|
| 1. Regenerate the manuscript from the archived records | notebook (either mode) or `python scripts/verify_manuscript_numbers.py` | about 1 min | Tables II–V and Figs. 1–2 follow from the archived per-run records of all 23,314 runs (statistics re-run with the pipeline's own functions; Fig. 1 also uses the shipped exact state table of its instance); of the 85 values quoted in the text, those whose inputs are shipped are recomputed, three are read from the shipped scenario files and training records, and the others are read from the archived pipeline tables (each value is labelled) |
| 2. Re-execute runs of the study (Demonstration Mode) | notebook, `MODE = "demo"` | about 10–12 min, 1 core | the unchanged code reproduces the archived records of the 17 re-executed runs (same schedule, same number of exact solves and generations, objective within the study's tolerance 1e-7) |
| 3. Full reproduction | notebook `MODE = "full"` or `scripts/reproduce_all.py` | about 1,600 core-hours | the study's statistics from scratch (data preparation, references, both campaigns, analysis) |

Levels 1 and 2 support the claim that the archived results were produced by this code and that the manuscript reports
them correctly. Only level 3 reproduces the study's statistics.

## Compute requirements of a full reproduction

Measured in the HPC study (sum of the wall-clock times of single-threaded runs, from `runs_all.csv.gz`):

| experiment | runs | core-hours | longest run (h) | note |
|---|---:|---:|---:|---|
| E1_main (equal budget) | 10,584 | 504.1 | 1.97 | |
| E2_ablation | 1,800 | 59.9 | 0.17 | |
| E3_params | 1,000 | 8.3 | 0.02 | |
| E4_wallclock | 640 | 304.1 | 2.67 | timed: run on otherwise idle nodes |
| E5_reference | 160 | 20.2 | 1.52 | |
| R0_regression | 14 | 0.5 | 0.36 | |
| R1_baselines (equal budget) | 6,864 | 184.5 | 1.04 | |
| R2_lambda | 760 | 40.3 | 0.47 | |
| R3_control_signal | 200 | 9.3 | 0.15 | |
| R3_sa_tuning | 160 | 1.2 | 0.03 | |
| R5_wallclock_exclusive | 1,132 | 439.2 | 2.68 | timed: exclusive nodes |
| **total** | **23,314** | **1,571.5** | 2.68 | |

By network: Chicago-Sketch 1,164.7, Anaheim 355.6, Sioux Falls 51.3 core-hours. In addition: certified optima
(about 18 core-hours for the four Anaheim n = 20 instances, 0.6 for Sioux Falls; recorded equilibrium-solve times of
the state tables), surrogate datasets (equilibrium labels of 11,568 network states: 6,320 Sioux Falls, 4,240 Anaheim,
1,008 Chicago-Sketch), and, only with `--retrain`, GNN training (recorded training times of the shipped ensembles,
trained on a GPU: 0.54 h Sioux Falls, 1.24 h Anaheim, 0.24 h Chicago-Sketch, plus the architecture selection). The
experiments used array tasks of 28 worker processes on 64-core nodes with 251 GB of memory and no GPU.

## Pipeline (scripts/reproduce_all.py)

| stage | research script(s) and arguments (as in the campaign) |
|---|---|
| data | download + SHA-256 check of the 24 TNTP files; copied into a fresh data root `<out>/data` |
| rebuild_data | `prepare_data.py --steps manifest tables validate scenarios surrogate_data --networks SiouxFalls Anaheim ChicagoSketch --force`; every regenerated file compared with the SHA-256 recorded by the study |
| tests | `pytest -q` on the fresh data root (left out of a `--smoke` run, whose data root holds Sioux Falls only) |
| references | `exact_reference.py --network SiouxFalls --max-n 14`; `exact_reference.py --network Anaheim --max-n 20 --crews 1` (split over array tasks); certified optima compared with the archived ones |
| surrogates | shipped models: `train_surrogates.py --eval-only`, `surrogate_schedule_ranking.py --network SiouxFalls`; `--retrain full`: `gnn_cost.py`, `select_gnn.py`, `train_surrogates.py` |
| plan, experiments | `run_experiments.py --profile full` (first campaign) and `--profile revision`, each with `--task-index/--task-count`; timed experiments (E4_wallclock, R5_wallclock_exclusive) separately on exclusive nodes |
| regression | `regression_check.py` (R0 anchors against the first campaign's runs) |
| lambda | `lambda_analysis.py --part states` |
| analysis | `analyze.py --v2-plan revision` (both campaigns, selected by their plan files), `lambda_analysis.py --part runs`, `evaluate_results.py`, `write_environment.py` |
| publication | `make_publication_outputs.py` |
| compare | `verify_manuscript_numbers.py --source <out>`: the manuscript's values regenerated from the REPRODUCED outputs |

The first campaign's runs are re-run with the revision's code. This is the study's own design: the revision's R0
experiment re-ran 14 first-campaign runs with the revised code and obtained bit-identical schedules and values
(`hpc_results/results/regression/regression_check.csv`).

## Expected differences in a reproduction

* **Timed results** (E4, R5, the wall-clock columns of Table V, computing times in the text) depend on the hardware
  and the load of the machine; they are measurements, not deterministic outputs.
* **Floating-point values.** Equilibria are solved to a relative gap of 1e-8 (Anaheim and Chicago-Sketch optimisation
  runs: 1e-6). On another CPU or library build the same state can be valued with a relative difference of about 1e-9.
  This was below the study's tolerance in every run re-executed for this repository (Demonstration Mode), but a
  difference in the last digits can, in principle, change a comparison between two candidate schedules and with it the
  trajectory of a stochastic search. Statistics over thousands of runs are expected to agree closely, not
  bit-for-bit, when the hardware differs.
* **Tables of the surrogate datasets** (`data/processed/surrogate_data/*.csv`) are never byte-identical to the
  study's: they hold measured solve times, and the study's copies store Δ with the penalty factor in force when they
  were generated (5 × T_max per unserved trip on all three networks; the factor was raised to 50 afterwards, see
  `docs/v1/DATASET_REPORT.md`). `train_surrogates.py` recomputes Δ from the stored TSTT and unmet demand with the
  current penalty, and the training target y does not depend on the penalty. The `.npz` files beside the tables
  (features and labels used for training) are compared byte for byte.
* **Retrained surrogates** (`--retrain`) differ from the shipped models (non-deterministic floating-point reductions in
  training); runs that use them are then not the study's runs.

## What was verified for this repository (and how)

On 10 December 2026, on a Windows 11 machine (Python 3.12.0, CPU only):

* levels 1 and 2: the notebook was executed from top to bottom in Demonstration Mode in a Jupyter kernel, in a fresh
  copy of the repository without downloaded data and without `outputs/`, with no errors (record:
  `reproducibility/verification_run/`). It downloaded the 18 data files from the pinned commit (all SHA-256 identical
  to the study's record); 20 of 20 test scenarios were regenerated identically; 17 of 17 re-executed runs reproduced
  their archived records; all 345 result values printed in the manuscript agreed at their printed precision;
* `python scripts/verify_manuscript_numbers.py`: 345 of 345 values MATCH;
* `pytest`: 51 of the 52 tests passed. The 52nd, `test_braess_analytic`, reads the Braess network, which had not been
  downloaded on that machine (`download_data.py` without `--all`); it stopped with `FileNotFoundError` and is
  therefore not verified;
* `scripts/verify_repository.py`: every shipped file identical to `MANIFEST.sha256.csv`, in the released folder, in
  the extracted ZIP and in two clones made after a local `git commit` of the repository (`core.autocrlf` true and
  false), and in a fresh clone from GitHub after the push.
* after the documentation update and the removal of the unused `src/ue_recovery/plots.py` (same day): every module of
  `src/ue_recovery` and `src/ise571_repro` imports; `pytest` again 51 of 52 (the same Braess test not verified);
  `verify_manuscript_numbers.py` again 345 of 345 MATCH; `verify_repository.py` every file of the manifest verified.

On 10 December 2026, in Google Colab (Python 3.13.18, Linux x86_64, 2 logical CPUs), with the notebook opened from
GitHub through the link in the README and Runtime → Run all: the first code cell cloned the repository, installed
`requirements.txt` and, as described in the README, stopped because the pinned numpy and matplotlib had replaced
versions that the session had already imported. Runtime → Restart session and run all then ran every cell without an
error. Its run record (the notebook's last cell): 18 data files verified, 20 of 20 test scenarios regenerated
identically, 17 of 17 re-executed runs reproduced their archived records (largest relative difference of the
objective 9.4e-15), 345 of 345 manuscript values MATCH and 21 figures saved. The outputs saved in the notebook come
from the local run, not from this one (see `reproducibility/verification_run/`).

On 6 December 2026, with an earlier release whose research code (`src/ue_recovery/`), `src/ise571_repro/data_access.py`
and pipeline scripts are identical to this release's, except `scripts/verify_manuscript_numbers.py` (the `compare`
stage, which a smoke run skips) and `src/ue_recovery/plots.py` (in that release, but imported by none of its files):

* `python scripts/reproduce_all.py --smoke --jobs 4` (tiny Sioux Falls profiles; it tests the orchestration and
  reproduces nothing): completed in 9.5 min with 4 worker processes. Ten stages ran: data, rebuild_data (5 of the 7
  regenerated files with a recorded hash byte-identical to the study's; the other two are the tables of the surrogate
  datasets, see "Expected differences"), references (the 2 recomputed certified optima identical to the study's),
  surrogates, plan, experiments (26 of 26 planned runs, none failed), progress, lambda, analysis and publication. A
  smoke run skips `tests`, `regression` and `compare` (no data for them) and says so in its log.

Not executed: level 3 at the study's scale (cost above), surrogate retraining, and an installation from
`requirements.txt` into a new local Python 3.12 environment. The local verification used the machine's existing
Python installation, whose numpy, scipy and matplotlib differ in the patch version from the pinned ones (the
notebook's first table lists every version); on Colab the pinned versions were installed, under Python 3.13.

## Mapping from the campaign packages

The study ran as two packages on the cluster: the first campaign's package (inputs, models, E1–E5 runs) and the
revision's package, which read the first package's inputs and runs. This repository merges them:
`src/ue_recovery` and the research scripts are the revision's final versions (they run both campaigns' profiles), the
inputs and models are the first package's (SHA-256 identical to `docs/v1/MANIFEST_v1_inputs.sha256.csv`), and
`hpc_results/` holds the final merged analysis. The campaign-specific scripts that only connected the two packages
(`consolidate_v1_cache.py`, `verify_package.py`, `compare_versions.py`, `analyze_v1.py`, `recover_r4.py`,
`verify_r4_recovery.py`, `run_notebook.py`, `build_main_notebook.py`) and the campaign notebooks are not included,
nor is `src/ue_recovery/plots.py`, the plotting module that only `analyze_v1.py` imported; every other module of
`src/ue_recovery` is included.
One research script, `scripts/exact_reference.py`, is the final cluster version: during the revision it was changed
so that concurrent array tasks write their own certificate files (merged by `scripts/reference_export.py`) and resume
by (network, scenario, K, penalty factor); it therefore differs from the revision package's first manifest. The
archived certified optima were produced with this version.
