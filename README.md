# Adaptive Surrogate-Assisted Memetic Search for Multi-Crew Road Recovery under User Equilibrium

Code, trained models, archived results and a research notebook for the ISE 571 term paper of the same title
(Md Shoaib Mahmud, Salman Ibrahim Saad, A I M Johurul Islam; Dept. of Industrial and Systems Engineering, King Fahd
University of Petroleum and Minerals).

[Open the notebook in Google Colab](https://colab.research.google.com/github/Md-Shoaib-Mahmud/multi-crew-road-network-recovery/blob/main/multi-crew-road-network-recovery.ipynb)

## What the study does

After a disaster, K identical crews repair damaged road segments. A repair schedule is valued by the resilience loss:
the time integral of the excess total system travel time (Beckmann user equilibrium with BPR link costs, solved for every
intermediate network state) plus a penalty for disconnected demand. The proposed method is a memetic genetic algorithm in
which a deep ensemble of graph neural networks pre-screens the offspring; only a share ρ of them is evaluated by an
exact equilibrium solve, and ρ adapts to the measured rank agreement between surrogate and exact values and to the
ensemble spread. The study compares 19 methods (priority rules, greedy heuristics, a separable time-indexed MIP,
simulated annealing, exact-evaluation and surrogate-screened GAs) in **23,314 runs on 72 instances** of the Sioux Falls,
Anaheim and Chicago-Sketch networks, with pre-registered stratified tests.

Main results (manuscript, Section V), including the negative ones: at an equal number of equilibrium solves the method
beat a tuned exact-evaluation GA on all three networks, and its greedy-seeded variant had the lowest mean gap and best
average rank on every network; without greedy seeding it was beaten by greedy heuristics on the two larger networks, and
at equal wall-clock time it beat the exact GA only on Chicago-Sketch, where one equilibrium solve takes about 1 s.

## Quick start

**Colab:** open `multi-crew-road-network-recovery.ipynb` with the Colab link above and run all cells. The first cell
clones this repository and installs the pinned requirements; no GitHub account, token or manual download is needed
(Colab itself needs a Google account). If the cell reports that already-loaded packages were replaced by the pinned
versions, restart the session (Runtime > Restart session) and run all cells again.

**Local (Python 3.12; verified on Windows 11, written for Linux and macOS as well):**

```bash
git clone https://github.com/Md-Shoaib-Mahmud/multi-crew-road-network-recovery.git
cd multi-crew-road-network-recovery
python -m pip install -r requirements.txt        # CPU build of PyTorch; no GPU needed
python scripts/download_data.py                  # 18 public TNTP files (3.9 MB), SHA-256 verified
python -m pip install jupyterlab                 # any Jupyter front end works (JupyterLab, Notebook, VS Code)
jupyter lab multi-crew-road-network-recovery.ipynb
```

The notebook downloads the data itself if `download_data.py` was not run.

## The notebook

`multi-crew-road-network-recovery.ipynb` is a self-contained research notebook in 13 numbered sections with a
clickable table of contents: (1) introduction – motivation, objectives, contributions, pre-specified hypotheses,
related work; (2) environment and configuration (all settings in one cell); (3) data – public networks, equilibrium
solver check, synthetic damage scenarios; (4) problem formulation – notation, Eqs. (1)–(5) of the paper, a table that
maps every equation to its implementation, a worked example; (5) proposed method – workflow diagram, Algorithm 1,
operators, GNN surrogate, adaptive evolution control, Eqs. (6)–(7); (6) experimental design – methods, budgets, seeds,
metrics, statistical tests, computing cost; (7) re-executed runs; (8) results – the paper's Tables II–V and Figs. 1–2
and further figures (gap distributions, ranks, convergence, hypothesis tests, efficiency, scalability, ablation,
parameter and penalty sensitivity), each with an interpretation, and the check of all 345 printed values;
(9) discussion; (10) conclusions; (11) reproducibility information; (12) references; (13) use of generative AI. Each
section states its objective, background and equations before the code and interprets the results after it. The
figures are also saved to `outputs/figures/` (PDF and PNG).

## Two execution modes

| | Demonstration Mode (default, `MODE = "demo"`) | Full Reproduction Mode (`MODE = "full"`) |
|---|---|---|
| What runs | 17 runs of the study re-executed with their original instance, crews, seed and budget (Sioux Falls and Anaheim), each compared with its archived record; the manuscript's Tables II–V and Figs. 1–2 regenerated from the archived per-run records of all 23,314 runs, and all 345 values printed in the manuscript checked against them | the complete study: data preparation, certified optima, surrogate evaluation, both experiment campaigns (23,314 runs), analysis, publication outputs, comparison with the archive |
| Compute | about 10–12 min on one CPU core (measured: `reproducibility/verification_run/`) | about 1,572 core-hours for the runs (longest single run 2.7 h) + about 18.5 core-hours for the certified optima; designed for a cluster (`hpc/`) |
| Claims it supports | the code reproduces the archived runs it re-executes; the manuscript's tables, figure and result values agree with the archived records | a reproduction of the study's statistics |

Demonstration Mode is **not** a reproduction of the study's statistics, and loading archived results is **not**
experimental execution. The notebook labels every output with its provenance:

* **HPC-ARCHIVED** – original output of the HPC study, loaded from `hpc_results/` (SHA-256 verified);
* **RECOMPUTED** – computed in the session from the archived per-run records (analysis code only);
* **PRECOMPUTED-INPUT** – trained surrogate models, damage scenarios, exact reference tables shipped with the repository;
* **COMPUTED** – computed in the session by the research code from the downloaded public data (network sizes,
  equilibrium checks, regenerated scenarios, illustrations), without any archived result;
* **DEMO** – computed in the session by re-executing a subset of the study's runs;
* **REPRODUCED** – computed in the session by the complete pipeline (Full Reproduction Mode).

## Repository layout

```
multi-crew-road-network-recovery.ipynb   research notebook (both modes), saved with the outputs of the
                        verification run (reproducibility/verification_run/)
src/ue_recovery/        research code, final version of the study (unchanged; see docs/REPRODUCIBILITY.md)
src/ise571_repro/       reproducibility layer: data download, archive access, table regeneration, demonstration runs,
                        figures of the notebook (figures.py)
scripts/                research pipeline scripts (unchanged) + download_data.py, reproduce_all.py,
                        verify_repository.py, verify_manuscript_numbers.py
tests/                  test suite of the research code (pytest)
models/                 trained GNN and XGBoost ensembles of the study, with training records
data/processed/scenarios/  the study's damage scenarios (regenerable from their seeds; checked by the notebook)
data/reference/         exact state tables and certified optima of the Sioux Falls instances (n <= 14)
data_v2/cost_model/     measured run costs used only for load balancing of the job array
data/tntp_files.sha256.csv  expected size and SHA-256 of every raw TNTP file (data are downloaded, not shipped)
hpc_results/            archived outputs of the HPC study (see hpc_results/README.md)
reproducibility/        values printed in the manuscript (test expectations) and the verification run's record
docs/                   methodology, pre-registration, revision report, reproducibility notes
hpc/                    generic SLURM template for Full Reproduction Mode
MANIFEST.sha256.csv     SHA-256 of every file of the repository
```

## Data

The networks come from *Transportation Networks for Research* (https://github.com/bstabler/TransportationNetworks),
pinned to commit `d1639b4ef218c17928ba573e806ddf8ba5e7ae6d`. The repository README states that the data are for academic
research purposes only and that the source must be cited; it grants no redistribution right, so the files are **not**
included here. `scripts/download_data.py` (and the notebook) download them from that commit and accept a file only if
its size and SHA-256 equal the values recorded when the HPC study read it. Details: `data/README.md`.

## Verification

```bash
python scripts/verify_repository.py           # every shipped file against MANIFEST.sha256.csv
python scripts/verify_manuscript_numbers.py   # the 345 values printed in the manuscript, regenerated and compared
python scripts/download_data.py --all         # the test suite also needs the Braess network (6 more files, 146 KB)
python -m pytest -q -p no:cacheprovider       # research test suite (48 tests)
```

## Full Reproduction Mode

See `docs/REPRODUCIBILITY.md` and `hpc/README.md`. In short:

```bash
python scripts/download_data.py --all
python scripts/reproduce_all.py --smoke --jobs 4      # orchestration test on tiny profiles (about 10 min)
python scripts/reproduce_all.py --stages all --jobs 28  # the whole study (cluster scale)
```

## What is not included, and why

* raw and processed TNTP data (network files, equilibrium-labelled surrogate datasets, oracle caches): no
  redistribution right; downloaded or regenerated by the code;
* per-generation run logs of the campaign (the per-run records and the binned controller traces are included);
* the campaign's cluster job scripts and per-job environment records (they contain cluster-specific settings; a
  summary of the software and hardware is in `hpc_results/environment/`);
* the campaign's two-package orchestration (`consolidate_v1_cache.py`, `compare_versions.py`, `verify_package.py`
  and the campaign notebooks), which a single repository does not need; `scripts/reproduce_all.py` runs the same
  research scripts with the same arguments.

## Citation and license

Please cite the paper (see `CITATION.cff`) and, for the networks, the Transportation Networks for Research repository.
Code, models and archived results: MIT License (`LICENSE`). The TNTP data are not covered by this license.

Generative AI (Anthropic Claude) was used to assist with developing the code and analysis scripts and with this
documentation; the authors reviewed and verified the content and are responsible for it.
