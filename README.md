# Adaptive Surrogate-Assisted Memetic Search for Multi-Crew Road Recovery under User Equilibrium

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Md-Shoaib-Mahmud/multi-crew-road-network-recovery/blob/main/multi-crew-road-network-recovery.ipynb)

**Md Shoaib Mahmud, Salman Ibrahim Saad, A I M Johurul Islam**<br>
Department of Industrial and Systems Engineering, King Fahd University of Petroleum and Minerals, Dhahran, Saudi Arabia<br>
Term project of ISE 571 *Heuristic Search Methods*, 2026

Code, trained models, archived results and a research notebook for the term paper of the same title.

**Contents:** [Overview](#overview) · [Methodology](#methodology) · [Results at a glance](#results-at-a-glance) ·
[Quick start](#quick-start) · [The notebook](#the-notebook) · [Data](#data) · [Verification](#verification) ·
[Full Reproduction Mode](#full-reproduction-mode) · [Repository layout](#repository-layout) ·
[Citation and license](#citation-and-license)

## Overview

After a disaster, K identical crews repair damaged road segments. A repair schedule is valued by the resilience loss:
the time integral of the excess total system travel time (Beckmann user equilibrium with BPR link costs, solved for every
intermediate network state) plus a penalty for disconnected demand. The proposed method is a memetic genetic algorithm in
which a deep ensemble of graph neural networks pre-screens the offspring; only a share ρ of them is evaluated by an
exact equilibrium solve, and ρ adapts to the measured rank agreement between surrogate and exact values and to the
ensemble spread. The study compares 19 methods (priority rules, greedy heuristics, a separable time-indexed MIP,
simulated annealing, exact-evaluation and surrogate-screened GAs) in **23,314 runs on 72 instances** of the Sioux Falls,
Anaheim and Chicago-Sketch networks, with pre-registered stratified tests.

![Workflow of the study and of one run of the proposed method](docs/images/workflow.png)

*(a) The study's pipeline and what the notebook does with each stage; (b) one run of the proposed method
(Section 5 of the notebook).*

## Methodology

* **Problem (bilevel).** Upper level: assign the damaged segments to K crews and order them. Lower level: for every
  intermediate network state S, the user-equilibrium flows and the state cost Φ(S) = TSTT(S) + λ · (unserved demand),
  with λ = κ T<sub>max</sub> (κ = 50, T<sub>max</sub> the largest free-flow origin-destination travel time). Objective:
  the resilience loss L(σ) = Σ<sub>i</sub> [Φ(S<sub>i−1</sub>) − Φ<sub>0</sub>] (θ<sub>i</sub> − θ<sub>i−1</sub>) of
  schedule σ, where θ<sub>i</sub> are the completion times of the repairs and Φ<sub>0</sub> is the cost of the intact
  network.
* **Proposed method.** Memetic GA (order and crew crossover; swap, insert and reassign mutation; simulated-annealing
  refinement of the best schedules). A deep ensemble of five graph neural networks predicts the loss of every
  candidate; a share ρ chosen by a lower confidence bound (plus random audits) is evaluated exactly, and ρ (start 0.3,
  bounds 0.1–0.6) adapts to the measured rank agreement and the ensemble spread. A greedy-seeded variant adds the
  greedy schedule to the initial population.
* **Design.** Equal exact-solve budgets per instance size, 10–30 seeds per instance, certified optima for 24
  instances (dynamic programming over all 2<sup>n</sup> repair states for one crew on Sioux Falls and on Anaheim with
  n = 20; enumeration for Sioux Falls with n = 10 and K = 2–4), stratified Wilcoxon tests and bootstrap probabilities of
  superiority with Holm adjustment, and an equal wall-clock comparison.

| Network | Nodes / links | Damaged segments n | Crews K | Instances | Seeds | Budget B (exact solves) | Time per exact solve |
|---|---|---|---|---|---|---|---|
| Sioux Falls | 24 / 76 | 10, 14 | 1–4 | 32 | 30 | 400, 2000 | 6.3 ms |
| Anaheim | 416 / 914 | 20, 40 | 1–4 | 32 | 20 | 2000, 4000 | 16.6 ms |
| Chicago-Sketch | 933 / 2950 | 20, 40 | 2, 4 | 8 | 10 | 1600, 3200 | 990 ms |

*Table II of the paper. Time per exact solve: median over the exact-GA runs.*

## Results at a glance

Mean gap (%) at an equal exact-solve budget, by network and number of damaged segments, measured against the certified
optimum where one exists (24 instances) and otherwise against the best loss of any run, and the share of runs that
attained the certified optimum (Table III of the paper; lower gap is better, best in bold):

| Method | SF 10 | SF 14 | AN 20 | AN 40 | CH 20 | CH 40 | Optimum reached (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Separable model, WSPT rule | 5.22 | 19.0 | 0.681 | 18.9 | 0.908 | 1.43 | 0.0 |
| Separable model, exact MIP | 5.81 | 21.8 | 0.666 | 20.3 | 0.798 | 1.10 | 0.0 |
| Greedy (Δ per repair day) | 3.00 | 1.10 | 0.266 | 11.8 | 0.417 | 1.04 | 37.5 |
| Greedy + exact SA | 0.216 | 0.116 | 0.237 | 5.97 | 0.409 | 1.02 | 55.1 |
| Exact SA | 1.55 | 0.613 | 4.57 | 25.9 | 5.41 | 16.4 | 3.2 |
| Exact GA, tuned (pop. 10) | 1.30 | 0.602 | 5.34 | 26.5 | 3.53 | 12.0 | 16.3 |
| Exact GA, tuned, greedy-seeded | 0.530 | 0.206 | 0.125 | 8.91 | 0.318 | 0.854 | 45.3 |
| Surrogate-only GA (GNN) | 6.54 | 4.16 | 2.24 | 25.3 | 5.96 | 16.4 | 4.9 |
| XGBoost, fixed ρ | 0.110 | 0.147 | 0.506 | 11.9 | 1.25 | 4.11 | 69.9 |
| GNN, fixed ρ, no fine-tuning | 0.115 | 0.145 | 0.412 | 12.0 | 1.37 | 3.57 | 66.9 |
| **Proposed** | 0.084 | 0.108 | 0.266 | 11.2 | 0.381 | 3.69 | 80.3 |
| **Proposed, greedy-seeded** | **0.021** | **0.064** | **0.028** | **1.59** | **0.026** | **0.098** | **86.5** |

*SF = Sioux Falls, AN = Anaheim, CH = Chicago-Sketch. Means over all runs; optimum reached: 680 runs per stochastic
method, 24 per deterministic method. The notebook regenerates this table from the archived run records.*

**Key findings** (paper, Section V), including the negative ones:

* At an equal number of equilibrium solves, the proposed method beat the tuned exact-evaluation GA on all three networks.
* Its greedy-seeded variant had the lowest mean gap in every column and the best average rank on every network, and
  reached the certified optimum in 86.5 % of the runs on the 24 instances with a certified optimum.
* Without greedy seeding, greedy heuristics outperformed it on the two larger networks.
* At equal wall-clock time it beat the exact GA only on Chicago-Sketch, where one equilibrium solve takes about 1 s.
* Solving the separable approximation to optimality (MIP) was competitive only on Chicago-Sketch.

![Recovery example of the paper](docs/images/recovery_example.png)

*Recovery example (Fig. 1 of the paper; Sioux Falls, n = 10, K = 2, seed 0), as regenerated by the notebook:
(a) excess cost over time, whose area is the resilience loss (gap to the certified optimum in brackets);
(b) crew schedules.*

## Quick start

**Colab:** open `multi-crew-road-network-recovery.ipynb` with the badge above and run all cells. The first cell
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

The notebook downloads the data itself if `download_data.py` was not run. A conda alternative is `environment.yml`.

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

### Two execution modes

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
python -m pytest -q -p no:cacheprovider       # 52 tests: 48 of the research code, 4 of the notebook's figures
```

What was run, where, and with which result (a local run and a Google Colab run of the notebook, the test suite, the
integrity checks): `docs/REPRODUCIBILITY.md`, section *What was verified*, and `reproducibility/verification_run/`.

## Full Reproduction Mode

See `docs/REPRODUCIBILITY.md` and `hpc/README.md`. In short:

```bash
python scripts/download_data.py --all
python scripts/reproduce_all.py --smoke --jobs 4      # orchestration test on tiny profiles (about 10 min)
python scripts/reproduce_all.py --stages all --jobs 28  # the whole study (cluster scale)
```

## Repository layout

```
multi-crew-road-network-recovery.ipynb   research notebook (both modes), saved with the outputs of the
                        verification run (reproducibility/verification_run/)
src/ue_recovery/        research code, final version of the study (see docs/REPRODUCIBILITY.md)
src/ise571_repro/       reproducibility layer: data download, archive access, table regeneration, demonstration runs,
                        figures of the notebook (figures.py)
scripts/                research pipeline scripts + download_data.py, reproduce_all.py, verify_repository.py,
                        verify_manuscript_numbers.py
tests/                  test suite (pytest)
models/                 trained GNN and XGBoost ensembles of the study, with training records
data/processed/scenarios/  the study's damage scenarios (regenerable from their seeds; checked by the notebook)
data/reference/         exact state tables and certified optima of the Sioux Falls instances (n <= 14)
data/tntp_files.sha256.csv  expected size and SHA-256 of every raw TNTP file (data are downloaded, not shipped)
data_v2/cost_model/     measured run costs used only for load balancing of the job array
hpc_results/            archived outputs of the HPC study (see hpc_results/README.md)
reproducibility/        values printed in the manuscript (test expectations) and the verification run's record
docs/                   methodology, pre-registration, revision report, reproducibility notes, README figures
hpc/                    generic SLURM template for Full Reproduction Mode
requirements.txt, environment.yml   pinned software versions (pip, conda)
MANIFEST.sha256.csv     SHA-256 of every file of the repository
CITATION.cff, LICENSE   how to cite; MIT License
```

## What is not included, and why

* raw and processed TNTP data (network files, equilibrium-labelled surrogate datasets, oracle caches): no
  redistribution right; downloaded or regenerated by the code;
* per-generation run logs of the campaign (the per-run records and the binned controller traces are included);
* the campaign's cluster job scripts and per-job environment records (they contain cluster-specific settings; a
  summary of the software and hardware is in `hpc_results/environment/`);
* the campaign's two-package orchestration (`consolidate_v1_cache.py`, `compare_versions.py`, `verify_package.py`
  and the campaign notebooks) and the first campaign's analysis script (`analyze_v1.py`, with its plotting module),
  which a single repository does not need; `scripts/reproduce_all.py` runs the same research scripts with the same
  arguments.

## Citation and license

If you use this code, the models or the archived results, please cite the paper (also in `CITATION.cff`):

> M. S. Mahmud, S. I. Saad, and A. I. M. J. Islam, "Adaptive surrogate-assisted memetic search for multi-crew road
> recovery under user equilibrium," ISE 571 term paper, Dept. of Industrial and Systems Engineering, King Fahd
> University of Petroleum and Minerals, Dhahran, Saudi Arabia, 2026. [Online]. Available:
> https://github.com/Md-Shoaib-Mahmud/multi-crew-road-network-recovery

and, for the networks, the Transportation Networks for Research repository. Code, models and archived results: MIT
License (`LICENSE`). The TNTP data are not covered by this license.

Generative AI (Anthropic Claude) was used to assist with developing the code and analysis scripts and with this
documentation; the authors reviewed and verified the content and are responsible for it.
