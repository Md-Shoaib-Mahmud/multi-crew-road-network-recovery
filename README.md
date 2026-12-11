# Adaptive Surrogate-Assisted Memetic Search for Multi-Crew Road Recovery under User Equilibrium

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Md-Shoaib-Mahmud/multi-crew-road-network-recovery/blob/main/multi-crew-road-network-recovery.ipynb)

**Md Shoaib Mahmud, Salman Ibrahim Saad, A I M Johurul Islam** · Department of Industrial and Systems Engineering,
King Fahd University of Petroleum and Minerals, Dhahran, Saudi Arabia · Term project of ISE 571 *Heuristic Search
Methods*, 2026

Code, trained models, archived results and the research notebook of the term paper of the same title.

## Quick start

**Google Colab (nothing to install):**

1. Open the notebook with the badge above. Running it needs a Google account; no GitHub account, token, upload or
   Drive mount is needed.
2. Choose *Runtime › Run all*. The default Demonstration Mode clones this repository, installs the pinned packages
   and downloads the public network data (3.9 MB) itself. A run takes about 10–12 minutes.
3. If the setup cell (Section 1.2) asks for a restart (it replaced packages that Colab had already loaded),
   choose *Runtime › Restart session* and then *Run all* again.

The notebook opens with a *Start here* table that links the setup, the main results and the verification. Every check
states its outcome first, as ✓ or ✗.

**Locally (Python 3.12; verified on Windows 11):**

```bash
git clone https://github.com/Md-Shoaib-Mahmud/multi-crew-road-network-recovery.git
cd multi-crew-road-network-recovery
python -m pip install -r requirements.txt        # CPU build of PyTorch; no GPU needed
python -m pip install jupyterlab                 # or any other Jupyter front end
jupyter lab multi-crew-road-network-recovery.ipynb
```

The notebook is the file `multi-crew-road-network-recovery.ipynb` in the repository root, the only maintained copy.
It downloads the data itself (or run `python scripts/download_data.py` first); `environment.yml` is a conda
alternative to `requirements.txt`.

**Contents:** [Overview](#overview) · [Main results](#main-results) · [Data](#data) · [Verification](#verification) ·
[Repository layout](#repository-layout) · [Citation and license](#citation-and-license) ·
[Use of generative AI](#use-of-generative-ai)

## Overview

After a disaster, K crews repair the damaged road segments of a network. The order of the repairs determines how much
extra travel delay road users accumulate until the network is restored, and valuing one repair schedule requires a
user-equilibrium traffic assignment for every intermediate network state. The proposed method is a memetic genetic
algorithm in which a deep ensemble of graph neural networks pre-screens the offspring: only a share ρ of them is solved
exactly, and ρ adapts to how well the surrogate currently ranks the schedules. The study compares 19 methods
in **23,314 runs on 72 instances** of the Sioux Falls, Anaheim and Chicago-Sketch networks, with pre-specified
statistical tests.

![Stages of the study and what the notebook does with each of them](docs/images/workflow.png)

*Stages of the study and what the notebook does with each of them; the colours are the notebook's provenance tags
(Figure 5.1 of the notebook).*

<details>
<summary><b>Method and experimental design</b></summary>

* **Problem.** The upper level assigns the damaged segments to the crews and orders them. The lower level is the
  Beckmann user equilibrium with BPR link costs, solved for every network state; the cost of a state is the total
  system travel time plus a penalty for every trip that cannot be served. A schedule is valued by its resilience
  loss: the excess cost over the intact network, accumulated over time until the last repair is complete.
* **Proposed method.** Memetic GA (order and crew crossover; swap, insert and reassign mutation; simulated-annealing
  refinement of the best schedules). A deep ensemble of five graph neural networks predicts the loss of every
  offspring; a share chosen by a lower confidence bound, plus random audits, is evaluated exactly, and ρ
  (start 0.3, bounds 0.1–0.6) adapts to the measured rank agreement and the ensemble spread. A greedy-seeded variant
  adds the greedy schedule to the initial population.
* **Design.** Equal budgets of exact solves per instance size, 10–30 seeds per instance, certified optima for 24
  instances, stratified signed-rank tests and bootstrap probabilities of superiority with Holm adjustment, and an
  equal wall-clock comparison. The notebook states the model, Eqs. (1)–(7) and Algorithm 1 in full.

| Network | Nodes / links | Damaged segments n | Crews K | Instances | Seeds | Budget B (exact solves) | Time per exact solve |
|---|---|---|---|---|---|---|---|
| Sioux Falls | 24 / 76 | 10, 14 | 1–4 | 32 | 30 | 400, 2000 | 6.3 ms |
| Anaheim | 416 / 914 | 20, 40 | 1–4 | 32 | 20 | 2000, 4000 | 16.6 ms |
| Chicago-Sketch | 933 / 2950 | 20, 40 | 2, 4 | 8 | 10 | 1600, 3200 | 990 ms |

*Table II of the paper. Time per exact solve: median over the exact-GA runs.*

</details>

## Main results

Findings of the paper (Section V), including the negative ones:

* At an equal number of equilibrium solves, the proposed method beat the tuned exact-evaluation GA on all three
  networks.
* Its greedy-seeded variant had the lowest mean gap in every column and the best average rank on every network, and
  reached the certified optimum in 86.5 % of its runs on the 24 instances with a certified optimum.
* Without greedy seeding, greedy heuristics outperformed it on the two larger networks.
* At equal wall-clock time it beat the exact GA only on Chicago-Sketch, where one equilibrium solve takes about 1 s.

![Recovery example of the paper](docs/images/recovery_example.png)

*Recovery example (Fig. 1 of the paper; Sioux Falls, n = 10, K = 2, seed 0), as regenerated by the notebook:
(a) excess cost over time, whose area is the resilience loss (gap to the certified optimum in brackets);
(b) crew schedules.*

<details>
<summary><b>Mean gap of every method at an equal exact-solve budget (Table III of the paper)</b></summary>

Mean gap (%) by network and number of damaged segments n, measured against the certified optimum where one exists and
otherwise against the best loss of any run, and the share of runs that reached the certified optimum (lower gap is
better; best value in bold):

| Method | Sioux Falls<br>n = 10 | Sioux Falls<br>n = 14 | Anaheim<br>n = 20 | Anaheim<br>n = 40 | Chicago-Sketch<br>n = 20 | Chicago-Sketch<br>n = 40 | Optimum<br>reached (%) |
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

*Means over all runs; optimum reached: share of the runs on the 24 instances with a certified optimum (680 runs per
stochastic method, 24 per deterministic method). The notebook regenerates this table from the archived run records
(Tables 8.3–8.4) and checks every value against the paper.*

</details>

## Data

The networks come from *Transportation Networks for Research* (https://github.com/bstabler/TransportationNetworks),
pinned to commit `d1639b4ef218c17928ba573e806ddf8ba5e7ae6d`. The upstream README states that the data are for
academic research only and that the source must be cited; it grants no redistribution right, so the files are **not**
included here. `scripts/download_data.py` and the notebook download them from that commit and accept a file only if
its size and SHA-256 equal the values recorded when the HPC study read it. Details: `data/README.md`.

## Verification

**Modes.** The notebook's default Demonstration Mode re-executes 17 runs of the study and compares each with its
archived record, regenerates the paper's tables and figures from the archived records of all 23,314 runs, and checks
the 345 values printed in the paper; it is **not** a reproduction of the study's statistics. Full Reproduction Mode
(`MODE = "full"` and `FULL_CONFIRM = True`) runs the complete pipeline: about 1,572 core-hours for the runs and about
18.5 core-hours for the certified optima, designed for a cluster (`hpc/README.md`). Every output in the notebook
carries a provenance tag; the notebook explains the tags once, at the top.

```bash
python scripts/verify_repository.py           # every shipped file against MANIFEST.sha256.csv
python scripts/verify_manuscript_numbers.py   # the 345 values printed in the paper, regenerated and compared
python scripts/download_data.py --all         # the test suite also needs the Braess network (6 more files, 146 KB)
python -m pytest -q -p no:cacheprovider       # test suite of the research code and the notebook layer
python scripts/reproduce_all.py --smoke --jobs 4         # Full Reproduction Mode on tiny profiles (about 10 min)
python scripts/reproduce_all.py --stages all --jobs 28   # the whole study (cluster scale)
```

What was run, where, and with which result (a local and a Google Colab run of the notebook, the test suite, the
integrity checks): `docs/REPRODUCIBILITY.md` and `reproducibility/verification_run/`.

## Repository layout

**Used by the notebook in Demonstration Mode**

```
multi-crew-road-network-recovery.ipynb   the research notebook, saved with the outputs of its verification run
src/ue_recovery/        research code of the study (final version)
src/ise571_repro/       notebook layer: data download, archive access, re-execution, tables, figures, layout
models/                 trained GNN and XGBoost ensembles of the study, with training records
data/                   damage scenarios, exact reference tables, checksums of the raw TNTP files (downloaded)
hpc_results/            archived outputs of the HPC study (see hpc_results/README.md)
reproducibility/        values printed in the paper and the record of the verification run
requirements.txt        pinned package versions (environment.yml: the same for conda)
MANIFEST.sha256.csv     SHA-256 of every file of the repository
```

**For full reproduction, testing and provenance**

```
scripts/                pipeline scripts, reproduce_all.py, download_data.py and the verification scripts
tests/                  test suite (pytest)
hpc/                    SLURM template for Full Reproduction Mode
data_v2/cost_model/     measured run costs, used only for load balancing of the job array
docs/                   methodology, pre-registration, revision report, reproducibility notes, README figures
CITATION.cff, LICENSE   how to cite; MIT License
```

<details>
<summary><b>What is not included, and why</b></summary>

* Raw and processed TNTP data (network files, equilibrium-labelled surrogate datasets, oracle caches): no
  redistribution right; downloaded or regenerated by the code.
* Per-generation run logs of the campaign (the per-run records and the binned controller traces are included).
* The campaign's cluster job scripts and per-job environment records, which contain cluster-specific settings; a
  summary of the software and hardware is in `hpc_results/environment/`.
* The campaign's two-package orchestration and the first campaign's analysis script, which a single repository does
  not need; `scripts/reproduce_all.py` runs the same research scripts with the same arguments.

</details>

## Citation and license

If you use this code, the models or the archived results, please cite the paper (also in `CITATION.cff`):

> M. S. Mahmud, S. I. Saad, and A. I. M. J. Islam, "Adaptive surrogate-assisted memetic search for multi-crew road
> recovery under user equilibrium," ISE 571 term paper, Dept. of Industrial and Systems Engineering, King Fahd
> University of Petroleum and Minerals, Dhahran, Saudi Arabia, 2026. [Online]. Available:
> https://github.com/Md-Shoaib-Mahmud/multi-crew-road-network-recovery

and, for the networks, the Transportation Networks for Research repository. Code, models and archived results: MIT
License (`LICENSE`). The TNTP data are not covered by this license.

## Use of generative AI

The authors used Anthropic's Claude, a generative AI assistant, for coding assistance (the research code, the analysis
and verification scripts, the tests, the figure functions and the notebook), for grammar enhancement and proofreading,
and for drafting and revising this documentation, the text of the notebook and parts of the text of the paper. The
authors reviewed all assisted code and text. The code and results were validated by the unit tests in `tests/`, by
re-executing archived runs, which reproduced their records, and by regenerating every value reported in the paper from
the archived results (`reproducibility/verification_run/`). The authors are responsible for the formulation,
experiments and interpretation.
