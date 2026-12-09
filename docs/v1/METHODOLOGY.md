# Methodology and design decisions — Idea 2

> **Package note (ISE571_HPC_Research_Package).** This document was written for the original project folder. In this
> package, `results/...` of the core run is shipped read-only as `docs/prior_core_results/...` (analysis, surrogate,
> evaluation, environment), the reference tables as `data/reference/`, and every new result is written to
> `outputs/results/...`. `results/runs/_superseded/` is not shipped. Section 11 (added) documents the HPC completion
> of the design (`full` profile).

*Uncertainty-aware GNN-surrogate-assisted adaptive memetic algorithm for multi-crew road-network recovery
scheduling under user equilibrium* (ISE 571 term project, idea document `TErm Project Ideas.md`, section 4).

The evidence labels of the idea document are kept: **[Verified]** = checked on a source; **[Inference]** = reasoned;
**[Hypothesis]** = a claim the experiments test; **[Not verified]**. This report documents what was implemented and
why, and lists every deviation from the idea document (§10). It contains no result interpretation.

## 1. Problem (idea section C)

**Data.** Directed network (N, A) with BPR link costs; OD demand; damaged jobs j = 1..n (physical road segments) with
residual capacity r_j ∈ {0, 0.25, 0.5, 0.75} and repair duration p_j (days); K identical crews.

**Decision.** Assign every job to one crew and order each crew's jobs: a permutation split into K crew lists.
Crews start at t = 0 and work without deliberate idle time. Crew travel between sites is not modelled, as in the
idea's formulation, where the crew lists alone fix the completion times C_j.

**Objective (resilience loss).**

    RL = Σ_{i=1..m} ( TSTT(S_{i−1}) − TSTT_0 ) · (t_i − t_{i−1})

Here 0 = t_0 < t_1 < … < t_m are the distinct completion times and S_i is the set of jobs repaired by t_i. Jobs that
finish at the same time change the state together. TSTT(S) is the total system travel time of the static
deterministic user equilibrium (Beckmann program) with the jobs outside S still damaged, plus the unserved-demand
penalty (§3, #3). TSTT(S) depends only on the set S, never on the order, so exact values are cached by bitmask
(idea E). Units: TSTT per assignment period (converted to vehicle-hours); durations in days.

**Constraints.** Each job is repaired once by one crew, crews do not overlap jobs, user equilibrium holds at the lower
level, and disconnected demand is penalised. The problem is a bi-level combinatorial schedule with an expensive
black-box lower level. It contains identical-parallel-machine scheduling, hence the NP-hardness argument of the
idea [Inference].

## 2. Lower level: the exact oracle

| Element | Choice | Justification |
|---|---|---|
| Solver | Path-based gradient projection with column generation (Jayakrishnan et al. 1994), numba | Reaches gap 1e-8 in 0.02–4 s; the Frank–Wolfe family stalls (Sioux Falls: 55k BFW iterations for 1e-8). |
| Cross-check solver | Frank–Wolfe, conjugate FW and bi-conjugate FW (Mitradjieva & Lindberg 2013) with exact line search | Shares only the Dijkstra/AON code with GP; the two agree on damaged states (tests). |
| Convergence measure | Relative gap (Σ x c − Σ d·SP)/Σ x c, computed from shortest paths on the costs of the returned flows | Solver-independent certificate. |
| Target gap, optimisation runs (`oracle_tol`) | 1e-8 (Sioux Falls); 1e-6 (Anaheim, Chicago-Sketch); intact baselines always 1e-8 | At 1e-8 the TSTT error is ~1e-7 relative (validated against the best-known flows). At 1e-6 the TSTT of damaged Anaheim states differs from the 1e-8 value by a median of 2.7e-6 and at most 2.3e-5 (24 test states), and solves are 4× faster. Chicago's error against the best-known flows is 1.4e-6. Differences in resilience loss below ~0.1 % are therefore within the solver noise on Anaheim and Chicago-Sketch. |
| Target gap, surrogate labels (`label_tol`) | 1e-8 (Sioux Falls, Anaheim); 1e-6 (Chicago-Sketch) | Labels are generated once, so the tighter gap is affordable except on Chicago-Sketch. |
| Acceptance policy | One retry with 5× iterations; a gap in (tol, 1e-5] is accepted and counted (`n_unconverged`); a larger gap raises | One rule (`ExactOracle.solve_checked`) for oracle states and labels; nothing is accepted silently. |
| Validation | Braess analytic solution; best-known solutions of three networks | `data/processed/solver_validation.csv` |

## 3. Modelling decisions not fixed by the idea document

| # | Decision | Value | Reason / evidence | Configurable |
|---|---|---|---|---|
| 1 | Repair job | Physical segment (both directions) | An earthquake-damaged road or bridge closes both directions. | `job_unit` |
| 2 | Damage generator | Random and spatially clustered (distance decay) | Idea H: "seeded random and spatially clustered". Stylised, not a calibrated seismic model. | `ScenarioConfig` |
| 3 | Unserved-demand penalty | 50 × max intact free-flow OD time per trip per day | 5× made reconnecting an isolated zone increase the objective (dataset report §5). | `penalty_factor` |
| 4 | Sioux Falls damage cap | n ≤ 14 of 38 segments | With up to 20 damaged segments, BPR extrapolation reached 7.2 × 10^4 × TSTT_0 (`data/processed/_diagnostics/`). | `train_n_range`, `test_sizes` |
| 5 | Chicago-Sketch demand | Original trip table | Doubled demand (README recommendation for algorithm testing): 40–180 s per exact solve on damaged states. | `demand_multiplier` |
| 6 | Instance sizes | Sioux Falls n ∈ {10, 14}; Anaheim n ∈ {20, 40}; Chicago-Sketch n ∈ {20, 40} (core: 20 only) | Idea I: "10–40 damaged links". | `config.py`, `plans.py` |
| 7 | Crew counts | Core: Sioux Falls K ∈ {1, 2, 4}, Anaheim {2, 4}, Chicago-Sketch {2}. Full: Sioux Falls and Anaheim {1, 2, 3, 4}, Chicago-Sketch {2, 4} | Idea I: "1–4 crews"; K = 3 is omitted in core (compute limit, §10). | `plans.py` |
| 8 | Generalized cost | Route choice by the README's generalized cost; objective counts travel time only | README weights; the idea specifies TSTT. | network specs |

## 4. Surrogate (idea E, "Role of GNN")

**Target split.** The penalty term is computed exactly from connectivity, a cheap all-or-nothing loading. The
surrogate learns only the congestion part, y(S) = (TSTT_served(S) − TSTT_0)/TSTT_0, and predicts
Δ̂(S) = TSTT_0·ŷ(S) + penalty·unmet(S). This removes the error source the idea flags ("surrogate error grows when
damage disconnects the network") [design choice].

**Inputs.** All inputs are available without solving an equilibrium:
* static node and link attributes, plus intact-network UE volume/capacity (solved once per network);
* per state: residual capacity, damaged/closed flags, the free-flow AON loading of the damaged network, and global
  descriptors (unmet share, change of free-flow shortest-path cost, flow-weighted lost capacity, open/closed job
  shares).

**Model.** Edge-centric message passing with node, link and global (virtual-node) updates, written in pure PyTorch.
Read-out is a mean of per-link embeddings plus node and global embeddings, with an auxiliary per-link
volume/capacity head. The target is transformed as z = asinh(y / s_y), which compresses the heavy upper tail.

**Uncertainty.** A deep ensemble of M = 5 independently initialised members. A schedule's prediction is computed per
member (Σ dt·Δ̂_m), so its standard deviation σ accounts for the correlation between the states of a schedule.
States already in the run's exact archive use their exact value (cache-aware surrogate).

**Transfer.** One model per network is trained on the training scenarios and reused for every test scenario of that
network without retraining, as the idea requires **[Hypothesis: the transfer holds; tested by the test-scenario
metrics in `results/surrogate/`]**. The test scenarios are disjoint from the training scenarios. A *state* is fully
described by its remaining damaged (segment, residual) set, so a few test states coincide with training states,
mostly those with one or two damaged segments left. The metrics are therefore also reported for the test states whose
configuration never occurs in training (subset `config_unseen_in_train`; counts in `results/surrogate/*_train_info.json`).

**Architecture selection** (`scripts/select_gnn.py`). Grid: hidden size ∈ {32, 64} × layers ∈ {3, 4}, two seeds each,
scored by mean validation z-MSE. Rule fixed in advance: the cheapest configuration (CPU inference per state,
`results/surrogate/gnn_cpu_cost.csv`, measured on training states) within 5 % of the best. Chosen: Sioux Falls 64/3,
Anaheim 32/3, Chicago-Sketch 64/3 (`models/<network>_gnn_config.json`). Caveat: the grid used the default training
settings (auxiliary weight 0.3, patience 20, no minimum epochs). On Anaheim those settings make some members stall on a
validation plateau (see below), so the larger Anaheim configurations may be under-estimated.

**Training.** Training scenarios only; early stopping on validation *scenarios*; test scenarios never used for
training or selection. AdamW, learning rate 2e-3 with cosine decay over 150 epochs (80 on Chicago-Sketch, also for
its selection grid), batch 64 (Sioux Falls), 32 (Anaheim) or 16 (Chicago-Sketch). Auxiliary link-flow loss weight 0.3
and early-stopping patience 20, except Anaheim. With those settings 4 of 5 Anaheim members fitted the training states
(z-MSE ≈ 0.1) but stalled near validation z-MSE 0.5. Longer training alone did not help (min. 100 epochs: 0.57 and
0.51), and neither did weight decay 1e-2 or batch 128. Auxiliary weight 1.0 did (0.076 and 0.365 on two of the
failing seeds; `logs/diag_an*.log`). Anaheim therefore uses auxiliary weight 1.0, no early stopping before epoch 100,
and patience 50. Every decision used validation scenarios only. The superseded ensemble is kept in
`models/_superseded/` for audit.

**Convergence rule** (`GNNEnsemble.repair_outliers`). A member whose best validation z-MSE exceeds 3 × the ensemble
median is retrained from a new random initialisation (at most 3 attempts; the best attempt is kept). Anaheim member 2
stalled at 0.497 (median 0.047) and was retrained twice: 0.397, then 0.140 (`results/surrogate/Anaheim_train_info.json`).
The Sioux Falls and Chicago-Sketch ensembles were trained before the rule was added to the code. It was verified
afterwards from their training histories: the largest member is 1.12 × and 1.09 × the median, so no retraining was due.
Final member validation z-MSE:

| Network | Members |
|---|---|
| Sioux Falls | 0.153, 0.128, 0.137, 0.130, 0.144 |
| Anaheim | 0.042, 0.043, 0.140, 0.047, 0.066 |
| Chicago-Sketch | 0.056, 0.075, 0.066, 0.069, 0.076 |

**Online adaptation** (idea E: "exact results are cached and used to fine-tune the surrogate online"). Message-passing
bodies stay frozen. Whenever at least 25 new exact states have accumulated, the last linear layer of every member is
refitted in closed form. The fit is a ridge regression shrunk towards the member's pre-trained weights, on the run's
exact states (all new ones plus a random sample of older ones, at most 512 in total) and an equal number of replayed
training-split embeddings. This is cheap (milliseconds), deterministic and keeps the members distinct. The tree model
adds 40 boosting rounds on the same kind of sample.

**Comparators.**
* XGBoost ensemble (5 boosters, row/column subsampling) on residual capacity per eligible segment plus global features.
  Same target and fine-tuning interface. This is the "Bosch-style" tree-model surrogate. Bosch et al. 2026 use
  NSGA-II with lower-bound pruning, which is **not** reproduced here; only the model family is.
* Ridge regression on the global features only, as an accuracy reference.

## 5. Search (idea E, "Primary metaheuristic")

**Memetic GA.**
* Encoding: crew-split permutation (perm, assign).
* Variation: OX crossover (PMX available) with job-wise uniform crossover of assign; swap, insert and crew-reassign
  mutations.
* Selection and replacement: binary tournament; (μ+λ) replacement, keeping unique schedules only.
* Local search: SA on the two best individuals every generation, 8 steps. Each step samples 3 neighbours, evaluates
  them together and moves to the best of the 3 with Metropolis acceptance, so a local search makes 24 neighbour
  evaluations. Relative temperature 0.02 → 0.002. In the surrogate modes, neighbours are scored by the surrogate.
* Defaults: population 20, candidate pool 40, p_c = 0.9, p_m = 0.4.
* Initial population: two rule seeds (flow-ratio, SPT) plus seeded random individuals, identical for every method and
  seed (common random numbers).

**Evaluation modes.**

| Mode | Use | Exact evaluations |
|---|---|---|
| `exact` | Reference GA (idea E: "GA with exact user equilibrium plus a state cache") | every candidate |
| `adaptive` | **Proposed** | share ρ_g of the candidate pool, chosen by LCB μ − βσ plus a random audit sample (20 % of the share) |
| `fixed` | Ablation / fixed-ρ sweep (E2, E3) | constant ρ; in E1 it runs without fine-tuning (`ga_gnn_fixed_noft`) |
| `random` | Ablation: does the surrogate ranking matter? | constant ρ, uniform choice (everything else as `fixed`) |
| `surrogate_only` | Fixed-surrogate GA, Madadi & de Almeida Correia 2024 style; 150 generations (Sioux Falls, Chicago-Sketch), 50 on Anaheim\* | none in the loop; final exact re-check of the top 5 |

Only exactly evaluated schedules enter the population in the first four modes, so every returned schedule is
exact-verified.

\* Compute limit. On Anaheim, 150 surrogate-only generations predicted 70–86k states (~1 h per run at ~40 ms per
5-member prediction under load). For comparison, the adaptive GA on Anaheim used 25–86 generations at n = 40
(median 48) and 47–560 at n = 20 (median 267) before its exact budget was spent. The 50-generation cap is therefore
comparable at n = 40 but well below the adaptive GA's generation count at n = 20. The six Anaheim runs made with 150
generations before this change are kept in `results/runs/_superseded/` and are excluded from the analysis.

**Adaptive evolution-control rule** (idea E: "ρ adapts to measured rank agreement (Kendall τ) and to ensemble
variance, within [ρ_min, ρ_max]"). Once per generation:

    τ_g    = Kendall τ_b(μ, f) over the candidates evaluated exactly in g      (out-of-sample: μ predicted before f)
    τ̄_g    = 0.7 τ̄_{g−1} + 0.3 τ_g
    u_g    = median_i σ_i / (IQR(μ)/1.349)                                     (disagreement vs spread of candidates)
    r_g    = 0.5 (1 − max(τ̄_g, 0)) + 0.5 min(1, u_g)                            (unreliability ∈ [0, 1])
    ρ_g+1  = clip(0.5 ρ_g + 0.5 [ρ_min + (ρ_max − ρ_min) r_g], ρ_min, ρ_max),   ρ_min = 0.1, ρ_max = 0.6, ρ_0 = 0.3

* **Signal:** rank agreement and ensemble disagreement.
* **Parameter controlled:** ρ, the share of the candidate pool evaluated exactly.
* **Update rule:** the smoothed mapping above (a continuous weighting of τ, not a τ threshold; see §10).
* **Bounds:** [ρ_min, ρ_max].

This is the "adaptive version" required by the course (L8 p. 17), compared with fixed ρ at equal exact-solve budgets
(E3 sweep) and at equal wall-clock (E4).

**Initialisation.** The surrogate modes evaluate exactly the rule seeds plus a share of the random initial
individuals. The share is the current ρ: ρ_0 = 0.3 in `adaptive`, ρ_fixed in `fixed` and `random`. The individuals are
chosen by LCB ranking (`random` mode: uniformly), rounded up, with no audit sample.

**Budget.** A schedule is evaluated exactly only if its unsolved states fit into the remaining exact-solve budget, so
n_exact ≤ B always holds.

**Stopping.** A run stops at the first of:
* the exact-solve budget B is reached;
* a requested schedule no longer fits into the remaining budget (so a run can end slightly below B);
* a time limit (E4);
* 100 generations without a new exact state and without improvement.

## 6. Baselines (idea E, I)

| Method | Description | Status |
|---|---|---|
| Exact GA | Same memetic GA, exact evaluation with the state cache | implemented |
| SA (exact) | Course algorithm; same neighbourhood; cooling per move in 2,000-move cycles (independent of the budget) | implemented |
| Greedy ΔTSTT | Repeatedly add the job with the largest immediate TSTT reduction, then list-schedule (n(n+1)/2 exact states) | implemented |
| Greedy ratio | Same, reduction per repair day | implemented |
| Betweenness ranking | Free-flow-weighted edge betweenness of the intact network | implemented |
| Flow, flow-ratio, SPT, closed-first rules | Priority rules with the list-scheduling decoder | implemented |
| Fixed-surrogate GA (Madadi-style) | GNN fitness only, final exact re-check | implemented |
| Tree-model surrogate GA (Bosch-style model) | XGBoost ensemble with fixed ρ, no adaptation | implemented |
| Gokalp et al. 2021 bidirectional heuristic | Idea E: "if it can be re-implemented (no public code found) [Not verified]" | **not implemented**: the algorithm could not be verified from an accessible source, and reconstructing it from memory would not be faithful |

**Certified optima** (small instances): all 2^n states are solved. One crew uses DP over subsets. K crews with n ≤ 10
use full enumeration of the no-idle schedule space (every permutation cut into ≤ K crew sequences). This is exact for
any objective; list-scheduling enumeration is kept as a cross-check, valid when the objective is monotone. Both are
verified against brute force in tests. The stored optimum is the value of the stored optimal schedule as evaluated by
the schedule evaluator.

## 7. Experimental design (idea I)

| Exp. | Question | Instances | Methods | Seeds (core) | Budget |
|---|---|---|---|---|---|
| E1 | Main comparison | All test scenarios with the crew sets of §3 #7; Chicago-Sketch: n = 20 only | Rules, greedy, SA, exact GA, fixed-surrogate GA, tree GA, fixed-ρ GNN GA without fine-tuning, proposed. Chicago-Sketch only: flow-ratio and betweenness rules, exact GA, fixed-surrogate GA, proposed | 10 (SF) / 3 (Anaheim) / 3 (Chicago) | B (equal) |
| E2 | Ablations | Sioux Falls n = 14 (4 scenarios); Anaheim n = 40 (2 of the 4 scenarios); K = 2 | Proposed and: no fine-tuning, no uncertainty, no local search, fixed ρ, random pre-screen, XGBoost in the proposed control, exact GA with and without LS | 10 / 3 | B |
| E3 | Parameter study | Sioux Falls n = 14, 2 scenarios, K = 2 | One factor at a time: population, pool, p_m, p_c, ρ bounds, τ weight, β, ensemble size, fine-tuning trigger; fixed-ρ sweep; exact-GA population | 5 | B |
| E4 | Equal wall-clock | Sioux Falls n = 14 (4 scenarios); Anaheim n = 40 (2 of the 4); K = 2 | Exact GA, SA, fixed ρ (with fine-tuning), proposed | 10 / 3 | time limit |
| E5 | Best-known references | Sioux Falls n = 14 (all crew counts, including K = 1, which also has a certified optimum); all Anaheim instances | Exact GA, 4 × B (Sioux Falls), 3 × B (Anaheim) | 3 / 1 | 3–4 B |

**Budgets B** (distinct exact states):

| Instance | B |
|---|---|
| Sioux Falls n = 10 | 400 |
| Sioux Falls n = 14 | 2,000 |
| Anaheim n = 20 | 2,000 |
| Anaheim n = 40 | 4,000 |
| Chicago-Sketch n = 20 | 1,600 |
| Chicago-Sketch n = 40 | 3,200 |

Share of B spent by the exact GA's initial population (measured, E1):

| Instances | Share of B |
|---|---|
| Sioux Falls n = 14 | 0.09–0.12 |
| Anaheim | 0.16–0.19 |
| Chicago-Sketch | 0.21–0.22 |
| Sioux Falls n = 10 | 0.20–0.38 (its whole state space has only 1,023 states) |

Anytime traces record each improvement against exact solves and total seconds, so results at smaller budgets are read
from the same runs (no method uses B to steer its search).

**E4 protocol (equal wall-clock).** The E4 batch starts from an *empty* equilibrium cache (`results/oracle_cache_e4/`):
* Every recorded solve was timed live inside that batch.
* The batch ran with no other workload from this project, as single-threaded workers on the 6 physical cores.
* Within a worker, later runs of the same scenario reuse the batch's cache and are charged the recorded times.
* A run stops when overhead + charged solve seconds reach the time limit (Sioux Falls n = 14: 60 s; Anaheim n = 40:
  600 s).
* E4 runs of the exact methods made earlier under heavy load are kept in `results/runs/_superseded/` and are not used.

**Cost accounting.**
* An exact state costs its recorded solve time. A shared cache per scenario saves computer time only: each run keeps
  its own archive and pays for every state it uses that it has not itself paid for.
* Overhead (GA, surrogate features, inference, fine-tuning) is measured wall-clock in single-threaded workers.
* Constructive baselines are charged only for the equilibrium solves of their construction.

**Metrics** (idea I):
* exact resilience loss (and in vehicle-hour-days);
* gap to the certified optimum or best-known value;
* exact solves and charged/total seconds;
* surrogate accuracy (R², median relative error, within-scenario Kendall τ, ±2σ coverage; state- and schedule-level)
  and in-run τ, ρ, u traces;
* unmet-demand trip-days and the congestion vs penalty split of RL;
* exact solves to reach 5 %, 1 % and 0.1 % gaps (time-to-target, with reach rates).

**Statistics** (idea I: "Wilcoxon and Friedman tests; effect sizes"):
* per instance: Wilcoxon signed-rank paired by seed (common random numbers), with matched-pairs rank-biserial r and
  Vargha–Delaney A12;
* across instances: Wilcoxon on instance medians with Holm correction; Friedman test with average ranks and the
  Nemenyi critical difference.

## 8. Mapping idea → code

| Idea element | Code |
|---|---|
| Network, BPR, OD, TNTP benchmark (H) | `tntp.py`, `network.py` |
| UE by Frank–Wolfe (C) | `ue.py` (FW/CFW/BFW), `ue_gp.py` (GP oracle) |
| Damaged links, durations, crews (C) | `scenarios.py`, `objective.py` |
| Resilience-loss objective, state cache (C, E) | `objective.py` (`schedule_events`, `events_of`, `ExactOracle`, `RunArchive`) |
| GNN surrogate, transfer, ensemble variance (E) | `features.py`, `gnn.py`, `surrogate.py`, `datagen.py`, `scripts/select_gnn.py`, `scripts/train_surrogates.py` |
| Memetic GA with SA local search (E) | `ga.py`, `sa.py` |
| Adaptive evolution control, online fine-tuning (E) | `ga.py` (`_update_rho`, `_select_exact`), `surrogate.py` (`fine_tune`), `gnn.py` (`fine_tune_heads`) |
| Baselines (E) | `heuristics.py`, `tree_surrogate.py`, `experiments.py` (`METHODS`) |
| Experiments, metrics, statistics (I) | `plans.py`, `experiments.py`, `analysis.py`, `plots.py`, `scripts/*.py` |
| Certified references | `exact.py`, `scripts/exact_reference.py` |

## 9. Known limitations (stated, not resolved)

* The static BPR user-equilibrium model has no queue spillback, and its travel times grow without bound under
  overload. The Sioux Falls cap (§3) bounds this.
* Damage scenarios and repair durations are synthetic and stylised (dataset report §5).
* Crew travel between sites, precedence between repairs, and crew heterogeneity are not modelled.
* The Gokalp et al. (2021) heuristic is not reproduced. The Bosch et al. (2026) comparison is limited to the
  surrogate model family.
* Wall-clock results depend on the hardware (single-threaded workers on the machine named in `results/environment.json`).

## 10. Deviations from the idea document

| Idea document | Implemented (core profile) | Reason |
|---|---|---|
| "20–30 seeds per scenario" (I) | 10 seeds on Sioux Falls (E1, E2, E4), 5 in E3, 3 on Anaheim and Chicago-Sketch; `full` profile: 30 / 20 / 10 | Compute: one laptop, about one day of runs. The full profile in `plans.py` restores the design. |
| "1–4 crews" (I) | K = 3 not run in core; Anaheim {2, 4}, Chicago-Sketch {2} | Compute |
| "Sioux Falls, then Anaheim, then Chicago-Sketch" with all baselines (I, E) | Chicago-Sketch: n = 20 only, 5 methods (rules, exact GA, fixed-surrogate GA, proposed) | Compute: one exact solve ~2.6 s; each adaptive run ~2.3 h |
| "τ threshold" in the parameter experiments (I) | The rule weights τ continuously (`tau_weight`), and E3 varies that weight; there is no threshold | The smoothed rule needs no threshold |
| Fixed-surrogate GA (Madadi-style) | 150 generations, 50 on Anaheim | Compute (§5 footnote) |
| Gokalp et al. bidirectional heuristic | Not implemented | Not verifiable (§6) |
| Bosch et al. XGBoost + NSGA-II with pruning | XGBoost model family inside the same GA | Isolates the surrogate model (§4) |
| Ablations on Anaheim | 2 of the 4 n = 40 scenarios in E2 and E4 | Compute |

## 11. HPC completion of the design (`full` profile)

*Added for the HPC package. Nothing in this section is a result: the `full` profile has not been run yet.*

The `full` profile in `plans.py` is the publication-scale design of the idea document (section I). It removes the
compute-driven deviations of §10 and leaves the methods, objective, budgets, instances and statistics unchanged.

| Exp. | Instances (test scenarios) | Crews K | Seeds | Runs |
|---|---|---|---|---|
| E1 | Sioux Falls 8 (n = 10, 14); Anaheim 8 (n = 20, 40); Chicago-Sketch 4 (n = 20, 40), all 13 methods on every network | SF, Anaheim 1–4; Chicago 2, 4 | 30 / 20 / 10 | 10,584 |
| E2 | Sioux Falls n = 14 (4); Anaheim n = 40 (all 4) | 2 | 30 / 20 | 1,800 |
| E3 | Sioux Falls n = 14 (2 scenarios), 25 configurations | 2 | 20 | 1,000 |
| E4 | Sioux Falls n = 14 (4); Anaheim n = 40 (4); Chicago-Sketch (4) | 2 | 20 / 10 / 10 | 640 |
| E5 | Sioux Falls n = 14 (4B); Anaheim all (3B); Chicago-Sketch all (2B) | SF, Anaheim 1–4; Chicago 2, 4 | 3 / 3 / 2 | 160 |
| | | | **Total** | **14,184** |

Deterministic methods (rules, greedy) run once per instance (seed 0). Counts are produced by `build_plan("full", ...)`
and checked by `tests/test_hpc.py`.

Two changes to the earlier `full` profile were made when the package was prepared:
1. **Fixed-surrogate GA on Anaheim: 150 generations** (the default on every network). The 50-generation cap of §10 was a
   compute limit of the laptop run; the `core` profile keeps it, so that the core run can be reproduced exactly.
2. **E4 also covers Chicago-Sketch**, the network with the most expensive equilibrium solves, so that the equal
   wall-clock comparison spans the network scale (idea section I). Time limits: 4,800 s for n = 20, which is the
   measured median total time of the exact GA at its budget B = 1,600 in the core run (4,720 s) rounded up
   **[Verified on the core-run data]**; 9,600 s for n = 40, scaled by the budget ratio B(40)/B(20) = 2
   **[Inference]**: the n = 40 time was never measured.

**E4 protocol on the cluster.** E4 runs in its own job array on whole nodes (`--exclusive`), with one single-threaded
worker per requested core, after the main phase of the same invocation and from its own, initially empty cache
(`outputs/results/oracle_cache_e4/`). As in the core run, a run is charged the recorded solve time of every state it
uses, also when the state came from the cache. Wall-clock results therefore depend on the node type: the E4 tasks
should run on identical nodes (the node type of every job is recorded in `outputs/logs/environment/`).

**Engineering changes that do not change what a run computes** (details: `Research_Audit.md`): deterministic grouping
of runs and load-balanced assignment to array tasks (`hpc.py`), resumable logging (a run is skipped if its key is
found in any log file of its scenario), atomic writes of results and caches, duplicate-safe loading in the analysis,
and portable paths (`config.py`). The analysis of the stored core runs with the new loader reproduces the earlier
tables exactly (maximum absolute difference 0).

**Not changed** (these are recommendations of `RESULTS_EVALUATION.md` §12 that would change the methods; they are
outside the established design and not implemented): the control signal of the adaptive rule, uncertainty
calibration, greedy-seeded populations, tuned baselines, a greedy + local-search baseline, additional networks.
