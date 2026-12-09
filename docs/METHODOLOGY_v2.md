# Methodology of the revision (v2): changes relative to v1

The problem, the objective (κ = 50), the equilibrium oracle, the surrogates and the proposed method are **unchanged**
(`docs/v1/METHODOLOGY.md`). This document covers only what the revision adds or corrects. Each change states its
justification and how it was verified.

---

## 1. Why the v1 runs are reused, not repeated

**Why the objective is the same.**
* The objective, budgets, instances, seeds, solver tolerances and every v1 method are unchanged.
* The v1 penalty choice is now justified by data (§4). Changing it would only have made the 14,184 runs incomparable.

**Validity conditions, both verified:**

1. **Same computation.** The v2 code must compute exactly what v1 computed for the unchanged methods.
   * Verified locally on 8 v1 configurations: Sioux Falls, Anaheim and Chicago-Sketch, including the proposed method on
     Anaheim n = 40 with GNN inference, fine-tuning and adaptive control.
   * Each reproduced the v1 schedule, number of exact states and generations exactly.
   * The loss differences were 1.2·10⁻¹⁶ to 3.6·10⁻⁹ relative. They come from the intact-network TSTT₀, which every
     process re-solves and which differs between the laptop and the EPYC cluster.
   * On the cluster this is re-checked by the R0 anchors (`scripts/regression_check.py`).
2. **Same state values.** The consolidated v1 cache keeps one record per state.
   * Duplicate records of the same state solved by different v1 workers agree to the last bit: the maximum disagreement
     over 40.8 million records of 6 scenarios was 0.0.
   * The solver is therefore deterministic, and reusing the cache cannot change a result.

**Cost accounting is unchanged.** Every run pays for every state it uses that it has not paid for itself, at the
recorded solve time. The cache saves computer time only.

The timed experiment R5 starts from its own empty cache, so its solve times are measured live on the exclusive nodes.

---

## 2. Corrections of the analysis

| # | v1 | v2 | Justification / verification |
|---|---|---|---|
| A1 | A run "below" a certified optimum by 10⁻⁹ raised an error; attainment counted only if the gap was ≤ 10⁻¹¹ % | Relative tolerance `CERT_RTOL` = 10⁻⁷ in `references()` and `add_gaps()`; attainment = within 10⁻⁷ | The same schedule is valued about 10⁻⁹ differently on the laptop (where the tables were made) and the cluster. Verified on the 14,184 runs: no false conflict, all 20 certifications kept, attainment of the proposed method 78.5 % (v1 report: 24 %); identical to the independent re-scoring on the exact tables |
| A2 | Certified optima matched by scenario and K | Matched by (scenario, K, **penalty factor**) | Needed for the penalty experiment; an optimum is never used for another objective |
| A3 | Across-instance Wilcoxon on instance medians (cannot reach p < 0.05 with ≤ 5 instances) | **Stratified** signed-rank test across instances (seeds paired); probability of superiority and mean difference with **two-stage bootstrap** CIs; Holm over the pre-registered family | Uses the paired, nested design; numpy/scipy only (statsmodels is not in the cluster environment) |
| A4 | Several penalty factors not allowed in one analysis | Instances keyed by penalty factor | R2 |
| A5 | "K = 1.0" labels; truncated axis label | Integer K; shorter label, wider margin | Cosmetic (v1 assessment §2.8) |

---

## 3. New methods

### 3.1 Stronger and fairer baselines (v1 assessment §2.4 and §8)

| Method | Definition |
|---|---|
| `ga_exact_p10` | The exact GA with population 10: the best exact-GA setting of v1 E3, which halved its mean gap (1.29 % → 0.48 %, p_Holm = 0.002). The tuned configuration is fixed from E3 before any v2 run |
| `ga_exact_p10_gs` | `ga_exact_p10` whose initial population contains the greedy-ratio schedule (list-scheduled for K crews) |
| `greedy_ratio_sa` | The greedy-ratio construction, then exact SA local search from its schedule on the remaining budget. Starting temperature 0.01 instead of 0.05: SA used as local search starts from a good solution (a cooler start avoids walking away from it). R3 tunes SA from random starts as a check |
| `ga_gnn_adaptive_gs` | The proposed method with the greedy-ratio schedule as an additional initial individual (pre-specified hypothesis H4) |

**Fair accounting in all greedy-based variants.** The greedy construction needs n(n+1)/2 exact states (n = 40: 820 of
the budget of 4,000). Those states and the construction time are charged to the run's budget, time and time limit. The
GA and SA accept the run's archive, and their clocks start at the construction (`MemeticGA.run(t0, solve0)`,
`run_sa(archive, t0, solve0)`).

### 3.2 Alternative modelling approaches (professor's feedback)

**Separable approximation.** If repairs did not interact, the extra travel time of a state would be the sum of the
effects of the jobs still damaged, Δ(S) = Σ_{j∉S} w_j, and the resilience loss would be Σ_j w_j C_j. This is the
identical-parallel-machine problem P_K‖Σw_jC_j used in the NP-hardness proof of the formulation.

The weights come from 2n + 1 exact equilibrium states:

    w_j = ½ [ (Δ(∅) − Δ({j}))  +  Δ(J∖{j}) ]
          first-repair benefit    last-repair damage

They are exact when repairs do not interact (verified in `tests/test_v2.py`).

**Two solution methods on the same model:**

| Method | How it solves the separable model |
|---|---|
| `rule_wspt_ue` | Smith's rule (descending w/p), list-scheduled. Optimal for one crew |
| `mip_wct_ue` | **Exact** time-indexed MIP solved with HiGHS (`scipy.optimize.milp`), `src/ue_recovery/mip.py` |

The MIP:

    min Σ_j Σ_s w_j (s + p_j) x_js
    s.t. Σ_s x_js = 1                       for every job j
         Σ_j Σ_{s ∈ (t−p_j, t]} x_js ≤ K    for every period t
         x_js ∈ {0, 1}

* Durations are integer days, so the time grid is exact.
* Horizon: ⌈Σp/K⌉ + max p. This is Graham's bound, so no non-delay optimum is lost.
* Negative weights are set to 0: the model forbids idling.
* Verified against brute force on 60 random instances: maximum excess 3·10⁻¹⁶. Instances with 40 jobs are solved to
  proven optimality in 1–3 s.
* The resulting schedule is then evaluated **exactly** under user equilibrium. The MIP is optimal for the approximation
  only.
* Diagnostics recorded per run: MIP status, gap, time, and the error of the approximation |Σw − Δ(∅)| / Δ(∅).

**Why no MPEC is implemented.** A single-level reformulation with equilibrium constraints (Wang & Lo 2010) needs, per
network state:
* destination-based flows with complementarity binaries: about 24 destinations × 76 links ≈ 1,800 binaries on Sioux Falls;
* a piecewise-linear BPR approximation.

A schedule passes through up to n states, so Sioux Falls with n = 14 would need more than 25,000 binaries. Even then,
the result is optimal only for the linearised model. The exact method for this problem class is dynamic programming over
the 2ⁿ states (Gokalp et al. 2021). It is implemented and extended (§5).

The cost of the exact approach is measured and extrapolated (`tab_exact_cost`), which quantifies where exact
optimisation stops being an option.

### 3.3 Control-signal variant (exploratory; v1 assessment §2.7)

`ga_gnn_adaptive_novel` computes the rank agreement τ and the spread u only on candidates with at least one state
outside the run's archive.

Why: in v1, candidates whose states were all archived received exact values from the cache-aware surrogate (σ = 0).
This inflated τ, deflated u, and kept ρ at its lower bound on Sioux Falls.

If no candidate of a generation needs the surrogate, ρ is not updated. With the default signal `"all"`, the code path
is identical to v1 (verified by the regression runs).

---

## 4. The unserved-demand penalty λ = κ · T_max (professor's feedback)

**What λ must do.** Disconnected trips leave the equilibrium, so reconnecting an OD pair can raise the served TSTT. λ
must make every reconnection worth its congestion.

For a repair j that reconnects demand:

    Φ_κ(S + j) ≤ Φ_κ(S)   ⇔   κ ≥ (TSTT(S+j) − TSTT(S)) / (T_max · (unmet(S) − unmet(S+j)))

**Threshold κ\*** = the largest right-hand side over all pairs of exactly solved states (`scripts/lambda_analysis.py`).

Measured locally on the available states (all 2ⁿ states of the 8 Sioux Falls test scenarios, and the v1 caches of
4 Anaheim and Chicago scenarios):

| Scenario | Reconnecting pairs | κ\* |
|---|---|---|
| Sioux Falls R14_s900006 (the only Sioux Falls scenario with disconnection) | 8,192 | **34.4** (median 10.2, p99 29.5) |
| Anaheim R20_s900002 | 44,101 | 0.79 |
| Anaheim R40_s900004 | 56,703 | 0.87 |
| Chicago-Sketch R20_s900000 | 20,967 | 0.72 |

The other scenarios have no unserved demand at all, so λ does not affect them (verified by a connectivity check in the
tests).

**Conclusions:**
* κ = 50 satisfies every scenario, with a margin of 1.45 on the binding one.
* κ = 5 fails, as the formulation states.

**Exact decision sensitivity** (Sioux Falls R14_s900006, one crew, all 16,384 states, dynamic programming per κ):

| κ | 1 | 5 | 10 | 20 | 35 | 50 | 100 | 250 | 1000 |
|---|---|---|---|---|---|---|---|---|---|
| Regret of the κ = 50 optimum (%) | 37.7 | 15.5 | 5.2 | 0.14 | **0** | 0 | 12.8 | 42.3 | 103.5 |
| Penalty share of the optimal loss (%) | 7 | 19 | 20 | 23 | 27 | 35 | 32 | 41 | 73 |

* The optimal schedule is the same for every κ from 35 (≈ κ\*) to 50.
* It shifts towards earlier reconnection beyond that.
* The decision is therefore stable in the range the reconnection argument allows, and the sensitivity outside it is
  real and reported.

**Interpretation.** κ = 50 prices an unserved trip-day at 11.5 h (Sioux Falls), 21.1 h (Anaheim) and 124 h
(Chicago-Sketch):

    λ = 50 · T_max,  with T_max = 0.23 h, 0.42 h and 2.49 h

T_max scaling ties the penalty to the size of each network. The R2 experiment checks whether the comparison of methods
depends on it.

**Braess-type repairs.** Some repairs raise TSTT without changing unmet demand, by up to 0.28 % of the intact TSTT on
Anaheim, far above the solver precision.
* No penalty can remove them; they are a property of user equilibrium.
* They make the no-idle restriction (assumption iv) a modelling choice: a delayed repair could lower the loss.
* They are reported, not hidden.

On the cluster all values are recomputed from every solved state (`reconnection_thresholds.csv`,
`exact_decision_sensitivity.csv`, `rescored_runs.csv.gz`), including the 4 Anaheim n = 20 full tables of R4.

---

## 5. Exact references (R4)

For the 4 Anaheim n = 20 scenarios:
* All 2²⁰ = 1,048,576 states are solved: v1 states are reused, the rest are solved in resumable chunks of 512.
* The certified single-crew optimum is computed by dynamic programming over subsets: exact for any objective.

Effect:
* 4 more certified instances on a second network;
* the stored v1 Anaheim K = 1 runs get exact gaps;
* exact λ sensitivity on two more disconnecting scenarios;
* a measured cost of the exact approach: about 5 core-hours per scenario.

The chunked builder reproduces the shipped Sioux Falls tables bit for bit (verified locally).

K ≥ 2 with n = 20 has no exact method here: full enumeration covers only n ≤ 10, and this is stated, not approximated.

---

## 6. Experiments R0–R5

| Exp. | Instances | K | Methods | Seeds | Runs | Budget / limit |
|---|---|---|---|---|---|---|
| R0 | 14 v1 E1 configurations | as v1 | as v1 | as v1 | 14 | v1 budget |
| R1 | all 72 E1 instances | SF, AN 1–4; CH 2, 4 | 4 stochastic + 2 deterministic (§3) | 30 / 20 / 10 | 6,864 | E1 budget B |
| R2 | the 6 disconnecting scenarios (SF R14_s900006; AN C20_s900003, R20_s900002, R40_s900004, R40_s900006; CH R20_s900000) | 2 | 5 stochastic + 5 deterministic | 20 / 10 / 10 | 760 | B; κ ∈ {10, 250} (κ = 50 from E1/R1) |
| R3a | SF n = 14 (2) and AN n = 40 (2) | 2 | SA with T0 0.01 or 0.2, cycle 500 or 8,000 | 10 | 160 | B |
| R3b | E2 instances (SF n = 14 × 4, AN n = 40 × 4) | 2 | `ga_gnn_adaptive_novel` | 30 / 20 | 200 | B |
| R5 | SF n = 14 (4), AN n = 40 (4), CH (4) | 2 | 7 stochastic + greedy ratio | 20 / 10 / 10 | 1,132 | time limits of v1 E4; exclusive nodes, empty cache |
| R4 | AN n = 20 (4) | 1 | DP over all states | — | — | ≈ 20–80 core-hours (2²⁰ solves per scenario at the median v1 cluster solve time, up to 4× that for cold solves as measured on the Sioux Falls tables; less where the v1 cache already holds states) |

Total: 9,130 runs. Estimated at most about 1,000 core-hours with a cold cache, using the cluster run times measured in
v1. Of these, about 660 are R5, which cannot use the cache.

---

## 7. Comparison framework (v1 vs v2)

`scripts/compare_versions.py` produces `outputs/results/comparison/` and `COMPARISON_REPORT.md`:

1. Corrections on the same runs (certified attainment: v1 reported vs v2).
2. Reference values (improvement of best-known values; newly certified instances; which method attains each).
3. Gap shift of the v1 methods under the stronger references.
4. Friedman ranks: 13 methods (v1) vs 19 methods (v2).
5. The v1 claims against H1–H4 with the pre-registered decision rule.
6. Equal wall-clock: shared (E4) vs exclusive (R5).
7. Regression anchors.
8. Penalty summary.

The v1 side comes from the snapshot of the archived v1 analysis in `docs/v1_results/` (job 2397664), so the
comparison does not need the archive.
