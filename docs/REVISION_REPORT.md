# Revision report: critical assessment, professor feedback, improvements, readiness

**Study:** multi-crew road-network recovery scheduling under user equilibrium; GNN-screened adaptive memetic GA (ISE 571,
Idea 2).

**Covers:**
* v1: `ISE571_HPC_Research_Package`, 14,184 runs, archive `ISE571_COMPLETE_14184_RUNS`;
* v2: this package.

**Evidence labels:**

| Label | Meaning |
|---|---|
| **[Verified]** | Computed or checked in this revision, on the archived data or with the v2 code |
| **[Prior]** | From the earlier full-run assessment (`docs/v1/RESEARCH_ASSESSMENT_FULL_RUNS.md`), not recomputed |
| **[Pending HPC]** | Needs the v2 runs on the cluster |
| **[Assumption]** | A judgement or design choice |

---

## 0. Summary

1. **The v1 study is sound in design and execution** [Verified].
   * Implementation and formulation agree (§1.1).
   * Runs are complete (14,184 of 14,184).
   * The solver is deterministic: duplicate state records agree to the last bit.
   * The v2 code reproduces v1 search trajectories exactly (§1.2).
2. **Its weaknesses are fixable and have been addressed:**
   * the analysis error: certified-optimum tolerance (corrected and verified: 78.5 % instead of 24 %);
   * the untuned and too weak baselines;
   * no greedy-seeded or greedy + local-search comparator;
   * the equal-time experiment on shared nodes without the XGBoost GA;
   * the underpowered across-instance tests;
   * the inactive adaptive controller on Sioux Falls;
   * the unjustified λ.
3. **Professor's feedback** (§2):
   * λ is now justified by data. κ = 50 is the smallest round value above the measured reconnection threshold
     κ\* = 34.4. On the binding instance the optimal schedule is the same for κ = 35 and κ = 50. The sensitivity outside
     that range is measured exactly and by a search experiment.
   * Alternative modelling approaches are now part of the experiments:
     * an exact time-indexed MIP on the separable approximation behind priority rules;
     * a WSPT rule on the same model;
     * five rules and two greedy methods (kept);
     * exact dynamic programming extended to Anaheim n = 20, with its measured cost.
   * The schematic and the density of the notation are writing items, left to the authors as you asked.
4. **The revised package is ready to run** [Verified locally, except the runs themselves]:
   * one notebook, 14 stages, 5 SLURM job types;
   * 9,130 new runs, about 1,000 core-hours at most;
   * 48 tests pass;
   * the analysis chain was exercised on the 14,184 archived runs.

   The v2 *results* are **[Pending HPC]**. No v2 claim can be made before they exist.

---

## 1. Critical assessment of the existing research (v1)

### 1.1 Formulation vs implementation [Verified]

| Formulation (A2) | Implementation | Check |
|---|---|---|
| Crew-split schedule σ, no preemption, no idle, C_j = cumulative durations | `crews_from_encoding`, `completion_times`, numba `_events_nb` | Python and numba events agree (test); brute force over all encodings agrees with DP / enumeration (tests) |
| L(σ) = Σ [Φ(S_{i−1}) − Φ₀](τ_i − τ_{i−1}), simultaneous completions change the state together | `schedule_events`, `loss_from_deltas` | unit tests; certified optima re-evaluated through the oracle to 10⁻⁹ |
| Lower level: Beckmann UE with BPR, closed links removed, disconnected OD pairs excluded | path-based gradient projection (`ue_gp.py`), relative gap ≤ 10⁻⁸ (SF) / 10⁻⁶ (AN, CH); Frank–Wolfe family as a cross-check | Braess analytic case and best-known flows of three networks (tests, `solver_validation.csv`) |
| Φ(S) = TSTT(S) + λ Σ unserved d_w, λ = 50 T_max | `ExactOracle.state`: `delta = tstt + penalty_per_trip · unmet − tstt0` | stored TSTT and unmet allow any λ (used by the λ analysis) |
| Φ₀ = Φ(J) | baseline solved at ≤ 10⁻⁸; full state Δ = 0 | — |
| NP-hard for K ≥ 2 (reduction to P2‖Σw_jC_j) | the separable special case is now solved exactly by the MIP (`mip.py`) | MIP = brute force on 60 random instances |
| Integer durations (10–30 closed, 3–12 otherwise) | `ScenarioConfig.dur_closed`, `dur_partial` | the time-indexed MIP relies on it and checks it |

**Inconsistencies found: none that change a result.** Two modelling facts deserve explicit mention in the paper
[Verified]:
* **Braess-type repairs exist** above solver precision. On Anaheim, up to 0.28 % of the intact TSTT, in tens of
  thousands of state pairs.
  * The no-idle restriction (assumption iv) is therefore a real restriction.
  * The state cost is not monotone, so list-scheduling enumeration is exact only on "regular" instances. The certified
    optima use full enumeration or DP and remain exact.
* **Routes use the network's generalised cost; the objective counts travel time** (v1 METHODOLOGY §3 #8). This is
  consistent with A2 assumption (i), but should be stated where TSTT is defined.

### 1.2 Reliability of the results [Verified]

* **Completeness and selection.** The v2 analysis selects exactly the 14,184 planned v1 runs (0 missing, 0 duplicates).
* **Determinism.**
  * Over 40.8 million cache records of 6 scenarios, duplicate records of the same state agree to the last bit.
  * The v2 code with the v1 cache reproduces 8 v1 runs exactly: schedule, exact states and generations. These include
    the proposed method on Anaheim n = 40 (GNN inference, fine-tuning, adaptive control; 0 new solves).
  * The losses differ by 10⁻¹⁶ to 4·10⁻⁹ relative, from the re-solved TSTT₀ on a different CPU.
* **The certified-optimum error is confirmed and corrected.**
  * v1 flagged 6 "conflicts" and reported a 24 % attainment for the proposed method.
  * The cause: v1 compared against the optima with 10⁻¹¹, while the same schedule is valued about 10⁻⁹ differently on
    the laptop and on the cluster.
  * With the corrected tolerance (10⁻⁷), the v2 analysis of the archived runs restores all 20 certified instances.

Corrected attainment [Verified, identical to the independent re-scoring of the prior assessment]:

| Method | Proposed | XGBoost, fixed ρ | GNN, fixed ρ, no FT | Greedy ratio | Exact GA | GNN surrogate only | Exact SA | Rules |
|---|---|---|---|---|---|---|---|---|
| Certified optimum reached | **78.5 %** | 69.8 % | 68.0 % | 30.0 % | 6.7 % | 5.5 % | 3.7 % | 0 % |

**The v2 statistics on the 14,184 archived runs** [Verified; `docs/v1_reanalysis_with_v2_code/analysis/primary_hypotheses.csv`,
`secondary_comparisons.csv`; produced with the analysis pipeline as it will run on the cluster]:

* **H3** (adaptive control + fine-tuning vs fixed screening without fine-tuning) is *supported* on both networks.
  It is the only primary hypothesis that v1 data can test.

  | Network | PS | 95 % CI | z | p_Holm | Mean diff. | Mean-diff. CI |
  |---|---|---|---|---|---|---|
  | Anaheim | 0.74 | 0.67–0.81 | −12.1 | 3·10⁻³³ | −0.48 pp | −1.27 to 0.39 |
  | Chicago-Sketch | 0.75 | 0.57–0.91 | −3.9 | 1.2·10⁻⁴ | −0.43 pp | −1.33 to 0.30 |

  The effect is consistent across instances, but small and heavy-tailed in magnitude.
* **H1, H2, H4** need the new comparators: *not tested* until the v2 runs exist.
* **Proposed vs each of the 12 v1 methods** (Holm within network, PS decision rule):
  * Sioux Falls: significantly better than all 12;
  * Anaheim and Chicago-Sketch: significantly better than 11 and significantly *worse* than greedy ratio.

  This is why H4 and the greedy-seeded variant were added.

### 1.3 Validity, novelty and weaknesses

| Issue | Severity | Evidence | v2 response |
|---|---|---|---|
| Certified-rate error; 6 certifications withdrawn | high (headline number) | [Verified] | fixed (A1) and verified |
| Greedy ratio beats the method on Anaheim (median gap 0.06 % vs 0.22 %) and Chicago (0.24 % vs 0.75 %), at 2–10 % of the time | **publication-threatening for a superiority claim** | [Prior] | R1: greedy-seeded proposed method (H4), greedy + SA, greedy-seeded tuned exact GA |
| Exact GA untuned (population 10 halves its gap); SA untuned | moderate (overstates effect sizes) | [Prior] | R1: tuned exact GA as the H1 comparator; R3: SA tuning |
| E4 on shared nodes; XGBoost GA absent from E4 | threatens the time claim | [Prior] | R5: exclusive nodes, empty cache, XGBoost GA, tuned exact GA, greedy variants, all networks |
| Across-instance tests underpowered (4–8 instances) | moderate | [Prior] | stratified signed-rank test + hierarchical bootstrap (A3); pre-registered family with Holm |
| Rank test and mean-based effect size disagree under heavy tails | moderate (found in this revision) | [Verified] H3 on v1 data: stratified z = −12.1 (Anaheim) and −3.9 (Chicago), but the 95 % CI of the mean gap difference includes 0 | decision rule on the probability of superiority, which matches the test; mean reported as magnitude |
| Adaptive controller inactive on Sioux Falls (ρ at its lower bound) | moderate (limits the adaptive-control claim) | [Prior] | R3: control signal from non-archived candidates (exploratory) |
| Best-known references depend on the compared methods (52 of 72 instances) | minor to moderate | [Prior] | stronger methods tighten them; R4 certifies 4 Anaheim instances |
| λ = 50 T_max asserted, sensitivity not shown | professor | [Verified] threshold and exact sensitivity | §2, item 3 |
| In the 6 disconnecting scenarios, the penalty is most of the loss: 27–99 % of the v1 run losses (scenario means; share > 1 occurs because dropped demand lowers TSTT). κ\* < 1 on Anaheim and Chicago-Sketch, so κ = 50 is 57–70× their threshold | moderate (interpretation): there the objective is mainly about restoring connectivity | [Verified] (`docs/v1_reanalysis_with_v2_code/lambda/penalty_share_in_results.csv`, `reconnection_thresholds.csv`) | reported; R2 re-optimises at κ = 10 and 250; R4 gives the exact κ-sensitivity on Anaheim n = 20 (K = 1) |
| Exact MIP/MPEC and priority rules only discussed briefly | professor | — | §2, item 2 |
| Uncertainty not calibrated (±2σ coverage 0.33–0.77); the uncertainty term has no effect | minor once the claim is dropped | [Prior] | claim dropped (no change of method) |
| Synthetic damage, static UE, no crew travel, identical crews | normal scope limits | — | stated (§7) |

**Novelty** [Assumption]. Multi-crew scheduling + traffic assignment + GA is not new (Tan et al. 2025). Learned UE
surrogates are not new (Liu & Meidani 2024; Madadi & Homem de Almeida Correia 2024).

The defensible contribution is the combination of:
* exact-verified, uncertainty-aware screening;
* a certified benchmark;
* the evidence of *when* learning pays off: per exact solve vs per second; the break-even with solve cost;
* the explicit treatment of disconnected demand with a justified penalty.

The literature review (A3) already frames it this way.

---

## 2. Professor's feedback: resolution

| # | Comment | Interpretation | Code-related? | Modification | Justification | Verification | Status |
|---|---|---|---|---|---|---|---|
| 1 | "The notation table and equations are very dense …, so a small schematic of the bi-level structure would help." | Presentation of the formulation | **No** (writing) | none in code; the figure belongs in the manuscript | as you asked, writing items are left to the authors | — | for the authors |
| 2 | "Alternative modeling approaches (exact MIP/MPEC, simple priority rules) are covered only briefly." | The paper must show why the bilevel black-box + metaheuristic model was chosen over exact MIP/MPEC formulations and simple rules, ideally with evidence | **Yes**, partly (evidence) | (a) separable model behind priority rules and scheduling MIPs: exact time-indexed MIP (`mip_wct_ue`, HiGHS) and Smith's rule (`rule_wspt_ue`), with 2n + 1 exact equilibrium solves for the weights; the schedule is evaluated exactly; (b) exact DP over all 2ⁿ states extended to Anaheim n = 20 (R4) with its measured cost, plus extrapolation (`tab_exact_cost`); (c) the 5 priority rules and 2 greedy methods kept in every comparison; (d) a modelling-approaches table and figure, and MIP diagnostics | an MPEC (Wang & Lo 2010) would need ≈ 1,800 complementarity binaries per state on Sioux Falls (> 25,000 for n = 14) and is optimal only for its linearisation; DP over states is the stronger exact method for this problem class (Gokalp et al. 2021) and is what the study uses | MIP = brute force (60 instances); MIP solves n = 40 optimally in 1–3 s; on SF R10 the MIP is optimal for the separable model but 3.9 % worse than the certified optimum at K = 2 (separable error 13 %) [Verified, one instance]; full comparison [Pending HPC] | implemented; results pending |
| 3 | "The λ penalty choice is noted as sensitive but not justified further." | Justify κ = 50 and quantify sensitivity | **Yes** | (a) reconnection threshold κ\* from every exactly solved state (`lambda_analysis.py`); (b) exact optimal schedules for κ ∈ {1, …, 1000} on fully solved disconnecting instances (regret of the κ = 50 optimum, Kendall distance, penalty share); (c) R2 search experiment at κ ∈ {10, 250} on the 6 scenarios where λ matters; (d) re-scoring of all stored schedules under every κ; (e) interpretation in hours per trip | λ must make every reconnection worth its congestion; the threshold is measurable exactly; λ is irrelevant (provably) in the 14 of 20 scenarios without disconnection | κ\* = 34.4 (SF R14_s900006; ≤ 0.9 elsewhere), κ = 50 satisfies all with margin 1.45; the κ = 50 optimum is optimal for κ = 35 and within 0.14 % at κ = 20; regret 5.2 % at κ = 10, 12.8 % at κ = 100, 42 % at κ = 250 [Verified]; Anaheim n = 20 and R2 [Pending HPC] | implemented; partly verified |
| — | Positive comments (problem definition, statistics, challenges, formulation, NP-hardness, assumptions) | — | — | kept unchanged | — | — | — |

**Further verified facts on λ** (archived v1 runs and the v1 equilibrium cache; for the write-up):
* **Value of one unserved trip-day at κ = 50:** 11.5 h on Sioux Falls, 21.1 h on Anaheim, 124 h on Chicago-Sketch
  (`docs/v1_reanalysis_with_v2_code/lambda/penalty_by_network.csv`). This is far above typical values of a lost trip in appraisal practice, so κ = 50 is
  a *connectivity-first* setting. The paper should say so explicitly. [Assumption: comparison with appraisal practice]
* **Re-scoring of every stored v1 schedule under every κ** (14 disconnecting instances whose states are in the local
  cache). Kendall's W of the method ranking across κ is 0.80–1.00. The best method changes with κ in 8 of the 14, but
  only at the extremes: κ = 1 on Anaheim R20_s900002, κ ≥ 100 on Sioux Falls R14_s900006. These schedules were
  optimised for κ = 50; R2 re-optimises at κ = 10 and 250 [Pending HPC]. On the cluster the re-scoring covers all 6
  disconnecting scenarios.
* **Limitation of R2's design:** for Anaheim and Chicago-Sketch, κ = 10 is still about 12× their κ\*. Values near
  their threshold are covered only by the exact analysis (R4 tables, K = 1) and the re-scoring, not by a search
  experiment.

**For the write-up (authors):**
* Add the bilevel schematic.
* Add a short "modelling approaches" subsection with the table `tab_modelling_approaches` and `tab_exact_cost`.
* Replace "λ is an assumed parameter … a factor of 5 failed" with:
  * the threshold argument and κ\*;
  * the exact sensitivity (`tab_lambda_decision`);
  * the R2 result.

---

## 3. Prioritised issues and implemented improvements

| Priority | Item | Implemented in | Verified | Needs HPC |
|---|---|---|---|---|
| 1 | Certified tolerance 10⁻⁷, penalty-matched references | `analysis.references/add_gaps` | yes: 78.5 % etc., 20 of 20 certified, no false conflict | — |
| 1 | Stratified tests, bootstrap CIs, pre-registered family, PS decision rule | `stats_v2.py`, `analyze.py`, `PREREGISTRATION_v2.md` | unit tests; run on the 14,184 runs | — |
| 1 | λ justification and exact sensitivity | `lambda_analysis.py` | yes (Sioux Falls, 4 cached AN/CH scenarios) | all scenarios, Anaheim tables |
| 1 | Validity of merging v1 runs (R0, cache consolidation) | `regression_check.py`, `consolidate_v1_cache.py` | 8 anchors locally; 0.0 disagreement over 40.8 M records | R0 on the cluster |
| 2 | Tuned exact GA, greedy-seeded exact GA, greedy + SA, greedy-seeded proposed method | `experiments.py`, `ga.py`, `sa.py` | budget accounting, tests, functional run on SF | R1 (6,864 runs) |
| 2 | Exact MIP and WSPT on the separable model (professor) | `mip.py`, `heuristics.py` | brute force; functional run | R1 |
| 2 | Equal wall-clock on exclusive nodes incl. XGBoost GA | `plans.py` R5, `r5_array.sbatch --exclusive` | plan and estimate | R5 (1,132 runs) |
| 2 | Exact references Anaheim n = 20 | `exact_reference.py` (chunked, resumable) | builder = shipped SF table bit for bit | R4 |
| 3 | Control signal on non-archived candidates | `ga.py` (`signal="novel"`) | tests; functional run | R3 |
| 3 | SA tuning | `plans.py` R3 | — | R3 |
| 3 | Cluster-measured cost model for load balancing | `hpc.HPCCostModel`, `data_v2/cost_model/` | covers every job | — |
| 3 | Comparison framework v1 vs v2 | `compare_versions.py` | run on the v1 data | final report |
| 3 | Cosmetic (integer K, axis label) | `publication.py` | — | — |
| — | Not changed (justified): objective, surrogates, proposed method, budgets, seeds | — | R0 | — |
| — | Not done: more Chicago-Sketch scenarios, a larger network, uncertainty calibration, crew travel | — | — | future work (§7) |

---

## 4. Revised design

R0–R5, 9,130 runs. See `docs/METHODOLOGY_v2.md` §6 for the full table and `README.md` for the execution.

Estimated compute, from the cluster run times measured in v1, with a cold cache:

| Part | Core-hours |
|---|---|
| R0–R3 | ≈ 340 |
| R5 | ≈ 660 |
| R4 | ≈ 20–80 (the Sioux Falls tables cost 4× the extrapolation from v1 solve times) |

---

## 5. Comparison framework

`scripts/compare_versions.py` produces `outputs/results/comparison/COMPARISON_REPORT.md`. It works from:
* the snapshot of the archived v1 analysis (`docs/v1_results/`);
* the v2 outputs.

Contents:
1. Corrections on the same runs.
2. Reference values (improved best-known values, new certified instances, who attains them).
3. Gap shift of the v1 methods.
4. Ranks: 13 vs 19 methods.
5. The v1 claims against H1–H4 (pre-registered decision rule).
6. Shared vs exclusive wall-clock.
7. Regression anchors.
8. Penalty analysis.

It interprets nothing beyond the decision rules.

---

## 6. What was run locally, and what was not

**Run (verification and analysis of existing data only):**
* unit tests (48);
* MIP vs brute force;
* each new method once on a Sioux Falls instance with its stored state table;
* 8 v1 configurations re-run (R0 logic);
* cache consolidation of 6 scenarios;
* the chunked table builder vs a shipped table;
* the λ state analysis;
* the full v2 analysis chain on the 14,184 archived runs: analysis, λ re-scoring, evaluation, comparison, publication
  items;
* a dry run of the revision plan.

**Not run (as you asked):** the main notebook and the v2 experiments. The smoke test (`bash hpc/submit_smoke.sh`) is the
first execution on the cluster.

---

## 7. Publication readiness

**Current state.**

| Area | Status |
|---|---|
| Methods and implementation | Publication-grade: exact-verified, deterministic, reproducible, tested |
| Results | The v1 results support the per-solve efficiency claim against the *untuned* exact GA and SA (72 of 72 instances) and the certified-optimum attainment (corrected). They do not support a claim of general superiority (greedy) or a general time saving |
| Readiness | Not yet submittable to a strong journal: the decisive comparisons (H1 with the tuned exact GA, H2 on exclusive nodes, H4 against greedy + SA) are [Pending HPC] |

**After the v2 runs.**
* If H1 and H2 are supported, the paper is a realistic candidate for an applied OR or transportation journal (e.g.
  Computers & Operations Research, Networks and Spatial Economics, Reliability Engineering & System Safety, TRR).
* If H4 is supported, the method can also be presented as the best overall on the larger networks.
* If not, the honest framing is "when learning pays off". This is still publishable [Assumption].

**Remaining limitations (to state in the paper):**
* Synthetic damage (random and clustered, stylised).
* Static deterministic UE (no queue spillback; BPR beyond capacity).
* Identical crews; no crew travel or precedence.
* The no-idle restriction under Braess-type effects.
* A connectivity-first penalty: in the disconnecting scenarios, the penalty makes up most of the loss.
* Three benchmark networks, with Chicago-Sketch the largest and only 4 scenarios.
* Certified optima only for small instances (SF n ≤ 14; AN n = 20, K = 1).
* Best-known references elsewhere.
* Surrogate uncertainty not calibrated.

**Unresolved concerns:**
1. Whether the greedy-seeded variant closes the gap to greedy on Anaheim and Chicago-Sketch (H4).
2. Whether the time advantage on Chicago-Sketch survives exclusive nodes and the tuned exact GA (H2).
3. Statistical power on Chicago-Sketch (8 instances; the stratified test helps).
4. Whether conclusions change with κ (R2).
5. The adaptive-control claim on small networks (R3, exploratory).

Nothing here is claimed as validated before the cluster results exist.
