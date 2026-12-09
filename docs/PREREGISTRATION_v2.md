# Pre-registration of the revision (v2)

Written on 2026-11-25, **before any v2 experiment was run** (the v2 runs execute on the KFUPM cluster afterwards). It fixes
the hypotheses, the tests, the effect sizes and the decision rules. The analysis code implements exactly this:
* `scripts/analyze.py` (`PRIMARY`, `comparisons`);
* `src/ue_recovery/stats_v2.py` (`compare`, `decide`);
* `scripts/compare_versions.py`.

Any later deviation must be reported as a deviation.

## 1. Data that enter the confirmatory analysis

| Source | Runs | Role |
|---|---|---|
| v1 `full` plan (E1–E5) | 14,184 | unchanged objective (κ = 50), merged; validity checked by R0 |
| v2 `revision` plan (R0–R5) | 9,130 | new runs |
| Certified optima | 20 (v1, Sioux Falls) + 4 (R4, Anaheim n = 20, K = 1) | references where available |

**Equal-budget design** = v1 E1 + v2 R1: the same 72 instances, budgets and seeds (common random numbers).

**Instance:** (network, scenario, K, penalty factor).

**Value:** the gap in % to the reference of the instance:
* the certified optimum, if one exists for the same penalty;
* otherwise the best loss of any analysed run of that instance.

## 2. Primary hypotheses (family of 8 tests, Holm-adjusted together)

| H | Claim tested | Comparison (a vs b) | Design | Networks | Prospective? |
|---|---|---|---|---|---|
| H1 | Learned pre-screening with exact verification beats a **tuned** exact-evaluation GA at an equal exact-solve budget | `ga_gnn_adaptive` vs `ga_exact_p10` | E1 + R1 | Sioux Falls, Anaheim, Chicago-Sketch | yes (new comparator) |
| H2 | It saves wall-clock time where solves are expensive | `ga_gnn_adaptive` vs `ga_exact_p10` | R5 (exclusive nodes, equal time) | Chicago-Sketch | yes (new experiment) |
| H3 | Adaptive control + online fine-tuning beat fixed screening without fine-tuning on the larger networks | `ga_gnn_adaptive` vs `ga_gnn_fixed_noft` | E1 | Anaheim, Chicago-Sketch | **no**: v1 runs only (re-analysis with the stratified test) |
| H4 | The greedy-seeded proposed method beats greedy + local search (the strongest constructive baseline) | `ga_gnn_adaptive_gs` vs `greedy_ratio_sa` | E1 + R1 | Anaheim, Chicago-Sketch | yes |

**Test.** A stratified Wilcoxon signed-rank test on the paired gap differences a − b:
* pairs = seeds, so methods share the same initial population (common random numbers);
* strata = instances, each with weight 1/(n_k + 1), so that every instance counts equally;
* two-sided.

A deterministic comparator (one run per instance) is compared with every run of a.

**Effect sizes**, each with a two-stage bootstrap 95 % CI (2,000 resamples; instances are resampled first, then seeds within instances):
* **probability of superiority (PS):** the mean over instances of P(a < b) + ½ P(a = b); PS = 0.5 means no effect;
* **mean gap difference:** in percentage points; descriptive (sensitive to heavy tails).

**Decision rule** (per row, after Holm over the family of 8 rows):

| Outcome | Condition |
|---|---|
| **Supported** | p_Holm < 0.05 and the PS CI lies entirely above 0.5 |
| **Contradicted** | p_Holm < 0.05 and the PS CI lies entirely below 0.5 |
| **Inconclusive** | otherwise |

Why PS and not the mean: the signed-rank test is about rank/dominance; the mean is dominated by a few heavy-tailed
instances. A check on the v1 data showed exactly this: for H3 the stratified test gave z = −12 on Anaheim, while the
mean-difference CI still included 0. The mean difference is reported, not used for the decision.

## 3. Secondary analyses (reported with Holm within network; no claim rests on them alone)

**Equal budget.**
* The proposed method, and its greedy-seeded variant, against every other method.
* Pairwise checks:

  | Effect | Comparison |
  |---|---|
  | seeding effect | `ga_exact_p10_gs` vs `ga_exact_p10` |
  | tuning effect | `ga_exact_p10` vs `ga_exact` |
  | local-search effect | `greedy_ratio_sa` vs `greedy_ratio` |
  | value of the exact MIP over Smith's rule | `mip_wct_ue` vs `rule_wspt_ue` |
  | MIP vs greedy | `mip_wct_ue` vs `greedy_ratio` |

* Average Friedman ranks with the Nemenyi critical difference.
* Certified-optimum attainment within relative 10⁻⁷.

**Equal wall-clock (R5, every network).** The proposed and greedy-seeded proposed methods against every R5 method. Shared
(v1 E4) vs exclusive (R5) results are compared descriptively.

**Penalty factor.**
* Reconnection thresholds κ* (all exactly solved states).
* Exact decision sensitivity:
  * the regret of the κ = 50 optimum under κ ∈ {1, 5, 10, 20, 35, 100, 250, 1000};
  * the Kendall distance between optimal orders.
* Search sensitivity (R2):
  * method ranks per κ;
  * Kendall's W across κ ∈ {10, 50, 250};
  * the proposed method vs each method at each κ.
* Re-scoring of the stored schedules under every κ.

**Modelling approaches.** Gaps, attainment, exact solves and time per approach, plus MIP diagnostics: proven
optimality, solve time, and the error of the separable approximation.

## 4. Exploratory analyses (no claim; reported as exploratory)

* `ga_gnn_adaptive_novel` (control signal on non-archived candidates) vs `ga_gnn_adaptive` and `ga_gnn_fixed` on the E2
  instances; controller traces.
* SA tuning (R3) vs the default SA.

## 5. Validity condition for the merge

All R0 anchors must reproduce their v1 run: identical schedule, exact states and generations, and loss within 10⁻⁷. If
any anchor fails, the comparison report flags the merge. The cause must then be found before the merged results are
used. A v1 method whose anchor fails is re-run in v2 instead of merged.

## 6. What would change the planned claims

| If … | Then … |
|---|---|
| H1 is inconclusive or contradicted on a network | The per-solve efficiency claim (v1 C1) is restricted to the networks where it is supported |
| H2 is not supported | The wall-clock claim is dropped. The break-even analysis remains descriptive |
| H4 is not supported | The paper reports that greedy + local search is sufficient on that network (a publishable negative result) and does not claim general superiority |
| Results differ materially across κ (Kendall W < 0.7, or the best method changes) | The conclusions are stated per penalty regime |
