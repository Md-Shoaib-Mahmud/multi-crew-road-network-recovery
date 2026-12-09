# Dataset report — Idea 2 (multi-crew recovery scheduling under user equilibrium)

> **Package note (ISE571_HPC_Research_Package).** The raw and processed data described here are shipped unchanged in
> `data/raw/` and `data/processed/` (checksums: `MANIFEST.sha256.csv`; check with `python scripts/verify_package.py`).
> Paths `results/...` of the original project folder correspond to `docs/prior_core_results/...` (core run) and
> `outputs/results/...` (new runs) in this package.

## 1. Source and licence

| Item | Value |
|---|---|
| Dataset | Transportation Networks for Research (TNTP format) |
| Repository | https://github.com/bstabler/TransportationNetworks |
| Commit used | `d1639b4ef218c17928ba573e806ddf8ba5e7ae6d` (2025-06-19) |
| Licence (repository README) | "Data sets are for academic research purposes only." Users must cite the repository. |
| Citation | Transportation Networks for Research Core Team. *Transportation Networks for Research*. https://github.com/bstabler/TransportationNetworks |
| Local copy | `data/raw/TransportationNetworks/` (byte-identical; SHA-256 of every file in `data/processed/raw_manifest.csv`) |

The raw files are never modified. Every processed file can be regenerated with `scripts/prepare_data.py`, except
the audit file in `data/processed/_diagnostics/` (it comes from a superseded Sioux Falls damage range, §5).

## 2. Original structure

Each network folder holds TNTP text files: metadata lines `<KEY> value` up to `<END OF METADATA>`, comment lines
starting with `~`, and records terminated by `;`.

| File | Content |
|---|---|
| `*_net.tntp` | one directed link per line: init node, term node, capacity, length, free-flow time, B, power, speed, toll, link type |
| `*_trips.tntp` | origin–destination demand: `Origin o` followed by `d : flow;` pairs |
| `*_flow.tntp` | best-known user-equilibrium solution: link volume and cost |
| `*_node.tntp` / `*.geojson` | node coordinates |
| `README.md` | units, generalized-cost weights, best-known objective, provenance, warnings |

Link travel time follows the BPR form `t = fft (1 + B (x/cap)^power)`; generalized cost adds
`toll_factor * toll + distance_factor * length` (README of each network).

| Network | Nodes | Links | Zones | First thru node | Segments (repair jobs)* | Damage-eligible segments | OD pairs > 0 | Demand used | Time unit |
|---|---|---|---|---|---|---|---|---|---|
| Sioux Falls | 24 | 76 | 24 | 1 | 38 | 38 | 528 | 360,600 | 0.01 h |
| Anaheim | 416 | 914 | 38 | 39 | 634 | 568 | 1,406 | 104,694.4 | min |
| Chicago-Sketch | 933 | 2,950 | 387 | 1 | 1,475 | 1,088 | 93,135 | 1,137,493.4 | min |
| Eastern Massachusetts | 74 | 258 | 74 | 1 | 129 | 129 | 1,113 | 65,576.4 | h |
| Braess example | 4 | 5 | 2 | 1 | 5 | 5 | 1 | 6 | — |

\* a segment is a directed link together with its reverse link when the reverse exists, otherwise the single link
(Anaheim: 280 two-way and 354 one-way segments; the Braess links are all one-way).

**Used in the experiments:** Sioux Falls, Anaheim and Chicago-Sketch (the scale path named in the idea document).
**Validation only:** Braess (analytic equilibrium). **Parsed but not used:** Eastern Massachusetts. Its README says the
true cost function is an estimated degree-8 polynomial and that the BPR form in the file is only a suggested test
function, and the idea document does not list it.

## 3. Validation of the raw data and of the equilibrium solvers

Checks run on every load (`tntp.py`, `network.load_network`): link and zone counts match the metadata; the parsed
total OD flow matches `<TOTAL OD FLOW>`; no parallel links (duplicate init/term pairs); all capacities > 0; all
free-flow times ≥ 0 (the 774 Chicago connectors have free-flow time 0).

Both solvers were validated against the repository's best-known solutions (`data/processed/solver_validation.csv`):

| Network | Solver, target gap | Achieved gap | Rel. error of Beckmann objective | Rel. error of TSTT | L1 flow error | Time |
|---|---|---|---|---|---|---|
| Braess | GP, 1e-12 | 7.4e-13 | — (flows 4/2/2/2/4, OD cost 92: analytic) | — | 1.6e-9 (max abs) | — |
| Sioux Falls | GP, 1e-8 | 9.5e-9 | 1.0e-13 | -1.3e-7 | 2.5e-7 | 0.04 s |
| Anaheim | GP, 1e-8 | 6.5e-11 | -8.0e-15 | -1.1e-9 | 1.3e-8 | 0.25 s |
| Chicago-Sketch | GP, 1e-8 | 9.5e-9 | 6.0e-12 | 2.2e-8 | 1.3e-6 | 3.9 s |
| Chicago-Sketch | GP, 1e-6 (used) | 6.3e-7 | 8.4e-9 | -1.4e-6 | 1.0e-4 | 2.4 s |
| Anaheim | GP, 1e-6 (used for optimization) | 8.2e-7 | 9.3e-8 | -9.2e-6 | 7.4e-4 | 0.04 s |

The Sioux Falls and Chicago-Sketch Beckmann values equal the README objectives (42.31335287 × 10^5 and
17,313,018.74). GP = path-based gradient projection (the "exact" oracle); the bi-conjugate Frank–Wolfe solver is
kept as an independent cross-check (it agrees on damaged states, `tests/test_data_and_solvers.py`).

## 4. Preprocessing

1. **Re-indexing.** Nodes become 0-based; zones are nodes 1..Z. The `first thru node` rule is enforced in the
   shortest-path code: zones below it may start or end a trip but may not be passed through (Anaheim).
2. **Intra-zonal trips removed.** Trips with origin = destination never load a network. Chicago-Sketch: 1,260,907.4
   in the file → 1,137,493.4 assigned (123,414.0 intra-zonal); Sioux Falls and Anaheim have none.
3. **Generalized cost.** Chicago-Sketch route choice uses 0.04 min/mile distance and 0.02 min/cent toll weights
   (all tolls are 0). The objective counts travel time only (total system travel time, TSTT).
4. **Segments and repair jobs.** Each two-way road (a link and its reverse) forms one repair job that closes or
   restores both directions together (configurable: `job_unit="link"`).
5. **Damage eligibility.** Centroid connectors are never damaged. These are the links touching a non-through zone
   (Anaheim, zones 1–38) and the Chicago-Sketch link type 3 (free-flow time 0).
6. **Demand level.** The original trip tables are used (multiplier 1.0). The Chicago-Sketch README recommends
   doubling demand "for algorithm testing". At doubled demand one exact equilibrium of a damaged state took 40–180 s
   on this hardware, against 2–11 s at the original demand, which rules out an optimization oracle. The deviation
   is configurable (`NetworkSettings.demand_multiplier`) and stated in the methodology report.
7. **Static features** for the surrogates: free-flow time, capacity, length, connector flag, link-type one-hot,
   intact-network UE volume/capacity and congestion ratio, node coordinates, zone production/attraction.

No values were imputed and no records were dropped, apart from the intra-zonal trips that cannot load a network.

## 5. Synthetic components (not in the raw data)

The TNTP data contain no damage information. As the idea document states, damage scenarios are generated. They
are the only synthetic data in the study (`src/ue_recovery/scenarios.py`; all parameters in `ScenarioConfig`). Every
scenario is a deterministic function of (network, configuration, seed).

| Component | Model |
|---|---|
| Damage pattern | `random`: n eligible segments uniformly without replacement. `clustered`: epicentre at the midpoint of a random eligible segment; segments drawn with probability ∝ exp(−d / (0.15·D)), D = bounding-box diagonal |
| Severity | closed (capacity 0) with probability 0.4 (random) or 0.7·exp(−d/(0.15·D)) (clustered); otherwise residual capacity 25 %, 50 % or 75 % |
| Repair duration (days, integer) | closed U{10..30}; partial U{3..12} |
| Unserved demand | trips of OD pairs disconnected in a state cost 50 × (largest intact free-flow OD travel time) per trip per day |

**Damage-size limits.** Sioux Falls uses at most 14 of its 38 segments. A first data generation with up to 20 damaged
segments produced states whose BPR travel time was up to 7.2×10^4 times the intact value
(`data/processed/_diagnostics/SiouxFalls_train_n4-20_rejected.csv`). That is far outside any defensible use of a static
BPR model, so the range was capped and the data regenerated. Anaheim and Chicago-Sketch use 8–45 and 10–45 damaged
segments (0.9–7.9 % of their damage-eligible segments).

**Penalty value.** With 5× instead of 50×, one Sioux Falls test instance (R14_s900006) showed reconnecting an isolated
zone *increasing* the objective. The reconnected trips (25,200) added more congestion than their penalty. An
optimizer would then delay reconnecting a community, which contradicts the purpose of recovery. At 50× the
reconnection effect disappears; the few remaining non-monotone state pairs are Braess-type (no change of unmet demand).
All raw equilibrium results (TSTT, unmet demand) are stored, so the objective can be recomputed for any penalty
without new solves.

## 6. Scenario sets and leakage control

| Network | Training/validation scenarios (seeds 100000+) | Test scenarios (seeds 900000+) |
|---|---|---|
| Sioux Falls | 500 (425 train / 75 validation), n ∈ [4, 14] | 8: n = 10 and 14, random and clustered |
| Anaheim | 400 (340 / 60), n ∈ [8, 45] | 8: n = 20 and 40 |
| Chicago-Sketch | 120 (102 / 18), n ∈ [10, 45] | 4: n = 20 and 40 |

* Training and test scenarios come from disjoint seed ranges, and a check rejects any test scenario whose damaged set
  equals a training one.
* The validation split is by scenario, not by state. Validation is used only for early stopping and model selection.
* The test scenarios are the optimization instances. Their states are never used to train or select a surrogate.
  During a search run the surrogate is adapted only with the exact results that this run paid for, plus replayed
  training-split states.
* A *state* is fully described by its remaining damaged (segment, residual) set. The same configuration can therefore
  occur in different scenarios, typically when only one or two damaged segments remain. Test states whose
  configuration also occurs among the training states: Sioux Falls 38 of 320 (11.9 %), Anaheim 1 of 240,
  Chicago-Sketch 0 of 48. The surrogate metrics are reported for all test states and for the states with unseen
  configurations (`results/surrogate/*_surrogate_metrics.csv`, subset `config_unseen_in_train`).

## 7. Exact-equilibrium surrogate datasets

For each scenario, repair states (bitmask of repaired jobs) are drawn as uniform subsets of a uniform size 0..n−1
(the distribution of intermediate states of a random schedule), always including the fully damaged state.
Every state is solved to the label gap `label_tol`: 1e-8 for Sioux Falls and Anaheim, 1e-6 for Chicago-Sketch.
The optimization runs use `oracle_tol`: 1e-8 for Sioux Falls, 1e-6 for Anaheim and Chicago-Sketch.

| Network | States train+val / test | Max gap | Mean solve s | States with unmet demand | Median y | 99 % quantile y |
|---|---|---|---|---|---|---|
| Sioux Falls | 6,000 / 320 | 1.0e-8 | 0.03 | 1.9 % / 4.4 % | 0.56 | 43.2 |
| Anaheim | 4,000 / 240 | 1.0e-8 | 0.24 | 19.5 % / 26.3 % | 0.018 | 1.39 |
| Chicago-Sketch | 960 / 48 | 1.0e-6 | 2.58 | 3.7 % / 18.8 % | 0.009 | 0.28 |

y = (TSTT of the served demand − TSTT_0) / TSTT_0, the learned congestion target; the unserved-demand penalty is
computed exactly from connectivity and is not learned.

**Certified reference tables.** For the eight Sioux Falls test scenarios, all 2^n states were solved (1,024 for n = 10;
16,384 for n = 14) and stored in `results/reference/<scenario>_table.npz`. The certified optima are in
`results/reference/certified_optima.csv` (20 certified optima): n = 10 with one crew by dynamic programming and
with 2–4 crews by full enumeration; n = 14 with one crew by dynamic programming. The core experiments use 16 of
them (K ∈ {1, 2, 4}).

## 8. Final research-ready structure

```
data/raw/TransportationNetworks/<network>/...        original files (unchanged)
data/processed/
  raw_manifest.csv, raw_source.json                 file hashes, source commit, licence, citation
  network_catalog.csv                               one row per network (sizes, units, settings)
  solver_validation.csv                             solver vs best-known solutions
  networks/<network>/links.csv nodes.csv od.csv segments.csv summary.json
  scenarios/<network>_{train,test}.json             damage scenarios (segments, residual capacity, durations, seed)
  scenarios/<network>_scenarios.csv                 one row per scenario (readable summary)
  surrogate_data/<network>_{train,test}.npz         features [states, links, 5], global features [states, 5],
                                                     y, link volume/capacity, unmet demand
  surrogate_data/<network>_{train,test}.csv         per-state metadata: scenario, split, mask, TSTT, unmet,
                                                     gap, iterations, solve seconds
  _diagnostics/                                     rejected first Sioux Falls data generation (kept for audit)
results/reference/                                  full state tables and certified optima (Sioux Falls)
```
