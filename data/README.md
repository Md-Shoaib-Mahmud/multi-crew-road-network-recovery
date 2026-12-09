# Data

## Raw network data (downloaded, not shipped)

Source: *Transportation Networks for Research* (Transportation Networks for Research Core Team),
https://github.com/bstabler/TransportationNetworks, **commit `d1639b4ef218c17928ba573e806ddf8ba5e7ae6d`** (the commit the
HPC study read). Files used:

| network | folder | files | role in the study |
|---|---|---|---|
| Sioux Falls | `SiouxFalls/` | net, trips, flow, node, coordinates, README | test network |
| Anaheim | `Anaheim/` | net, trips, flow, node/link GeoJSON, README | test network |
| Chicago-Sketch | `Chicago-Sketch/` | net, trips, flow, node, README | test network |
| Eastern Massachusetts | `Eastern-Massachusetts/` | net, trips, README | network catalogue only (Full mode) |
| Braess example | `Braess-Example/` | net, trips, README | solver validation only (Full mode) |

plus the repository's root `README.md`, whose section *License* states the terms of use: academic research use, with
the source cited. It grants no right to redistribute the files, so this repository does not contain them.
`tntp_files.sha256.csv` lists the 24 files with the size and SHA-256 recorded when the HPC study read them
(from `docs/v1/MANIFEST_v1_inputs.sha256.csv`). `python scripts/download_data.py` (three test networks, 18 files,
3.9 MB) or `--all` (24 files, 4.1 MB) downloads them from the pinned commit into `data/raw/TransportationNetworks/`
and rejects any file whose size or SHA-256 differs; no account, token or manual step is involved.

## Shipped inputs computed by the study (PRECOMPUTED-INPUT)

| path | content | how to regenerate |
|---|---|---|
| `processed/scenarios/` | damage scenarios of the study: training (surrogates) and test (optimization) sets, as JSON and CSV | `prepare_data.py --steps scenarios` (deterministic from seeds; the notebook regenerates and compares the test scenarios) |
| `reference/` | exact equilibrium values of all 2^n repair states of the 8 Sioux Falls test instances (n = 10, 14) and their certified optima | `exact_reference.py --network SiouxFalls --max-n 14` |
| `../models/` | trained GNN deep ensembles (M = 5) and XGBoost ensembles of the three networks, with training records | `select_gnn.py`, `train_surrogates.py` (`reproduce_all.py --retrain full`) |
| `../data_v2/cost_model/` | per-run costs measured on the cluster, used only to balance the job array | – |

The scenarios and state tables are derived from the TNTP networks (damaged segment ids, repair durations, equilibrium
travel times of the study's own scenarios); they are the study's computed inputs and are needed to re-run its exact
instances. The equilibrium-labelled surrogate datasets (`processed/surrogate_data/`, 46 MB of solved network states)
and the oracle caches are not shipped; Full Reproduction Mode regenerates them.
