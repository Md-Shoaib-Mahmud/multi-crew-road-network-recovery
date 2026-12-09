"""Central configuration: paths, per-network settings, seeds and experiment profiles.

Every value that is a methodological choice not fixed by the idea document is set here, documented, and
overridable. docs/v1/METHODOLOGY.md and docs/METHODOLOGY_v2.md list them with their justification.

Revised package (v2). The datasets, the trained surrogates and the 14,184 completed runs of the first HPC study are
NOT copied into this package. They are read from the first package (v1), which is already on the cluster:
  * inputs  : <v1>/data (raw TNTP files, processed networks and scenarios, surrogate data, certified tables) and
              <v1>/models (the validated GNN and XGBoost ensembles) -- verified by SHA-256 against
              docs/v1/MANIFEST_v1_inputs.sha256.csv before any run (stage `verify`);
  * results : <v1>/outputs/results (run logs, oracle caches) -- read only; merged into the v2 analysis.
Nothing in the v1 folder is ever written.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------------------------------------------
# Paths. Environment variables override single locations:
#   UE_RECOVERY_ROOT     this (v2) package root          (default: two levels above this file)
#   UE_PREVIOUS_PACKAGE  the first package (v1)          (default: <root>/../ISE571_HPC_Research_Package)
#   UE_DATA_ROOT         data folder to use              (default: <root>/data if it exists, else <v1>/data)
#   UE_MODELS_DIR        trained surrogates to use       (default: <root>/models if it exists, else <v1>/models)
#   UE_PREVIOUS_OUTPUTS  outputs of the v1 HPC study     (default: <v1>/outputs; contains results/runs and
#                                                         results/oracle_cache)
#   UE_OUTPUT_DIR        all generated v2 outputs        (default: <root>/outputs)
#   UE_RESULTS_DIR       numerical v2 results            (default: <output dir>/results)
#   UE_PROCESSED_DIR     processed data                  (default: <data root>/processed)
# ---------------------------------------------------------------------------------------------------------------
ROOT = Path(os.environ.get("UE_RECOVERY_ROOT", Path(__file__).resolve().parents[2])).resolve()
PREVIOUS_PACKAGE = Path(os.environ.get("UE_PREVIOUS_PACKAGE", ROOT.parent / "ISE571_HPC_Research_Package")).resolve()


DATA_ROOT = Path(os.environ.get("UE_DATA_ROOT", ROOT / "data" if (ROOT / "data" / "processed").exists()
                                else PREVIOUS_PACKAGE / "data"))
RAW_DIR = DATA_ROOT / "raw" / "TransportationNetworks"
PROCESSED_DIR = Path(os.environ.get("UE_PROCESSED_DIR", DATA_ROOT / "processed"))
REFERENCE_DATA_DIR = DATA_ROOT / "reference"           # v1 certified optima and exact state tables (Sioux Falls)
COST_MODEL_DIR = ROOT / "data_v2" / "cost_model"       # measured run costs (load balancing only)
OUTPUT_DIR = Path(os.environ.get("UE_OUTPUT_DIR", ROOT / "outputs"))
MODELS_DIR = Path(os.environ.get("UE_MODELS_DIR", ROOT / "models" if (ROOT / "models").exists()
                                 else PREVIOUS_PACKAGE / "models"))
RESULTS_DIR = Path(os.environ.get("UE_RESULTS_DIR", OUTPUT_DIR / "results"))
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"
LOGS_DIR = OUTPUT_DIR / "logs"
PREVIOUS_OUTPUTS = Path(os.environ.get("UE_PREVIOUS_OUTPUTS", PREVIOUS_PACKAGE / "outputs"))
PREVIOUS_RESULTS = PREVIOUS_OUTPUTS / "results"        # v1 run logs (runs/), oracle caches (oracle_cache/)
V1_PROFILE = "full"                                    # the v1 design whose 14,184 runs are merged
V1_RUNS_EXPECTED = 14184

# ---------------------------------------------------------------------------------------------------------------
# Objective and analysis constants of the revision (docs/METHODOLOGY_v2.md)
# ---------------------------------------------------------------------------------------------------------------
PENALTY_FACTOR = 50.0            # kappa: unserved trip = kappa x max intact free-flow OD time (unchanged from v1)
# Decision sensitivity on the exactly solved instances (no new equilibrium solves: the stored TSTT and unmet demand of
# every state are re-weighted). 34.4 is the largest reconnection threshold measured on the v1 states (Sioux Falls
# R14_s900006); it is recomputed from the data by scripts/lambda_analysis.py.
LAMBDA_GRID = (1.0, 5.0, 10.0, 20.0, 35.0, 50.0, 100.0, 250.0, 1000.0)
LAMBDA_SEARCH = (10.0, 250.0)    # search experiment R2 (plus the default 50 of E1/R1)
# Relative tolerance for "a run attains / does not beat a certified optimum": two orders of magnitude above the
# equilibrium solver precision (relative gap 1e-8 gives TSTT errors of about 1e-9 to 1e-8 relative, so the same
# schedule is valued about 1e-9 differently on two machines; v1 compared with 1e-11 -- RESEARCH_ASSESSMENT 2.2).
CERT_RTOL = 1e-7

# Pinned source of the raw data (repository commit used for this study).
TNTP_REPO = "bstabler/TransportationNetworks"
TNTP_COMMIT = "d1639b4ef218c17928ba573e806ddf8ba5e7ae6d"
TNTP_FILES = {
    "SiouxFalls": ["README.md", "SiouxFalls_net.tntp", "SiouxFalls_trips.tntp", "SiouxFalls_flow.tntp",
                   "SiouxFalls_node.tntp", "SiouxFallsCoordinates.geojson"],
    "Anaheim": ["README.md", "Anaheim_net.tntp", "Anaheim_trips.tntp", "Anaheim_flow.tntp", "anaheim_nodes.geojson",
                "anaheim.geojson"],
    "Chicago-Sketch": ["README.md", "ChicagoSketch_net.tntp", "ChicagoSketch_trips.tntp", "ChicagoSketch_flow.tntp",
                       "ChicagoSketch_node.tntp"],
    "Eastern-Massachusetts": ["README.md", "EMA_net.tntp", "EMA_trips.tntp"],
    "Braess-Example": ["README.md", "Braess_net.tntp", "Braess_trips.tntp"],
}

# Seed ranges. Training and test damage scenarios come from disjoint seed ranges (no leakage).
TRAIN_SEED_BASE = 100_000
TEST_SEED_BASE = 900_000
RUN_SEED_BASE = 1_000


@dataclass
class NetworkSettings:
    name: str
    demand_multiplier: float = 1.0
    oracle_tol: float = 1e-8               # target relative gap of every "exact" equilibrium solve in the
                                           # optimisation runs (states that need a retry and end in (tol, 1e-5] are
                                           # accepted and counted)
    label_tol: float = 1e-8                # target gap of the surrogate training/test labels
    penalty_factor: float = 50.0           # unserved trip = penalty_factor x max intact free-flow OD travel time
                                           # (5 made reconnecting an isolated zone *increase* the objective on a
                                           # Sioux Falls test instance; see reports/METHODOLOGY.md)
    train_n_range: tuple = (4, 20)         # damaged jobs per training scenario (uniform integer)
    n_train_scenarios: int = 400
    states_per_train_scenario: int = 12
    val_share: float = 0.15                # share of training *scenarios* held out for early stopping
    test_sizes: tuple = (10, 20)           # damaged jobs of the optimization test scenarios
    n_test_scenarios_per_size: int = 4     # half random, half clustered
    states_per_test_scenario: int = 40     # random states per test scenario for surrogate accuracy evaluation
    gnn_hidden: int = 64
    gnn_layers: int = 4
    gnn_epochs: int = 150
    gnn_batch: int = 32
    gnn_patience: int = 20
    gnn_min_epochs: int = 0
    gnn_aux_weight: float = 0.3            # weight of the auxiliary link volume/capacity loss


NETWORKS = {
    # Sioux Falls has 38 two-way segments. Damage is capped at 14 segments (37 %): with up to 20 damaged segments the
    # BPR extrapolation reached 7.2 x 10^4 x the intact travel time (data/processed/_diagnostics/, see
    # reports/DATASET_REPORT.md), which is outside any defensible use of the static model.
    "SiouxFalls": NetworkSettings(
        "SiouxFalls", train_n_range=(4, 14), n_train_scenarios=500, states_per_train_scenario=12,
        test_sizes=(10, 14), gnn_batch=64),
    # Optimization oracle at gap 1e-6 (4x faster than 1e-8 on damaged states; TSTT differs by median 2.7e-6, max
    # 2.3e-5 relative, measured on 24 damaged test states). Surrogate labels were generated at 1e-8.
    "Anaheim": NetworkSettings(
        "Anaheim", oracle_tol=1e-6, train_n_range=(8, 45), n_train_scenarios=400, states_per_train_scenario=10,
        test_sizes=(20, 40), states_per_test_scenario=30,
        # With aux weight 0.3 most Anaheim members fit the training states but stall near validation z-MSE 0.5;
        # validation diagnostics (logs/diag_an2_*.log): aux weight 1.0 -> 0.076 / 0.365 on two failing seeds,
        # weight decay 1e-2 or batch 128 -> no improvement. Hence aux 1.0, no early stop before epoch 100, patience 50.
        gnn_patience=50, gnn_min_epochs=100, gnn_aux_weight=1.0),
    # Original trip table (see reports/METHODOLOGY.md: the README's doubled demand makes one exact solve take
    # 40-180 s on damaged states, which is incompatible with an optimization oracle on this hardware).
    "ChicagoSketch": NetworkSettings(
        "ChicagoSketch", oracle_tol=1e-6, label_tol=1e-6, train_n_range=(10, 45), n_train_scenarios=120,
        states_per_train_scenario=8, test_sizes=(20, 40), n_test_scenarios_per_size=2, states_per_test_scenario=12,
        # architecture: models/ChicagoSketch_gnn_config.json (64/3, chosen by scripts/select_gnn.py) overrides these
        gnn_hidden=64, gnn_layers=3, gnn_epochs=80, gnn_batch=16),
}


def ensure_dirs():
    """Create the v2 output folders only (the v1 inputs are read-only and never created or written here)."""
    for d in (RESULTS_DIR, FIGURES_DIR, TABLES_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def input_locations() -> dict:
    """Where the inputs are read from (printed by the notebook and stored with every run's environment record)."""
    return dict(package_root=str(ROOT), previous_package=str(PREVIOUS_PACKAGE), data_root=str(DATA_ROOT),
                raw_dir=str(RAW_DIR), processed_dir=str(PROCESSED_DIR), reference_dir=str(REFERENCE_DATA_DIR),
                models_dir=str(MODELS_DIR), previous_results=str(PREVIOUS_RESULTS), output_dir=str(OUTPUT_DIR),
                results_dir=str(RESULTS_DIR))
