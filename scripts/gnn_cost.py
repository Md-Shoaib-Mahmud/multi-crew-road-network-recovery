"""CPU inference cost of the candidate GNN architectures, measured single-threaded in the experiment environment
(cost does not depend on the weights). Output: results/surrogate/gnn_cpu_cost.csv"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from ue_recovery.config import NETWORKS, PROCESSED_DIR, RESULTS_DIR  # noqa: E402
from ue_recovery.datagen import load_dataset, network_and_baseline  # noqa: E402
from ue_recovery.gnn import GNNConfig, GNNEnsemble, Normalizer  # noqa: E402

torch.set_num_threads(1)
rows = []
for name in NETWORKS:
    net, base, sg = network_and_baseline(name)
    d, m = load_dataset(PROCESSED_DIR / "surrogate_data" / f"{name}_train")
    for hidden, layers in [(32, 3), (32, 4), (64, 3), (64, 4)]:
        ens = GNNEnsemble(sg, GNNConfig(hidden=hidden, layers=layers, ensemble_size=1), 5, 5,
                          device=torch.device("cpu"))
        ens.norm = Normalizer.fit(d["link_state"], d["glob"], d["y"], d["vc"])
        for bs in (8, 64):
            ls, gl = d["link_state"][:bs], d["glob"][:bs]
            ens.embed(ls, gl)
            best = np.inf
            for _ in range(5):
                t0 = time.perf_counter()
                ens.embed(ls, gl)
                best = min(best, time.perf_counter() - t0)
            rows.append(dict(network=name, hidden=hidden, layers=layers, batch=bs,
                             ms_per_state_member=1000 * best / bs))
            print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(RESULTS_DIR / "surrogate" / "gnn_cpu_cost.csv", index=False)
