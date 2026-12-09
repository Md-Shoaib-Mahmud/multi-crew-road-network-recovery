"""GNN architecture selection on the validation scenarios (never on test scenarios).

    python scripts/select_gnn.py --networks SiouxFalls Anaheim ChicagoSketch [--seeds 2]

Grid: hidden in {32, 64} x message-passing layers in {3, 4}. Each configuration is trained with `--seeds` independent
single-member runs (same procedure as the ensemble members) and scored by the mean validation z-MSE. The CPU
inference cost per state and member is measured single-threaded (the setting of the experiment workers).

Pre-declared rule: among configurations whose mean validation z-MSE is within 5 % of the best, choose the one with
the lowest CPU inference cost (the surrogate is used inside a search, so cost matters). The cost is taken from
results/surrogate/gnn_cpu_cost.csv (scripts/gnn_cost.py: single-threaded, batch 64, measured on an idle machine)
when it exists, otherwise from the timing taken during this script. `--choose-only` re-applies the rule to an
existing <network>_gnn_selection.csv. The choice is written to
models/<network>_gnn_config.json and used by scripts/train_surrogates.py.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ue_recovery.config import MODELS_DIR, NETWORKS, PROCESSED_DIR, RESULTS_DIR  # noqa: E402
from ue_recovery.datagen import load_dataset, network_and_baseline  # noqa: E402
from ue_recovery.features import GLOBAL_FEATURES, STATE_LINK_FEATURES  # noqa: E402

GRID = [(32, 3), (32, 4), (64, 3), (64, 4)]


def cpu_cost_ms(ens, data, n=64, reps=3):
    import torch
    torch.set_num_threads(1)
    ens_cpu = ens.clone()
    ens_cpu.device = torch.device("cpu")
    from ue_recovery.gnn import GraphTensors
    ens_cpu.gt = GraphTensors(ens.sg, torch.device("cpu"))
    for m in ens_cpu.members:
        m.to("cpu")
    ls, gl = data["link_state"][:n], data["glob"][:n]
    ens_cpu.embed(ls[:4], gl[:4])
    best = np.inf
    for _ in range(reps):
        t0 = time.perf_counter()
        ens_cpu.embed(ls, gl)
        best = min(best, time.perf_counter() - t0)
    torch.set_num_threads(4)
    return 1000 * best / n / len(ens_cpu.members)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--networks", nargs="+", default=list(NETWORKS))
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--choose-only", action="store_true")
    args = ap.parse_args()
    if args.choose_only:
        for name in args.networks:
            choose(name, pd.read_csv(RESULTS_DIR / "surrogate" / f"{name}_gnn_selection.csv"))
        return
    import torch
    from ue_recovery.gnn import GNNConfig, GNNEnsemble, get_device
    out_dir = RESULTS_DIR / "surrogate"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.networks:
        st = NETWORKS[name]
        net, base, sg = network_and_baseline(name)
        tr, mtr = load_dataset(PROCESSED_DIR / "surrogate_data" / f"{name}_train")
        train_idx = np.flatnonzero(mtr["split"].to_numpy() == "train")
        val_idx = np.flatnonzero(mtr["split"].to_numpy() == "val")
        rows = []
        for hidden, layers in GRID:
            for seed in range(args.seeds):
                cfg = GNNConfig(hidden=hidden, layers=layers, epochs=args.epochs or st.gnn_epochs,
                                batch_size=st.gnn_batch, ensemble_size=1, n_replay=8)
                ens = GNNEnsemble(sg, cfg, len(STATE_LINK_FEATURES), len(GLOBAL_FEATURES),
                                  device=get_device(args.device), seed=1000 + seed)
                t0 = time.time()
                ens.fit(tr, train_idx, val_idx, seed=1000 + seed, log=lambda *a: None)
                secs = time.time() - t0
                h = pd.DataFrame(ens.history)
                best = float(h["val_z_mse"].min())
                cost = cpu_cost_ms(ens, tr)
                rows.append(dict(network=name, hidden=hidden, layers=layers, seed=seed, val_z_mse=best,
                                 epochs=int(h["epoch"].max() + 1), train_seconds=secs, cpu_ms_per_state_member=cost,
                                 params=sum(p.numel() for p in ens.members[0].parameters())))
                print(rows[-1], flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / f"{name}_gnn_selection.csv", index=False)
        choose(name, df)


def choose(name, df):
    agg = df.groupby(["hidden", "layers"]).agg(val_z_mse=("val_z_mse", "mean"), val_z_mse_sd=("val_z_mse", "std"),
                                               cpu_ms=("cpu_ms_per_state_member", "median")).reset_index()
    cost_p = RESULTS_DIR / "surrogate" / "gnn_cpu_cost.csv"
    source = "timing during selection"
    if cost_p.exists():
        c = pd.read_csv(cost_p)
        c = c[(c["network"] == name) & (c["batch"] == 64)][["hidden", "layers", "ms_per_state_member"]]
        if len(c):
            agg = agg.drop(columns="cpu_ms").merge(c.rename(columns={"ms_per_state_member": "cpu_ms"}),
                                                   on=["hidden", "layers"])
            source = "gnn_cpu_cost.csv (batch 64, single thread)"
    ok = agg[agg["val_z_mse"] <= 1.05 * agg["val_z_mse"].min()]
    pick = ok.sort_values(["cpu_ms", "val_z_mse"]).iloc[0]
    choice = dict(network=name, hidden=int(pick["hidden"]), layers=int(pick["layers"]),
                  val_z_mse=float(pick["val_z_mse"]), cpu_ms_per_state_member=float(pick["cpu_ms"]),
                  cost_source=source, rule="min CPU cost among configs within 5% of the best mean validation z-MSE",
                  grid=agg.to_dict("records"))
    (MODELS_DIR / f"{name}_gnn_config.json").write_text(json.dumps(choice, indent=2))
    print(json.dumps(choice, indent=1))


if __name__ == "__main__":
    main()
