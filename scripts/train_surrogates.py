"""Pre-train the surrogates of one network (GNN deep ensemble, tree ensemble, ridge reference) on the training
scenarios only, select epochs on the validation scenarios, and evaluate on the unseen test scenarios.

    python scripts/train_surrogates.py --networks SiouxFalls [--models gnn tree ridge] [--device auto]

Outputs: models/<net>_gnn.pt, models/<net>_tree_*.json, results/surrogate/<net>_*.csv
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
from ue_recovery.datagen import load_dataset, make_oracle, network_and_baseline, load_scenarios  # noqa: E402
from ue_recovery.features import GLOBAL_FEATURES, STATE_LINK_FEATURES  # noqa: E402
from ue_recovery.surrogate_eval import grouped_metrics  # noqa: E402


def seg_residual_matrix(meta, sg, scen_by_id, n_states):
    """Tree-model inputs (residual capacity per eligible segment) rebuilt from scenario + mask."""
    pos = {int(s): i for i, s in enumerate(sg.eligible_segments)}
    X = np.ones((n_states, len(sg.eligible_segments)), dtype=np.float32)
    for r, (sid, mask) in enumerate(zip(meta["scenario_id"], meta["mask"])):
        sc = scen_by_id[sid]
        for j, s in enumerate(sc.segments):
            if not (int(mask) >> j) & 1:
                X[r, pos[int(s)]] = sc.residual[j]
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--networks", nargs="+", default=list(NETWORKS))
    ap.add_argument("--models", nargs="+", default=["gnn", "tree", "ridge"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ensemble", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repair", action="store_true",
                    help="load the saved GNN ensemble and apply the convergence rule (retrain outlier members)")
    ap.add_argument("--eval-only", action="store_true",
                    help="load the saved models and only recompute the metrics (e.g. after a penalty change)")
    args = ap.parse_args()
    import torch
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    from ue_recovery.gnn import GNNConfig, GNNEnsemble, get_device
    from ue_recovery.tree_surrogate import TreeConfig, TreeEnsemble

    out_dir = RESULTS_DIR / "surrogate"
    out_dir.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name in args.networks:
        st = NETWORKS[name]
        net, base, sg = network_and_baseline(name)
        tr, mtr = load_dataset(PROCESSED_DIR / "surrogate_data" / f"{name}_train")
        te, mte = load_dataset(PROCESSED_DIR / "surrogate_data" / f"{name}_test")
        scen = {s.scenario_id: s for s in load_scenarios(PROCESSED_DIR / "scenarios" / f"{name}_train.json")}
        scen.update({s.scenario_id: s for s in load_scenarios(PROCESSED_DIR / "scenarios" / f"{name}_test.json")})
        any_sc = next(iter(scen.values()))
        orc = make_oracle(name, any_sc)
        tstt0, pen = orc.tstt0, orc.penalty_per_trip
        assert abs(tstt0 - base.tstt) < 1e-9 * tstt0
        # Delta under the *current* objective (the stored column used the penalty at generation time); the learned
        # target y does not depend on the penalty
        for m in (mtr, mte):
            m["delta"] = orc.delta_from(m["tstt"], m["unmet"])
        train_idx = np.flatnonzero(mtr["split"].to_numpy() == "train")
        val_idx = np.flatnonzero(mtr["split"].to_numpy() == "val")
        # leakage guards: scenario-level split; test scenarios never appear in training data
        assert set(mtr.loc[train_idx, "scenario_id"]).isdisjoint(set(mtr.loc[val_idx, "scenario_id"]))
        assert set(mtr["scenario_id"]).isdisjoint(set(mte["scenario_id"]))
        print(f"== {name}: train {len(train_idx)} states / val {len(val_idx)} / test {len(mte)} "
              f"(scenarios {mtr.loc[train_idx, 'scenario_id'].nunique()}/{mtr.loc[val_idx, 'scenario_id'].nunique()}"
              f"/{mte['scenario_id'].nunique()})")
        # A state is fully described by its remaining damaged (segment, residual) set; the same configuration can occur
        # in different scenarios (e.g. one damaged segment left). Flag validation/test states whose configuration also
        # occurs among the training states; metrics are reported with and without them ("config_unseen_in_train").
        def config_key(sid, mask):
            sc = scen[sid]
            return frozenset((int(seg), float(res)) for j, (seg, res) in enumerate(zip(sc.segments, sc.residual))
                             if not (int(mask) >> j) & 1)
        train_cfg = {config_key(a, b) for a, b in zip(mtr.loc[train_idx, "scenario_id"], mtr.loc[train_idx, "mask"])}
        mtr["config_in_train"] = [config_key(a, b) in train_cfg for a, b in zip(mtr["scenario_id"], mtr["mask"])]
        mte["config_in_train"] = [config_key(a, b) in train_cfg for a, b in zip(mte["scenario_id"], mte["mask"])]
        info_overlap = dict(val_states_config_in_train=int(mtr.loc[val_idx, "config_in_train"].sum()),
                            test_states_config_in_train=int(mte["config_in_train"].sum()))
        print("configuration overlap with training states:", info_overlap)
        val_meta = mtr.iloc[val_idx].reset_index(drop=True)
        rows, preds = [], {}
        info_path = out_dir / f"{name}_train_info.json"
        old_info = json.loads(info_path.read_text()) if ((args.eval_only or args.repair) and info_path.exists()) else {}
        info = dict(old_info)
        info.update(network=name, tstt0=tstt0, penalty_per_trip=pen, n_train=len(train_idx), n_val=len(val_idx),
                    n_test=len(mte), **info_overlap)
        if "gnn" in args.models:
            hidden, layers = st.gnn_hidden, st.gnn_layers
            sel = MODELS_DIR / f"{name}_gnn_config.json"
            if sel.exists():       # architecture chosen on validation data by scripts/select_gnn.py
                c = json.loads(sel.read_text())
                hidden, layers = int(c["hidden"]), int(c["layers"])
            info["gnn_hidden"], info["gnn_layers"] = hidden, layers
            cfg = GNNConfig(hidden=hidden, layers=layers, epochs=args.epochs or st.gnn_epochs,
                            batch_size=st.gnn_batch, ensemble_size=args.ensemble or GNNConfig.ensemble_size,
                            patience=st.gnn_patience, min_epochs=min(st.gnn_min_epochs, args.epochs or st.gnn_epochs),
                            aux_weight=st.gnn_aux_weight)
            dev = get_device(args.device)
            if args.repair:
                import pandas as pd_
                ens = GNNEnsemble.load(MODELS_DIR / f"{name}_gnn.pt", sg, device=dev)
                hist_p = out_dir / f"{name}_gnn_history.csv"
                h = pd_.read_csv(hist_p)
                mv = ens.member_val or h.groupby("member")["val_z_mse"].min().sort_index().tolist()
                ens.history = h.to_dict("records")
                ens.cfg.patience, ens.cfg.min_epochs = st.gnn_patience, st.gnn_min_epochs
                ens.cfg.aux_weight = st.gnn_aux_weight
                ev = ens.repair_outliers(tr, train_idx, val_idx, seed=args.seed, member_val=mv)
                info["gnn_retrain_events"] = ev
                ens.save(MODELS_DIR / f"{name}_gnn.pt")
                pd.DataFrame(ens.history).to_csv(hist_p, index=False)
            elif args.eval_only:
                ens = GNNEnsemble.load(MODELS_DIR / f"{name}_gnn.pt", sg, device=dev)
            else:
                ens = GNNEnsemble(sg, cfg, len(STATE_LINK_FEATURES), len(GLOBAL_FEATURES), device=dev, seed=args.seed)
                t0 = time.time()
                ens.fit(tr, train_idx, val_idx, seed=args.seed)
                info["gnn_train_seconds"] = time.time() - t0
                info["gnn_member_val_z_mse"] = ens.member_val
                info["gnn_retrain_events"] = ens.retrain_events
                info["gnn_device"] = str(dev)
                info["gnn_params_per_member"] = sum(p.numel() for p in ens.members[0].parameters())
                ens.save(MODELS_DIR / f"{name}_gnn.pt")
                pd.DataFrame(ens.history).to_csv(out_dir / f"{name}_gnn_history.csv", index=False)
            t0 = time.time()
            p_val = ens.predict_y(tr["link_state"][val_idx], tr["glob"][val_idx])
            p_te = ens.predict_y(te["link_state"], te["glob"])
            info["gnn_inference_ms_per_state"] = 1000 * (time.time() - t0) / (len(val_idx) + len(mte))
            rows += [dict(r, split="val") for r in grouped_metrics(val_meta, p_val, tstt0, pen, "gnn")]
            rows += [dict(r, split="test") for r in grouped_metrics(mte, p_te, tstt0, pen, "gnn")]
            preds["gnn"] = p_te
            fl = ens.predict_flows(te["link_state"][:64], te["glob"][:64]).mean(0)
            info["gnn_flow_vc_mae_test64"] = float(np.mean(np.abs(fl - te["vc"][:64])))
        if "tree" in args.models:
            Xtr = np.concatenate([seg_residual_matrix(mtr, sg, scen, len(mtr)), tr["glob"]], 1)
            Xte = np.concatenate([seg_residual_matrix(mte, sg, scen, len(mte)), te["glob"]], 1)
            if args.eval_only:
                tens = TreeEnsemble.load(str(MODELS_DIR / f"{name}_tree"))
            else:
                tens = TreeEnsemble(TreeConfig(n_jobs=4), seed=args.seed)
                t0 = time.time()
                tens.fit(Xtr, tr["y"], train_idx, val_idx)
                info["tree_train_seconds"] = time.time() - t0
                tens.save(str(MODELS_DIR / f"{name}_tree"))
            p_val = tens.predict_y(Xtr[val_idx])
            p_te = tens.predict_y(Xte)
            rows += [dict(r, split="val") for r in grouped_metrics(val_meta, p_val, tstt0, pen, "tree")]
            rows += [dict(r, split="test") for r in grouped_metrics(mte, p_te, tstt0, pen, "tree")]
            preds["tree"] = p_te
        if "ridge" in args.models:
            from sklearn.linear_model import RidgeCV
            ys = max(float(np.median(np.abs(tr["y"][train_idx]))), 1e-4)
            r = RidgeCV(alphas=np.logspace(-4, 3, 15)).fit(tr["glob"][train_idx], np.arcsinh(tr["y"][train_idx] / ys))
            p_val = (np.sinh(r.predict(tr["glob"][val_idx])) * ys)[None, :]
            p_te = (np.sinh(r.predict(te["glob"])) * ys)[None, :]
            rows += [dict(r_, split="val") for r_ in grouped_metrics(val_meta, p_val, tstt0, pen, "ridge_global")]
            rows += [dict(r_, split="test") for r_ in grouped_metrics(mte, p_te, tstt0, pen, "ridge_global")]
            preds["ridge_global"] = p_te
        met = pd.DataFrame(rows)
        met.insert(0, "network", name)
        met.to_csv(out_dir / f"{name}_surrogate_metrics.csv", index=False)
        pt = mte[["scenario_id", "damage_type", "n", "mask", "n_repaired", "unmet", "y", "delta",
                  "config_in_train"]].copy()
        for k, p in preds.items():
            pt[f"{k}_y_mean"] = p.mean(0)
            pt[f"{k}_y_sd"] = p.std(0, ddof=1) if p.shape[0] > 1 else 0.0
        pt.to_csv(out_dir / f"{name}_test_predictions.csv", index=False)
        info_path.write_text(json.dumps(info, indent=2))
        show = met[met.subset == "all"][["model", "split", "r2_delta", "r2_asinh_y", "median_rel_err_delta",
                                         "mean_within_scenario_kendall", "coverage_2sd"]]
        print(show.to_string(index=False))
        print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
