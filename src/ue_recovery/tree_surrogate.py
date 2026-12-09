"""Tree-model surrogate (Bosch-style baseline): gradient-boosted trees on a flat state vector.

Bosch, Rogetzer, van Heeswijk & Mes (arXiv 2602.15554, 2026) pair an XGBoost surrogate with a genetic search for
road-renovation scheduling under user equilibrium. Here the same model family replaces the GNN inside the identical
search framework, so the comparison isolates the surrogate model. Input: residual capacity of every damage-eligible
segment (scenario-independent coordinates, so one model per network transfers across scenarios) plus the global
state features of features.py. Target: z = asinh(y / s_y), the same transformed congestion target as the GNN.
An ensemble of boosters trained with different seeds and row/column subsampling provides a predictive spread.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class TreeConfig:
    ensemble_size: int = 5
    n_estimators: int = 600
    max_depth: int = 6
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: float = 1.0
    early_stopping_rounds: int = 50
    ft_rounds: int = 40          # trees added per online fine-tuning call
    n_jobs: int = 1


class TreeEnsemble:
    def __init__(self, cfg: TreeConfig = TreeConfig(), seed: int = 0):
        self.cfg, self.seed = cfg, seed
        self.models = []
        self.y_scale = 1.0

    def _z(self, y):
        return np.arcsinh(y / self.y_scale)

    def _y(self, z):
        return np.sinh(z) * self.y_scale

    def fit(self, X, y, train_idx, val_idx, log=print):
        import xgboost as xgb
        self.y_scale = max(float(np.median(np.abs(y[train_idx]))), 1e-4)
        z = self._z(y)
        self.models = []
        for m in range(self.cfg.ensemble_size):
            model = xgb.XGBRegressor(n_estimators=self.cfg.n_estimators, max_depth=self.cfg.max_depth,
                                     learning_rate=self.cfg.learning_rate, subsample=self.cfg.subsample,
                                     colsample_bytree=self.cfg.colsample_bytree,
                                     min_child_weight=self.cfg.min_child_weight, random_state=self.seed * 1000 + m,
                                     n_jobs=self.cfg.n_jobs, tree_method="hist",
                                     early_stopping_rounds=self.cfg.early_stopping_rounds)
            model.fit(X[train_idx], z[train_idx], eval_set=[(X[val_idx], z[val_idx])], verbose=False)
            self.models.append(model)
            best = model.best_score if hasattr(model, "best_score") else float("nan")
            log(f"  tree member {m}: best val z-RMSE {best:.5f} ({model.best_iteration + 1} trees)")
        return self

    def predict_y(self, X) -> np.ndarray:
        return np.stack([self._y(m.predict(X)) for m in self.models])

    def fine_tune(self, X, y, replay=None, rng=None):
        """Continue boosting on the run's exact archive (+ replayed pre-training rows)."""
        import xgboost as xgb
        z = self._z(y)
        if replay is not None and rng is not None:
            k = min(len(replay["y"]), len(y))
            ridx = rng.choice(len(replay["y"]), size=k, replace=False)
            X = np.concatenate([X, replay["X"][ridx]])
            z = np.concatenate([z, self._z(replay["y"][ridx])])
        new = []
        self._n_ft = getattr(self, "_n_ft", 0) + 1
        for i, m in enumerate(self.models):
            b = m.get_booster()
            bi = getattr(m, "best_iteration", None)
            if bi is not None:
                b = b[: int(bi) + 1]           # keep only the selected trees, otherwise new trees are never used
            mm = xgb.XGBRegressor(n_estimators=self.cfg.ft_rounds, max_depth=self.cfg.max_depth,
                                  learning_rate=self.cfg.learning_rate, subsample=self.cfg.subsample,
                                  colsample_bytree=self.cfg.colsample_bytree,
                                  min_child_weight=self.cfg.min_child_weight,
                                  random_state=self.seed * 1000 + i + 7919 * self._n_ft, n_jobs=1,
                                  tree_method="hist")
            mm.fit(X, z, xgb_model=b, verbose=False)
            new.append(mm)
        self.models = new

    def clone(self):
        import copy
        c = TreeEnsemble(self.cfg, self.seed)
        c.y_scale = self.y_scale
        c.models = [copy.deepcopy(m) for m in self.models]
        return c

    def save(self, path_prefix):
        import json
        for i, m in enumerate(self.models):
            m.save_model(f"{path_prefix}_m{i}.json")
        with open(f"{path_prefix}_meta.json", "w") as f:
            json.dump(dict(cfg=asdict(self.cfg), seed=self.seed, y_scale=self.y_scale, n=len(self.models)), f)

    @staticmethod
    def load(path_prefix):
        import json
        import xgboost as xgb
        meta = json.load(open(f"{path_prefix}_meta.json"))
        t = TreeEnsemble(TreeConfig(**meta["cfg"]), meta["seed"])
        t.y_scale = meta["y_scale"]
        for i in range(meta["n"]):
            m = xgb.XGBRegressor()
            m.load_model(f"{path_prefix}_m{i}.json")
            t.models.append(m)
        return t
