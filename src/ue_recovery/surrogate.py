"""Scenario-level surrogate evaluator used inside the search.

Wraps a pre-trained ensemble (GNN or tree model) for one (network, damage scenario):
  * state features, GNN read-out embeddings and per-member predictions are cached by state bitmask;
  * predicted extra travel time of a state: Delta_hat(S) = TSTT_0 * y_hat(S) + penalty * unmet(S), with unmet(S)
    exact (connectivity) and y_hat the learned congestion part;
  * schedule-level prediction: for every ensemble member the loss sum_i dt_i * Delta_m(S_i), where states already
    in the run's exact archive use their exact value (cache-aware surrogate). Mean and standard deviation over
    members give mu and sigma (the ensemble spread therefore accounts for the correlation between states);
  * online fine-tuning on the run's exact archive (GNN: member heads on cached embeddings; tree model: extra
    boosting rounds).
All time spent here is measured and charged to the run.
"""
from __future__ import annotations

import time

import numpy as np

from .features import state_features, tree_features
from .objective import events_of


class SurrogateEvaluator:
    def __init__(self, kind: str, model, net, sg, scenario, oracle, replay: dict | None = None,
                 ft_max_samples: int = 512, seed: int = 0):
        assert kind in ("gnn", "tree")
        self.kind, self.model, self.net, self.sg, self.sc = kind, model, net, sg, scenario
        self.tstt0 = oracle.tstt0
        self.penalty = oracle.penalty_per_trip
        self.replay = replay                       # tree model only (GNN replay embeddings live in the model)
        self.ft_max_samples = ft_max_samples
        self.rng = np.random.default_rng(seed + 424242)
        self.feat: dict[int, object] = {}
        self.emb: dict[int, np.ndarray] = {}       # GNN: [M, 3H] per state
        self.pred: dict[int, np.ndarray] = {}      # [M] Delta predictions per state
        self.feature_seconds = 0.0
        self.inference_seconds = 0.0
        self.finetune_seconds = 0.0
        self.n_finetunes = 0
        self.n_state_predictions = 0
        self.version = 0

    @property
    def M(self) -> int:
        return len(self.model.members) if self.kind == "gnn" else len(self.model.models)

    def _ensure_features(self, masks):
        t0 = time.perf_counter()
        for m in masks:
            if m not in self.feat:
                self.feat[m] = state_features(self.net, self.sg, self.sc, m)
        self.feature_seconds += time.perf_counter() - t0

    def _ensure_emb(self, masks):
        need = [m for m in masks if m not in self.emb]
        if not need:
            return
        self._ensure_features(need)
        t0 = time.perf_counter()
        ls = np.stack([self.feat[m].link_state for m in need])
        gl = np.stack([self.feat[m].glob for m in need])
        e = self.model.embed(ls, gl)
        for i, m in enumerate(need):
            self.emb[m] = e[:, i]
            self.feat[m].link_state = None      # only the embedding is needed from now on (saves memory)
        self.inference_seconds += time.perf_counter() - t0

    def _raw_y(self, masks) -> np.ndarray:
        if self.kind == "gnn":
            self._ensure_emb(masks)
            t0 = time.perf_counter()
            y = self.model.head_y(np.stack([self.emb[m] for m in masks], axis=1))
        else:
            self._ensure_features(masks)
            for m in masks:
                self.feat[m].link_state = None  # the tree model uses only segment residuals and global features
            t0 = time.perf_counter()
            y = self.model.predict_y(np.stack([tree_features(self.feat[m]) for m in masks]))
        self.inference_seconds += time.perf_counter() - t0
        return y

    def predict_states(self, masks) -> np.ndarray:
        """Per-member Delta predictions [M, len(masks)]."""
        masks = list(masks)
        need = [m for m in dict.fromkeys(masks) if m not in self.pred]
        if need:
            y = self._raw_y(need)
            unmet = np.array([self.feat[m].unmet for m in need])
            d = self.tstt0 * y + self.penalty * unmet[None, :]
            for i, m in enumerate(need):
                self.pred[m] = d[:, i]
            self.n_state_predictions += len(need)
        return np.stack([self.pred[m] for m in masks], axis=1) if masks else np.zeros((self.M, 0))

    def schedule_predictions(self, crews_list, known: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """mu, sigma (over members) and per-member losses [M, S] for a list of schedules (crew lists)."""
        events = []
        need = set()
        for crews in crews_list:
            masks, dts = events_of(crews, self.sc.duration)
            events.append((masks, dts))
            need.update(m for m in masks if m not in known)
        if need:
            self.predict_states(list(need))
        out = np.zeros((self.M, len(crews_list)))
        for s, (masks, dts) in enumerate(events):
            tot = np.zeros(self.M)
            for m, dt in zip(masks, dts):
                v = known.get(m)
                tot += dt * (v if v is not None else self.pred[m])
            out[:, s] = tot
        sd = out.std(0, ddof=1) if self.M > 1 else np.zeros(len(crews_list))
        return out.mean(0), sd, out

    def fine_tune(self, archive_known: dict, new_masks: list):
        """Fine-tune on exact states of the run: all new states plus a random sample of older ones (capped)."""
        t0 = time.perf_counter()
        full = (1 << self.sc.n) - 1
        new = [m for m in dict.fromkeys(new_masks) if m != full]
        new_set = set(new)
        old = [m for m in archive_known if m != full and m not in new_set]
        k_old = max(0, min(len(old), self.ft_max_samples - len(new)))
        old = [int(x) for x in self.rng.choice(np.array(old, dtype=np.int64), size=k_old, replace=False)] if k_old else []
        masks = new[-self.ft_max_samples:] + old
        if not masks:
            return
        self._ensure_features(masks)
        if self.kind == "gnn":
            self._ensure_emb(masks)
        t0 = time.perf_counter()        # feature/embedding time is already counted in its own buckets
        unmet = np.array([self.feat[m].unmet for m in masks])
        delta = np.array([archive_known[m] for m in masks])
        y = (delta - self.penalty * unmet) / self.tstt0
        if self.kind == "gnn":
            self.model.fine_tune_heads(np.stack([self.emb[m] for m in masks], axis=1), y, self.rng)
        else:
            X = np.stack([tree_features(self.feat[m]) for m in masks])
            self.model.fine_tune(X, y, self.replay, self.rng)
        self.pred.clear()
        self.version += 1
        self.n_finetunes += 1
        self.finetune_seconds += time.perf_counter() - t0

    @property
    def overhead_seconds(self) -> float:
        return self.feature_seconds + self.inference_seconds + self.finetune_seconds
