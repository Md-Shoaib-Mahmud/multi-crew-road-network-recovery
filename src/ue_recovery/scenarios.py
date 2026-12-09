"""Synthetic post-disaster damage scenarios on the TNTP networks.

The TNTP data contain no damage information, so damage scenarios must be generated (Idea 2, section H: "damage
scenarios must be generated (seeded random and spatially clustered), so that part is synthetic"). This module is
the only place where synthetic data enter the study. Every scenario is a pure function of
(network, ScenarioConfig, seed), so it can be regenerated bit-for-bit.

Damage model (stylized; all parameters are in ScenarioConfig and documented in reports/DATASET_REPORT.md):
  * Repair jobs are physical segments (both directions of a two-way road) that are not centroid connectors.
  * ``random``: n segments drawn uniformly without replacement.
  * ``clustered`` (earthquake-like spatial correlation): an epicentre is placed at the midpoint of a uniformly drawn
    eligible segment; n segments are drawn without replacement with probability proportional to
    exp(-d / (corr_length * D)), d = distance from the epicentre to the segment midpoint, D = diagonal of the network
    bounding box.
  * Severity: a damaged segment is closed (residual capacity 0) with probability p_closed (for ``clustered`` the
    probability decays with distance: p_closed * exp(-d / (corr_length * D)) rescaled so that the epicentre value
    is p_closed_max); otherwise its capacity is reduced to a residual fraction drawn from partial_levels.
  * Repair duration (days, integer): closed ~ U{dur_closed}, partial ~ U{dur_partial}.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

import numpy as np

from .network import Network


@dataclass(frozen=True)
class ScenarioConfig:
    damage_type: str = "random"            # "random" | "clustered"
    n_damaged: int = 10
    p_closed: float = 0.4                  # random damage: probability that a damaged segment is closed
    p_closed_max: float = 0.7              # clustered damage: closure probability at the epicentre
    partial_levels: tuple = (0.25, 0.5, 0.75)   # residual capacity fractions of partially damaged segments
    dur_closed: tuple = (10, 30)           # inclusive integer range, days
    dur_partial: tuple = (3, 12)           # inclusive integer range, days
    corr_length: float = 0.15              # clustered damage: correlation length as a share of the bbox diagonal


@dataclass
class DamageScenario:
    scenario_id: str
    network: str
    seed: int
    config: ScenarioConfig
    segments: np.ndarray            # int64 [n] damaged segment ids (sorted ascending)
    residual: np.ndarray            # float64 [n] residual capacity fraction (0 = closed)
    duration: np.ndarray            # int64 [n] repair duration in days
    epicenter: tuple | None = None
    split: str = ""                 # "train" | "val" | "test" ...

    @property
    def n(self) -> int:
        return int(self.segments.shape[0])

    def link_jobs(self, net: Network) -> list:
        """For every job (damaged segment) the list of directed link ids it contains."""
        return [list(net.segments[s]) for s in self.segments]

    def cap_factor(self, net: Network, repaired: np.ndarray) -> np.ndarray:
        """Per-link capacity factor for a state in which ``repaired[j]`` (bool, per job) jobs are repaired."""
        cf = np.ones(net.n_links)
        for j, s in enumerate(self.segments):
            if not repaired[j]:
                for a in net.segments[s]:
                    cf[a] = self.residual[j]
        return cf

    def to_dict(self) -> dict:
        return dict(scenario_id=self.scenario_id, network=self.network, seed=self.seed, split=self.split,
                    config=asdict(self.config), segments=self.segments.tolist(), residual=self.residual.tolist(),
                    duration=self.duration.tolist(), epicenter=None if self.epicenter is None else list(self.epicenter))

    @staticmethod
    def from_dict(d: dict) -> "DamageScenario":
        cfg = d["config"]
        cfg = ScenarioConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in cfg.items()})
        return DamageScenario(scenario_id=d["scenario_id"], network=d["network"], seed=int(d["seed"]), config=cfg,
                              segments=np.array(d["segments"], dtype=np.int64),
                              residual=np.array(d["residual"], dtype=np.float64),
                              duration=np.array(d["duration"], dtype=np.int64),
                              epicenter=None if d.get("epicenter") is None else tuple(d["epicenter"]),
                              split=d.get("split", ""))


def segment_midpoints(net: Network) -> np.ndarray:
    if net.node_xy is None or np.isnan(net.node_xy).any():
        raise ValueError(f"{net.name}: node coordinates are required for clustered damage")
    mids = np.zeros((len(net.segments), 2))
    for s, links in enumerate(net.segments):
        a = links[0]
        mids[s] = 0.5 * (net.node_xy[net.init[a]] + net.node_xy[net.term[a]])
    return mids


def generate_scenario(net: Network, cfg: ScenarioConfig, seed: int, split: str = "", prefix: str = "") -> DamageScenario:
    rng = np.random.default_rng(seed)
    elig = np.flatnonzero(net.damage_eligible_segment)
    if cfg.n_damaged > len(elig):
        raise ValueError(f"{net.name}: n_damaged={cfg.n_damaged} exceeds {len(elig)} eligible segments")
    epic = None
    if cfg.damage_type == "random":
        segs = rng.choice(elig, size=cfg.n_damaged, replace=False)
        p_closed = np.full(cfg.n_damaged, cfg.p_closed)
    elif cfg.damage_type == "clustered":
        mids = segment_midpoints(net)
        diag = float(np.linalg.norm(np.nanmax(net.node_xy, 0) - np.nanmin(net.node_xy, 0)))
        epic = tuple(mids[rng.choice(elig)])
        d = np.linalg.norm(mids[elig] - np.array(epic), axis=1)
        w = np.exp(-d / (cfg.corr_length * diag))
        w = w / w.sum()
        segs = rng.choice(elig, size=cfg.n_damaged, replace=False, p=w)
        dsel = np.linalg.norm(mids[segs] - np.array(epic), axis=1)
        p_closed = cfg.p_closed_max * np.exp(-dsel / (cfg.corr_length * diag))
    else:
        raise ValueError(f"unknown damage_type {cfg.damage_type!r}")
    closed = rng.random(cfg.n_damaged) < p_closed
    partial = rng.choice(np.array(cfg.partial_levels, dtype=np.float64), size=cfg.n_damaged)
    residual = np.where(closed, 0.0, partial)
    dur = np.where(closed, rng.integers(cfg.dur_closed[0], cfg.dur_closed[1] + 1, size=cfg.n_damaged),
                   rng.integers(cfg.dur_partial[0], cfg.dur_partial[1] + 1, size=cfg.n_damaged)).astype(np.int64)
    order = np.argsort(segs)
    sid = f"{prefix}{net.name}_{cfg.damage_type[0].upper()}{cfg.n_damaged}_s{seed}"
    return DamageScenario(scenario_id=sid, network=net.name, seed=int(seed), config=cfg,
                          segments=segs[order].astype(np.int64), residual=residual[order],
                          duration=dur[order], epicenter=epic, split=split)


def scenario_hash(sc: DamageScenario) -> str:
    return hashlib.sha256(json.dumps(sc.to_dict(), sort_keys=True).encode()).hexdigest()[:12]
