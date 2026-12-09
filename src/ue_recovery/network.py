"""Network data structure used by the equilibrium solver, the scenario generator and the surrogates.

Conventions
-----------
* Nodes are re-indexed 0..N-1 (TNTP id - 1). Zones are TNTP nodes 1..Z, i.e. indices 0..Z-1.
* ``first_thru_node`` (TNTP metadata, 1-based): nodes with id < first_thru_node are zones that traffic may not pass
  through (only start or end a trip there). With first_thru_node == 1 every node is a through node.
* A *segment* is a physical road element: a directed link together with its reverse link if the reverse exists.
  Repair jobs are segments (an earthquake-damaged bridge or road closes both directions); this is configurable
  (``job_unit="link"`` treats every directed link as its own job).
* Centroid connectors are never damaged: links incident to a non-through zone node (first_thru_node > 1) and, for
  Chicago-Sketch, link type 3 (free-flow time 0, the zone connectors of that network).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import tntp


@dataclass
class NetworkSpec:
    """How to load one TNTP network (raw file names and dataset-documented settings)."""
    name: str
    folder: str
    net_file: str
    trips_file: str
    flow_file: str | None = None
    node_file: str | None = None
    # Generalized cost weights from the network README ("Generalized Cost Weights").
    toll_factor: float = 0.0
    distance_factor: float = 0.0
    # Link types that are centroid connectors (never damaged) in addition to links touching non-through zones.
    connector_link_types: tuple = ()
    # Best-known Beckmann objective stated in the README (for validation), if any.
    readme_objective: float | None = None
    time_unit: str = ""
    notes: str = ""


# Settings transcribed from the README.md of each network folder (data/raw/TransportationNetworks/<net>/README.md).
NETWORK_SPECS = {
    "SiouxFalls": NetworkSpec(
        name="SiouxFalls", folder="SiouxFalls", net_file="SiouxFalls_net.tntp", trips_file="SiouxFalls_trips.tntp",
        flow_file="SiouxFalls_flow.tntp", node_file="SiouxFalls_node.tntp", toll_factor=0.0, distance_factor=0.0,
        readme_objective=42.31335287107440, time_unit="0.01 h (README: often viewed as minutes)",
        notes="README: not a realistic network; good for code debugging. OD flows = original x 100."),
    "Anaheim": NetworkSpec(
        name="Anaheim", folder="Anaheim", net_file="Anaheim_net.tntp", trips_file="Anaheim_trips.tntp",
        flow_file="Anaheim_flow.tntp", node_file="anaheim_nodes.geojson", toll_factor=0.0, distance_factor=0.0,
        time_unit="minutes", notes="1992 network (Ban & Jayakrishnan); first thru node 39."),
    "ChicagoSketch": NetworkSpec(
        name="ChicagoSketch", folder="Chicago-Sketch", net_file="ChicagoSketch_net.tntp",
        trips_file="ChicagoSketch_trips.tntp", flow_file="ChicagoSketch_flow.tntp", node_file="ChicagoSketch_node.tntp",
        toll_factor=0.02, distance_factor=0.04, connector_link_types=(3,), readme_objective=17313018.7387477,
        time_unit="minutes",
        notes="README: original demand gives low congestion; doubling the trip table is recommended for algorithm "
              "testing. Generalized cost weights: toll 0.02 min/cent, distance 0.04 min/mile."),
    "EasternMassachusetts": NetworkSpec(
        name="EasternMassachusetts", folder="Eastern-Massachusetts", net_file="EMA_net.tntp",
        trips_file="EMA_trips.tntp", time_unit="hours",
        notes="README: estimated degree-8 polynomial cost; the BPR form in the file is the suggested test function."),
    "Braess": NetworkSpec(
        name="Braess", folder="Braess-Example", net_file="Braess_net.tntp", trips_file="Braess_trips.tntp",
        notes="Braess paradox example (validation only)."),
}


@dataclass
class Network:
    name: str
    n_nodes: int
    n_zones: int
    first_thru_node: int          # 1-based, as in TNTP
    init: np.ndarray              # int64 [L]
    term: np.ndarray              # int64 [L]
    capacity: np.ndarray          # float64 [L]
    length: np.ndarray
    fft: np.ndarray
    b: np.ndarray
    power: np.ndarray
    toll: np.ndarray
    link_type: np.ndarray
    gc_const: np.ndarray          # toll_factor*toll + distance_factor*length (constant part of generalized cost)
    od: np.ndarray                # float64 [Z, Z] demand (already multiplied by demand_multiplier)
    demand_multiplier: float = 1.0
    node_xy: np.ndarray | None = None   # float64 [N, 2] or None
    # derived
    fs_start: np.ndarray = field(default=None, repr=False)   # CSR forward star [N+1]
    fs_link: np.ndarray = field(default=None, repr=False)    # link ids sorted by init node
    is_thru: np.ndarray = field(default=None, repr=False)    # bool [N]
    reverse: np.ndarray = field(default=None, repr=False)    # reverse link id or -1
    segment_of_link: np.ndarray = field(default=None, repr=False)
    segments: list = field(default=None, repr=False)          # list of tuples of link ids
    damage_eligible_segment: np.ndarray = field(default=None, repr=False)
    spec: NetworkSpec | None = field(default=None, repr=False)

    @property
    def n_links(self) -> int:
        return int(self.init.shape[0])

    @property
    def total_demand(self) -> float:
        return float(self.od.sum())

    def finalize(self, job_unit: str = "segment"):
        L, N = self.n_links, self.n_nodes
        order = np.lexsort((self.term, self.init))
        self.fs_link = order.astype(np.int64)
        counts = np.bincount(self.init, minlength=N)
        self.fs_start = np.zeros(N + 1, dtype=np.int64)
        np.cumsum(counts, out=self.fs_start[1:])
        self.is_thru = np.ones(N, dtype=np.bool_)
        if self.first_thru_node > 1:
            self.is_thru[: self.first_thru_node - 1] = False
        key = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(self.init, self.term))}
        if len(key) != L:
            raise ValueError(f"{self.name}: parallel links (duplicate init/term pairs) are not supported")
        self.reverse = np.array([key.get((int(b), int(a)), -1) for a, b in zip(self.init, self.term)], dtype=np.int64)
        seg_of = -np.ones(L, dtype=np.int64)
        segs = []
        for k in range(L):
            if seg_of[k] >= 0:
                continue
            r = self.reverse[k]
            members = (k,) if (job_unit == "link" or r < 0) else (k, int(r))
            for m in members:
                seg_of[m] = len(segs)
            segs.append(members)
        self.segment_of_link = seg_of
        self.segments = segs
        connector = np.zeros(L, dtype=np.bool_)
        if self.first_thru_node > 1:
            zone_limit = self.first_thru_node - 1
            connector |= (self.init < zone_limit) | (self.term < zone_limit)
        if self.spec is not None and self.spec.connector_link_types:
            connector |= np.isin(self.link_type, np.array(self.spec.connector_link_types))
        self.damage_eligible_segment = np.array([not connector[list(s)].any() for s in segs], dtype=np.bool_)
        return self

    def link_cost(self, flow: np.ndarray, cap_factor: np.ndarray | None = None) -> np.ndarray:
        cap = self.capacity if cap_factor is None else self.capacity * cap_factor
        with np.errstate(divide="ignore", invalid="ignore"):
            t = self.fft * (1.0 + self.b * np.power(np.where(cap > 0, flow / np.where(cap > 0, cap, 1.0), 0.0),
                                                    self.power))
        return t

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        for a in (self.init, self.term, self.capacity, self.fft, self.b, self.power, self.gc_const, self.od):
            h.update(np.ascontiguousarray(a).tobytes())
        h.update(str(self.first_thru_node).encode())
        return h.hexdigest()[:16]

    def summary(self) -> dict:
        return dict(network=self.name, nodes=self.n_nodes, links=self.n_links, zones=self.n_zones,
                    first_thru_node=self.first_thru_node, segments=len(self.segments),
                    damage_eligible_segments=int(self.damage_eligible_segment.sum()),
                    od_pairs_positive=int((self.od > 0).sum()), total_demand=self.total_demand,
                    demand_multiplier=self.demand_multiplier, fingerprint=self.fingerprint())


def load_network(raw_root: str | Path, name: str, demand_multiplier: float = 1.0, job_unit: str = "segment") -> Network:
    """Load a TNTP network from the raw data folder (never modifies the raw files)."""
    spec = NETWORK_SPECS[name]
    folder = Path(raw_root) / spec.folder
    net_df, meta = tntp.read_net(folder / spec.net_file)
    od_dict, tmeta = tntp.read_trips(folder / spec.trips_file)
    n_nodes = meta.get_int("NUMBER OF NODES")
    n_zones = meta.get_int("NUMBER OF ZONES")
    ftn = meta.get_int("FIRST THRU NODE", 1)
    if tmeta.get_int("NUMBER OF ZONES") != n_zones:
        raise ValueError(f"{name}: zone count differs between net and trips files")
    if net_df[["init_node", "term_node"]].to_numpy().max() > n_nodes:
        raise ValueError(f"{name}: link references a node id above NUMBER OF NODES")
    od = np.zeros((n_zones, n_zones), dtype=np.float64)
    for (o, d), v in od_dict.items():
        if o == d:
            continue  # intra-zonal trips never load the network
        od[o - 1, d - 1] += v
    od *= demand_multiplier
    node_xy = None
    if spec.node_file and (folder / spec.node_file).exists():
        c = tntp.read_node_coordinates(folder / spec.node_file)
        xy = np.full((n_nodes, 2), np.nan)
        for nid, x, y in c[["node", "x", "y"]].itertuples(index=False):
            if 1 <= nid <= n_nodes:
                xy[int(nid) - 1] = (x, y)
        node_xy = xy
    if not (net_df["capacity"] > 0).all():
        raise ValueError(f"{name}: non-positive link capacity")
    if not (net_df["free_flow_time"] >= 0).all():
        raise ValueError(f"{name}: negative free-flow time")
    gc = spec.toll_factor * net_df["toll"].to_numpy() + spec.distance_factor * net_df["length"].to_numpy()
    net = Network(
        name=name, n_nodes=n_nodes, n_zones=n_zones, first_thru_node=ftn,
        init=net_df["init_node"].to_numpy(np.int64) - 1, term=net_df["term_node"].to_numpy(np.int64) - 1,
        capacity=net_df["capacity"].to_numpy(np.float64), length=net_df["length"].to_numpy(np.float64),
        fft=net_df["free_flow_time"].to_numpy(np.float64), b=net_df["b"].to_numpy(np.float64),
        power=net_df["power"].to_numpy(np.float64), toll=net_df["toll"].to_numpy(np.float64),
        link_type=net_df["link_type"].to_numpy(np.int64), gc_const=gc.astype(np.float64), od=od,
        demand_multiplier=demand_multiplier, node_xy=node_xy, spec=spec)
    return net.finalize(job_unit=job_unit)


def network_to_frames(net: Network) -> dict:
    """Processed, research-ready tables for export (0-based ids plus original 1-based ids)."""
    links = pd.DataFrame(dict(
        link_id=np.arange(net.n_links), init_node=net.init + 1, term_node=net.term + 1, capacity=net.capacity,
        length=net.length, free_flow_time=net.fft, b=net.b, power=net.power, toll=net.toll, link_type=net.link_type,
        gc_const=net.gc_const, reverse_link_id=net.reverse, segment_id=net.segment_of_link,
        damage_eligible=net.damage_eligible_segment[net.segment_of_link]))
    nodes = pd.DataFrame(dict(node=np.arange(net.n_nodes) + 1, is_zone=np.arange(net.n_nodes) < net.n_zones,
                              is_thru=net.is_thru))
    if net.node_xy is not None:
        nodes["x"], nodes["y"] = net.node_xy[:, 0], net.node_xy[:, 1]
    oz, dz = np.nonzero(net.od)
    od = pd.DataFrame(dict(origin=oz + 1, destination=dz + 1, demand=net.od[oz, dz]))
    segs = pd.DataFrame(dict(segment_id=np.arange(len(net.segments)),
                             links=[";".join(str(x) for x in s) for s in net.segments],
                             n_directions=[len(s) for s in net.segments],
                             damage_eligible=net.damage_eligible_segment))
    return dict(links=links, nodes=nodes, od=od, segments=segs)


def save_summary_json(net: Network, path: str | Path):
    Path(path).write_text(json.dumps(net.summary(), indent=2))
