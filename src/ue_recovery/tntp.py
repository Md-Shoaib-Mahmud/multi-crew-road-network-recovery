"""Parsers for the TNTP format of the Transportation Networks for Research repository.

Format (repository README, "TNTP Data format"):
  * metadata lines ``<KEY> value`` until ``<END OF METADATA>``;
  * comment lines start with ``~``;
  * network file: one directed link per line, fields
    init node, term node, capacity, length, free-flow time, B, power, speed, toll, link type, terminated by ``;``;
  * trip file: ``Origin o`` followed by ``d : flow;`` pairs;
  * flow file (best-known solution): ``From To Volume Cost`` table.

Link travel time = free-flow time * (1 + B * (flow/capacity)^power)  (BPR form, as stated in the README).
Generalized cost  = travel time + toll_factor * toll + distance_factor * length.

The parsers never modify the raw files; they only read them.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

NET_COLUMNS = ["init_node", "term_node", "capacity", "length", "free_flow_time", "b", "power", "speed", "toll",
               "link_type"]


@dataclass
class TNTPMetadata:
    raw: dict = field(default_factory=dict)

    def get_int(self, key: str, default=None):
        v = self.raw.get(key)
        return int(float(v)) if v is not None else default

    def get_float(self, key: str, default=None):
        v = self.raw.get(key)
        return float(v) if v is not None else default


def _read_metadata(lines):
    meta = {}
    end = None
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith("<END OF METADATA>"):
            end = i
            break
        m = re.match(r"<([^>]+)>\s*(.*)", s)
        if m:
            meta[m.group(1).strip().upper()] = m.group(2).strip()
    if end is None:
        raise ValueError("TNTP file has no <END OF METADATA> marker")
    return TNTPMetadata(meta), end


def read_net(path: str | Path) -> tuple[pd.DataFrame, TNTPMetadata]:
    """Read a ``*_net.tntp`` file into a DataFrame with the standard TNTP columns (node ids as in the file, 1-based)."""
    lines = Path(path).read_text().splitlines()
    meta, end = _read_metadata(lines)
    rows = []
    for line in lines[end + 1:]:
        s = line.strip()
        if not s or s.startswith("~"):
            continue
        s = s.replace(";", " ")
        parts = s.split()
        if len(parts) < 10:
            raise ValueError(f"{path}: malformed link line: {line!r}")
        rows.append([float(x) for x in parts[:10]])
    df = pd.DataFrame(rows, columns=NET_COLUMNS)
    df["init_node"] = df["init_node"].astype(int)
    df["term_node"] = df["term_node"].astype(int)
    df["link_type"] = df["link_type"].astype(int)
    n_links = meta.get_int("NUMBER OF LINKS")
    if n_links is not None and n_links != len(df):
        raise ValueError(f"{path}: metadata says {n_links} links, parsed {len(df)}")
    return df, meta


def read_trips(path: str | Path) -> tuple[dict, TNTPMetadata]:
    """Read a ``*_trips.tntp`` file. Returns {(origin, destination): flow} (1-based zone ids) and metadata."""
    text = Path(path).read_text()
    lines = text.splitlines()
    meta, end = _read_metadata(lines)
    body = "\n".join(l for l in lines[end + 1:] if not l.strip().startswith("~"))
    od = {}
    blocks = re.split(r"Origin\s+", body)
    for block in blocks[1:]:
        head, _, rest = block.partition("\n")
        o = int(head.strip().split()[0])
        for m in re.finditer(r"(\d+)\s*:\s*([0-9eE+\-.]+)\s*;", rest):
            d, v = int(m.group(1)), float(m.group(2))
            if v != 0.0:
                od[(o, d)] = od.get((o, d), 0.0) + v
    total = meta.get_float("TOTAL OD FLOW")
    if total is not None:
        s = sum(od.values())
        if abs(s - total) > 1e-6 * max(1.0, abs(total)) + 1e-3:
            raise ValueError(f"{path}: parsed total OD flow {s} differs from metadata {total}")
    return od, meta


def read_flow(path: str | Path) -> pd.DataFrame:
    """Read a best-known ``*_flow.tntp`` solution: columns init_node, term_node, volume, cost."""
    rows = []
    for line in Path(path).read_text().splitlines():
        s = line.strip().replace(";", " ")
        if not s or s.lower().startswith("from"):
            continue
        parts = s.split()
        if len(parts) < 4:
            continue
        try:
            rows.append([int(parts[0]), int(parts[1]), float(parts[2]), float(parts[3])])
        except ValueError:
            continue
    return pd.DataFrame(rows, columns=["init_node", "term_node", "volume", "cost"])


def read_node_coordinates(path: str | Path) -> pd.DataFrame:
    """Read node coordinates from ``*_node.tntp`` (Node X Y) or a GeoJSON point collection with an ``id`` property."""
    path = Path(path)
    if path.suffix.lower() in (".geojson", ".json"):
        gj = json.loads(path.read_text())
        rows = []
        for f in gj["features"]:
            props = f.get("properties", {})
            nid = props.get("id", props.get("node", props.get("Node")))
            x, y = f["geometry"]["coordinates"][:2]
            rows.append([int(nid), float(x), float(y)])
        return pd.DataFrame(rows, columns=["node", "x", "y"])
    rows = []
    for line in path.read_text().splitlines():
        s = line.strip().replace(";", " ")
        parts = s.split()
        if len(parts) < 3:
            continue
        try:
            rows.append([int(parts[0]), float(parts[1]), float(parts[2])])
        except ValueError:
            continue
    return pd.DataFrame(rows, columns=["node", "x", "y"])
