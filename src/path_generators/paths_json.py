"""JSON read/write helpers for demand path sets."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

logger = logging.getLogger("rsa")


def save_paths_json(data: Dict[str, Any], path: Path, *, indent: int = 2) -> None:
    """Save all demands' paths to a single JSON file deterministically."""
    normalized = _normalize_payload(data)
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(normalized, indent=int(indent), sort_keys=True) + "\n",
        encoding="utf-8",
    )
    logger.info("Paths JSON saved: %s demands=%d", path, len(normalized))


def load_paths_json(path: Path) -> Dict[str, Any]:
    """Load paths JSON and return raw dict (arcs are [u,v] lists as stored)."""
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Paths JSON not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("Paths JSON top-level object must be a dict.")
    logger.info("Paths JSON loaded: %s demands=%d", path, len(raw))
    return raw


def load_paths_as_nodes_map(path: Path) -> Dict[str, List[List[int]]]:
    """Load paths JSON and return {demand_id: [nodes_path,...]}."""
    data = load_paths_json(path)
    return {d_id: [p["nodes"] for p in d["paths"]] for d_id, d in data.items()}


def load_paths_as_arcs_map(path: Path) -> Dict[str, List[List[Tuple[int, int]]]]:
    """Load paths JSON and return {demand_id: [arc_path,...]} with (u,v) tuples."""
    data = load_paths_json(path)
    out: Dict[str, List[List[Tuple[int, int]]]] = {}
    for d_id, d in data.items():
        out[d_id] = [[(int(a[0]), int(a[1])) for a in p["arcs"]] for p in d["paths"]]
    return out


def _normalize_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize payload types to make JSON output stable and strict."""
    if not isinstance(data, dict):
        raise TypeError("paths payload must be a dict.")

    out: Dict[str, Any] = {}
    for demand_id, entry in data.items():
        d_id = str(demand_id)
        if not isinstance(entry, dict):
            raise TypeError(f"Demand entry must be a dict: {d_id}")
        source = _req_int(entry, "source", d_id)
        target = _req_int(entry, "target", d_id)
        paths = entry.get("paths", [])
        if paths is None:
            paths = []
        if not isinstance(paths, list):
            raise TypeError(f"'paths' must be a list for demand: {d_id}")

        norm_paths = [_normalize_path_record(p, d_id, i) for i, p in enumerate(paths)]
        out[d_id] = {"source": source, "target": target, "paths": norm_paths}

    return out


def _normalize_path_record(rec: Any, demand_id: str, idx: int) -> Dict[str, Any]:
    """Normalize one path record and enforce (nodes <-> arcs) consistency."""
    if not isinstance(rec, dict):
        raise TypeError(f"Path record must be a dict: demand={demand_id} idx={idx}")

    nodes = rec.get("nodes", [])
    arcs = rec.get("arcs", [])

    nodes_i = _as_int_list(nodes, ctx=f"demand={demand_id} path={idx} nodes")
    arcs_ij = _as_arc_list(arcs, ctx=f"demand={demand_id} path={idx} arcs")

    if arcs_ij and nodes_i:
        expected = [[nodes_i[i], nodes_i[i + 1]] for i in range(len(nodes_i) - 1)]
        if expected != arcs_ij:
            raise ValueError(
                f"Inconsistent nodes/arcs: demand={demand_id} idx={idx} nodes={nodes_i} arcs={arcs_ij}"
            )
    if nodes_i and not arcs_ij and len(nodes_i) > 1:
        arcs_ij = [[nodes_i[i], nodes_i[i + 1]] for i in range(len(nodes_i) - 1)]
    if arcs_ij and not nodes_i:
        nodes_i = _arcs_to_nodes(arcs_ij, ctx=f"demand={demand_id} path={idx}")

    return {"nodes": nodes_i, "arcs": arcs_ij}


def _req_int(entry: Dict[str, Any], key: str, demand_id: str) -> int:
    """Read required int from dict."""
    if key not in entry:
        raise ValueError(f"Missing key '{key}' for demand: {demand_id}")
    v = entry[key]
    if not isinstance(v, int):
        raise TypeError(
            f"Key '{key}' must be int for demand={demand_id}, got {type(v)}"
        )
    return int(v)


def _as_int_list(values: Any, *, ctx: str) -> List[int]:
    """Convert list-like to list[int] with validation."""
    if values is None:
        return []
    if not isinstance(values, list):
        raise TypeError(f"{ctx} must be a list, got {type(values)}")
    out: List[int] = []
    for x in values:
        if not isinstance(x, int):
            raise TypeError(f"{ctx} must contain ints, got {type(x)}")
        out.append(int(x))
    return out


def _as_arc_list(values: Any, *, ctx: str) -> List[List[int]]:
    """Convert arc list-like to list[[u,v],...] with validation."""
    if values is None:
        return []
    if not isinstance(values, list):
        raise TypeError(f"{ctx} must be a list, got {type(values)}")

    out: List[List[int]] = []
    for a in values:
        if not (isinstance(a, list) and len(a) == 2):
            raise TypeError(f"{ctx} must contain [u,v] lists, got {a!r}")
        u, v = a
        if not isinstance(u, int) or not isinstance(v, int):
            raise TypeError(f"{ctx} must contain int endpoints, got {a!r}")
        out.append([int(u), int(v)])
    return out


def _arcs_to_nodes(arcs: List[List[int]], *, ctx: str) -> List[int]:
    """Reconstruct nodes [v0,...,vk] from arcs [[v0,v1],...]."""
    if not arcs:
        return []
    nodes = [int(arcs[0][0])]
    prev = nodes[0]
    for u, v in arcs:
        if int(u) != prev:
            raise ValueError(f"{ctx}: arcs are not contiguous at ({u},{v})")
        nodes.append(int(v))
        prev = int(v)
    return nodes
