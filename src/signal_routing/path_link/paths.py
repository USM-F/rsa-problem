"""Candidate path generation for path-link RSA models."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.helpers.config_access import (
    optional_bool,
    optional_int,
    optional_int_or_none,
    optional_str,
)
from src.helpers.graph import DirectedGraph
from src.path_generators import (
    all_simple_paths,
    penalized_paths,
    shortest_paths,
    clustered_paths,
)
from src.path_generators.all_simple_paths import RoutePath
from src.path_generators.paths_json import load_paths_json
from src.signal_routing.instance import Demand, RsaInstance

logger = logging.getLogger("rsa")


@dataclass(frozen=True)
class PathCandidate:
    """Single candidate path with arc indices for fast MILP building."""

    nodes: Tuple[int, ...]
    arcs: Tuple[Tuple[int, int], ...]
    arc_idx: Tuple[int, ...]


def generate_candidate_paths(
    instance: RsaInstance, cfg: Any, *, log: Optional[logging.Logger] = None
) -> Tuple[Tuple[PathCandidate, ...], ...]:
    """Generate deterministic candidate paths per demand."""
    lg = log or logger
    g = instance.graph

    arc_to_idx = {(a.tail, a.head): e for e, a in enumerate(g.arcs)}
    gen = optional_str(cfg, "model.path_link.generator", default="shortest").lower()
    max_paths = optional_int(cfg, "model.path_link.max_paths", default=8)
    max_hops = optional_int_or_none(cfg, "model.path_link.max_hops", default=None)
    disjoint = optional_bool(cfg, "model.path_link.disjoint", default=False)
    pool_size = optional_int(cfg, "model.path_link.pool_size", default=50)
    linkage = optional_str(cfg, "model.path_link.linkage", default="average")

    if gen in ("json", "from_json"):
        raw_by_demand = _load_raw_paths_from_json(
            instance, cfg, max_paths=max_paths, log=lg
        )
        out: List[Tuple[PathCandidate, ...]] = []
        for dem, raw in zip(instance.demands, raw_by_demand):
            cand = tuple(_convert_paths(raw, arc_to_idx, demand_id=dem.demand_id))
            if not cand:
                raise ValueError(
                    f"No candidate paths for demand={dem.demand_id} ({dem.source}->{dem.target})."
                )
            lg.info("Candidate paths: demand=%s count=%d", dem.demand_id, len(cand))
            out.append(cand)
        return tuple(out)

    out = []
    for dem in instance.demands:
        raw = _generate_for_demand(
            g,
            dem.source,
            dem.target,
            generator=gen,
            max_paths=max_paths,
            max_hops=max_hops,
            disjoint=disjoint,
            pool_size=pool_size,
            linkage=linkage,
            log=lg,
        )
        cand = tuple(_convert_paths(raw, arc_to_idx, demand_id=dem.demand_id))
        if not cand:
            raise ValueError(
                f"No candidate paths for demand={dem.demand_id} ({dem.source}->{dem.target})."
            )
        lg.info("Candidate paths: demand=%s count=%d", dem.demand_id, len(cand))
        out.append(cand)

    return tuple(out)


def _load_raw_paths_from_json(
    instance: RsaInstance, cfg: Any, *, max_paths: int, log: logging.Logger
) -> List[List[RoutePath]]:
    """Load per-demand raw paths from JSON payload for generator='json'."""
    if int(max_paths) <= 0:
        raise ValueError(
            f"model.path_link.max_paths must be positive, got {max_paths}."
        )

    raw_path = optional_str(cfg, "model.path_link.paths_json", default="").strip()
    if not raw_path:
        raise ValueError(
            "model.path_link.paths_json must be set when model.path_link.generator='json'."
        )

    p = Path(raw_path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Paths JSON not found: {p}")

    payload = load_paths_json(p)
    log.info("Loaded paths JSON: %s demands=%d", p, len(payload))

    out: List[List[RoutePath]] = []
    for dem in instance.demands:
        out.append(_paths_for_demand_from_payload(payload, dem, max_paths=max_paths))
    return out


def _paths_for_demand_from_payload(
    payload: Dict[str, Any], demand: Demand, *, max_paths: int
) -> List[RoutePath]:
    """Convert JSON payload entry into a list[RoutePath] for one demand."""
    entry = payload.get(str(demand.demand_id))
    if not isinstance(entry, dict):
        raise ValueError(f"Paths JSON missing demand entry: {demand.demand_id}")

    src = int(entry.get("source", -1))
    dst = int(entry.get("target", -1))
    if src != int(demand.source) or dst != int(demand.target):
        raise ValueError(
            "Paths JSON endpoints mismatch for demand="
            f"{demand.demand_id}: expected {demand.source}->{demand.target}, got {src}->{dst}"
        )

    paths = entry.get("paths", [])
    if not isinstance(paths, list) or not paths:
        raise ValueError(f"Paths JSON has no paths for demand: {demand.demand_id}")

    raw: List[RoutePath] = []
    for i, rec in enumerate(paths[: int(max_paths)]):
        if not isinstance(rec, dict):
            raise TypeError(
                f"Path record must be a dict: demand={demand.demand_id} idx={i}"
            )

        nodes = tuple(int(x) for x in rec.get("nodes", []))
        arcs_raw = rec.get("arcs", [])
        arcs = tuple((int(a[0]), int(a[1])) for a in arcs_raw)

        if (
            not nodes
            or nodes[0] != int(demand.source)
            or nodes[-1] != int(demand.target)
        ):
            raise ValueError(
                f"Invalid path endpoints in JSON: demand={demand.demand_id} idx={i} nodes={list(nodes)}"
            )
        if len(arcs) != len(nodes) - 1:
            raise ValueError(
                f"Invalid nodes/arcs lengths in JSON: demand={demand.demand_id} idx={i}"
            )
        if arcs and list(arcs) != list(zip(nodes[:-1], nodes[1:])):
            raise ValueError(
                f"Invalid nodes/arcs consistency in JSON: demand={demand.demand_id} idx={i}"
            )

        raw.append(RoutePath(nodes=nodes, arcs=arcs))

    return raw


def _generate_for_demand(
    graph: DirectedGraph,
    source: int,
    target: int,
    *,
    generator: str,
    max_paths: int,
    max_hops: Optional[int],
    disjoint: bool,
    pool_size: int,
    linkage: str,
    log: logging.Logger,
):
    """Generate raw Path objects from path_generators."""
    if int(max_paths) <= 0:
        raise ValueError(
            f"model.path_link.max_paths must be positive, got {max_paths}."
        )

    if generator == "shortest":
        return shortest_paths.generate_shortest_paths(
            graph,
            source,
            target,
            max_paths=int(max_paths),
            disjoint=bool(disjoint),
            log=log,
        )
    if generator == "all_simple":
        return all_simple_paths.generate_all_simple_paths(
            graph,
            source,
            target,
            max_paths=int(max_paths),
            max_hops=max_hops,
            log=log,
        )
    if generator in ("penalized_additive", "penalized_multiplicative"):
        mode = generator.split("_", 1)[1]
        return penalized_paths.generate_penalized_paths(
            graph,
            source,
            target,
            max_paths=int(max_paths),
            penalty_mode=mode,
            log=log,
        )

    if generator == "clustered":
        return clustered_paths.generate_clustered_paths(
            graph,
            source,
            target,
            max_paths=int(max_paths),
            pool_size=int(pool_size),
            linkage_method=linkage,
            log=log,
        )

    raise ValueError(f"Unknown model.path_link.generator: {generator!r}.")


def _convert_paths(
    raw_paths: List[Any], arc_to_idx: Dict[Tuple[int, int], int], *, demand_id: str
) -> List[PathCandidate]:
    """Convert generator paths into PathCandidate with arc indices."""
    seen: set[Tuple[int, ...]] = set()
    out: List[PathCandidate] = []
    for p in raw_paths:
        nodes = tuple(int(x) for x in getattr(p, "nodes"))
        arcs = tuple((int(u), int(v)) for (u, v) in getattr(p, "arcs"))
        idx = tuple(_arc_idx(arc_to_idx, a, demand_id=demand_id) for a in arcs)
        if idx in seen:
            continue
        seen.add(idx)
        out.append(PathCandidate(nodes=nodes, arcs=arcs, arc_idx=idx))
    return out


def _arc_idx(
    arc_to_idx: Dict[Tuple[int, int], int], arc: Tuple[int, int], *, demand_id: str
) -> int:
    """Map (u,v) into graph arc index, failing fast on inconsistency."""
    if arc not in arc_to_idx:
        raise ValueError(f"Path arc not found in graph: demand={demand_id} arc={arc}.")
    return int(arc_to_idx[arc])
