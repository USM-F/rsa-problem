"""Candidate path generation for path-link RSA models."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from src.helpers.graph import DirectedGraph
from src.path_generators import all_simple_paths, shortest_paths
from src.signal_routing.node_link.instance import RsaInstance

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
    gen = _opt_str(cfg, "model.path_link.generator", default="shortest").lower()
    max_paths = _opt_int(cfg, "model.path_link.max_paths", default=8)
    max_hops = _opt_int_or_none(cfg, "model.path_link.max_hops", default=None)
    disjoint = _opt_bool(cfg, "model.path_link.disjoint", default=False)

    out: List[Tuple[PathCandidate, ...]] = []
    for d, dem in enumerate(instance.demands):
        raw = _generate_for_demand(
            g,
            dem.source,
            dem.target,
            generator=gen,
            max_paths=max_paths,
            max_hops=max_hops,
            disjoint=disjoint,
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


def _generate_for_demand(
    graph: DirectedGraph,
    source: int,
    target: int,
    *,
    generator: str,
    max_paths: int,
    max_hops: Optional[int],
    disjoint: bool,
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


def _walk_attr(cfg: Any, dotted: str) -> Any:
    """Walk attributes by dotted path and return None if missing."""
    cur: Any = cfg
    for part in dotted.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


def _opt_str(cfg: Any, dotted: str, *, default: str) -> str:
    """Read optional string config key."""
    v = _walk_attr(cfg, dotted)
    if v is None:
        return str(default)
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"Config key must be a non-empty string: {dotted}")
    return v.strip()


def _opt_int(cfg: Any, dotted: str, *, default: int) -> int:
    """Read optional int config key."""
    v = _walk_attr(cfg, dotted)
    if v is None:
        return int(default)
    if not isinstance(v, int):
        raise ValueError(f"Config key must be an int: {dotted}")
    return int(v)


def _opt_int_or_none(cfg: Any, dotted: str, *, default: Optional[int]) -> Optional[int]:
    """Read optional int-or-None config key."""
    v = _walk_attr(cfg, dotted)
    if v is None:
        return default
    if v is None:
        return None
    if not isinstance(v, int):
        raise ValueError(f"Config key must be an int or None: {dotted}")
    return int(v)


def _opt_bool(cfg: Any, dotted: str, *, default: bool) -> bool:
    """Read optional boolean config key."""
    v = _walk_attr(cfg, dotted)
    if v is None:
        return bool(default)
    if not isinstance(v, bool):
        raise ValueError(f"Config key must be a bool: {dotted}")
    return bool(v)
