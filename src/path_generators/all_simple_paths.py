"""Simple path enumeration utilities for path-based MILP models."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from src.helpers.graph import DirectedGraph

logger = logging.getLogger("rsa")


@dataclass(frozen=True)
class Path:
    """Single s->t path represented by nodes and arcs."""

    nodes: Tuple[int, ...]
    arcs: Tuple[Tuple[int, int], ...]


def build_sorted_adjacency(graph: DirectedGraph) -> Tuple[Tuple[int, ...], ...]:
    """Build a deterministic adjacency list (neighbors sorted) indexed by 1-based node ids."""
    adj: List[List[int]] = [[] for _ in range(graph.num_nodes + 1)]
    for v in range(1, graph.num_nodes + 1):
        heads = [graph.arcs[e].head for e in graph.outgoing[v]]
        adj[v] = sorted(set(heads))
    return tuple(tuple(xs) for xs in adj)


def iter_simple_paths_nodes(
    adj: Tuple[Tuple[int, ...], ...],
    source: int,
    target: int,
    *,
    max_paths: Optional[int] = None,
    max_hops: Optional[int] = None,
) -> Iterator[List[int]]:
    """Yield simple paths as node lists using iterative DFS with optional caps."""
    if max_paths is not None and max_paths <= 0:
        return
    if max_hops is not None and max_hops < 0:
        return
    if source == target:
        yield [source]
        return

    path: List[int] = [source]
    visited = {source}
    stack: List[Tuple[int, int]] = [(source, 0)]
    produced = 0

    while stack:
        u, i = stack[-1]

        if u == target:
            produced += 1
            yield list(path)
            if max_paths is not None and produced >= max_paths:
                return
            stack.pop()
            visited.remove(u)
            path.pop()
            continue

        if max_hops is not None and (len(path) - 1) >= max_hops:
            stack.pop()
            visited.remove(u)
            path.pop()
            continue

        nbrs = adj[u]
        if i >= len(nbrs):
            stack.pop()
            visited.remove(u)
            path.pop()
            continue

        v = nbrs[i]
        stack[-1] = (u, i + 1)
        if v in visited:
            continue

        visited.add(v)
        path.append(v)
        stack.append((v, 0))


def generate_all_simple_paths(
    graph: DirectedGraph,
    source: int,
    target: int,
    *,
    max_paths: Optional[int] = None,
    max_hops: Optional[int] = None,
    log: Optional[logging.Logger] = None,
) -> List[Path]:
    """Enumerate simple s->t paths and return them as Path objects."""
    lg = log or logger
    _validate_endpoints(graph, source, target)
    adj = build_sorted_adjacency(graph)

    effective_max_hops = (graph.num_nodes - 1) if max_hops is None else int(max_hops)
    nodes_paths = list(
        iter_simple_paths_nodes(
            adj,
            source,
            target,
            max_paths=max_paths,
            max_hops=effective_max_hops,
        )
    )
    out = [Path(nodes=tuple(p), arcs=_nodes_to_arcs(p)) for p in nodes_paths]
    lg.info(
        "Generated simple paths: %d (source=%d target=%d max_paths=%s max_hops=%s)",
        len(out),
        source,
        target,
        str(max_paths),
        str(effective_max_hops),
    )
    return out


def generate_paths_payload(
    graph: DirectedGraph,
    demand_id: str,
    source: int,
    target: int,
    *,
    max_paths: Optional[int] = None,
    max_hops: Optional[int] = None,
    log: Optional[logging.Logger] = None,
) -> Dict[str, Any]:
    """Generate JSON-ready payload for one demand (arcs stored as [u,v] pairs)."""
    paths = generate_all_simple_paths(
        graph,
        source,
        target,
        max_paths=max_paths,
        max_hops=max_hops,
        log=log,
    )
    return {
        str(demand_id): {
            "source": int(source),
            "target": int(target),
            "paths": [_path_to_json_record(p) for p in paths],
        }
    }


def _path_to_json_record(path: Path) -> Dict[str, Any]:
    """Convert Path to a JSON-serializable dict."""
    return {
        "nodes": [int(x) for x in path.nodes],
        "arcs": [[int(u), int(v)] for (u, v) in path.arcs],
    }


def _nodes_to_arcs(nodes: Sequence[int]) -> Tuple[Tuple[int, int], ...]:
    """Convert node list [v0,v1,...,vk] to arc list [(v0,v1),...,(v{k-1},vk)]."""
    if len(nodes) <= 1:
        return tuple()
    return tuple((int(u), int(v)) for u, v in zip(nodes[:-1], nodes[1:]))


def _validate_endpoints(graph: DirectedGraph, source: int, target: int) -> None:
    """Fail fast on invalid endpoints; no-path cases are handled by returning []."""
    if not (1 <= int(source) <= graph.num_nodes):
        raise ValueError(f"source out of range: {source} (num_nodes={graph.num_nodes})")
    if not (1 <= int(target) <= graph.num_nodes):
        raise ValueError(f"target out of range: {target} (num_nodes={graph.num_nodes})")
