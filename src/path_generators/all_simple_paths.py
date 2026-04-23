"""Simple path enumeration utilities for path-based MILP models."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

from src.helpers.graph import DirectedGraph
from src.path_generators.utils import nodes_to_arcs, validate_endpoints

logger = logging.getLogger("rsa")

_OVERSAMPLE_FACTOR = 12
_MAX_OVERSAMPLED_CANDIDATES = 4000
_EDGE_REUSE_WEIGHT = 0.2
_EDGE_COVERAGE_WEIGHT = 1.5


@dataclass(frozen=True)
class RoutePath:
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


def _candidate_pool_limit(max_paths: Optional[int]) -> Optional[int]:
    """Return candidate enumeration cap before quality-based down-selection."""
    if max_paths is None:
        return None
    k = int(max_paths)
    if k <= 0:
        return 0
    return max(k, min(_MAX_OVERSAMPLED_CANDIDATES, k * _OVERSAMPLE_FACTOR))


def _sorted_unique_paths(nodes_paths: List[List[int]]) -> List[Tuple[int, ...]]:
    """Sort paths by quality baseline: shortest first, then lexicographic."""
    unique = {tuple(p) for p in nodes_paths}
    return sorted(unique, key=lambda p: (len(p) - 1, p))


def _path_quality_key(
    nodes: Tuple[int, ...], edge_load: Dict[Tuple[int, int], int]
) -> Tuple[float, float, int, Tuple[int, ...]]:
    """Composite score: prefer short paths and penalize overlap with selected paths."""
    arcs = nodes_to_arcs(nodes)
    hops = len(arcs)
    if hops == 0:
        return (0.0, 0.0, 0, nodes)

    shared_edges = sum(edge_load.get(a, 0) for a in arcs)
    shared_ratio = shared_edges / float(hops)
    score = (
        float(hops)
        + _EDGE_COVERAGE_WEIGHT * shared_ratio
        + _EDGE_REUSE_WEIGHT * shared_edges
    )
    return (score, shared_ratio, shared_edges, nodes)


def _select_high_quality_paths(
    nodes_paths: List[List[int]],
    max_paths: Optional[int],
) -> List[Tuple[int, ...]]:
    """Select up to max_paths using a shortest+diversity greedy criterion."""
    ranked = _sorted_unique_paths(nodes_paths)
    if max_paths is None:
        return ranked

    k = int(max_paths)
    if k <= 0:
        return []
    if len(ranked) <= k:
        return ranked

    selected: List[Tuple[int, ...]] = [ranked[0]]
    selected_set = {ranked[0]}
    edge_load: Dict[Tuple[int, int], int] = {}
    for a in nodes_to_arcs(ranked[0]):
        edge_load[a] = edge_load.get(a, 0) + 1

    while len(selected) < k:
        best_nodes: Optional[Tuple[int, ...]] = None
        best_key: Optional[Tuple[float, float, int, Tuple[int, ...]]] = None

        for nodes in ranked:
            if nodes in selected_set:
                continue
            key = _path_quality_key(nodes, edge_load)
            if best_key is None or key < best_key:
                best_key = key
                best_nodes = nodes

        if best_nodes is None:
            break

        selected.append(best_nodes)
        selected_set.add(best_nodes)
        for a in nodes_to_arcs(best_nodes):
            edge_load[a] = edge_load.get(a, 0) + 1

    return selected


def generate_all_simple_paths(
    graph: DirectedGraph,
    source: int,
    target: int,
    *,
    max_paths: Optional[int] = None,
    max_hops: Optional[int] = None,
    log: Optional[logging.Logger] = None,
) -> List[RoutePath]:
    """Enumerate simple s->t paths and return quality-filtered RoutePath objects."""
    lg = log or logger
    validate_endpoints(graph, source, target)
    if max_paths is not None and int(max_paths) <= 0:
        return []

    adj = build_sorted_adjacency(graph)

    effective_max_hops = (graph.num_nodes - 1) if max_hops is None else int(max_hops)
    candidate_limit = _candidate_pool_limit(max_paths)
    candidate_nodes_paths = list(
        iter_simple_paths_nodes(
            adj,
            source,
            target,
            max_paths=candidate_limit,
            max_hops=effective_max_hops,
        )
    )
    selected_nodes_paths = _select_high_quality_paths(candidate_nodes_paths, max_paths)
    out = [RoutePath(nodes=p, arcs=nodes_to_arcs(p)) for p in selected_nodes_paths]
    lg.info(
        "Generated simple paths: %d selected from %d candidates "
        "(source=%d target=%d requested_max_paths=%s candidate_cap=%s max_hops=%s)",
        len(out),
        len(candidate_nodes_paths),
        source,
        target,
        str(max_paths),
        str(candidate_limit),
        str(effective_max_hops),
    )
    return out
