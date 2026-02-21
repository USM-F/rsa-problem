"""Shortest path utilities (BFS and Yen k-shortest) with JSON payload export."""

from __future__ import annotations

import heapq
import logging
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from src.helpers.graph import DirectedGraph

logger = logging.getLogger("rsa")


@dataclass(frozen=True)
class Path:
    """Single s->t path represented by nodes and arcs."""

    nodes: Tuple[int, ...]
    arcs: Tuple[Tuple[int, int], ...]


def build_adj(edges: List[Tuple[int, int]]) -> Dict[int, List[int]]:
    """Build deterministic adjacency dict from directed edges."""
    adj: Dict[int, List[int]] = defaultdict(list)
    for u, v in edges:
        adj[u].append(v)
    for u in adj:
        adj[u].sort()
    return adj


def get_shortest_path_bfs(
    adj: Dict[int, List[int]],
    source: int,
    target: int,
    banned_out: Optional[Dict[int, Set[int]]] = None,
    banned_nodes: Optional[Set[int]] = None,
) -> Optional[List[int]]:
    """Find a shortest s->t path by BFS with optional banned edges/nodes."""
    if source == target:
        return [source]

    banned_out = banned_out or {}
    banned_nodes = banned_nodes or set()
    if source in banned_nodes or target in banned_nodes:
        return None

    q: deque[int] = deque([source])
    parent: Dict[int, int] = {source: -1}

    while q:
        u = q.popleft()
        ban_u = banned_out.get(u)
        for v in adj.get(u, []):
            if ban_u is not None and v in ban_u:
                continue
            if v in banned_nodes:
                continue
            if v in parent:
                continue

            parent[v] = u
            if v == target:
                return _reconstruct_path(parent, target)
            q.append(v)

    return None


def _reconstruct_path(parent: Dict[int, int], target: int) -> List[int]:
    """Reconstruct a path from BFS parent pointers."""
    path = [target]
    cur = target
    while parent[cur] != -1:
        cur = parent[cur]
        path.append(cur)
    path.reverse()
    return path


def get_k_shortest_paths(
    edge_list: list, source: int, target: int, k: int
) -> List[List[int]]:
    """Find k shortest simple paths by Yen's algorithm on an unweighted directed graph."""
    paths: List[List[int]] = []
    if k <= 0:
        return paths

    adj = build_adj(edge_list)
    p0 = get_shortest_path_bfs(adj, source, target)
    if p0 is None:
        return paths

    paths = [p0]
    candidates: List[Tuple[int, Tuple[int, ...]]] = []
    candidates_seen: Set[Tuple[int, ...]] = set()

    for _ in range(1, k):
        prev = paths[-1]

        for spur_idx in range(len(prev) - 1):
            spur_node = prev[spur_idx]
            root_path = prev[: spur_idx + 1]

            banned_out = defaultdict(set)
            for p in paths:
                if len(p) > spur_idx and p[: spur_idx + 1] == root_path:
                    banned_out[p[spur_idx]].add(p[spur_idx + 1])

            banned_nodes = set(root_path[:-1])

            spur_path = get_shortest_path_bfs(
                adj,
                spur_node,
                target,
                banned_out=banned_out,
                banned_nodes=banned_nodes,
            )
            if spur_path is None:
                continue

            cand = root_path[:-1] + spur_path
            cand_t = tuple(cand)
            if cand_t in candidates_seen:
                continue
            candidates_seen.add(cand_t)
            heapq.heappush(candidates, (len(cand) - 1, cand_t))

        if not candidates:
            break

        _, best_t = heapq.heappop(candidates)
        paths.append(list(best_t))

    return paths


def get_k_shortest_disjoint_paths(
    edge_list: list, source: int, target: int, k: int
) -> List[List[int]]:
    """Find up to k edge-disjoint shortest paths by iterative BFS banning used edges."""
    if k <= 0:
        return []

    banned_out = defaultdict(set)
    adj = build_adj(edge_list)
    paths: List[List[int]] = []

    for _ in range(k):
        p = get_shortest_path_bfs(adj, source, target, banned_out=banned_out)
        if p is None:
            break
        paths.append(p)
        for i in range(len(p) - 1):
            banned_out[p[i]].add(p[i + 1])

    return paths


def generate_shortest_paths(
    graph: DirectedGraph,
    source: int,
    target: int,
    *,
    max_paths: int,
    disjoint: bool = False,
    log: Optional[logging.Logger] = None,
) -> List[Path]:
    """Generate up to max_paths shortest paths and return them as Path objects."""
    lg = log or logger
    _validate_endpoints(graph, source, target)
    if int(max_paths) <= 0:
        return []

    edges = [(a.tail, a.head) for a in graph.arcs]
    if disjoint:
        nodes_paths = get_k_shortest_disjoint_paths(
            edges, int(source), int(target), int(max_paths)
        )
    else:
        nodes_paths = get_k_shortest_paths(
            edges, int(source), int(target), int(max_paths)
        )

    out = [Path(nodes=tuple(p), arcs=_nodes_to_arcs(p)) for p in nodes_paths]
    lg.info(
        "Generated shortest paths: %d (source=%d target=%d max_paths=%d disjoint=%s)",
        len(out),
        int(source),
        int(target),
        int(max_paths),
        bool(disjoint),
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
    disjoint: bool = False,
    log: Optional[logging.Logger] = None,
) -> Dict[str, Any]:
    """Generate JSON-ready payload for one demand (arcs stored as [u,v] pairs)."""
    _ = max_hops
    k = int(graph.num_nodes) if max_paths is None else int(max_paths)
    paths = generate_shortest_paths(
        graph,
        source,
        target,
        max_paths=k,
        disjoint=disjoint,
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
