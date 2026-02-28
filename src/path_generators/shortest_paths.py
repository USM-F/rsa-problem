"""
Shortest paths generators module
"""

from collections import defaultdict
import heapq
import logging
from typing import List, Optional, Set, Tuple

from src.helpers.graph import DirectedGraph

from .all_simple_paths import RoutePath
from .utils import build_adj, get_shortest_path_bfs, nodes_to_arcs, validate_endpoints

logger = logging.getLogger("rsa")

logger = logging.getLogger("rsa")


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
) -> List[RoutePath]:
    """Generate up to max_paths shortest paths and return them as RoutePath objects."""
    lg = log or logger
    validate_endpoints(graph, source, target)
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

    out = [RoutePath(nodes=tuple(p), arcs=nodes_to_arcs(p)) for p in nodes_paths]
    lg.info(
        "Generated shortest paths: %d (source=%d target=%d max_paths=%d disjoint=%s)",
        len(out),
        int(source),
        int(target),
        int(max_paths),
        bool(disjoint),
    )
    return out
