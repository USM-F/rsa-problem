"""
Helper functions for path generators
"""

from typing import List, Tuple, Dict, Optional, Sequence, Set
from collections import defaultdict
import heapq

from src.helpers.graph import DirectedGraph


def build_adj(edges: List[Tuple[int, int]]) -> Dict[int, List[int]]:
    """
    Create a dict with nodes as keys and lists of adjacent nodes as values (with respect to direction).
    """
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
    """
    Find the shortest path from source to target in a graph represented by an adjacency list, using BFS.

    Args:
        banned_out: {node: set of banned ends for edges starting at the node}
        banned_nodes: set of banned nodes
    """
    path = None

    if source == target:
        return [source]

    banned_out = banned_out or {}
    banned_nodes = banned_nodes or set()
    if not source in banned_nodes and target not in banned_nodes:
        q = [source]
        parent = {source: -1}

        while q:
            u = q.pop(0)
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
                    path = [target]
                    cur = target
                    while parent[cur] != -1:
                        cur = parent[cur]
                        path.append(cur)
                    path.reverse()
                    return path
                q.append(v)

    return path


def get_shortest_path_dijkstra(
    adj: Dict[int, List[int]],
    edge_weights: Dict[Tuple[int, int], float],
    source: int,
    target: int,
) -> Optional[List[int]]:
    """
    Find shortest path from source to target using Dijkstra's algorithm.
    """
    if source == target:
        return [source]

    distances = {source: 0.0}
    parent = {source: -1}
    q = [(0.0, source)]  # priority queue storing tuples of (distance, node)

    while q:
        d, u = heapq.heappop(q)

        # Skip if we found a shorter path to u already
        if d > distances.get(u, float("inf")):
            continue

        if u == target:
            break

        for v in adj.get(u, []):
            # Default weight is 1.0 if not explicitly defined
            weight = edge_weights.get((u, v), 1.0)
            new_d = d + weight

            if new_d < distances.get(v, float("inf")):
                distances[v] = new_d
                parent[v] = u
                heapq.heappush(q, (new_d, v))

    if target not in parent:
        return None

    path = []
    cur = target
    while cur != -1:
        path.append(cur)
        cur = parent[cur]
    path.reverse()

    return path


def nodes_to_arcs(nodes: Sequence[int]) -> Tuple[Tuple[int, int], ...]:
    """Convert node list [v0,v1,...,vk] to arc list [(v0,v1),...,(v{k-1},vk)]."""
    if len(nodes) <= 1:
        return tuple()
    return tuple((int(u), int(v)) for u, v in zip(nodes[:-1], nodes[1:]))


def validate_endpoints(graph: DirectedGraph, source: int, target: int) -> None:
    """Fail fast on invalid endpoints; no-path cases are handled by returning []."""
    if not (1 <= int(source) <= graph.num_nodes):
        raise ValueError(f"source out of range: {source} (num_nodes={graph.num_nodes})")
    if not (1 <= int(target) <= graph.num_nodes):
        raise ValueError(f"target out of range: {target} (num_nodes={graph.num_nodes})")
