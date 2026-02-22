"""
Penalized for overlap paths generators module
"""

from typing import List, Tuple, Dict, Optional
from .utils import build_adj, get_shortest_path_dijkstra
import heapq


def get_k_diverse_paths(
    edge_list: List[Tuple[int, int]],
    source: int,
    target: int,
    k: int,
    penalty: float = 1.0,
    attemps_coeff: int = 10,
) -> List[List[int]]:
    """
    Find k distinct paths using an additive penalty (+1).
    balances finding short paths vs finding disjoint paths.
    """
    paths = []
    seen_paths = set()

    adj = build_adj(edge_list)
    edge_weights: Dict[Tuple[int, int], float] = {(u, v): 1.0 for u, v in edge_list}

    if k < 1:
        return paths

    # Safeguard against infinite loops if the graph doesn't have k distinct paths
    max_attempts = k * attemps_coeff
    attempts = 0

    while len(paths) < k and attempts < max_attempts:
        attempts += 1

        p = get_shortest_path_dijkstra(adj, edge_weights, source, target)
        if p is None:
            break

        # Penalize the edges (+1 to weight)
        for i in range(len(p) - 1):
            u, v = p[i], p[i + 1]
            edge_weights[(u, v)] += penalty

        # Check if we have seen this exact path before
        p_tuple = tuple(p)
        if p_tuple not in seen_paths:
            seen_paths.add(p_tuple)
            paths.append(p)

    return paths


def get_k_soft_disjoint_paths(
    edge_list: List[Tuple[int, int]],
    source: int,
    target: int,
    k: int,
    penalty_factor: float = 10.0,
    attemps_coeff: int = 10,
) -> List[List[int]]:
    """
    Find k distinct paths using a multiplicative penalty (*10).
    Strongly penalizes reused edges to force disjoint paths whenever possible,
    even if it requires taking massive detours.
    """
    paths = []
    seen_paths = set()

    adj = build_adj(edge_list)
    edge_weights: Dict[Tuple[int, int], float] = {(u, v): 1.0 for u, v in edge_list}

    if k < 1:
        return paths

    max_attempts = k * attemps_coeff
    attempts = 0

    while len(paths) < k and attempts < max_attempts:
        attempts += 1

        p = get_shortest_path_dijkstra(adj, edge_weights, source, target)
        if p is None:
            break

        # Penalize edges multiplicatively (*10 to weight)
        for i in range(len(p) - 1):
            u, v = p[i], p[i + 1]
            edge_weights[(u, v)] *= penalty_factor

        p_tuple = tuple(p)
        if p_tuple not in seen_paths:
            seen_paths.add(p_tuple)
            paths.append(p)

    return paths
