"""
Generate k paths with edge-overlap penalties to encourage distinct routes.
"""

import operator
from typing import List, Tuple, Dict, Callable
from .utils import build_adj, get_shortest_path_dijkstra


def get_k_penalized_paths(
    edge_list: List[Tuple[int, int]],
    source: int,
    target: int,
    k: int,
    penalty_val: float,
    penalty_func: Callable[[float, float], float],
    attempts_coeff: int = 10,
) -> List[List[int]]:
    """
    Core logic for finding k distinct paths with a generic penalty application.
    """
    paths = []
    seen_paths = set()

    adj = build_adj(edge_list)
    edge_weights: Dict[Tuple[int, int], float] = {(u, v): 1.0 for u, v in edge_list}

    if k < 1:
        return paths

    # Safeguard against infinite loops if the graph doesn't have k distinct paths
    max_attempts = k * attempts_coeff
    attempts = 0

    while len(paths) < k and attempts < max_attempts:
        attempts += 1

        p = get_shortest_path_dijkstra(adj, edge_weights, source, target)
        if p is None:
            break

        # Penalize the edges based on the provided penalty_func strategy
        for i in range(len(p) - 1):
            u, v = p[i], p[i + 1]
            edge_weights[(u, v)] = penalty_func(edge_weights[(u, v)], penalty_val)

        # Check if we have seen this exact path before
        p_tuple = tuple(p)
        if p_tuple not in seen_paths:
            seen_paths.add(p_tuple)
            paths.append(p)

    return paths


def get_k_paths_additive_penalty(
    edge_list: List[Tuple[int, int]],
    source: int,
    target: int,
    k: int,
    penalty: float = 1.0,
    attempts_coeff: int = 10,
) -> List[List[int]]:
    """
    Find k distinct paths using an additive penalty (+1).
    Balances finding short paths vs finding disjoint paths.
    """
    return get_k_penalized_paths(
        edge_list,
        source,
        target,
        k,
        penalty,
        penalty_func=operator.add,
        attempts_coeff=attempts_coeff,
    )


def get_k_paths_multiplicative_penalty(
    edge_list: List[Tuple[int, int]],
    source: int,
    target: int,
    k: int,
    penalty_factor: float = 10.0,
    attempts_coeff: int = 10,
) -> List[List[int]]:
    """
    Find k distinct paths using a multiplicative penalty (*10).
    Strongly penalizes reused edges to force disjoint paths whenever possible,
    even if it requires taking massive detours.
    """
    return get_k_penalized_paths(
        edge_list,
        source,
        target,
        k,
        penalty_factor,
        penalty_func=operator.mul,
        attempts_coeff=attempts_coeff,
    )
