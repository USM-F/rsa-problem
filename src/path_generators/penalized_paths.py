"""
Generate k paths with edge-overlap penalties to encourage distinct routes.
"""

import logging
import operator
from typing import Callable, Dict, List, Optional, Tuple

from src.helpers.graph import DirectedGraph

from .all_simple_paths import RoutePath
from .utils import (
    build_adj,
    get_shortest_path_dijkstra,
    nodes_to_arcs,
    validate_endpoints,
)

logger = logging.getLogger("rsa")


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


def generate_penalized_paths(
    graph: DirectedGraph,
    source: int,
    target: int,
    *,
    max_paths: int,
    penalty_mode: str = "additive",
    log: Optional[logging.Logger] = None,
) -> List[RoutePath]:
    """Generate up to max_paths penalized paths and return them as RoutePath objects."""
    lg = log or logger
    validate_endpoints(graph, source, target)
    if int(max_paths) <= 0:
        return []

    edges = [(a.tail, a.head) for a in graph.arcs]
    if penalty_mode == "multiplicative":
        nodes_paths = get_k_paths_multiplicative_penalty(
            edges, int(source), int(target), int(max_paths)
        )
    else:
        nodes_paths = get_k_paths_additive_penalty(
            edges, int(source), int(target), int(max_paths)
        )

    out = [RoutePath(nodes=tuple(p), arcs=nodes_to_arcs(p)) for p in nodes_paths]
    lg.info(
        "Generated penalized paths: %d (source=%d target=%d max_paths=%d mode=%s)",
        len(out),
        int(source),
        int(target),
        int(max_paths),
        penalty_mode,
    )
    return out
