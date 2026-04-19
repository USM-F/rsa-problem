"""
Clustered paths by Mori & Shigeno
https://www.sciencedirect.com/science/article/pii/S1573427725000335
"""

import logging
import numpy as np
from typing import List, Tuple, Optional
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from src.path_generators.shortest_paths import get_k_shortest_paths
from .utils import nodes_to_arcs, validate_endpoints
from .all_simple_paths import RoutePath
from src.helpers.graph import DirectedGraph

logger = logging.getLogger("rsa")


def calculate_path_similarity(p1: List[int], p2: List[int]) -> float:
    """
    Calculates similarity based on shared edges (Mori & Shigeno).
    """
    edges1 = set(zip(p1[:-1], p1[1:]))
    edges2 = set(zip(p2[:-1], p2[1:]))
    shared_edges = edges1.intersection(edges2)

    if not edges1 or not edges2:
        return 0.0
    return len(shared_edges) / min(len(edges1), len(edges2))


def get_k_paths_clustering(
    edge_list: List[Tuple[int, int]],
    source: int,
    target: int,
    k: int,
    pool_size: int = 100,
    linkage_method: str = "average",
) -> List[List[int]]:
    """
    Path Clustering (PC) heuristic.
    Uses standard k-Shortest Paths to create a pool, then clusters them.
    """
    if k < 1:
        return []

    pool_paths = get_k_shortest_paths(edge_list, source, target, k=pool_size)

    if len(pool_paths) <= k:
        return pool_paths

    n_paths = len(pool_paths)
    distances = np.zeros((n_paths, n_paths))

    for i in range(n_paths):
        for j in range(i + 1, n_paths):
            sim = calculate_path_similarity(pool_paths[i], pool_paths[j])
            dist = 1.0 - sim
            distances[i, j] = dist
            distances[j, i] = dist

    condensed_dist = squareform(distances)
    Z = linkage(condensed_dist, method=linkage_method)

    # Generate exactly k clusters
    cluster_labels = fcluster(Z, t=k, criterion="maxclust")

    final_paths = []
    selected_indices = set()

    for cluster_id in range(1, k + 1):
        members = [i for i, label in enumerate(cluster_labels) if label == cluster_id]
        if not members:
            continue

        # Select the shortest path from the pool in this cluster.
        # Since get_k_shortest_paths returns paths sorted by length,
        # the lowest index is always the shortest path.
        shortest_idx = min(members)

        if shortest_idx not in selected_indices:
            final_paths.append(pool_paths[shortest_idx])
            selected_indices.add(shortest_idx)

    # Backfill if necessary
    if len(final_paths) < k:
        for i, p in enumerate(pool_paths):
            if i not in selected_indices and len(final_paths) < k:
                final_paths.append(p)
                selected_indices.add(i)

    return final_paths


def generate_clustered_paths(
    graph: DirectedGraph,
    source: int,
    target: int,
    *,
    max_paths: int,
    pool_size: int = 50,
    linkage_method: str = "average",
    log: Optional[logging.Logger] = None,
) -> List[RoutePath]:
    """Generate diverse paths using Mori & Shigeno clustering heuristic."""
    lg = log or logger
    validate_endpoints(graph, source, target)
    if int(max_paths) <= 0:
        return []

    edges = [(a.tail, a.head) for a in graph.arcs]

    nodes_paths = get_k_paths_clustering(
        edge_list=edges,
        source=int(source),
        target=int(target),
        k=int(max_paths),
        pool_size=int(pool_size),
        linkage_method=str(linkage_method),
    )

    out = [RoutePath(nodes=tuple(p), arcs=nodes_to_arcs(p)) for p in nodes_paths]

    lg.info(
        "Generated clustered paths: %d (source=%d target=%d max_paths=%d pool=%d linkage=%s)",
        len(out),
        int(source),
        int(target),
        int(max_paths),
        int(pool_size),
        str(linkage_method),
    )
    return out
