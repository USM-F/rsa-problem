"""
Shortest paths generators module
"""

from collections import defaultdict
from typing import List, Tuple, Dict, Optional, Set
import heapq
from .utils import build_adj, get_shortest_path_bfs


def get_k_shortest_paths(
    edge_list: list, source: int, target: int, k: int
) -> List[List[int]]:
    """
    Yen algorithm.
    Find k shortest paths from source to target in a graph represented by an edge list.
    """
    paths = []

    adj = build_adj(edge_list)
    p0 = get_shortest_path_bfs(adj, source, target)

    if p0 is not None and k >= 1:
        paths = [p0]
        candidates = []  # heap of tuples (len, path)
        candidates_seen = set()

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
    """Find k shortest disjoint paths from source to target in a graph represented by an edge list."""
    banned_out = defaultdict(set)
    paths = []
    adj = build_adj(edge_list)

    if k >= 1:
        for _ in range(k):
            p = get_shortest_path_bfs(adj, source, target, banned_out=banned_out)
            if p is None:
                break
            paths.append(p)
            for i in range(len(p) - 1):
                banned_out[p[i]].add(p[i + 1])

    return paths
