from collections import defaultdict
from typing import List, Tuple, Dict, Optional, Set
import heapq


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
        Find shortest path from source to target in a graph represented by an edge list  by BFS .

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
                    break
                q.append(v)

    return path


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
