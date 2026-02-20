import unittest
from typing import List, Tuple, Set
import numpy as np

import src.path_generators.shortest_paths as sp


def _edges_of_path(path: List[int]) -> Set[Tuple[int, int]]:
    return {(path[i], path[i + 1]) for i in range(len(path) - 1)}


def _assert_path_valid(
    tc: unittest.TestCase, edges: List[Tuple[int, int]], path: List[int], s: int, t: int
):
    tc.assertIsInstance(path, list)
    tc.assertGreaterEqual(len(path), 1)
    tc.assertEqual(path[0], s)
    tc.assertEqual(path[-1], t)

    edge_set = set(edges)
    for u, v in zip(path[:-1], path[1:]):
        tc.assertIn(
            (u, v), edge_set, msg=f"Edge ({u}->{v}) not in graph for path {path}"
        )


def _assert_path_simple(testcase: unittest.TestCase, path: List[int]):
    testcase.assertEqual(len(path), len(set(path)), msg=f"Path is not simple: {path}")


class TestUtils(unittest.TestCase):
    def test_build_adj(self):
        edges = [(0, 1), (0, 2), (1, 3)]
        adj = sp.build_adj(edges)

        self.assertEqual(set(adj[0]), {1, 2})
        self.assertEqual(adj[1], [3])
        self.assertNotIn(2, adj)

    def test_build_adj_groups_out_neighbors(self):
        edges = [(0, 1), (0, 2), (1, 3), (0, 3)]
        adj = sp.build_adj(edges)

        self.assertEqual(set(adj[0]), {1, 2, 3})
        self.assertEqual(adj[1], [3])
        self.assertNotIn(2, adj)

    def test_build_adj_deterministic_sorted(self):
        edges = [(0, 2), (0, 1), (0, 3)]
        adj = sp.build_adj(edges)
        self.assertEqual(adj[0], [1, 2, 3])


class TestBFS(unittest.TestCase):
    def setUp(self):
        # Graph (directed):
        # 0->1->4, 0->2->4, 0->3->4
        self.edges = [(0, 1), (0, 2), (0, 3), (1, 4), (2, 4), (3, 4)]
        self.adj = sp.build_adj(self.edges)

    def test_bfs_returns_none_if_no_path(self):
        p = sp.bfs_shortest_path(self.adj, 3, 0)
        self.assertIsNone(p)

    def test_bfs_source_equals_target(self):
        p = sp.bfs_shortest_path(self.adj, 2, 2)
        self.assertEqual(p, [2])

    def test_bfs_returns_a_shortest_path(self):
        # shortest length from 0 to 4 is 2 edges
        p = sp.bfs_shortest_path(self.adj, 0, 4)
        self.assertIsNotNone(p)
        self.assertEqual(p[0], 0)
        self.assertEqual(p[-1], 4)
        _assert_path_valid(self, self.edges, p, 0, 4)
        self.assertEqual(len(p) - 1, 2)

        # In this graph, shortest paths are one of:
        self.assertIn(tuple(p), {(0, 1, 4), (0, 2, 4), (0, 3, 4)})

    def test_bfs_respects_banned_nodes(self):
        # Ban node 1 and 2 and 3 => no path 0->4 possible
        p = sp.bfs_shortest_path(self.adj, 0, 4, banned_nodes={1, 2, 3})
        self.assertIsNone(p)

        # Ban only node 1 => still possible via 0->2->4 or 0->3->4
        p2 = sp.bfs_shortest_path(self.adj, 0, 4, banned_nodes={1})
        self.assertIsNotNone(p2)
        self.assertNotIn(1, p2)
        _assert_path_valid(self, self.edges, p2, 0, 4)

    def test_bfs_respects_banned_out_edges(self):
        # Ban edge 0->1 and 0->2 and 0->3 => impossible
        banned_out = {0: {1, 2, 3}}
        p = sp.bfs_shortest_path(self.adj, 0, 4, banned_out=banned_out)
        self.assertIsNone(p)

        # Ban only 0->1 => path exists, but not using that edge
        banned_out = {0: {1}}
        p2 = sp.bfs_shortest_path(self.adj, 0, 4, banned_out=banned_out)
        self.assertIsNotNone(p2)
        self.assertNotEqual(tuple(p2[:2]), (0, 1))
        _assert_path_valid(self, self.edges, p2, 0, 4)

    def test_bfs_respects_banned_out_and_nodes_combined(self):
        # Force BFS to take 0->2->4 by banning node 3 and banning edge 0->1
        p = sp.bfs_shortest_path(self.adj, 0, 4, banned_nodes={3}, banned_out={0: {1}})
        self.assertEqual(p, [0, 2, 4])


class TestKShortestPathsEdges(unittest.TestCase):
    def test_k_shortest_paths_basic(self):
        edges = [(0, 1), (0, 2), (1, 3), (2, 3), (1, 2)]
        paths = sp.k_shortest_paths(edges, 0, 3, 3)

        self.assertEqual(len(paths), 3)

        es = set(edges)
        for p in paths:
            self.assertEqual(p[0], 0)
            self.assertEqual(p[-1], 3)
            self.assertEqual(len(p), len(set(p)), msg=f"Path not simple: {p}")
            for u, v in zip(p[:-1], p[1:]):
                self.assertIn((u, v), es)

        lens = [len(p) - 1 for p in paths]
        self.assertEqual(lens, sorted(lens))

        expected = {(0, 1, 3), (0, 2, 3), (0, 1, 2, 3)}
        self.assertEqual({tuple(p) for p in paths}, expected)


class TestKShortestPaths(unittest.TestCase):
    def test_k_shortest_paths_returns_empty_if_no_path(self):
        # 0 and 1 are disconnected
        edges = [(0, 2)]
        paths = sp.k_shortest_paths(edges, 0, 1, 5)
        self.assertEqual(paths, [])

    def test_k_shortest_paths_returns_up_to_k_and_are_valid_simple_sorted(self):
        # Graph (directed):
        # 0->1, 0->2
        # 1->3, 2->3
        # 1->2 (to create a longer 3rd path)
        # 3->5
        #
        # Shortest paths 0->1->3->5 and 0->2->3->5 (len 3 edges)
        # Next: 0->1->2->3->5 (len 4 edges)
        edges = [(0, 1), (0, 2), (1, 3), (2, 3), (1, 2), (3, 5)]

        k = 3
        paths = sp.k_shortest_paths(edges, 0, 5, k)

        self.assertLessEqual(len(paths), k)
        self.assertEqual(len(paths), 3)

        for p in paths:
            _assert_path_valid(self, edges, p, 0, 5)
            _assert_path_simple(self, p)

        lengths = [len(p) - 1 for p in paths]
        self.assertEqual(lengths, sorted(lengths))

        expected = {
            (0, 1, 3, 5),
            (0, 2, 3, 5),
            (0, 1, 2, 3, 5),
        }
        self.assertEqual({tuple(p) for p in paths}, expected)

    def test_k_shortest_paths_k_more_than_exists(self):
        # Only one path exists
        edges = [(0, 1), (1, 2), (2, 3)]

        paths = sp.k_shortest_paths(edges, 0, 3, 10)
        self.assertEqual(paths, [[0, 1, 2, 3]])

    def test_k_shortest_paths_k_nonpositive(self):
        edges = [(0, 1)]

        self.assertEqual(sp.k_shortest_paths(edges, 0, 1, 0), [])
        self.assertEqual(sp.k_shortest_paths(edges, 0, 1, -3), [])


class TestKShortestDisjointPaths(unittest.TestCase):
    def test_k_shortest_disjoint_paths_returns_empty_if_no_path(self):
        edge_list = [(0, 2)]
        paths = sp.k_shortest_disjoint_paths(edge_list, 0, 1, 2)
        self.assertEqual(paths, [])

    def test_k_shortest_disjoint_paths_edge_disjoint_and_valid(self):
        # Two edge-disjoint shortest paths from 0 to 4:
        # 0->1->4 and 0->2->4
        n = 5
        edges = [(0, 1), (1, 4), (0, 2), (2, 4), (1, 2), (2, 1)]
        paths = sp.k_shortest_disjoint_paths(edges, 0, 4, 3)

        # Only 2 edge-disjoint s->t paths exist here
        self.assertEqual(len(paths), 2)

        for p in paths:
            _assert_path_valid(self, edges, p, 0, 4)

        e0 = _edges_of_path(paths[0])
        e1 = _edges_of_path(paths[1])
        self.assertTrue(e0.isdisjoint(e1), msg=f"Paths are not edge-disjoint: {paths}")

        self.assertEqual(sorted([len(p) - 1 for p in paths]), [2, 2])

        expected = {(0, 1, 4), (0, 2, 4)}
        self.assertEqual({tuple(p) for p in paths}, expected)

    def test_k_shortest_disjoint_paths_k_nonpositive(self):
        edges = [(0, 1)]
        self.assertEqual(sp.k_shortest_disjoint_paths(edges, 0, 1, 0), [])
        self.assertEqual(sp.k_shortest_disjoint_paths(edges, 0, 1, -1), [])

    def test_k_shortest_disjoint_paths_edge_disjoint(self):
        # Two edge-disjoint paths 0->1->4 and 0->2->4
        edges = [(0, 1), (1, 4), (0, 2), (2, 4), (1, 2), (2, 1)]
        paths = sp.k_shortest_disjoint_paths(edges, 0, 4, 3)

        self.assertEqual(len(paths), 2)

        es = set(edges)
        for p in paths:
            self.assertEqual(p[0], 0)
            self.assertEqual(p[-1], 4)
            for u, v in zip(p[:-1], p[1:]):
                self.assertIn((u, v), es)

        e0 = _edges_of_path(paths[0])
        e1 = _edges_of_path(paths[1])
        self.assertTrue(e0.isdisjoint(e1), msg=f"Not edge-disjoint: {paths}")

        self.assertEqual(sorted([len(p) - 1 for p in paths]), [2, 2])
