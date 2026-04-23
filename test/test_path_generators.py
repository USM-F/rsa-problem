import operator

import unittest
from typing import List, Tuple, Set

import src.path_generators.shortest_paths as sp
import src.path_generators.penalized_paths as pp
import src.path_generators.clustered_paths as cp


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
        p = sp.get_shortest_path_bfs(self.adj, 3, 0)
        self.assertIsNone(p)

    def test_bfs_source_equals_target(self):
        p = sp.get_shortest_path_bfs(self.adj, 2, 2)
        self.assertEqual(p, [2])

    def test_bfs_returns_a_shortest_path(self):
        # shortest length from 0 to 4 is 2 edges
        p = sp.get_shortest_path_bfs(self.adj, 0, 4)
        self.assertIsNotNone(p)
        self.assertEqual(p[0], 0)
        self.assertEqual(p[-1], 4)
        _assert_path_valid(self, self.edges, p, 0, 4)
        self.assertEqual(len(p) - 1, 2)

        # In this graph, shortest paths are one of:
        self.assertIn(tuple(p), {(0, 1, 4), (0, 2, 4), (0, 3, 4)})

    def test_bfs_respects_banned_nodes(self):
        # Ban node 1 and 2 and 3 => no path 0->4 possible
        p = sp.get_shortest_path_bfs(self.adj, 0, 4, banned_nodes={1, 2, 3})
        self.assertIsNone(p)

        # Ban only node 1 => still possible via 0->2->4 or 0->3->4
        p2 = sp.get_shortest_path_bfs(self.adj, 0, 4, banned_nodes={1})
        self.assertIsNotNone(p2)
        self.assertNotIn(1, p2)
        _assert_path_valid(self, self.edges, p2, 0, 4)

    def test_bfs_respects_banned_out_edges(self):
        # Ban edge 0->1 and 0->2 and 0->3 => impossible
        banned_out = {0: {1, 2, 3}}
        p = sp.get_shortest_path_bfs(self.adj, 0, 4, banned_out=banned_out)
        self.assertIsNone(p)

        # Ban only 0->1 => path exists, but not using that edge
        banned_out = {0: {1}}
        p2 = sp.get_shortest_path_bfs(self.adj, 0, 4, banned_out=banned_out)
        self.assertIsNotNone(p2)
        self.assertNotEqual(tuple(p2[:2]), (0, 1))
        _assert_path_valid(self, self.edges, p2, 0, 4)

    def test_bfs_respects_banned_out_and_nodes_combined(self):
        # Force BFS to take 0->2->4 by banning node 3 and banning edge 0->1
        p = sp.get_shortest_path_bfs(
            self.adj, 0, 4, banned_nodes={3}, banned_out={0: {1}}
        )
        self.assertEqual(p, [0, 2, 4])


class TestKShortestPaths(unittest.TestCase):
    def test_k_shortest_paths_returns_empty_if_no_path(self):
        # 0 and 1 are disconnected
        edges = [(0, 2)]
        paths = sp.get_k_shortest_paths(edges, 0, 1, 5)
        self.assertEqual(paths, [])

    def test_k_shortest_paths_returns_up_to_k_and_are_valid_simple_sorted(self):
        # Graph (directed):
        # 0->1, 0->2
        # 1->3, 2->3
        # 1->2
        # 3->5
        #
        # Shortest paths 0->1->3->5 and 0->2->3->5 (len 3 edges)
        # Next: 0->1->2->3->5 (len 4 edges)
        edges = [(0, 1), (0, 2), (1, 3), (2, 3), (1, 2), (3, 5)]

        k = 3
        paths = sp.get_k_shortest_paths(edges, 0, 5, k)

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

        paths = sp.get_k_shortest_paths(edges, 0, 3, 10)
        self.assertEqual(paths, [[0, 1, 2, 3]])

    def test_k_shortest_paths_k_nonpositive(self):
        edges = [(0, 1)]

        self.assertEqual(sp.get_k_shortest_paths(edges, 0, 1, 0), [])
        self.assertEqual(sp.get_k_shortest_paths(edges, 0, 1, -3), [])

    def test_k_shortest_paths_basic(self):
        edges = [(0, 1), (0, 2), (1, 3), (2, 3), (1, 2)]
        paths = sp.get_k_shortest_paths(edges, 0, 3, 3)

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


class TestKShortestDisjointPaths(unittest.TestCase):
    def test_k_shortest_disjoint_paths_returns_empty_if_no_path(self):
        edge_list = [(0, 2)]
        paths = sp.get_k_shortest_disjoint_paths(edge_list, 0, 1, 2)
        self.assertEqual(paths, [])

    def test_k_shortest_disjoint_paths_edge_disjoint_and_valid(self):
        # Two edge-disjoint shortest paths from 0 to 4:
        # 0->1->4 and 0->2->4
        edges = [(0, 1), (1, 4), (0, 2), (2, 4), (1, 2), (2, 1)]
        paths = sp.get_k_shortest_disjoint_paths(edges, 0, 4, 3)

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
        self.assertEqual(sp.get_k_shortest_disjoint_paths(edges, 0, 1, 0), [])
        self.assertEqual(sp.get_k_shortest_disjoint_paths(edges, 0, 1, -1), [])

    def test_k_shortest_disjoint_paths_edge_disjoint(self):
        # Two edge-disjoint paths 0->1->4 and 0->2->4
        edges = [(0, 1), (1, 4), (0, 2), (2, 4), (1, 2), (2, 1)]
        paths = sp.get_k_shortest_disjoint_paths(edges, 0, 4, 3)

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


class TestDijkstra(unittest.TestCase):
    def setUp(self):
        # Graph (directed):
        # 0->1->2, 0->3->2
        self.edges = [(0, 1), (1, 2), (0, 3), (3, 2)]
        self.adj = sp.build_adj(self.edges)
        self.weights = {(u, v): 1.0 for u, v in self.edges}

    def test_returns_none_if_no_path(self):
        p = pp.get_shortest_path_dijkstra(self.adj, self.weights, 2, 0)
        self.assertIsNone(p)

    def test_source_equals_target(self):
        p = pp.get_shortest_path_dijkstra(self.adj, self.weights, 1, 1)
        self.assertEqual(p, [1])

    def test_returns_a_shortest_path(self):
        # With all weights = 1.0, it behaves like BFS
        p_dijkstra = pp.get_shortest_path_dijkstra(self.adj, self.weights, 0, 2)
        p_bfs = sp.get_shortest_path_bfs(self.adj, 0, 2)

        self.assertIsNotNone(p_dijkstra)
        self.assertIsNotNone(p_bfs)

        # Both algorithms should find a path of the exact same length
        self.assertEqual(len(p_dijkstra), len(p_bfs))

        self.assertEqual(p_dijkstra[0], 0)
        self.assertEqual(p_dijkstra[-1], 2)

        _assert_path_valid(self, self.edges, p_dijkstra, 0, 2)
        _assert_path_valid(self, self.edges, p_bfs, 0, 2)

        # Expecting one of the two shortest paths for both algorithms
        self.assertIn(tuple(p_dijkstra), {(0, 1, 2), (0, 3, 2)})
        self.assertIn(tuple(p_bfs), {(0, 1, 2), (0, 3, 2)})

    def test_respects_weights(self):
        # Increase the weight of 0->1 heavily
        self.weights[(0, 1)] = 10.0

        p = pp.get_shortest_path_dijkstra(self.adj, self.weights, 0, 2)

        # It must now strictly prefer 0->3->2
        self.assertIsNotNone(p)
        self.assertEqual(p, [0, 3, 2])

    def test_takes_longer_edge_path_if_cheaper(self):
        # Add a 3-edge path 0->4->5->2 that is very cheap
        self.edges.extend([(0, 4), (4, 5), (5, 2)])
        self.adj = sp.build_adj(self.edges)

        # Update weights: make old paths expensive
        self.weights.update({(0, 4): 0.1, (4, 5): 0.1, (5, 2): 0.1})
        self.weights[(0, 1)] = 5.0
        self.weights[(0, 3)] = 5.0

        p = pp.get_shortest_path_dijkstra(self.adj, self.weights, 0, 2)

        # Should pick the 3-edge path because its sum (0.3) < (6.0)
        self.assertEqual(p, [0, 4, 5, 2])


class TestGetKPenalizedPaths(unittest.TestCase):
    def test_custom_lambda_penalty_function(self):
        edges = [(0, 1), (1, 2), (0, 3), (3, 2)]

        # Custom penalty: square the penalty value and add to weight
        def custom_penalty(w, p):
            return w + (p**2)

        paths = pp.get_k_penalized_paths(
            edge_list=edges,
            source=0,
            target=2,
            k=2,
            penalty_val=3.0,  # 3.0^2 = 9.0 added to edges
            penalty_func=custom_penalty,
        )

        self.assertEqual(len(paths), 2)
        expected = {(0, 1, 2), (0, 3, 2)}
        self.assertEqual({tuple(p) for p in paths}, expected)

    def test_edge_removal_penalty(self):
        edges = [(0, 1), (1, 2), (0, 3), (3, 4), (4, 2)]

        # Penalty function that completely replaces weight with the penalty value
        def replace_penalty(w, p):
            return p

        paths = pp.get_k_penalized_paths(
            edge_list=edges,
            source=0,
            target=2,
            k=5,  # Ask for 5 paths, but only 2 exist
            penalty_val=float("inf"),  # Edges become un-traversable
            penalty_func=replace_penalty,
        )

        # Should only find 2 paths and stop when Dijkstra returns None
        self.assertEqual(len(paths), 2)
        expected = {(0, 1, 2), (0, 3, 4, 2)}
        self.assertEqual({tuple(p) for p in paths}, expected)

    def test_max_attempts_breaks_infinite_loop(self):
        edges = [(0, 1), (1, 2)]

        # A broken penalty function that does nothing (weight remains 1.0)
        def do_nothing_penalty(w, p):
            return w

        # Ask for 3 paths. Max attempts should be k(3) * attempts_coeff(2) = 6.
        paths = pp.get_k_penalized_paths(
            edge_list=edges,
            source=0,
            target=2,
            k=3,
            penalty_val=1.0,
            penalty_func=do_nothing_penalty,
            attempts_coeff=2,
        )

        # It should find the path once, then fail to find any new unique paths
        # in the next 5 attempts return the 1 path
        self.assertEqual(len(paths), 1)
        self.assertEqual(paths, [[0, 1, 2]])

    def test_unreachable_target(self):
        # Disconnected graph
        edges = [(0, 1), (2, 3)]

        paths = pp.get_k_penalized_paths(
            edge_list=edges,
            source=0,
            target=3,
            k=2,
            penalty_val=1.0,
            penalty_func=operator.add,
        )

        # Dijkstra returns None
        self.assertEqual(paths, [])

    def test_empty_edge_list(self):
        paths = pp.get_k_penalized_paths(
            edge_list=[],
            source=0,
            target=1,
            k=3,
            penalty_val=1.0,
            penalty_func=operator.add,
        )
        self.assertEqual(paths, [])

    def test_k_less_than_one(self):
        edges = [(0, 1), (1, 2)]

        self.assertEqual(
            pp.get_k_penalized_paths(edges, 0, 2, 0, 1.0, operator.add), []
        )
        self.assertEqual(
            pp.get_k_penalized_paths(edges, 0, 2, -10, 1.0, operator.add), []
        )

    def test_source_equals_target(self):
        edges = [(0, 1), (1, 2)]

        paths = pp.get_k_penalized_paths(
            edge_list=edges,
            source=0,
            target=0,
            k=2,
            penalty_val=1.0,
            penalty_func=operator.add,
        )

        # For the current Dijkstra implementation, source == target yields [0].
        # The penalization loop `range(len(p) - 1)` doesn't execute (no edges),
        # so [0] is added to seen_paths, attempts repeat until max_attempts,
        # and the function deterministically returns [[0]].
        self.assertEqual(paths, [[0]])


class TestGetKPathsAdditivePenalty(unittest.TestCase):
    def test_returns_empty_if_no_path(self):
        edges = [(0, 2)]
        paths = pp.get_k_paths_additive_penalty(edges, 0, 1, 3)
        self.assertEqual(paths, [])

    def test_nonpositive(self):
        edges = [(0, 1)]
        self.assertEqual(pp.get_k_paths_additive_penalty(edges, 0, 1, 0), [])
        self.assertEqual(pp.get_k_paths_additive_penalty(edges, 0, 1, -5), [])

    def test_basic_overlap_handling(self):
        # Graph:
        # 0->1->3
        # 0->2->3
        # 1->2
        edges = [(0, 1), (0, 2), (1, 3), (2, 3), (1, 2)]
        paths = pp.get_k_paths_additive_penalty(edges, 0, 3, 3)

        # Fascinatingly, it will only find 2 paths!
        # Path A: 0->1->3
        # Path B: 0->2->3
        # Path C (0->1->2->3) shares 0->1 with A and 2->3 with B.
        # A or B is penalized, C's cost also increases.
        # C is NEVER the shortest path, and the algorithm safely rejects it
        # as a highly redundant path mixed with already used edges.
        self.assertEqual(len(paths), 2)

        expected = {(0, 1, 3), (0, 2, 3)}
        self.assertEqual({tuple(p) for p in paths}, expected)

    def test_finds_all_independent_paths(self):
        # 3 independent paths
        # 0->1->4
        # 0->2->4
        # 0->3->4
        edges = [(0, 1), (1, 4), (0, 2), (2, 4), (0, 3), (3, 4)]
        paths = pp.get_k_paths_additive_penalty(edges, 0, 4, 3)

        # Penalizing one doesn't affect the others.
        # It should easily find all 3.
        self.assertEqual(len(paths), 3)
        expected = {(0, 1, 4), (0, 2, 4), (0, 3, 4)}
        self.assertEqual({tuple(p) for p in paths}, expected)

    def test_stops_when_no_more_unique_paths(self):
        # Only one path exists
        edges = [(0, 1), (1, 2), (2, 3)]

        # Even if we request 10 paths, it should exhaust attempts and return 1
        paths = pp.get_k_paths_additive_penalty(edges, 0, 3, 10)

        self.assertEqual(len(paths), 1)
        self.assertEqual(paths, [[0, 1, 2, 3]])

    def test_forces_alternative_routes(self):
        # Bottleneck graph:
        # 0->1->2->3 (Path A, len 3)
        # 0->4->2->3 (Path B, len 3)
        # 2->3 is a bottleneck edge
        edges = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 2)]

        paths = pp.get_k_paths_additive_penalty(edges, 0, 3, 2)

        self.assertEqual(len(paths), 2)

        for p in paths:
            _assert_path_valid(self, edges, p, 0, 3)

        # Path A and B should both be found despite the shared bottleneck edge 2->3
        # The additive penalty naturally handles the shared edge by accepting it
        # when no fully disjoint alternatives exist.
        expected = {(0, 1, 2, 3), (0, 4, 2, 3)}
        self.assertEqual(set(tuple(p) for p in paths), expected)

    def test_allows_moderate_overlap_over_huge_detours(
        self,
    ):
        # 0->1->2 (Cheap path)
        # 0->3->4->5->6->7->8->2 (Massive detour)
        edges = [(0, 1), (1, 2), (0, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 2)]

        # Requesting 2 paths with penalty=1.0
        # The massive detour costs 8 edges.
        # The cheap path costs 2 edges.
        # Even penalized once (+1), the cheap path's cost is 4.0, which is < 8.0.
        # Eventually traverse the massive detour because it explicitly ignores
        # paths it has already yielded.
        paths = pp.get_k_paths_additive_penalty(edges, 0, 2, 2)

        self.assertEqual(len(paths), 2)
        self.assertEqual(paths[0], [0, 1, 2])
        self.assertEqual(paths[1], [0, 3, 4, 5, 6, 7, 8, 2])


class TestGetKPathsMultiplicativePenalty(unittest.TestCase):
    def test_returns_empty_if_no_path(self):
        edges = [(0, 2)]
        paths = pp.get_k_paths_multiplicative_penalty(edges, 0, 1, 3)
        self.assertEqual(paths, [])

    def test_nonpositive(self):
        edges = [(0, 1)]
        self.assertEqual(pp.get_k_paths_multiplicative_penalty(edges, 0, 1, 0), [])
        self.assertEqual(pp.get_k_paths_multiplicative_penalty(edges, 0, 1, -5), [])

    def test_stops_when_exhausted(self):
        # Only one path exists
        edges = [(0, 1), (1, 2), (2, 3)]

        # Requesting 10 paths, but only 1 exists
        paths = pp.get_k_paths_multiplicative_penalty(edges, 0, 3, 10)

        self.assertEqual(len(paths), 1)
        self.assertEqual(paths, [[0, 1, 2, 3]])

    def test_handles_bottleneck(self):
        # Bottleneck graph:
        # 0->1->2->3 (Path A, len 3)
        # 0->4->2->3 (Path B, len 3)
        # 2->3 is a bottleneck edge
        edges = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 2)]

        paths = pp.get_k_paths_multiplicative_penalty(edges, 0, 3, 2)

        self.assertEqual(len(paths), 2)
        for p in paths:
            _assert_path_valid(self, edges, p, 0, 3)

        expected = {(0, 1, 2, 3), (0, 4, 2, 3)}
        self.assertEqual(set(tuple(p) for p in paths), expected)

    def test_takes_massive_detour(self):
        # 0->1->2 (Cheap path, len 2)
        # 0->3->4->5->6->7->8->2 (Massive detour, len 8)
        edges = [(0, 1), (1, 2), (0, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 2)]

        # The cheap path costs 2.0
        # The detour costs 8.0
        # After iteration 1, the cheap path edges are multiplied by penalty_factor
        # 0->1 weight = 10.0, 1->2 weight = 10.0 -> Total cost = 20.0
        # Because 20.0 > 8.0, the algorithm takes the massive 8-edge detour
        # instead of trying to reuse the cheap path edges.
        paths = pp.get_k_paths_multiplicative_penalty(
            edges, 0, 2, 2, penalty_factor=10.0
        )

        self.assertEqual(len(paths), 2)
        self.assertEqual(paths[0], [0, 1, 2])
        self.assertEqual(paths[1], [0, 3, 4, 5, 6, 7, 8, 2])


class TestPathClustering(unittest.TestCase):

    def test_calculate_path_similarity(self):
        """Tests the Mori & Shigeno similarity metric calculation."""
        # Identical paths
        p1 = [0, 1, 2, 3]
        self.assertEqual(cp.calculate_path_similarity(p1, p1), 1.0)

        # Disjoint paths
        p2 = [0, 4, 5, 3]
        self.assertEqual(cp.calculate_path_similarity(p1, p2), 0.0)

        # Partially overlapping (1 shared edge out of 3)
        p3 = [0, 1, 4, 3]
        self.assertAlmostEqual(cp.calculate_path_similarity(p1, p3), 1.0 / 3.0)

        # Subset path
        p4 = [0, 1]
        self.assertAlmostEqual(cp.calculate_path_similarity(p1, p4), 1.0)

    def test_clustering_variants(self):
        """Tests 'average', 'single', and 'complete' linkage modes."""
        edges = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 3), (0, 5), (5, 3)]
        modes = ["average", "single", "complete"]

        for mode in modes:
            with self.subTest(mode=mode):
                paths = cp.get_k_paths_clustering(
                    edges, 0, 3, k=2, pool_size=10, linkage_method=mode
                )
                self.assertGreater(len(paths), 0)
                self.assertLessEqual(len(paths), 2)
                for p in paths:
                    _assert_path_valid(self, edges, p, 0, 3)
                    _assert_path_simple(self, p)

    def test_clustering_diversity(self):
        """
        Critical Test: Ensure Clustering picks a diverse path over a slightly shorter redundant one.
        Standard kSP (k=2) would pick P1 and P2.
        Clustering (k=2) should pick P1 and P3 because P1 and P2 are too similar.
        """
        edges = [
            (0, 1),
            (1, 2),
            (2, 3),  # P1 (Shortest)
            (0, 1),
            (1, 4),
            (4, 3),  # P2 (Shortest, but shares edge 0-1 with P1)
            (0, 5),
            (5, 6),
            (6, 3),  # P3 (Slightly longer, but 100% disjoint)
        ]

        # We ask for 2 paths out of a pool of 3
        paths = cp.get_k_paths_clustering(edges, 0, 3, k=2, pool_size=3)
        path_tuples = [tuple(p) for p in paths]

        # Diversity check: P3 must be included
        self.assertIn(
            (0, 5, 6, 3), path_tuples, "Clustering failed to select the diverse path P3"
        )
        self.assertEqual(len(paths), 2)

    def test_clustering_returns_empty_if_no_path(self):
        edges = [(0, 1), (2, 3)]  # Disconnected
        paths = cp.get_k_paths_clustering(edges, 0, 3, 2)
        self.assertEqual(paths, [])

    def test_clustering_k_nonpositive(self):
        edges = [(0, 1), (1, 2)]
        self.assertEqual(cp.get_k_paths_clustering(edges, 0, 2, 0), [])
        self.assertEqual(cp.get_k_paths_clustering(edges, 0, 2, -5), [])

    def test_clustering_k_greater_than_pool_or_available_paths(self):
        edges = [(0, 1), (1, 2)]
        # Requesting 5 paths when only 1 exists
        paths = cp.get_k_paths_clustering(edges, 0, 2, 5, pool_size=3)
        self.assertEqual(len(paths), 1)
        self.assertEqual(paths[0], [0, 1, 2])
