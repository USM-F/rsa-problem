import tempfile
from unittest import TestCase
from pathlib import Path
import random

import experiments.request_data_generator as rdg
import experiments.solution_check as sc

DATA_PATH = Path(__file__).parent.joinpath("data")


class TestGenerator(TestCase):
    def test_generate_distinct_pairs_simple(self):
        pairs = rdg.generate_distinct_pairs(d=5, n=6)

        self.assertEqual(len(set(pairs)), 5)

        for u, v in pairs:
            self.assertGreaterEqual(u, 1)
            self.assertLess(u, v)
            self.assertLessEqual(v, 6)

    def test_generate_distinct_pairs_max(self):
        n = 5
        max_pairs = n * (n - 1) // 2

        pairs = rdg.generate_distinct_pairs(d=max_pairs, n=n)
        self.assertEqual(len(pairs), max_pairs)

    def test_generate_distinct_pairs_too_many(self):
        with self.assertRaises(ValueError):
            rdg.generate_distinct_pairs(d=10, n=4)

    def test_generate_from_values_list_domain(self):
        values = [1, 2, 4]
        random.seed(1)

        for _ in range(20):
            v = rdg.generate_from_values_list(values)
            self.assertIn(v, values)

    def test_generate_from_values_list_reproducible(self):
        random.seed(0)
        a = [rdg.generate_from_values_list([1, 2, 4]) for _ in range(5)]

        random.seed(0)
        b = [rdg.generate_from_values_list([1, 2, 4]) for _ in range(5)]

        self.assertEqual(a, b)

    def test_generate_from_demands_and_FS_simple(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            request_data_path = Path(tmp_dir)

            node_number, demand_number, fs_number = 5, 3, 10

            rdg.generate_from_demands_and_FS(
                "test", node_number, demand_number, fs_number, request_data_path
            )

            files = list(request_data_path.iterdir())
            self.assertEqual(len(files), 1)

            content = files[0].read_text().strip().splitlines()
            self.assertEqual(content[0], f"{demand_number} {fs_number}")
            self.assertEqual(len(content), 4)
            for line in content[1:]:
                u, v, w = map(int, line.split())
                self.assertGreaterEqual(u, 1)
                self.assertLess(u, v)
                self.assertLessEqual(v, node_number)
                self.assertIn(w, {1, 2, 4})

    def test_generate_from_demands_and_FS_seed_reproducible(self):
        node_number, demand_number, fs_number = 5, 4, 20

        for seed in [0, 23, 42]:
            content = {}
            for attempt in ["first", "second"]:
                with tempfile.TemporaryDirectory() as tmp_dir:
                    request_data_path = Path(tmp_dir)
                    random.seed(seed)

                    rdg.generate_from_demands_and_FS(
                        "test", node_number, demand_number, fs_number, request_data_path
                    )
                    files = list(request_data_path.iterdir())
                    self.assertEqual(len(files), 1)
                    content[attempt] = files[0].read_text()

            self.assertEqual(content["first"], content["second"])

    def test_generate_for_graph_invalid_args(self):
        graph_file = "test_graph_small.txt"

        with tempfile.TemporaryDirectory() as tmp_dir:
            request_data_path = Path(tmp_dir)

            with self.assertRaises(ValueError):
                rdg.generate_for_graph(
                    graph_file,
                    DATA_PATH,
                    request_data_path,
                    all=False,
                    demands=None,
                    fs=10,
                )
            with self.assertRaises(ValueError):
                rdg.generate_for_graph(
                    graph_file,
                    DATA_PATH,
                    request_data_path,
                    all=False,
                    demands=10,
                    fs=None,
                )
            with self.assertRaises(ValueError):
                rdg.generate_for_graph(
                    graph_file,
                    DATA_PATH,
                    request_data_path,
                    all=False,
                    demands=None,
                    fs=None,
                )

    def test_generate_for_graph_all_without_params(self):
        graph_file = "test_graph_big.txt"
        with tempfile.TemporaryDirectory() as tmp_dir:
            request_data_path = Path(tmp_dir)
            rdg.generate_for_graph(
                graph_file,
                DATA_PATH,
                request_data_path=request_data_path,
                all=True,
            )

            files = list(request_data_path.iterdir())
            self.assertEqual(len(files), 12)

    def test_generate_for_graph_all_with_params(self):
        graph_file = "test_graph_small.txt"
        params = {"seed": 42, "demands_number_list": [5, 10]}
        with tempfile.TemporaryDirectory() as tmp_dir:
            request_data_path = Path(tmp_dir)
            rdg.generate_for_graph(
                graph_file,
                DATA_PATH,
                request_data_path=request_data_path,
                all=True,
                params=params,
            )

            files = list(request_data_path.iterdir())
            self.assertEqual(len(files), 8)

    def test_generate_for_graph_single(self):
        graph_file = "test_graph_small.txt"
        with tempfile.TemporaryDirectory() as tmp_dir:
            request_data_path = Path(tmp_dir)
            rdg.generate_for_graph(
                graph_file, DATA_PATH, request_data_path, all=False, demands=3, fs=10
            )

            files = list(request_data_path.iterdir())
            self.assertEqual(len(files), 1)

            content = files[0].read_text().splitlines()
            self.assertEqual(content[0], "3 10")

    def test_generate_for_graph_seed_reproducible(self):
        params = {"demands_number_list": [3, 8]}
        graph_file = "test_graph_small.txt"
        for seed in [0, 23, 42]:
            content = {}
            for attempt in ["first", "second"]:
                with tempfile.TemporaryDirectory() as tmp_dir:
                    request_data_path = Path(tmp_dir)
                    params["seed"] = seed

                    rdg.generate_for_graph(
                        graph_file, DATA_PATH, request_data_path, True, params=params
                    )
                    content[attempt] = sorted(
                        f.read_text() for f in request_data_path.iterdir()
                    )

            self.assertEqual(content["first"], content["second"])


class TestCheckSolution(TestCase):
    def test_graph_from_file(self):
        n, edge_list = sc.graph_from_file(DATA_PATH / "test_graph_small.txt")
        edge_set_control = {
            (1, 2),
            (1, 4),
            (2, 3),
            (2, 5),
            (3, 4),
            (4, 5),
            (2, 1),
            (4, 1),
            (3, 2),
            (5, 2),
            (4, 3),
            (5, 4),
        }
        self.assertEqual(n, 5)
        self.assertEqual(set(edge_list), edge_set_control)

    def test_info_from_file(self):
        fs_num, requests = sc.info_from_file(DATA_PATH / "test_requests_data_small.txt")
        requests_control = [(1, 3, 1), (1, 5, 2), (3, 2, 1), (4, 2, 4), (2, 3, 2)]

        self.assertEqual(fs_num, 4)
        self.assertEqual(len(requests), 5)
        self.assertEqual(requests, requests_control)

    def test_solution_from_file(self):
        solution, spectrum_size = sc.solution_from_file(
            DATA_PATH / "test_solution_small_correct.txt"
        )

        solution_control = {
            0: {
                "width": 1,
                "slots": [0],
                "nodes": [1, 4, 3],
                "arcs": [(1, 4), (4, 3)],
            },
            1: {
                "width": 2,
                "slots": [1, 2],
                "nodes": [1, 4, 5],
                "arcs": [(1, 4), (4, 5)],
            },
            2: {
                "width": 1,
                "slots": [0],
                "nodes": [3, 2],
                "arcs": [(3, 2)],
            },
            3: {
                "width": 4,
                "slots": [0, 1, 2, 3],
                "nodes": [4, 1, 2],
                "arcs": [(4, 1), (1, 2)],
            },
            4: {
                "width": 2,
                "slots": [0, 1],
                "nodes": [2, 3],
                "arcs": [(2, 3)],
            },
        }

        self.assertEqual(spectrum_size, 4)
        self.assertEqual(solution.keys(), solution_control.keys())
        for d_id in solution:
            self.assertEqual(solution[d_id], solution_control[d_id])

    def test_check_solution_correct(self):
        edge_list_file = DATA_PATH / "test_graph_small.txt"
        info_file = DATA_PATH / "test_requests_data_small.txt"
        solution_file = DATA_PATH / "test_solution_small_correct.txt"

        errors, used_spectrum_size = sc.check_solution(
            edge_list_file, info_file, solution_file
        )

        self.assertEqual(errors, [])
        self.assertEqual(used_spectrum_size, 4)

    def test_check_solution_unserved_demands(self):
        edge_list_file = DATA_PATH / "test_graph_small.txt"
        info_file = DATA_PATH / "test_requests_data_small.txt"
        solution_file = DATA_PATH / "test_solution_small_unserved_demands.txt"

        errors, used_spectrum_size = sc.check_solution(
            edge_list_file, info_file, solution_file
        )

        errors_control = [
            "Number of requests in solution (3) != number of requests (5)",
            "Request d3 is not served",
            "Request d4 is not served",
        ]

        self.assertEqual(errors, errors_control)
        self.assertEqual(used_spectrum_size, 3)

    def test_check_solution_incorrect_used_spectrum_size(self):
        edge_list_file = DATA_PATH / "test_graph_small.txt"
        info_file = DATA_PATH / "test_requests_data_small.txt"
        solution_file = (
            DATA_PATH / "test_solution_small_incorrect_used_spectrum_size.txt"
        )

        errors, _ = sc.check_solution(edge_list_file, info_file, solution_file)

        self.assertEqual(
            errors, ["Spectrum size mismatch (expected 6, but max used slot is 3)"]
        )

    def test_check_solution_incorrect(self):
        edge_list_file = DATA_PATH / "test_graph_small.txt"
        info_file = DATA_PATH / "test_requests_data_small.txt"
        solution_file = DATA_PATH / "test_solution_small_incorrect.txt"

        errors, _ = sc.check_solution(edge_list_file, info_file, solution_file)

        errors_control = [
            "d0: width mismatch (expected 1, got 2)",
            "d0: path endpoints incorrect (expected 1->3, got 1->5)",
            "d1: incorrect number of slots",
            "d1: arcs/nodes length mismatch",
            "Spectrum conflict on edge (1->4), slot 0 between d1 and d0",
            "d2: nodes/arcs inconsistency",
            "d3: slots exceed spectrum size",
            "d3: edge (4->2) not in graph",
            "d4: slots are not contiguous",
            "Spectrum size mismatch (expected 4, but max used slot is 4)",
        ]

        self.assertEqual(errors, errors_control)
