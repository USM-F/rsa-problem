import tempfile
from unittest import TestCase
from pathlib import Path
import random

import experiments.request_data_generator as rdg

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
        params = {"seed": 42, "demand_number_lists": [5, 10]}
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
        params = {"demand_number_lists": [3, 8]}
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
