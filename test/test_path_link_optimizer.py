"""
Path-link optimizer tests.

Why these tests:
- validate the path-link MILP model is solvable on a tiny deterministic instance;
- validate non-overlap is enforced when demands are forced onto the same links.
"""

import tempfile
import unittest
from pathlib import Path

from src.helpers.instance_io import load_instance
from src.signal_routing.path_link.optimizer import solve_path_link


class TestPathLinkOptimizer(unittest.TestCase):
    """Test path-link model build/solve on a tiny instance."""

    def test_small_instance_non_overlap(self):
        """Two demands forced onto same path must be assigned disjoint spectrum."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            graph_file = tmp_path / "g_graph.txt"
            graph_file.write_text(
                "\n".join(
                    [
                        "3 2",
                        "1 2",
                        "2 3",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            request_file = tmp_path / "g_2_3.txt"
            request_file.write_text(
                "\n".join(
                    [
                        "2 3",
                        "1 3 2",
                        "1 3 1",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            instance, _ = load_instance(request_file, graph_file)

            class Cfg:
                class solver:
                    type = "CP_SAT"
                    time_limit_sec = 5.0
                    threads = 1
                    relative_gap = 0.0
                    random_seed = 0
                    enable_output = False

                class model:
                    add_spectrum_non_overlap_constraints = True
                    add_makespan_constraints = True
                    add_path_length_of = True
                    add_spectrum_size_of = True

                    class path_link:
                        generator = "shortest"
                        max_paths = 8
                        max_hops = None
                        disjoint = False

            solution = solve_path_link(instance, Cfg, logger=_NullLogger())

            self.assertIn(
                solution["termination_reason"],
                ("TerminationReason.OPTIMAL", "TerminationReason.FEASIBLE"),
            )
            self.assertEqual(solution["spectrum_size"], 3)

            d0 = next(d for d in solution["demands"] if d["id"] == "d0")
            d1 = next(d for d in solution["demands"] if d["id"] == "d1")

            self.assertEqual(d0["arcs"], [(1, 2), (2, 3)])
            self.assertEqual(d1["arcs"], [(1, 2), (2, 3)])

            l0 = d0["left_slot"]
            l1 = d1["left_slot"]
            self.assertTrue(l0 + d0["width"] <= l1 or l1 + d1["width"] <= l0)


class _NullLogger:
    """Minimal logger stub for core tests."""

    def log(self, *args, **kwargs):
        return

    def debug(self, *args, **kwargs):
        return

    def info(self, *args, **kwargs):
        return

    def warning(self, *args, **kwargs):
        return

    def error(self, *args, **kwargs):
        return
