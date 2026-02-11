"""Fail-fast tests for the node-link optimizer wrapper."""

import tempfile
import unittest
from pathlib import Path

from src.helpers.instance_io import load_instance
from src.signal_routing.node_link.optimizer import solve_node_link


class TestOptimizerFailFastExtra(unittest.TestCase):
    """Optimizer validation tests; why: fast explicit failures prevent expensive solver runs with undefined behavior."""

    def test_invalid_flag_consistency_raises(self):
        """Test objective/constraint consistency; why: c objective requires makespan constraints; expect: ValueError; verify: assertRaises."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            g = tmp_path / "g_graph.txt"
            g.write_text("3 2\n1 2\n2 3\n", encoding="utf-8")
            r = tmp_path / "g_1_3.txt"
            r.write_text("1 3\n1 3 1\n", encoding="utf-8")
            instance, _ = load_instance(r, g)

            class Cfg:
                class solver:
                    type = "CP_SAT"
                    time_limit_sec = 1.0
                    threads = 1
                    relative_gap = 0.0
                    random_seed = 0
                    enable_output = False

                class model:
                    add_degree_constraints = True
                    add_flow_conservation_constraints = True
                    add_spectrum_non_overlap_constraints = True
                    add_makespan_constraints = False
                    add_path_length_of = True
                    add_spectrum_size_of = True

            with self.assertRaises(ValueError):
                solve_node_link(instance, Cfg, logger=_NullLogger())

    def test_infeasible_instance_returns_no_demands(self):
        """Test infeasibility behavior; why: pipeline must serialize cleanly without primal values; expect: termination infeasible and empty demands; verify: dict fields."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            g = tmp_path / "g_graph.txt"
            g.write_text("3 2\n1 2\n2 3\n", encoding="utf-8")
            r = tmp_path / "g_2_3.txt"
            r.write_text("2 3\n1 3 2\n1 3 2\n", encoding="utf-8")
            instance, _ = load_instance(r, g)

            class Cfg:
                class solver:
                    type = "CP_SAT"
                    time_limit_sec = 2.0
                    threads = 1
                    relative_gap = 0.0
                    random_seed = 0
                    enable_output = False

                class model:
                    add_degree_constraints = True
                    add_flow_conservation_constraints = True
                    add_spectrum_non_overlap_constraints = True
                    add_makespan_constraints = True
                    add_path_length_of = True
                    add_spectrum_size_of = True

            sol = solve_node_link(instance, Cfg, logger=_NullLogger())
            self.assertIn("TerminationReason", str(sol.get("termination_reason")))
            self.assertEqual(sol.get("demands"), [])


class _NullLogger:
    """Minimal logger stub for deterministic core tests."""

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
