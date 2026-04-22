"""
Test path-link model with every path generator strategy.

Each generator must produce a feasible solution on the small test instance.
Solutions may differ in routing and spectrum usage, but all must pass the
full feasibility check (correct routing, contiguous spectrum, no overlaps).
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, Tuple

from experiments.solution_check import check_solution
from src.helpers.instance_io import load_instance
from src.helpers.solution_io import write_solution_txt
from src.signal_routing.path_link.optimizer import solve_path_link

_DATA_DIR = Path(__file__).parent / "data"
_GRAPH_PATH = _DATA_DIR / "test_graph_small.txt"
_REQUEST_PATH = _DATA_DIR / "request_data" / "test_2_10.txt"


def _make_cfg(generator: str, **overrides: Any):
    """Build a minimal cfg object for path-link with the given generator."""
    max_paths = overrides.get("max_paths", 8)
    max_hops = overrides.get("max_hops", None)
    disjoint = overrides.get("disjoint", False)

    class Cfg:
        class solver:
            type = "CP_SAT"
            time_limit_sec = 10.0
            threads = 1
            relative_gap = 0.0
            random_seed = 0
            enable_output = False

        class model:
            add_spectrum_non_overlap_constraints = True
            add_makespan_constraints = True
            add_path_length_of = False
            add_spectrum_size_of = True

            class path_link:
                pass

    Cfg.model.path_link.generator = generator
    Cfg.model.path_link.max_paths = max_paths
    Cfg.model.path_link.max_hops = max_hops
    Cfg.model.path_link.disjoint = disjoint
    return Cfg


def _solve_and_check(
    test_case: unittest.TestCase,
    cfg: Any,
    instance: Any,
    graph_path: Path,
    request_path: Path,
) -> Dict[str, Any]:
    """Solve with path-link, write solution, run feasibility check."""
    solution = solve_path_link(instance, cfg, logger=_NullLogger())

    test_case.assertIn(
        solution["termination_reason"],
        ("TerminationReason.OPTIMAL", "TerminationReason.FEASIBLE"),
        msg=f"Unexpected termination: {solution['termination_reason']}",
    )

    test_case.assertIsNotNone(solution.get("demands"))
    test_case.assertGreater(len(solution["demands"]), 0)

    with tempfile.TemporaryDirectory() as tmp:
        sol_file = Path(tmp) / "solution.txt"
        write_solution_txt(solution, sol_file)

        errors, used_spectrum = check_solution(
            str(graph_path), str(request_path), str(sol_file)
        )

    test_case.assertEqual(errors, [], msg="Feasibility errors:\n" + "\n".join(errors))
    test_case.assertGreater(used_spectrum, 0)
    return solution


class TestPathLinkWithShortestPaths(unittest.TestCase):
    """Path-link model solved with the 'shortest' generator."""

    def test_shortest_feasible(self):
        instance, _ = load_instance(_REQUEST_PATH, _GRAPH_PATH)
        cfg = _make_cfg("shortest")
        _solve_and_check(self, cfg, instance, _GRAPH_PATH, _REQUEST_PATH)

    def test_shortest_disjoint_feasible(self):
        instance, _ = load_instance(_REQUEST_PATH, _GRAPH_PATH)
        cfg = _make_cfg("shortest", disjoint=True)
        _solve_and_check(self, cfg, instance, _GRAPH_PATH, _REQUEST_PATH)


class TestPathLinkWithAllSimplePaths(unittest.TestCase):
    """Path-link model solved with the 'all_simple' generator."""

    def test_all_simple_feasible(self):
        instance, _ = load_instance(_REQUEST_PATH, _GRAPH_PATH)
        cfg = _make_cfg("all_simple")
        _solve_and_check(self, cfg, instance, _GRAPH_PATH, _REQUEST_PATH)

    def test_all_simple_with_max_hops_feasible(self):
        instance, _ = load_instance(_REQUEST_PATH, _GRAPH_PATH)
        cfg = _make_cfg("all_simple", max_hops=3)
        _solve_and_check(self, cfg, instance, _GRAPH_PATH, _REQUEST_PATH)


class TestPathLinkWithPenalizedAdditivePaths(unittest.TestCase):
    """Path-link model solved with the 'penalized_additive' generator."""

    def test_penalized_additive_feasible(self):
        instance, _ = load_instance(_REQUEST_PATH, _GRAPH_PATH)
        cfg = _make_cfg("penalized_additive")
        _solve_and_check(self, cfg, instance, _GRAPH_PATH, _REQUEST_PATH)


class TestPathLinkWithPenalizedMultiplicativePaths(unittest.TestCase):
    """Path-link model solved with the 'penalized_multiplicative' generator."""

    def test_penalized_multiplicative_feasible(self):
        instance, _ = load_instance(_REQUEST_PATH, _GRAPH_PATH)
        cfg = _make_cfg("penalized_multiplicative")
        _solve_and_check(self, cfg, instance, _GRAPH_PATH, _REQUEST_PATH)


class TestPathLinkWithClusteredPaths(unittest.TestCase):
    """Path-link model solved with the 'clustered' generator."""

    def test_clustered_feasible(self):
        instance, _ = load_instance(_REQUEST_PATH, _GRAPH_PATH)
        cfg = _make_cfg("clustered")
        _solve_and_check(self, cfg, instance, _GRAPH_PATH, _REQUEST_PATH)


class TestPathLinkGeneratorsConsistency(unittest.TestCase):
    """All generators produce solutions on the same instance; all must be feasible."""

    _GENERATORS = [
        "shortest",
        "all_simple",
        "penalized_additive",
        "penalized_multiplicative",
        "clustered",
    ]

    def test_all_generators_feasible(self):
        """Every generator must produce a feasible solution."""
        instance, _ = load_instance(_REQUEST_PATH, _GRAPH_PATH)
        solutions: Dict[str, Dict[str, Any]] = {}

        for gen in self._GENERATORS:
            with self.subTest(generator=gen):
                cfg = _make_cfg(gen)
                sol = _solve_and_check(self, cfg, instance, _GRAPH_PATH, _REQUEST_PATH)
                solutions[gen] = sol

        # All spectrum sizes must be positive integers
        for gen, sol in solutions.items():
            with self.subTest(generator=gen, check="spectrum_positive"):
                self.assertGreater(int(sol["spectrum_size"]), 0)

    def test_all_generators_serve_all_demands(self):
        """Every generator must route every demand."""
        instance, _ = load_instance(_REQUEST_PATH, _GRAPH_PATH)
        expected_ids = {d.demand_id for d in instance.demands}

        for gen in self._GENERATORS:
            with self.subTest(generator=gen):
                cfg = _make_cfg(gen)
                sol = solve_path_link(instance, cfg, logger=_NullLogger())
                solved_ids = {d["id"] for d in sol.get("demands", [])}
                self.assertEqual(solved_ids, expected_ids)

    def test_all_generators_non_overlapping_spectrum(self):
        """Every solution must have non-overlapping spectrum on shared arcs."""
        instance, _ = load_instance(_REQUEST_PATH, _GRAPH_PATH)

        for gen in self._GENERATORS:
            with self.subTest(generator=gen):
                cfg = _make_cfg(gen)
                sol = solve_path_link(instance, cfg, logger=_NullLogger())

                # Build (arc, slot) occupation map
                usage: Dict[Tuple[int, int, int], str] = {}
                for d in sol.get("demands", []):
                    for arc in d["arcs"]:
                        arc_key = (int(arc[0]), int(arc[1]))
                        for s in d["slots"]:
                            key = (arc_key[0], arc_key[1], int(s))
                            self.assertNotIn(
                                key,
                                usage,
                                msg=(
                                    f"Generator={gen}: spectrum conflict on "
                                    f"arc {arc_key} slot {s} between "
                                    f"{d['id']} and {usage.get(key)}"
                                ),
                            )
                            usage[key] = d["id"]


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
