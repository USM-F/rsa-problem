"""
Path-link optimizer tests.

Why these tests:
- validate the path-link MILP model is solvable on a tiny deterministic instance;
- validate non-overlap is enforced when demands are forced onto the same links.
"""

import tempfile
import unittest
from pathlib import Path

from ortools.math_opt.python import mathopt

from src.helpers.graph import Arc, DirectedGraph
from src.helpers.instance_io import load_instance
from src.signal_routing.instance import Demand, RsaInstance
from src.signal_routing.path_link.constraints import (
    add_exactly_one_path,
    add_share_upper_bounds,
    build_index,
)
from src.signal_routing.path_link.heuristics import build_greedy_incumbent
from src.signal_routing.path_link.optimizer import solve_path_link
from src.signal_routing.path_link.paths import PathCandidate, generate_candidate_paths
from src.signal_routing.path_link.variables import (
    PathLinkVariables,
    add_pair_variables,
    add_path_choice_variables,
)
from src.signal_routing.solver_utils import (
    add_left_slot_variables,
    add_makespan_variable,
)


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
            self.assertEqual(solution["num_candidate_paths"], 2)
            self.assertEqual(solution["num_conflict_pairs"], 1)
            self.assertEqual(solution["num_share_activation_rows"], 2)
            self.assertEqual(solution["num_share_upper_bound_rows"], 1)
            self.assertEqual(solution["num_non_overlap_rows"], 2)
            self.assertEqual(solution["greedy_upper_bound"], 3)

            d0 = next(d for d in solution["demands"] if d["id"] == "d0")
            d1 = next(d for d in solution["demands"] if d["id"] == "d1")

            self.assertEqual(d0["arcs"], [(1, 2), (2, 3)])
            self.assertEqual(d1["arcs"], [(1, 2), (2, 3)])

            l0 = d0["left_slot"]
            l1 = d1["left_slot"]
            self.assertTrue(l0 + d0["width"] <= l1 or l1 + d1["width"] <= l0)

    def test_greedy_incumbent_builds_expected_spectrum(self):
        """Greedy incumbent should build a complete feasible assignment on a tiny instance."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            graph_file = tmp_path / "g_graph.txt"
            graph_file.write_text("3 2\n1 2\n2 3\n", encoding="utf-8")

            request_file = tmp_path / "g_2_3.txt"
            request_file.write_text("2 3\n1 3 2\n1 3 1\n", encoding="utf-8")

            instance, _ = load_instance(request_file, graph_file)
            cfg = _make_cfg()
            demand_paths = generate_candidate_paths(instance, cfg, log=_NullLogger())

            incumbent = build_greedy_incumbent(
                instance, demand_paths, log=_NullLogger()
            )

            self.assertIsNotNone(incumbent)
            self.assertEqual(incumbent.spectrum_size, 3)
            self.assertEqual(incumbent.path_choice, {0: 0, 1: 0})
            self.assertEqual(incumbent.left_slot, {0: 0, 1: 2})

            computed_spectrum = max(
                incumbent.left_slot[d] + instance.demands[d].width
                for d in range(len(instance.demands))
            )
            self.assertEqual(computed_spectrum, incumbent.spectrum_size)

    def test_share_upper_bounds_force_zero_for_disjoint_selected_paths(self):
        """Selected disjoint paths must force s[d1,d2]=0 under the new upper bounds."""
        graph = _build_graph(
            6,
            [(1, 2), (2, 4), (1, 3), (3, 4), (5, 2), (5, 6), (6, 4)],
        )
        instance = RsaInstance(
            graph=graph,
            spectrum_slots=4,
            demands=(
                Demand(demand_id="d0", source=1, target=4, width=1),
                Demand(demand_id="d1", source=5, target=4, width=1),
            ),
        )

        demand_paths = (
            (
                _candidate(instance, (1, 2, 4)),
                _candidate(instance, (1, 3, 4)),
            ),
            (
                _candidate(instance, (5, 2, 4)),
                _candidate(instance, (5, 6, 4)),
            ),
        )
        idx = build_index(instance, demand_paths)

        self.assertEqual(idx.conflict_pairs, ((0, 1),))
        self.assertEqual(idx.conflict_paths_by_pair[(0, 1)], ((0,), ()))

        model = mathopt.Model(name="share_upper_bound_test")
        x = add_path_choice_variables(model, len(instance.demands), {0: 2, 1: 2})
        left_slot = add_left_slot_variables(model, instance)
        c = add_makespan_variable(model, instance)
        s, o = add_pair_variables(model, idx.conflict_pairs)
        var = PathLinkVariables(x=x, left_slot=left_slot, s=s, o=o, c=c)

        add_exactly_one_path(model, instance, var, idx)
        add_share_upper_bounds(model, var, idx)

        _fix_binary(model, var.x[(0, 0)], 0.0, "fix_x_0_0")
        _fix_binary(model, var.x[(0, 1)], 1.0, "fix_x_0_1")
        _fix_binary(model, var.x[(1, 0)], 0.0, "fix_x_1_0")
        _fix_binary(model, var.x[(1, 1)], 1.0, "fix_x_1_1")

        model.maximize(var.s[(0, 1)])
        result = mathopt.solve(
            model,
            mathopt.SolverType.CP_SAT,
            params=mathopt.SolveParameters(enable_output=False),
        )

        self.assertEqual(str(result.termination.reason), "TerminationReason.OPTIMAL")
        values = result.variable_values()
        self.assertEqual(int(round(values[var.s[(0, 1)]])), 0)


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


def _make_cfg():
    """Build a minimal path-link cfg used by helper-focused tests."""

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
            add_path_length_of = False
            add_spectrum_size_of = True

            class path_link:
                generator = "shortest"
                max_paths = 8
                max_hops = None
                disjoint = False

    return Cfg


def _build_graph(num_nodes, arc_pairs):
    """Build a small directed graph for formulation tests."""
    arcs = tuple(Arc(tail=u, head=v) for u, v in arc_pairs)
    outgoing = [[] for _ in range(num_nodes + 1)]
    incoming = [[] for _ in range(num_nodes + 1)]
    for e, arc in enumerate(arcs):
        outgoing[arc.tail].append(e)
        incoming[arc.head].append(e)
    return DirectedGraph(
        num_nodes=num_nodes,
        arcs=arcs,
        outgoing=tuple(tuple(v) for v in outgoing),
        incoming=tuple(tuple(v) for v in incoming),
    )


def _candidate(instance: RsaInstance, nodes):
    """Create a PathCandidate from a node sequence."""
    arc_to_idx = {
        (arc.tail, arc.head): e for e, arc in enumerate(instance.graph.arcs)
    }
    arcs = tuple(zip(nodes[:-1], nodes[1:]))
    return PathCandidate(
        nodes=tuple(nodes),
        arcs=arcs,
        arc_idx=tuple(arc_to_idx[a] for a in arcs),
    )


def _fix_binary(model: mathopt.Model, var: mathopt.Variable, value: float, name: str):
    """Fix a binary variable to a deterministic value."""
    model.add_linear_constraint(expr=var, lb=value, ub=value, name=name)
