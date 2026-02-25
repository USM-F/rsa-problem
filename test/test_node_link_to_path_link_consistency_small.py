"""Consistency test: node-link -> fixed paths -> path-link on small dataset."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

from experiments.solution_check import check_solution
from src.helpers.instance_io import load_instance_request_txt
from src.helpers.solution_io import write_solution_txt
from src.path_generators.paths_json import save_paths_json
from src.signal_routing.node_link.optimizer import solve_node_link
from src.signal_routing.path_link.optimizer import solve_path_link


class TestNodeLinkToPathLinkConsistencySmall(unittest.TestCase):
    """Ensure node-link and path-link match when path-link is fed node-link paths."""

    def test_small_instance_node_link_vs_path_link_same_paths_and_spectrum(self):
        data_dir = Path(__file__).parent / "data"
        graph_path = data_dir / "test_graph_small.txt"
        request_path = data_dir / "request_data" / "test_2_10.txt"

        instance, _ = load_instance_request_txt(request_path, graph_path)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            node_sol = solve_node_link(instance, _NodeCfg, logger=_NullLogger())
            node_sol_file = tmp_dir / "node_link_solution.txt"
            write_solution_txt(node_sol, node_sol_file)

            node_errors, node_used = check_solution(
                str(graph_path), str(request_path), str(node_sol_file)
            )
            self.assertEqual(node_errors, [], msg="\n".join(node_errors))

            paths_json_file = tmp_dir / "fixed_paths.json"
            save_paths_json(_paths_payload_from_solution(node_sol), paths_json_file)

            path_cfg = _make_path_cfg(paths_json_file)
            path_sol = solve_path_link(instance, path_cfg, logger=_NullLogger())
            path_sol_file = tmp_dir / "path_link_solution.txt"
            write_solution_txt(path_sol, path_sol_file)

            path_errors, path_used = check_solution(
                str(graph_path), str(request_path), str(path_sol_file)
            )
            self.assertEqual(path_errors, [], msg="\n".join(path_errors))

            self.assertEqual(node_used, path_used)
            self.assertEqual(
                int(node_sol["spectrum_size"]), int(path_sol["spectrum_size"])
            )

            node_arcs = _arcs_by_demand_id(node_sol)
            path_arcs = _arcs_by_demand_id(path_sol)
            self.assertEqual(node_arcs, path_arcs)


def _paths_payload_from_solution(solution: Dict[str, Any]) -> Dict[str, Any]:
    """Build paths JSON payload with exactly one path per demand taken from a solution."""
    payload: Dict[str, Any] = {}
    for d in solution.get("demands", []):
        d_id = str(d["id"])
        arcs = [tuple(a) for a in d.get("arcs", [])]
        nodes = _nodes_from_arcs(arcs, demand_id=d_id)

        payload[d_id] = {
            "source": int(d.get("source", nodes[0] if nodes else -1)),
            "target": int(d.get("target", nodes[-1] if nodes else -1)),
            "paths": [
                {
                    "nodes": [int(x) for x in nodes],
                    "arcs": [[int(u), int(v)] for (u, v) in arcs],
                }
            ],
        }
    return payload


def _nodes_from_arcs(arcs: List[Tuple[int, int]], *, demand_id: str) -> List[int]:
    """Reconstruct nodes from contiguous arcs, failing fast if inconsistent."""
    if not arcs:
        raise ValueError(f"Empty arcs for demand={demand_id}; cannot export to JSON.")
    nodes = [int(arcs[0][0])]
    prev = nodes[0]
    for u, v in arcs:
        if int(u) != prev:
            raise ValueError(f"Non-contiguous arcs for demand={demand_id}: {arcs}")
        nodes.append(int(v))
        prev = int(v)
    return nodes


def _arcs_by_demand_id(solution: Dict[str, Any]) -> Dict[str, List[Tuple[int, int]]]:
    """Return {demand_id: arcs} map."""
    out: Dict[str, List[Tuple[int, int]]] = {}
    for d in solution.get("demands", []):
        out[str(d["id"])] = [tuple(a) for a in d.get("arcs", [])]
    return out


def _make_path_cfg(paths_json_file: Path):
    """Create a minimal cfg-like object for path-link with generator='json'."""
    paths_json_abs = str(Path(paths_json_file).expanduser().resolve())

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
                generator = "json"
                max_paths = 8
                max_hops = None
                disjoint = False
                paths_json = paths_json_abs

    return Cfg


class _NodeCfg:
    """Minimal cfg-like object for node-link."""

    class solver:
        type = "CP_SAT"
        time_limit_sec = 15.0
        threads = 0
        relative_gap = 0.0
        random_seed = 0
        enable_output = False

    class model:
        add_degree_constraints = True
        add_flow_conservation_constraints = True
        add_spectrum_non_overlap_constraints = True
        add_makespan_constraints = True
        add_path_length_of = False
        add_spectrum_size_of = True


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
