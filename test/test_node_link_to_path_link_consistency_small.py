"""Consistency test: node-link -> fixed paths -> path-link on small dataset."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

from experiments.solution_check import check_solution
from src.helpers.instance_io import load_instance_request_txt
from src.helpers.solution_io import write_solution_txt
from src.path_generators import all_simple_paths
from src.path_generators.paths_json import save_paths_json
from src.signal_routing.instance import RsaInstance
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

    def test_node_link_paths_plus_all_simple_paths_vs_path_link(self):
        """Path-link with node-link paths + all-simple paths gives same spectrum."""
        data_dir = Path(__file__).parent / "data"
        graph_path = data_dir / "test_graph_small.txt"
        request_path = data_dir / "request_data" / "test_2_10.txt"

        instance, _ = load_instance_request_txt(request_path, graph_path)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # 1. Solve node-link
            node_sol = solve_node_link(instance, _NodeCfg, logger=_NullLogger())
            node_sol_file = tmp_dir / "node_link_solution.txt"
            write_solution_txt(node_sol, node_sol_file)

            node_errors, node_used = check_solution(
                str(graph_path), str(request_path), str(node_sol_file)
            )
            self.assertEqual(node_errors, [], msg="\n".join(node_errors))

            # 2. Build expanded path set: node-link paths + all simple paths
            payload = _paths_payload_with_all_simple(node_sol, instance)

            # 3. Verify expanded set has MORE paths than node-link alone
            total_candidates = sum(len(entry["paths"]) for entry in payload.values())
            self.assertGreater(
                total_candidates,
                len(instance.demands),
                msg="Expected extra candidate paths from all-simple generation",
            )

            # 4. Verify node-link chosen path is among candidates
            for d in node_sol.get("demands", []):
                d_id = str(d["id"])
                node_path_arcs = [tuple(a) for a in d.get("arcs", [])]
                candidate_arcs_list = [
                    [tuple(a) for a in p["arcs"]] for p in payload[d_id]["paths"]
                ]
                self.assertIn(
                    node_path_arcs,
                    candidate_arcs_list,
                    msg=f"Node-link path not in candidates for demand={d_id}",
                )

            # 5. Solve path-link with expanded path set
            paths_json_file = tmp_dir / "expanded_paths.json"
            save_paths_json(payload, paths_json_file)

            path_cfg = _make_path_cfg(paths_json_file)
            path_sol = solve_path_link(instance, path_cfg, logger=_NullLogger())
            path_sol_file = tmp_dir / "path_link_solution.txt"
            write_solution_txt(path_sol, path_sol_file)

            path_errors, path_used = check_solution(
                str(graph_path), str(request_path), str(path_sol_file)
            )
            self.assertEqual(path_errors, [], msg="\n".join(path_errors))

            # 6. Spectrum must match (both optimal on same instance)
            self.assertEqual(
                int(node_sol["spectrum_size"]), int(path_sol["spectrum_size"])
            )

            # 7. Path-link chosen arcs must come from the candidate set
            for d in path_sol.get("demands", []):
                d_id = str(d["id"])
                chosen_arcs = [tuple(a) for a in d.get("arcs", [])]
                candidate_arcs_list = [
                    [tuple(a) for a in p["arcs"]] for p in payload[d_id]["paths"]
                ]
                self.assertIn(
                    chosen_arcs,
                    candidate_arcs_list,
                    msg=f"Path-link chose path not in candidates for demand={d_id}",
                )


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


def _paths_payload_with_all_simple(
    solution: Dict[str, Any], instance: RsaInstance
) -> Dict[str, Any]:
    """Build paths JSON payload: node-link solution paths + all simple paths (deduped)."""
    payload: Dict[str, Any] = {}
    for dem, d in zip(instance.demands, solution.get("demands", [])):
        d_id = str(d["id"])

        sol_arcs = [tuple(a) for a in d.get("arcs", [])]
        sol_nodes = _nodes_from_arcs(sol_arcs, demand_id=d_id)

        all_paths = all_simple_paths.generate_all_simple_paths(
            instance.graph, dem.source, dem.target, log=_NullLogger()
        )

        seen: set = set()
        path_records: List[Dict[str, Any]] = []

        sol_nodes_key = tuple(sol_nodes)
        seen.add(sol_nodes_key)
        path_records.append(
            {
                "nodes": [int(x) for x in sol_nodes],
                "arcs": [[int(u), int(v)] for (u, v) in sol_arcs],
            }
        )

        for p in all_paths:
            if p.nodes not in seen:
                seen.add(p.nodes)
                path_records.append(
                    {
                        "nodes": [int(x) for x in p.nodes],
                        "arcs": [[int(u), int(v)] for (u, v) in p.arcs],
                    }
                )

        payload[d_id] = {
            "source": int(dem.source),
            "target": int(dem.target),
            "paths": path_records,
        }
    return payload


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
