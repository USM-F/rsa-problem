"""Benchmark pipeline v3: NL-derived path banks for path-link RSA.

Phase 1 (Training): Build path banks from training request sets.
  - gi_only banks: generate paths using each generator
  - nl_derived bank: extract paths from node-link solutions

Phase 2 (Testing): Evaluate banks on test request sets with lazy completion.
  - Fill missing (s,t) pairs on-the-fly and log fill statistics
  - Solve path-link with bank paths
  - Solve node-link as quality reference

Phase 3 (Reporting): Generate results_per_testset.csv, summary_per_graph.csv,
    bank_stats.json, training_summary.json, and comparison plots.

Usage:
    python experiments/benchmark_generators.py [OPTIONS]

    --output-dir DIR           Resume into existing output directory
    --graphs PATTERN           Filter graph names (substring)
    --generators LIST          Comma-separated (default: all 5 incl node_link)
    --skip-training            Skip training, use existing pools
    --skip-node-link           Skip node-link baseline
    --training-sizes LIST      Demand sizes for training (default: 10,20,40,80,150)
    --test-sizes LIST          Demand sizes for test (default: 10,20,40)
    --num-train-sets N         Number of training sets per size (default: 3)
    --num-test-sets N          Number of test sets per size (default: 5)
    --path-link-time-limit N   Path-link time limit in seconds (default: 120)
    --node-link-time-limit N   Node-link time limit for baselines (default: 600)
    --nl-train-time-limit N    Node-link time limit for NL-derived training (default: 300)
    --max-paths N              Paths per (s,t) generation call (default: 0 -> adaptive)
    --retry-max-paths N        Paths on retry generation (default: 0 -> adaptive retry)
    --k-max-pair N             Max paths stored per pair (default: 0 -> unlimited)
    --seed N                   Random seed (default: 12345)
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.helpers.instance_io import load_instance
from src.path_generators.paths_json import save_paths_json
from src.signal_routing.node_link.optimizer import solve_node_link
from src.signal_routing.path_link.optimizer import solve_path_link
from src.signal_routing.path_link.paths import _generate_for_demand
from src.helpers.graph import DirectedGraph, read_graph_txt

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DATA_DIR = Path(__file__).resolve().parent / "data"
_REQUEST_DIR = _DATA_DIR / "request_data"

_SUCCESS_REASONS = {"TerminationReason.OPTIMAL", "TerminationReason.FEASIBLE"}

ALL_GENERATORS = [
    "shortest",
    "all_simple",
    "penalized_additive",
    "penalized_multiplicative",
    "node_link",
]

_GENERATOR_COLORS = {
    "shortest": "#1f77b4",
    "all_simple": "#ff7f0e",
    "penalized_additive": "#2ca02c",
    "penalized_multiplicative": "#d62728",
    "node_link": "#9467bd",
}

_DEFAULT_PATH_BUDGET = {
    "shortest": 32,
    "all_simple": 64,
    "penalized_additive": 40,
    "penalized_multiplicative": 40,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _NullLogger:
    def log(self, *a, **kw):
        pass

    debug = info = warning = error = log


_NULL_LOG = _NullLogger()


def _resolve_path_budget(
    generator: str,
    requested_max_paths: Optional[int],
    *,
    retry: bool = False,
) -> int:
    """Resolve generation budget; non-positive requests fall back to adaptive defaults."""
    if requested_max_paths is not None and int(requested_max_paths) > 0:
        return int(requested_max_paths)

    base = int(_DEFAULT_PATH_BUDGET.get(generator, 32))
    if retry:
        return min(base * 2, 256)
    return base


def _resolve_k_max_pair_limit(k_max_pair: Optional[int]) -> Optional[int]:
    """Convert non-positive --k-max-pair values into unlimited storage (None)."""
    if k_max_pair is None:
        return None
    k = int(k_max_pair)
    return None if k <= 0 else k


def _make_node_link_cfg(*, time_limit: float = 600.0):
    class Cfg:
        class solver:
            type = "CP_SAT"
            time_limit_sec = time_limit
            threads = 0
            relative_gap = 0.0
            random_seed = 42
            enable_output = False

        class model:
            add_degree_constraints = True
            add_flow_conservation_constraints = True
            add_spectrum_non_overlap_constraints = True
            add_makespan_constraints = True
            add_spectrum_size_of = True
            add_path_length_of = False

    return Cfg


def _make_path_link_json_cfg(
    paths_json: str, *, time_limit: float = 120.0, max_paths: int = 9999
):
    class Cfg:
        class solver:
            type = "CP_SAT"
            time_limit_sec = time_limit
            threads = 0
            relative_gap = 0.01
            random_seed = 42
            enable_output = False

        class model:
            add_spectrum_non_overlap_constraints = True
            add_makespan_constraints = True
            add_spectrum_size_of = True
            add_path_length_of = False

            class path_link:
                pass

    Cfg.model.path_link.generator = "json"
    Cfg.model.path_link.paths_json = paths_json
    Cfg.model.path_link.max_paths = max_paths
    Cfg.model.path_link.max_hops = None
    Cfg.model.path_link.disjoint = False
    return Cfg


def _safe_solve_node_link(instance, cfg, *, logger=None):
    """Solve node-link with StatusNotOk exception handling."""
    try:
        return solve_node_link(instance, cfg, logger=logger or _NULL_LOG)
    except Exception as exc:
        exc_name = type(exc).__name__
        return {
            "termination_reason": f"ERROR:{exc_name}",
            "spectrum_size": None,
            "solve_wall_time_sec": None,
            "solver_time_sec": None,
            "error_message": str(exc),
        }


def _safe_solve_path_link(instance, cfg, *, logger=None):
    """Solve path-link with StatusNotOk exception handling."""
    try:
        return solve_path_link(instance, cfg, logger=logger or _NULL_LOG)
    except Exception as exc:
        exc_name = type(exc).__name__
        return {
            "termination_reason": f"ERROR:{exc_name}",
            "spectrum_size": None,
            "solve_wall_time_sec": None,
            "solver_time_sec": None,
            "error_message": str(exc),
        }


# ---------------------------------------------------------------------------
# PathPool
# ---------------------------------------------------------------------------


class PathPool:
    """Per-(source, target) path collection for a single graph + generator."""

    def __init__(self):
        self._paths: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}

    def has_paths(self, src: int, dst: int) -> bool:
        return bool(self._paths.get((src, dst)))

    def get_paths(self, src: int, dst: int) -> List[Dict[str, Any]]:
        return list(self._paths.get((src, dst), []))

    def add_paths(
        self,
        src: int,
        dst: int,
        new_paths: List[Dict[str, Any]],
        *,
        k_max_pair: Optional[int] = None,
    ) -> int:
        """Add paths, deduplicating by node tuple. Returns count of newly added."""
        existing = self._paths.setdefault((src, dst), [])
        existing_sigs = {tuple(p["nodes"]) for p in existing}
        added = 0
        for p in new_paths:
            sig = tuple(p["nodes"])
            if sig not in existing_sigs:
                if k_max_pair is not None and len(existing) >= k_max_pair:
                    break
                existing.append(p)
                existing_sigs.add(sig)
                added += 1
        return added

    def total_paths(self) -> int:
        return sum(len(v) for v in self._paths.values())

    def total_pairs(self) -> int:
        return len(self._paths)

    def avg_paths_per_pair(self) -> float:
        if not self._paths:
            return 0.0
        return self.total_paths() / self.total_pairs()

    def path_length_stats(self) -> Dict[str, Any]:
        """Compute min/mean/max hop count across all paths."""
        lengths = []
        for paths in self._paths.values():
            for p in paths:
                lengths.append(len(p.get("arcs", [])))
        if not lengths:
            return {"min_hops": 0, "mean_hops": 0.0, "max_hops": 0}
        return {
            "min_hops": min(lengths),
            "mean_hops": round(sum(lengths) / len(lengths), 2),
            "max_hops": max(lengths),
        }

    def coverage_for_demands(self, demands) -> float:
        """Fraction of demand (s,t) pairs already having at least 1 path."""
        if not demands:
            return 1.0
        pairs = {(int(d.source), int(d.target)) for d in demands}
        covered = sum(1 for s, t in pairs if self.has_paths(s, t))
        return covered / len(pairs)

    def deep_copy(self) -> "PathPool":
        """Return an independent deep copy."""
        new = PathPool()
        for (s, d), paths in self._paths.items():
            new._paths[(s, d)] = [
                {"nodes": list(p["nodes"]), "arcs": [list(a) for a in p["arcs"]]}
                for p in paths
            ]
        return new

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        out: Dict[str, Any] = {}
        for (s, d), paths in sorted(self._paths.items()):
            key = f"{s}_{d}"
            out[key] = {"source": s, "target": d, "paths": paths}
        path.write_text(
            json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def load(self, path: Path) -> None:
        raw = json.loads(path.read_text(encoding="utf-8"))
        for _key, entry in raw.items():
            s, d = int(entry["source"]), int(entry["target"])
            for p in entry.get("paths", []):
                self.add_paths(s, d, [p])

    def build_demand_json(
        self,
        demands: Any,
        output_path: Path,
        *,
        fallback_paths: Optional[Dict[Tuple[int, int], List[Dict]]] = None,
    ) -> Tuple[Path, int]:
        """Build demand-keyed JSON for solver. Returns (path, missing_count)."""
        payload: Dict[str, Any] = {}
        missing = 0
        for dem in demands:
            src, dst = int(dem.source), int(dem.target)
            paths = self.get_paths(src, dst)
            if not paths and fallback_paths:
                paths = fallback_paths.get((src, dst), [])
            if not paths:
                missing += 1
                continue
            payload[dem.demand_id] = {
                "source": src,
                "target": dst,
                "paths": paths,
            }
        save_paths_json(payload, output_path)
        return output_path, missing


# ---------------------------------------------------------------------------
# Path generation for a single (src, dst) pair
# ---------------------------------------------------------------------------


def generate_paths_for_pair(
    graph: DirectedGraph,
    source: int,
    target: int,
    generator: str,
    *,
    max_paths: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Generate paths using a specific generator, return as list of dicts."""
    budget = _resolve_path_budget(generator, max_paths)
    raw = _generate_for_demand(
        graph,
        source,
        target,
        generator=generator,
        max_paths=budget,
        max_hops=None,
        disjoint=False,
        log=_NULL_LOG,
    )
    out: List[Dict[str, Any]] = []
    for p in raw:
        nodes = [int(x) for x in p.nodes]
        arcs = [[int(u), int(v)] for u, v in p.arcs]
        out.append({"nodes": nodes, "arcs": arcs})
    return out


def _extract_paths_from_solution(
    solution: Dict[str, Any],
) -> Dict[Tuple[int, int], List[Dict[str, Any]]]:
    """Extract per-(src, dst) paths from a node-link solution."""
    paths: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    for dem in solution.get("demands", []):
        src = int(dem["source"])
        dst = int(dem["target"])
        arcs_raw = dem.get("arcs", [])
        if not arcs_raw:
            continue
        # Build adjacency from arcs for ordered node reconstruction
        arc_map: Dict[int, int] = {}
        for arc in arcs_raw:
            tail, head = int(arc[0]), int(arc[1])
            arc_map[tail] = head
        nodes = [src]
        cur = src
        visited = {src}
        while cur != dst:
            nxt = arc_map.get(cur)
            if nxt is None or nxt in visited:
                break
            nodes.append(nxt)
            visited.add(nxt)
            cur = nxt
        if cur != dst:
            continue
        arcs = [[int(arc[0]), int(arc[1])] for arc in arcs_raw]
        paths.setdefault((src, dst), []).append({"nodes": nodes, "arcs": arcs})
    return paths


# ---------------------------------------------------------------------------
# Instance discovery
# ---------------------------------------------------------------------------


def discover_graphs(*, graph_filter: Optional[str] = None) -> List[Tuple[str, Path]]:
    """Return [(graph_name, graph_path), ...]."""
    graph_files = sorted(_DATA_DIR.glob("*_graph.txt"))
    out = []
    for gf in graph_files:
        name = gf.stem.replace("_graph", "")
        if graph_filter and graph_filter not in name:
            continue
        out.append((name, gf))
    return out


# ---------------------------------------------------------------------------
# Request set generation (training + test)
# ---------------------------------------------------------------------------


def _generate_request_set(
    graph_name: str,
    graph_path: Path,
    output_dir: Path,
    *,
    num_demands: int,
    spectrum_slots: int,
    seed: int,
    tag: str,
) -> Tuple[str, Path]:
    """Generate a single request set file. Returns (name, path)."""
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(graph_path) as f:
        node_number = int(f.readline().strip().split()[0])

    name = f"{graph_name}_{tag}_{num_demands}_{spectrum_slots}"
    filepath = output_dir / f"{name}.txt"

    if filepath.exists():
        return name, filepath

    rng = random.Random(seed)
    max_pairs = node_number * (node_number - 1)
    actual_demands = min(num_demands, max_pairs)
    all_pairs = [
        (i, j)
        for i in range(1, node_number + 1)
        for j in range(1, node_number + 1)
        if i != j
    ]
    selected = rng.sample(all_pairs, actual_demands)

    with open(filepath, "w") as f:
        f.write(f"{actual_demands} {spectrum_slots}\n")
        for s, t in selected:
            width = rng.choice([1, 2, 4])
            f.write(f"{s} {t} {width}\n")

    return name, filepath


def generate_training_data(
    graph_name: str,
    graph_path: Path,
    output_dir: Path,
    *,
    sizes: List[int],
    num_sets: int,
    seed: int,
) -> List[Tuple[str, Path, int]]:
    """Generate training request sets. Returns [(name, path, num_demands), ...]."""
    training_files: List[Tuple[str, Path, int]] = []
    for num_demands in sorted(sizes):
        fs = 2 * num_demands + 20
        for set_id in range(num_sets):
            set_seed = seed + set_id * 10000 + num_demands
            tag = f"train_s{set_id}"
            name, filepath = _generate_request_set(
                graph_name,
                graph_path,
                output_dir,
                num_demands=num_demands,
                spectrum_slots=fs,
                seed=set_seed,
                tag=tag,
            )
            training_files.append((name, filepath, num_demands))
    return training_files


def generate_test_data(
    graph_name: str,
    graph_path: Path,
    output_dir: Path,
    *,
    sizes: List[int],
    num_sets: int,
    seed: int,
) -> List[Tuple[str, Path]]:
    """Generate test request sets. Returns [(name, path), ...]."""
    test_files: List[Tuple[str, Path]] = []
    # Use a seed offset to avoid overlap with training data
    test_seed_offset = 5000000
    for num_demands in sorted(sizes):
        fs = 2 * num_demands + 20
        for set_id in range(num_sets):
            set_seed = seed + test_seed_offset + set_id * 10000 + num_demands
            tag = f"test_s{set_id}"
            name, filepath = _generate_request_set(
                graph_name,
                graph_path,
                output_dir,
                num_demands=num_demands,
                spectrum_slots=fs,
                seed=set_seed,
                tag=tag,
            )
            test_files.append((name, filepath))
    return test_files


def _verify_files_exist(files: List[Tuple[str, Path, ...]]) -> List[str]:
    """Check that all file paths exist. Returns list of missing file names."""
    missing = []
    for item in files:
        path = item[1]
        if not path.exists():
            missing.append(item[0])
    return missing


# ---------------------------------------------------------------------------
# Phase 1: Training
# ---------------------------------------------------------------------------


def train_pool(
    graph_name: str,
    graph_path: Path,
    generator: str,
    training_files: List[Tuple[str, Path, int]],
    output_dir: Path,
    *,
    max_paths: Optional[int] = None,
    retry_max_paths: Optional[int] = None,
    k_max_pair: Optional[int] = None,
    pl_time_limit: float = 120.0,
    nl_time_limit: float = 300.0,
) -> Tuple[PathPool, Dict[str, Any]]:
    """Build a path pool incrementally from training demands.

    For node_link generator: solve node-link and extract routes.
    For standard generators: generate paths, solve path-link, retry if infeasible.
    No coverage completion on all pairs (coverage is measured as a diagnostic).
    """
    pool = PathPool()
    stats: Dict[str, Any] = {
        "graph": graph_name,
        "generator": generator,
        "initial_generations": 0,
        "re_generation_events": 0,
        "training_cases_solved": 0,
        "training_cases_unsolved": 0,
        "training_details": [],
    }

    pool_dir = output_dir / "pool_paths" / generator
    pool_dir.mkdir(parents=True, exist_ok=True)
    tmp_json = pool_dir / f"_{graph_name}_tmp.json"

    is_node_link = generator == "node_link"
    initial_budget = _resolve_path_budget(generator, max_paths)
    retry_budget = _resolve_path_budget(generator, retry_max_paths, retry=True)
    pair_limit = _resolve_k_max_pair_limit(k_max_pair)

    for name, train_path, _num_demands in training_files:
        print(f"    train {name:50s}", end=" ", flush=True)

        # Verify training file still exists (WSL filesystem resilience)
        if not train_path.exists():
            print(f"SKIP (file missing: {train_path.name})")
            stats["training_details"].append({"case": name, "status": "file_missing"})
            continue

        try:
            instance, _ = load_instance(train_path, graph_path)
        except Exception as exc:
            print(f"load error: {exc}")
            stats["training_details"].append(
                {"case": name, "status": "load_error", "error": str(exc)}
            )
            continue

        graph = instance.graph

        if is_node_link:
            # --- Node-link generator: solve node-link, extract paths ---
            cfg = _make_node_link_cfg(time_limit=nl_time_limit)
            solution = _safe_solve_node_link(instance, cfg)
            reason = str(solution.get("termination_reason", ""))

            if reason not in _SUCCESS_REASONS:
                stats["training_cases_unsolved"] += 1
                detail = {"case": name, "status": "unsolved", "reason": reason}
                stats["training_details"].append(detail)
                print(f"node-link failed ({reason})")
                continue

            extracted = _extract_paths_from_solution(solution)
            new_pairs = 0
            for (s, d), path_list in extracted.items():
                was_empty = not pool.has_paths(s, d)
                pool.add_paths(s, d, path_list, k_max_pair=pair_limit)
                if was_empty:
                    new_pairs += 1
                    stats["initial_generations"] += 1

            spec = solution.get("spectrum_size", "?")
            stats["training_cases_solved"] += 1
            detail = {
                "case": name,
                "status": "ok",
                "spectrum_size": spec,
                "new_pairs": new_pairs,
            }
            stats["training_details"].append(detail)
            print(f"ok  spectrum={spec}  new_pairs={new_pairs}")
            continue

        # --- Standard path generators ---
        # Generate initial paths for missing pairs
        new_pairs = 0
        for dem in instance.demands:
            if not pool.has_paths(dem.source, dem.target):
                paths = generate_paths_for_pair(
                    graph,
                    dem.source,
                    dem.target,
                    generator,
                    max_paths=initial_budget,
                )
                pool.add_paths(dem.source, dem.target, paths, k_max_pair=pair_limit)
                stats["initial_generations"] += 1
                new_pairs += 1

        # Build JSON and solve
        json_path, missing = pool.build_demand_json(instance.demands, tmp_json)
        if missing > 0:
            detail = {"case": name, "status": "missing_paths", "missing": missing}
            stats["training_details"].append(detail)
            stats["training_cases_unsolved"] += 1
            print(f"missing {missing} pairs")
            continue

        cfg = _make_path_link_json_cfg(str(json_path), time_limit=pl_time_limit)
        solution = _safe_solve_path_link(instance, cfg)
        reason = str(solution.get("termination_reason", ""))

        if reason in _SUCCESS_REASONS:
            spec = solution.get("spectrum_size", "?")
            stats["training_cases_solved"] += 1
            detail = {
                "case": name,
                "status": "ok",
                "spectrum_size": spec,
                "new_pairs": new_pairs,
            }
            stats["training_details"].append(detail)
            print(f"ok  spectrum={spec}  new_pairs={new_pairs}")
            continue

        # Infeasible -> re-generate with more paths
        stats["re_generation_events"] += 1
        added_total = 0
        for dem in instance.demands:
            more = generate_paths_for_pair(
                graph,
                dem.source,
                dem.target,
                generator,
                max_paths=retry_budget,
            )
            added_total += pool.add_paths(
                dem.source,
                dem.target,
                more,
                k_max_pair=pair_limit,
            )

        # Retry
        json_path, _ = pool.build_demand_json(instance.demands, tmp_json)
        cfg = _make_path_link_json_cfg(str(json_path), time_limit=pl_time_limit)
        solution = _safe_solve_path_link(instance, cfg)
        reason2 = str(solution.get("termination_reason", ""))

        if reason2 in _SUCCESS_REASONS:
            spec = solution.get("spectrum_size", "?")
            stats["training_cases_solved"] += 1
            detail = {
                "case": name,
                "status": "ok_after_retry",
                "spectrum_size": spec,
                "paths_added": added_total,
            }
            stats["training_details"].append(detail)
            print(f"ok (retry)  spectrum={spec}  +{added_total} paths")
        else:
            stats["training_cases_unsolved"] += 1
            detail = {"case": name, "status": "unsolved", "reason": reason2}
            stats["training_details"].append(detail)
            print(f"unsolved ({reason2})")

    # Save pool (NO coverage completion on all pairs)
    pool_path = pool_dir / f"{graph_name}_pool.json"
    pool.save(pool_path)
    stats["total_paths_in_pool"] = pool.total_paths()
    stats["total_pairs_in_pool"] = pool.total_pairs()
    stats["avg_paths_per_pair"] = round(pool.avg_paths_per_pair(), 2)
    length_stats = pool.path_length_stats()
    stats.update(length_stats)

    # Clean up temp file
    if tmp_json.exists():
        tmp_json.unlink()

    print(
        f"    pool: {pool.total_pairs()} pairs, "
        f"{pool.total_paths()} paths, "
        f"{stats['re_generation_events']} re-gens"
    )

    return pool, stats


# ---------------------------------------------------------------------------
# Phase 2: Testing
# ---------------------------------------------------------------------------


def test_with_pool(
    graph_name: str,
    graph_path: Path,
    generator: str,
    pool: PathPool,
    test_instances: List[Tuple[str, Path]],
    output_dir: Path,
    *,
    nl_baselines: Dict[str, Dict[str, Any]],
    pl_time_limit: float = 120.0,
    max_paths: Optional[int] = None,
    completion_gen: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Test path-link with pool paths on all test instances.

    Performs lazy completion for missing (s,t) pairs and logs fill statistics.
    """
    results: List[Dict[str, Any]] = []
    tmp_json = output_dir / f"_test_tmp_{generator}.json"

    # Determine completion generator
    if completion_gen is None:
        completion_gen = "shortest" if generator == "node_link" else generator
    completion_budget = _resolve_path_budget(completion_gen, max_paths)

    for req_name, req_path in test_instances:
        if not req_path.exists():
            print(f"  {generator:30s} {req_name:30s} SKIP (file missing)")
            continue

        try:
            instance, _ = load_instance(req_path, graph_path)
        except Exception as exc:
            print(f"  {generator:30s} {req_name:30s} load error: {exc}")
            continue

        # Measure coverage BEFORE lazy completion
        coverage_after_train = pool.coverage_for_demands(instance.demands)

        # Lazy completion: generate paths for missing (s,t) pairs
        fallback: Dict[Tuple[int, int], List[Dict]] = {}
        fill_events = 0
        fill_pairs: Set[Tuple[int, int]] = set()
        fill_paths_added = 0
        t_fill_start = time.perf_counter()

        for dem in instance.demands:
            s, t = int(dem.source), int(dem.target)
            if not pool.has_paths(s, t) and (s, t) not in fallback:
                fb_paths = generate_paths_for_pair(
                    instance.graph,
                    s,
                    t,
                    completion_gen,
                    max_paths=completion_budget,
                )
                fallback[(s, t)] = fb_paths
                fill_events += 1
                fill_pairs.add((s, t))
                fill_paths_added += len(fb_paths)

        t_fill_total = time.perf_counter() - t_fill_start

        json_path, still_missing = pool.build_demand_json(
            instance.demands, tmp_json, fallback_paths=fallback
        )

        # Parse demand counts for result
        num_demands = len(instance.demands)
        spectrum_slots = instance.spectrum_slots

        nl_entry = nl_baselines.get(req_name, {})
        nl_optimal = nl_entry.get("spectrum_size")
        nl_time = nl_entry.get("solve_wall_time_sec")

        result: Dict[str, Any] = {
            "graph": graph_name,
            "testset": req_name,
            "num_demands": num_demands,
            "spectrum_slots": spectrum_slots,
            "method": generator,
            "obj_PL": None,
            "gap_PL": None,
            "t_PL": None,
            "t_fill": round(t_fill_total, 4),
            "t_total": None,
            "feasible": False,
            "status": "error",
            "termination_reason": None,
            "solver_time_sec": None,
            "node_link_obj": nl_optimal,
            "node_link_time": nl_time,
            "fill_events": fill_events,
            "fill_pairs": len(fill_pairs),
            "fill_paths_added": fill_paths_added,
            "coverage_after_train": round(coverage_after_train, 4),
        }

        if still_missing > 0:
            result["status"] = "missing_paths"
            results.append(result)
            print(f"  {generator:30s} {req_name:30s} missing {still_missing} pairs")
            continue

        # Solve path-link
        t_pl_start = time.perf_counter()
        cfg = _make_path_link_json_cfg(str(json_path), time_limit=pl_time_limit)
        solution = _safe_solve_path_link(instance, cfg)
        t_pl = time.perf_counter() - t_pl_start

        reason = str(solution.get("termination_reason", ""))
        result["termination_reason"] = reason
        result["t_PL"] = round(t_pl, 4)
        result["t_total"] = round(t_fill_total + t_pl, 4)
        result["solver_time_sec"] = solution.get("solver_time_sec")

        if reason in _SUCCESS_REASONS:
            result["obj_PL"] = solution.get("spectrum_size")
            result["feasible"] = True
            result["status"] = "ok"
            if nl_optimal and result["obj_PL"] is not None:
                gap = (result["obj_PL"] - nl_optimal) / max(nl_optimal, 1) * 100.0
                result["gap_PL"] = round(gap, 2)
        elif "INFEASIBLE" in reason:
            result["status"] = "infeasible"
        elif "ERROR" in reason:
            result["status"] = "error"
            result["error_message"] = solution.get("error_message", "")
        else:
            result["status"] = "timeout"

        results.append(result)

        spec = result.get("obj_PL", "N/A")
        gap = result.get("gap_PL")
        gap_s = f"gap={gap:.1f}%" if gap is not None else ""
        t_s = f"{t_pl:.2f}s" if t_pl else ""
        fill_s = f"fill={fill_events}" if fill_events else ""
        cov_s = f"cov={coverage_after_train:.0%}"
        print(
            f"  {generator:30s} {req_name:30s} spectrum={str(spec):>5} "
            f"{gap_s:>12} {t_s:>8} {cov_s:>8} {fill_s} [{result['status']}]"
        )

    if tmp_json.exists():
        tmp_json.unlink()
    return results


def solve_node_link_baselines(
    graph_name: str,
    graph_path: Path,
    test_instances: List[Tuple[str, Path]],
    output_dir: Path,
    *,
    time_limit: float = 600.0,
) -> Dict[str, Dict[str, Any]]:
    """Solve node-link for each test instance; cache results."""
    cache_dir = output_dir / "node_link_baselines"
    cache_dir.mkdir(parents=True, exist_ok=True)
    baselines: Dict[str, Dict[str, Any]] = {}

    for req_name, req_path in test_instances:
        cache_file = cache_dir / f"{req_name}.json"

        if cache_file.exists():
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            baselines[req_name] = data
            print(
                f"  node-link {req_name:30s} cached optimal={data.get('spectrum_size')}"
            )
            continue

        if not req_path.exists():
            print(f"  node-link {req_name:30s} SKIP (file missing)")
            baselines[req_name] = {
                "termination_reason": "FILE_MISSING",
                "spectrum_size": None,
            }
            continue

        print(f"  node-link {req_name:30s}", end=" ", flush=True)
        try:
            instance, _ = load_instance(req_path, graph_path)
            cfg = _make_node_link_cfg(time_limit=time_limit)
            solution = _safe_solve_node_link(instance, cfg)
            reason = str(solution.get("termination_reason", ""))

            entry: Dict[str, Any] = {
                "termination_reason": reason,
                "spectrum_size": None,
                "solve_wall_time_sec": solution.get("solve_wall_time_sec"),
                "solver_time_sec": solution.get("solver_time_sec"),
                "num_demands": len(instance.demands),
                "spectrum_slots": instance.spectrum_slots,
            }
            if reason in _SUCCESS_REASONS:
                entry["spectrum_size"] = solution.get("spectrum_size")
                print(f"optimal={entry['spectrum_size']}")
            else:
                err_msg = solution.get("error_message", "")
                print(f"failed ({reason}) {err_msg}")

            baselines[req_name] = entry
            cache_file.write_text(
                json.dumps(entry, indent=2, default=str) + "\n", encoding="utf-8"
            )
        except Exception as exc:
            print(f"error ({exc})")
            baselines[req_name] = {
                "termination_reason": "ERROR",
                "spectrum_size": None,
                "error_message": str(exc),
            }

    return baselines


# ---------------------------------------------------------------------------
# Phase 3: Reporting
# ---------------------------------------------------------------------------

_CSV_COLUMNS = [
    "graph",
    "testset",
    "num_demands",
    "spectrum_slots",
    "method",
    "obj_PL",
    "gap_PL",
    "t_PL",
    "t_fill",
    "t_total",
    "feasible",
    "status",
    "termination_reason",
    "solver_time_sec",
    "node_link_obj",
    "node_link_time",
    "fill_events",
    "fill_pairs",
    "fill_paths_added",
    "coverage_after_train",
]


def save_results_csv(results: List[Dict], output_dir: Path) -> None:
    path = output_dir / "results_per_testset.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow(r)


def save_summary_per_graph(results: List[Dict], output_dir: Path) -> None:
    """Aggregate results per graph+method."""
    path = output_dir / "summary_per_graph.csv"
    # Group by (graph, method)
    groups: Dict[Tuple[str, str], List[Dict]] = {}
    for r in results:
        key = (r["graph"], r["method"])
        groups.setdefault(key, []).append(r)

    summary_cols = [
        "graph",
        "method",
        "num_testsets",
        "solved",
        "infeasible",
        "errors",
        "mean_gap_PL",
        "median_gap_PL",
        "mean_t_total",
        "median_t_total",
        "mean_t_fill",
        "mean_t_PL",
        "mean_coverage_after_train",
        "mean_fill_events",
        "mean_fill_pairs",
    ]

    rows = []
    for (graph, method), group in sorted(groups.items()):
        ok = [r for r in group if r["status"] == "ok"]
        gaps = [r["gap_PL"] for r in ok if r.get("gap_PL") is not None]
        t_totals = [r["t_total"] for r in ok if r.get("t_total") is not None]
        t_fills = [r["t_fill"] for r in group if r.get("t_fill") is not None]
        t_pls = [r["t_PL"] for r in ok if r.get("t_PL") is not None]
        coverages = [
            r["coverage_after_train"]
            for r in group
            if r.get("coverage_after_train") is not None
        ]
        fill_events = [
            r["fill_events"] for r in group if r.get("fill_events") is not None
        ]
        fill_pairs = [r["fill_pairs"] for r in group if r.get("fill_pairs") is not None]

        row = {
            "graph": graph,
            "method": method,
            "num_testsets": len(group),
            "solved": len(ok),
            "infeasible": sum(1 for r in group if r["status"] == "infeasible"),
            "errors": sum(
                1 for r in group if r["status"] not in ("ok", "infeasible", "timeout")
            ),
            "mean_gap_PL": round(np.mean(gaps), 2) if gaps else None,
            "median_gap_PL": round(float(np.median(gaps)), 2) if gaps else None,
            "mean_t_total": round(np.mean(t_totals), 4) if t_totals else None,
            "median_t_total": (
                round(float(np.median(t_totals)), 4) if t_totals else None
            ),
            "mean_t_fill": round(np.mean(t_fills), 4) if t_fills else None,
            "mean_t_PL": round(np.mean(t_pls), 4) if t_pls else None,
            "mean_coverage_after_train": (
                round(np.mean(coverages), 4) if coverages else None
            ),
            "mean_fill_events": (
                round(np.mean(fill_events), 2) if fill_events else None
            ),
            "mean_fill_pairs": (round(np.mean(fill_pairs), 2) if fill_pairs else None),
        }
        rows.append(row)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_cols, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_bank_stats(training_stats: List[Dict], output_dir: Path) -> None:
    """Save per-graph/method pool diagnostics."""
    path = output_dir / "bank_stats.json"
    stats = {}
    for s in training_stats:
        key = f"{s['graph']}/{s['generator']}"
        stats[key] = {
            "total_pairs": s.get("total_pairs_in_pool", 0),
            "total_paths": s.get("total_paths_in_pool", 0),
            "avg_paths_per_pair": s.get("avg_paths_per_pair", 0),
            "min_hops": s.get("min_hops", 0),
            "mean_hops": s.get("mean_hops", 0),
            "max_hops": s.get("max_hops", 0),
            "training_cases_solved": s.get("training_cases_solved", 0),
            "training_cases_unsolved": s.get("training_cases_unsolved", 0),
            "re_generation_events": s.get("re_generation_events", 0),
        }
    path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")


def save_training_summary(stats: List[Dict], output_dir: Path) -> None:
    path = output_dir / "training_summary.json"
    path.write_text(json.dumps(stats, indent=2, default=str) + "\n", encoding="utf-8")


def save_summary_json(
    training_stats: List[Dict],
    test_results: List[Dict],
    output_dir: Path,
) -> None:
    data = {"training": training_stats, "testing": test_results}
    path = output_dir / "summary.json"
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def _ok_results(results: List[Dict]) -> List[Dict]:
    return [r for r in results if r["status"] == "ok"]


def _plot_grouped_bars(
    results: List[Dict],
    y_key: str,
    ylabel: str,
    title: str,
    output_path: Path,
    *,
    log_scale: bool = False,
    opt_key: Optional[str] = None,
):
    ok = [r for r in _ok_results(results) if r.get(y_key) is not None]
    if not ok:
        return
    generators = sorted(set(r["method"] for r in ok))
    instances = sorted(set(r["testset"] for r in ok))
    data: Dict[str, Dict[str, Any]] = {g: {} for g in generators}
    opt_map: Dict[str, Any] = {}
    for r in ok:
        data[r["method"]][r["testset"]] = r[y_key]
        if opt_key and r.get(opt_key) is not None:
            opt_map[r["testset"]] = r[opt_key]

    x = np.arange(len(instances))
    w = 0.8 / max(len(generators), 1)
    fig, ax = plt.subplots(figsize=(max(14, len(instances) * 0.8), 6))
    for i, gen in enumerate(generators):
        vals = [data[gen].get(inst, 0) or 0 for inst in instances]
        ax.bar(x + i * w, vals, w, label=gen, color=_GENERATOR_COLORS.get(gen))
    if opt_map:
        for j, inst in enumerate(instances):
            opt = opt_map.get(inst)
            if opt is not None:
                ax.hlines(
                    opt,
                    j - 0.1,
                    j + len(generators) * w,
                    colors="black",
                    linestyles="dashed",
                    linewidth=0.8,
                )
    ax.set_xlabel("Instance")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if log_scale:
        ax.set_yscale("log")
    ax.set_xticks(x + w * (len(generators) - 1) / 2)
    ax.set_xticklabels(instances, rotation=45, ha="right", fontsize=7)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_coverage_by_method(results: List[Dict], output_path: Path) -> None:
    """Box plot of coverage_after_train by method."""
    ok = [r for r in results if r.get("coverage_after_train") is not None]
    if not ok:
        return
    methods = sorted(set(r["method"] for r in ok))
    data = [
        [r["coverage_after_train"] for r in ok if r["method"] == m] for m in methods
    ]
    fig, ax = plt.subplots(figsize=(10, 6))
    bp = ax.boxplot(data, tick_labels=methods, patch_artist=True)
    for i, m in enumerate(methods):
        color = _GENERATOR_COLORS.get(m, "#888888")
        bp["boxes"][i].set_facecolor(color)
        bp["boxes"][i].set_alpha(0.5)
    ax.set_ylabel("Coverage After Train")
    ax.set_title("Pool Coverage by Method (before lazy completion)")
    ax.set_ylim(-0.05, 1.05)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_fill_stats(results: List[Dict], output_path: Path) -> None:
    """Bar plot of average fill events by method."""
    ok = [r for r in results if r.get("fill_events") is not None]
    if not ok:
        return
    methods = sorted(set(r["method"] for r in ok))
    means = []
    for m in methods:
        vals = [r["fill_events"] for r in ok if r["method"] == m]
        means.append(np.mean(vals) if vals else 0)
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [_GENERATOR_COLORS.get(m, "#888888") for m in methods]
    ax.bar(methods, means, color=colors)
    ax.set_ylabel("Avg Fill Events per Test Set")
    ax.set_title("Lazy Completion Fill Events by Method")
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_pool_sizes(training_stats: List[Dict], output_path: Path) -> None:
    if not training_stats:
        return
    labels = [f"{s['graph']}\n{s['generator']}" for s in training_stats]
    sizes = [s.get("total_paths_in_pool", 0) for s in training_stats]
    colors = [_GENERATOR_COLORS.get(s["generator"], "#888888") for s in training_stats]
    fig, ax = plt.subplots(figsize=(max(10, len(labels) * 0.6), 6))
    ax.bar(range(len(labels)), sizes, color=colors)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Total Paths in Pool")
    ax.set_title("Pool Size by Graph + Generator")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_solve_rate(results: List[Dict], output_path: Path) -> None:
    if not results:
        return
    generators = sorted(set(r["method"] for r in results))
    solved = []
    infeasible = []
    timeout = []
    errors = []
    for gen in generators:
        sub = [r for r in results if r["method"] == gen]
        solved.append(sum(1 for r in sub if r["status"] == "ok"))
        infeasible.append(sum(1 for r in sub if r["status"] == "infeasible"))
        timeout.append(sum(1 for r in sub if r["status"] == "timeout"))
        errors.append(
            sum(1 for r in sub if r["status"] not in ("ok", "infeasible", "timeout"))
        )

    x = np.arange(len(generators))
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x, solved, label="Solved", color="#2ca02c")
    ax.bar(x, infeasible, bottom=solved, label="Infeasible", color="#d62728")
    bottom2 = [s + i for s, i in zip(solved, infeasible)]
    ax.bar(x, timeout, bottom=bottom2, label="Timeout", color="#ff7f0e")
    bottom3 = [b + t for b, t in zip(bottom2, timeout)]
    ax.bar(x, errors, bottom=bottom3, label="Error", color="#7f7f7f")
    ax.set_xticks(x)
    ax.set_xticklabels(generators, rotation=30, ha="right")
    ax.set_ylabel("Test Cases")
    ax.set_title("Test Solve Rate by Method")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def generate_all_plots(
    training_stats: List[Dict], test_results: List[Dict], output_dir: Path
) -> None:
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    _plot_grouped_bars(
        test_results,
        "obj_PL",
        "Spectrum Size",
        "Spectrum Size by Method",
        plots_dir / "spectrum_size_comparison.png",
        opt_key="node_link_obj",
    )
    _plot_grouped_bars(
        test_results,
        "gap_PL",
        "Gap to Optimal (%)",
        "Gap to Node-Link Optimal",
        plots_dir / "gap_to_optimal.png",
    )
    _plot_grouped_bars(
        test_results,
        "t_total",
        "Total Time (s) = fill + solve",
        "Total Time by Method",
        plots_dir / "total_time_comparison.png",
        log_scale=True,
    )
    _plot_grouped_bars(
        test_results,
        "t_PL",
        "Path-Link Solve Time (s)",
        "Path-Link Solve Time",
        plots_dir / "solve_time_comparison.png",
        log_scale=True,
    )
    plot_coverage_by_method(test_results, plots_dir / "coverage_by_method.png")
    plot_fill_stats(test_results, plots_dir / "fill_events_by_method.png")
    plot_pool_sizes(training_stats, plots_dir / "pool_size_by_generator.png")
    plot_solve_rate(test_results, plots_dir / "test_solve_rate.png")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Benchmark path generators with NL-derived path banks."
    )
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--graphs", type=str, default=None, help="Filter graph names.")
    p.add_argument("--generators", type=str, default=None, help="Comma-separated.")
    p.add_argument("--skip-training", action="store_true")
    p.add_argument("--skip-node-link", action="store_true")
    p.add_argument(
        "--training-sizes",
        type=str,
        default="10,20,40,80,150",
        help="Comma-separated demand sizes for training.",
    )
    p.add_argument(
        "--test-sizes",
        type=str,
        default="10,20,40",
        help="Comma-separated demand sizes for testing.",
    )
    p.add_argument(
        "--num-train-sets",
        type=int,
        default=3,
        help="Number of training request sets per size.",
    )
    p.add_argument(
        "--num-test-sets",
        type=int,
        default=5,
        help="Number of test request sets per size.",
    )
    p.add_argument("--path-link-time-limit", type=float, default=120.0)
    p.add_argument("--node-link-time-limit", type=float, default=600.0)
    p.add_argument(
        "--nl-train-time-limit",
        type=float,
        default=300.0,
        help="Node-link time limit for NL-derived training.",
    )
    p.add_argument(
        "--max-paths",
        type=int,
        default=0,
        help=(
            "Paths per generation call (<=0 uses adaptive per-generator defaults: "
            "shortest=32, all_simple=64, penalized=40)."
        ),
    )
    p.add_argument(
        "--retry-max-paths",
        type=int,
        default=0,
        help=(
            "Paths per retry generation call (<=0 uses adaptive retry budget: "
            "2x default, capped at 256)."
        ),
    )
    p.add_argument(
        "--k-max-pair",
        type=int,
        default=0,
        help="Max paths stored per (s,t) pair; <=0 disables the cap.",
    )
    p.add_argument("--seed", type=int, default=12345)
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    k_max_pair_limit = _resolve_k_max_pair_limit(args.k_max_pair)

    if args.output_dir:
        output_dir = Path(args.output_dir).resolve()
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path(__file__).resolve().parent / "benchmark_results" / ts

    output_dir.mkdir(parents=True, exist_ok=True)

    graphs = discover_graphs(graph_filter=args.graphs)
    if not graphs:
        print("No graphs found.")
        return 1

    selected_gens = ALL_GENERATORS[:]
    if args.generators:
        selected_gens = [g.strip() for g in args.generators.split(",") if g.strip()]

    training_sizes = [int(x) for x in args.training_sizes.split(",")]
    test_sizes = [int(x) for x in args.test_sizes.split(",")]

    # Save run configuration
    run_info = {
        "graphs": [g[0] for g in graphs],
        "generators": selected_gens,
        "training_sizes": training_sizes,
        "test_sizes": test_sizes,
        "num_train_sets": args.num_train_sets,
        "num_test_sets": args.num_test_sets,
        "max_paths": args.max_paths,
        "retry_max_paths": args.retry_max_paths,
        "k_max_pair": args.k_max_pair,
        "k_max_pair_effective": k_max_pair_limit,
        "default_path_budget": _DEFAULT_PATH_BUDGET,
        "path_link_time_limit": args.path_link_time_limit,
        "node_link_time_limit": args.node_link_time_limit,
        "nl_train_time_limit": args.nl_train_time_limit,
        "seed": args.seed,
        "output_dir": str(output_dir),
    }

    (output_dir / "run_config.json").write_text(
        json.dumps(run_info, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Graphs: {[g[0] for g in graphs]}")
    print(f"Generators: {selected_gens}")
    print(f"Training sizes: {training_sizes} x {args.num_train_sets} sets")
    print(f"Test sizes: {test_sizes} x {args.num_test_sets} sets")
    print(
        "Path budgets: "
        f"initial={'adaptive' if args.max_paths <= 0 else args.max_paths}, "
        f"retry={'adaptive' if args.retry_max_paths <= 0 else args.retry_max_paths}"
    )
    print(f"Per-pair pool cap: {k_max_pair_limit if k_max_pair_limit else 'none'}")
    print(f"Output: {output_dir}")

    all_training_stats: List[Dict[str, Any]] = []
    all_test_results: List[Dict[str, Any]] = []
    pools: Dict[Tuple[str, str], PathPool] = {}  # (graph, gen) -> pool

    # ===== PHASE 1: TRAINING =====
    if not args.skip_training:
        print("\n" + "=" * 60)
        print("PHASE 1: TRAINING")
        print("=" * 60)

        for graph_name, graph_path in graphs:
            print(f"\n--- Graph: {graph_name} ---")

            training_dir = output_dir / "training_data"
            training_files = generate_training_data(
                graph_name,
                graph_path,
                training_dir,
                sizes=training_sizes,
                num_sets=args.num_train_sets,
                seed=args.seed,
            )
            print(
                f"  Training files: {len(training_files)} "
                f"({len(training_sizes)} sizes x {args.num_train_sets} sets)"
            )

            for gen in selected_gens:
                print(f"  Generator: {gen}")

                # Verify training files before starting (WSL resilience)
                missing = _verify_files_exist(training_files)
                if missing:
                    print(
                        f"    WARNING: {len(missing)} training files missing, "
                        f"regenerating..."
                    )
                    training_files = generate_training_data(
                        graph_name,
                        graph_path,
                        training_dir,
                        sizes=training_sizes,
                        num_sets=args.num_train_sets,
                        seed=args.seed,
                    )

                pool, stats = train_pool(
                    graph_name,
                    graph_path,
                    gen,
                    training_files,
                    output_dir,
                    max_paths=args.max_paths,
                    retry_max_paths=args.retry_max_paths,
                    k_max_pair=k_max_pair_limit,
                    pl_time_limit=args.path_link_time_limit,
                    nl_time_limit=args.nl_train_time_limit,
                )
                pools[(graph_name, gen)] = pool
                all_training_stats.append(stats)
    else:
        # Load existing pools
        print("\nSkipping training, loading existing pools...")
        for graph_name, _ in graphs:
            for gen in selected_gens:
                pool_path = output_dir / "pool_paths" / gen / f"{graph_name}_pool.json"
                if pool_path.exists():
                    pool = PathPool()
                    pool.load(pool_path)
                    pools[(graph_name, gen)] = pool
                    print(
                        f"  Loaded {gen}/{graph_name}: {pool.total_pairs()} pairs, "
                        f"{pool.total_paths()} paths"
                    )

    save_training_summary(all_training_stats, output_dir)
    save_bank_stats(all_training_stats, output_dir)

    # ===== PHASE 2: TESTING =====
    print("\n" + "=" * 60)
    print("PHASE 2: TESTING")
    print("=" * 60)

    for graph_name, graph_path in graphs:
        print(f"\n--- Graph: {graph_name} ---")

        # Generate test request sets
        test_dir = output_dir / "test_data"
        test_instances = generate_test_data(
            graph_name,
            graph_path,
            test_dir,
            sizes=test_sizes,
            num_sets=args.num_test_sets,
            seed=args.seed,
        )

        if not test_instances:
            print("  No test instances generated.")
            continue

        print(
            f"  Test instances: {len(test_instances)} "
            f"({len(test_sizes)} sizes x {args.num_test_sets} sets)"
        )

        # Node-link baselines (for gap calculation reference)
        nl_baselines: Dict[str, Dict[str, Any]] = {}
        if not args.skip_node_link:
            nl_baselines = solve_node_link_baselines(
                graph_name,
                graph_path,
                test_instances,
                output_dir,
                time_limit=args.node_link_time_limit,
            )

        # Test each generator
        for gen in selected_gens:
            pool = pools.get((graph_name, gen))
            if pool is None:
                print(f"  {gen}: no pool available, skipping")
                continue

            # Use a deep copy so lazy completion doesn't pollute the base pool
            test_pool = pool.deep_copy()

            results = test_with_pool(
                graph_name,
                graph_path,
                gen,
                test_pool,
                test_instances,
                output_dir,
                nl_baselines=nl_baselines,
                pl_time_limit=args.path_link_time_limit,
                max_paths=args.max_paths,
            )
            all_test_results.extend(results)

    # ===== PHASE 3: REPORTING =====
    print("\n" + "=" * 60)
    print("PHASE 3: REPORTING")
    print("=" * 60)

    save_summary_json(all_training_stats, all_test_results, output_dir)
    print("  summary.json")
    save_results_csv(all_test_results, output_dir)
    print("  results_per_testset.csv")
    save_summary_per_graph(all_test_results, output_dir)
    print("  summary_per_graph.csv")
    save_bank_stats(all_training_stats, output_dir)
    print("  bank_stats.json")
    generate_all_plots(all_training_stats, all_test_results, output_dir)
    print("  plots/")

    # Print aggregate stats
    print("\n--- Aggregate Results ---")
    for gen in selected_gens:
        gen_results = [r for r in all_test_results if r["method"] == gen]
        solved = sum(1 for r in gen_results if r["status"] == "ok")
        total = len(gen_results)
        gaps = [r["gap_PL"] for r in gen_results if r.get("gap_PL") is not None]
        avg_gap = sum(gaps) / len(gaps) if gaps else None
        coverages = [
            r["coverage_after_train"]
            for r in gen_results
            if r.get("coverage_after_train") is not None
        ]
        avg_cov = sum(coverages) / len(coverages) if coverages else None
        fills = [
            r["fill_events"] for r in gen_results if r.get("fill_events") is not None
        ]
        avg_fill = sum(fills) / len(fills) if fills else None
        print(
            f"  {gen:30s} solved={solved}/{total}  "
            f"avg_gap={f'{avg_gap:.2f}%' if avg_gap is not None else 'N/A':>8}  "
            f"avg_cov={f'{avg_cov:.0%}' if avg_cov is not None else 'N/A':>5}  "
            f"avg_fill={f'{avg_fill:.1f}' if avg_fill is not None else 'N/A':>5}"
        )

    print(f"\nDone. Results in: {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
