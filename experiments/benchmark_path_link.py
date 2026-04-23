"""Benchmark path-link solver with all path generators.

Solves every instance in experiments/data/test_data/ using the path-link MILP
formulation with each available path generator:
  - shortest (Yen's k-shortest paths)
  - shortest_disjoint (edge-disjoint shortest paths)
  - all_simple (DFS enumeration + quality selection)
  - penalized_additive (edge-penalty additive mode)
  - penalized_multiplicative (edge-penalty multiplicative mode)

Uses the same instances and time limits as benchmark_node_link.py.
Baseline node-link results are loaded from experiments/benchmark_node_link_results/node_link_results/
for comparison.

Output structure (under experiments/benchmark_path_link_results/<timestamp>/):
    <generator_name>/
        <graph_name>/
            <instance_name>/
                solution.txt
                result.json
        results_all.csv
        summary_per_graph.csv
        summary_overall.json
    comparison.csv               -- side-by-side with node-link baseline
    run_config.json
    debug.log

Usage:
    python experiments/benchmark_path_link.py [OPTIONS]

    --output-dir DIR        Resume/write into an existing output directory
    --graphs PATTERN        Filter graph names by substring
    --sizes LIST            Comma-separated demand sizes (default: 10,20,40,80,150)
    --time-limits JSON      JSON dict mapping demand-count -> seconds
    --max-paths N           Number of candidate paths per demand (default: 8)
    --threads N             Solver worker threads; 0 means all available
    --cpu-fraction F        Approximate fraction of logical CPU threads to use
    --generators LIST       Comma-separated generator names to run
                            (default: shortest,shortest_disjoint,all_simple,penalized_additive,penalized_multiplicative)
    --skip-solved           Skip instances whose result.json already exists
    --solver-type TYPE      Solver backend (default: CP_SAT)
    --baseline-dir DIR      Directory with node-link baseline results
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.helpers.instance_io import load_instance
from src.helpers.solution_io import write_solution_txt
from src.signal_routing.path_link.optimizer import solve_path_link

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DATA_DIR = Path(__file__).resolve().parent / "data"
_TEST_DATA_DIR = _DATA_DIR / "test_data"

_DEFAULT_BASELINE_DIR = (
    Path(__file__).resolve().parent
    / "benchmark_node_link_results"
    / "node_link_results"
)

_SUCCESS_REASONS = {"TerminationReason.OPTIMAL", "TerminationReason.FEASIBLE"}

_ALL_GENERATORS = [
    "shortest",
    "shortest_disjoint",
    "all_simple",
    "penalized_additive",
    "penalized_multiplicative",
]

# Tuned for the current 150-instance inventory
# ({10: 40, 20: 40, 40: 40, 80: 15, 150: 15}) so that a full
# 5-generator sequential run has a worst-case budget of ~36.7 hours
# while shifting more time budget to the hard 80/150-demand cases.
_DEFAULT_TIME_LIMITS: Dict[int, float] = {
    10: 30.0,
    20: 60.0,
    40: 120.0,
    80: 600.0,
    150: 600.0,
}


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------


def _setup_logging(output_dir: Path) -> logging.Logger:
    """Configure a dedicated logger writing to output_dir/debug.log."""
    log = logging.getLogger("benchmark_path_link")
    log.setLevel(logging.DEBUG)
    log.handlers.clear()

    fh = logging.FileHandler(output_dir / "debug.log", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(
        logging.Formatter(
            "%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S"
        )
    )
    log.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(ch)

    return log


# ---------------------------------------------------------------------------
# Solver configuration builder
# ---------------------------------------------------------------------------


def _make_path_link_cfg(
    *,
    time_limit: float = 1200.0,
    solver_type: str = "CP_SAT",
    generator: str = "shortest",
    max_paths: int = 8,
    solver_threads: int = 0,
    disjoint: bool = False,
    use_path_length: bool = True,
):
    """Build a config object understood by solve_path_link()."""

    class Cfg:
        class solver:
            pass

        class model:
            class path_link:
                pass

    Cfg.solver.type = solver_type
    Cfg.solver.time_limit_sec = time_limit
    Cfg.solver.threads = solver_threads
    Cfg.solver.relative_gap = 0.0
    Cfg.solver.random_seed = 42
    Cfg.solver.enable_output = False

    Cfg.model.add_spectrum_non_overlap_constraints = True
    Cfg.model.add_makespan_constraints = True
    Cfg.model.add_spectrum_size_of = True
    Cfg.model.add_path_length_of = use_path_length

    Cfg.model.path_link.generator = generator
    Cfg.model.path_link.max_paths = max_paths
    Cfg.model.path_link.disjoint = disjoint

    return Cfg


def _resolve_solver_threads(
    *, explicit_threads: Optional[int], cpu_fraction: Optional[float]
) -> int:
    """Resolve CLI thread settings to a solver thread count."""
    if explicit_threads is not None:
        if explicit_threads < 0:
            raise ValueError("--threads must be >= 0.")
        return explicit_threads

    if cpu_fraction is None:
        return 0

    if not (0.0 < cpu_fraction <= 1.0):
        raise ValueError("--cpu-fraction must be in the interval (0, 1].")

    if cpu_fraction == 1.0:
        return 0

    cpu_total = os.cpu_count() or 1
    return max(1, int(cpu_total * cpu_fraction))


# ---------------------------------------------------------------------------
# Instance discovery (reused from benchmark_node_link)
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


def discover_instances(
    graph_name: str,
    *,
    sizes: Optional[List[int]] = None,
) -> List[Tuple[str, Path, int, int]]:
    """Find all test_data files for a graph.

    Returns [(instance_name, instance_path, num_demands, spectrum_slots), ...].
    """
    pattern = f"{graph_name}_*.txt"
    files = sorted(_TEST_DATA_DIR.glob(pattern))
    out: List[Tuple[str, Path, int, int]] = []
    for f in files:
        name = f.stem
        parts = name.rsplit("_", 2)
        if len(parts) < 3:
            continue
        try:
            num_demands = int(parts[-2])
            spectrum_slots = int(parts[-1])
        except ValueError:
            continue
        if sizes and num_demands not in sizes:
            continue
        out.append((name, f, num_demands, spectrum_slots))
    return out


# ---------------------------------------------------------------------------
# Safe solve wrapper
# ---------------------------------------------------------------------------


def _safe_solve(instance, cfg, *, logger: logging.Logger) -> Dict[str, Any]:
    """Solve path-link; catch all exceptions, return error dict on failure."""
    try:
        return solve_path_link(instance, cfg, logger=logger)
    except Exception as exc:
        logger.error("solve_path_link raised %s: %s", type(exc).__name__, exc)
        logger.debug(traceback.format_exc())
        return {
            "termination_reason": f"ERROR:{type(exc).__name__}",
            "spectrum_size": None,
            "solve_wall_time_sec": None,
            "solver_time_sec": None,
            "error_message": str(exc),
        }


# ---------------------------------------------------------------------------
# Path characteristics extraction
# ---------------------------------------------------------------------------


def _extract_path_stats(solution: Dict[str, Any]) -> Dict[str, Any]:
    """Compute path characteristics from a successful path-link solution."""
    demands = solution.get("demands", [])
    if not demands:
        return {}

    hop_counts: List[int] = []
    widths: List[int] = []
    arc_usage: Dict[Tuple[int, int], int] = {}

    for d in demands:
        arcs = d.get("arcs", [])
        hops = len(arcs)
        hop_counts.append(hops)
        widths.append(d.get("width", 1))
        for arc in arcs:
            if isinstance(arc, (list, tuple)) and len(arc) == 2:
                key = (int(arc[0]), int(arc[1]))
                arc_usage[key] = arc_usage.get(key, 0) + 1

    reuse_counts = [v for v in arc_usage.values() if v > 1]

    hops_by_width: Dict[int, List[int]] = {}
    for h, w in zip(hop_counts, widths):
        hops_by_width.setdefault(w, []).append(h)

    hops_by_width_stats = {}
    for w in sorted(hops_by_width):
        vals = hops_by_width[w]
        hops_by_width_stats[str(w)] = {
            "count": len(vals),
            "min": min(vals),
            "mean": round(sum(vals) / len(vals), 2),
            "max": max(vals),
        }

    return {
        "num_demands": len(demands),
        "total_hops": sum(hop_counts),
        "min_hops": min(hop_counts) if hop_counts else 0,
        "mean_hops": round(sum(hop_counts) / len(hop_counts), 2) if hop_counts else 0,
        "max_hops": max(hop_counts) if hop_counts else 0,
        "total_distinct_arcs_used": len(arc_usage),
        "arcs_reused_by_multiple_demands": len(reuse_counts),
        "max_arc_reuse": max(arc_usage.values()) if arc_usage else 0,
        "hops_by_width": hops_by_width_stats,
    }


# ---------------------------------------------------------------------------
# Per-instance result saving
# ---------------------------------------------------------------------------


def _save_instance_result(
    output_dir: Path,
    generator_name: str,
    graph_name: str,
    instance_name: str,
    result: Dict[str, Any],
    solution: Dict[str, Any],
    *,
    logger: logging.Logger,
) -> None:
    """Save result.json and solution.txt for one instance immediately."""
    inst_dir = output_dir / generator_name / graph_name / instance_name
    inst_dir.mkdir(parents=True, exist_ok=True)

    result_path = inst_dir / "result.json"
    result_path.write_text(
        json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8"
    )

    if solution.get("demands"):
        sol_path = inst_dir / "solution.txt"
        write_solution_txt(solution, sol_path)
        logger.debug("Saved solution: %s", sol_path)

    logger.debug("Saved result: %s", result_path)


# ---------------------------------------------------------------------------
# CSV / reporting helpers
# ---------------------------------------------------------------------------

_CSV_COLUMNS = [
    "generator",
    "graph",
    "instance",
    "num_demands",
    "spectrum_slots",
    "spectrum_size",
    "termination_reason",
    "status",
    "objective_value",
    "objective_raw_value",
    "solve_wall_time_sec",
    "solver_time_sec",
    "max_rss_mb",
    "max_rss_delta_mb",
    "time_limit_sec",
    "total_hops",
    "min_hops",
    "mean_hops",
    "max_hops",
    "total_distinct_arcs_used",
    "arcs_reused_by_multiple_demands",
    "max_arc_reuse",
    "num_candidate_paths",
    "num_conflict_pairs",
    "num_share_activation_rows",
    "num_share_upper_bound_rows",
    "num_non_overlap_rows",
    "greedy_upper_bound",
]


def _save_results_csv(results: List[Dict], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow(r)


def _build_graph_summary(results: List[Dict]) -> List[Dict[str, Any]]:
    """Aggregate results per graph."""
    from collections import defaultdict

    groups: Dict[str, List[Dict]] = defaultdict(list)
    for r in results:
        groups[r["graph"]].append(r)

    summaries = []
    for graph in sorted(groups):
        group = groups[graph]
        ok = [r for r in group if r["status"] in ("optimal", "feasible")]
        spectrums = [
            r["spectrum_size"] for r in ok if r.get("spectrum_size") is not None
        ]
        wall_times = [
            r["solve_wall_time_sec"]
            for r in ok
            if r.get("solve_wall_time_sec") is not None
        ]
        hops = [r["mean_hops"] for r in ok if r.get("mean_hops") is not None]

        summaries.append(
            {
                "graph": graph,
                "total_instances": len(group),
                "optimal": sum(1 for r in group if r["status"] == "optimal"),
                "feasible": sum(1 for r in group if r["status"] == "feasible"),
                "failed": sum(
                    1 for r in group if r["status"] not in ("optimal", "feasible")
                ),
                "mean_spectrum_size": (
                    round(sum(spectrums) / len(spectrums), 2) if spectrums else None
                ),
                "mean_wall_time_sec": (
                    round(sum(wall_times) / len(wall_times), 2) if wall_times else None
                ),
                "max_wall_time_sec": (
                    round(max(wall_times), 2) if wall_times else None
                ),
                "mean_hops": (round(sum(hops) / len(hops), 2) if hops else None),
            }
        )
    return summaries


def _build_overall_summary(
    results: List[Dict], graph_summaries: List[Dict]
) -> Dict[str, Any]:
    """Build cross-graph summary."""
    ok = [r for r in results if r["status"] in ("optimal", "feasible")]
    spectrums = [r["spectrum_size"] for r in ok if r.get("spectrum_size") is not None]
    wall_times = [
        r["solve_wall_time_sec"] for r in ok if r.get("solve_wall_time_sec") is not None
    ]

    size_stats: Dict[int, Dict[str, Any]] = {}
    for r in results:
        nd = r["num_demands"]
        bucket = size_stats.setdefault(
            nd,
            {
                "num_demands": nd,
                "total": 0,
                "optimal": 0,
                "feasible": 0,
                "failed": 0,
                "spectrums": [],
                "wall_times": [],
            },
        )
        bucket["total"] += 1
        if r["status"] == "optimal":
            bucket["optimal"] += 1
        elif r["status"] == "feasible":
            bucket["feasible"] += 1
        else:
            bucket["failed"] += 1
        if r.get("spectrum_size") is not None and r["status"] in (
            "optimal",
            "feasible",
        ):
            bucket["spectrums"].append(r["spectrum_size"])
        if r.get("solve_wall_time_sec") is not None and r["status"] in (
            "optimal",
            "feasible",
        ):
            bucket["wall_times"].append(r["solve_wall_time_sec"])

    by_size = []
    for nd in sorted(size_stats):
        b = size_stats[nd]
        specs = b.pop("spectrums")
        times = b.pop("wall_times")
        b["mean_spectrum"] = round(sum(specs) / len(specs), 2) if specs else None
        b["mean_wall_time_sec"] = round(sum(times) / len(times), 2) if times else None
        b["max_wall_time_sec"] = round(max(times), 2) if times else None
        by_size.append(b)

    return {
        "total_instances": len(results),
        "total_optimal": sum(1 for r in results if r["status"] == "optimal"),
        "total_feasible": sum(1 for r in results if r["status"] == "feasible"),
        "total_failed": sum(
            1 for r in results if r["status"] not in ("optimal", "feasible")
        ),
        "mean_spectrum_size": (
            round(sum(spectrums) / len(spectrums), 2) if spectrums else None
        ),
        "total_wall_time_sec": round(sum(wall_times), 2) if wall_times else None,
        "by_size": by_size,
        "by_graph": graph_summaries,
    }


# ---------------------------------------------------------------------------
# Baseline loading
# ---------------------------------------------------------------------------


def _load_baseline(baseline_dir: Path, logger: logging.Logger) -> Dict[str, Dict]:
    """Load node-link baseline results keyed by instance name."""
    baseline = {}
    if not baseline_dir.exists():
        logger.warning("Baseline dir not found: %s", baseline_dir)
        return baseline

    for graph_dir in sorted(baseline_dir.iterdir()):
        if not graph_dir.is_dir():
            continue
        for inst_dir in sorted(graph_dir.iterdir()):
            if not inst_dir.is_dir():
                continue
            result_file = inst_dir / "result.json"
            if result_file.exists():
                try:
                    data = json.loads(result_file.read_text(encoding="utf-8"))
                    baseline[data.get("instance", inst_dir.name)] = data
                except Exception:
                    pass

    logger.info(
        "Loaded %d baseline (node-link) results from %s", len(baseline), baseline_dir
    )
    return baseline


def _save_comparison_csv(
    all_gen_results: Dict[str, List[Dict]],
    baseline: Dict[str, Dict],
    output_dir: Path,
) -> None:
    """Save a comparison CSV: one row per (instance, generator) with baseline columns."""
    columns = [
        "instance",
        "graph",
        "num_demands",
        "spectrum_slots",
        "generator",
        "pl_status",
        "pl_spectrum_size",
        "pl_solve_wall_time_sec",
        "pl_mean_hops",
        "nl_status",
        "nl_spectrum_size",
        "nl_solve_wall_time_sec",
        "nl_mean_hops",
        "spectrum_diff",
    ]

    rows = []
    for gen_name, results in sorted(all_gen_results.items()):
        for r in results:
            inst = r["instance"]
            bl = baseline.get(inst, {})
            nl_spectrum = bl.get("spectrum_size")
            pl_spectrum = r.get("spectrum_size")
            diff = None
            if pl_spectrum is not None and nl_spectrum is not None:
                diff = pl_spectrum - nl_spectrum

            rows.append(
                {
                    "instance": inst,
                    "graph": r["graph"],
                    "num_demands": r["num_demands"],
                    "spectrum_slots": r["spectrum_slots"],
                    "generator": gen_name,
                    "pl_status": r["status"],
                    "pl_spectrum_size": pl_spectrum,
                    "pl_solve_wall_time_sec": r.get("solve_wall_time_sec"),
                    "pl_mean_hops": r.get("mean_hops"),
                    "nl_status": bl.get("status"),
                    "nl_spectrum_size": nl_spectrum,
                    "nl_solve_wall_time_sec": bl.get("solve_wall_time_sec"),
                    "nl_mean_hops": bl.get("mean_hops"),
                    "spectrum_diff": diff,
                }
            )

    path = output_dir / "comparison.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Solve one generator across all instances
# ---------------------------------------------------------------------------


def _run_generator(
    generator_name: str,
    all_instances: List[Tuple[str, Path, str, Path, int, int]],
    *,
    output_dir: Path,
    time_limits: Dict[int, float],
    max_paths: int,
    solver_type: str,
    solver_threads: int,
    add_path_length: bool,
    skip_solved: bool,
    logger: logging.Logger,
) -> List[Dict[str, Any]]:
    """Run a single path generator across all instances."""

    # Handle "shortest_disjoint" as shortest + disjoint=True
    if generator_name == "shortest_disjoint":
        gen_key = "shortest"
        disjoint = True
    else:
        gen_key = generator_name
        disjoint = False

    results: List[Dict[str, Any]] = []
    solved_count = 0
    skipped_count = 0
    failed_count = 0

    for idx, (graph_name, graph_path, inst_name, inst_path, nd, fs) in enumerate(
        all_instances, 1
    ):
        tl = time_limits.get(nd, 1200.0)

        # Check if already solved
        if skip_solved:
            existing = (
                output_dir / generator_name / graph_name / inst_name / "result.json"
            )
            if existing.exists():
                try:
                    cached = json.loads(existing.read_text(encoding="utf-8"))
                    results.append(cached)
                    skipped_count += 1
                    logger.info(
                        "  [%d/%d] SKIP (cached) %s  spectrum=%s",
                        idx,
                        len(all_instances),
                        inst_name,
                        cached.get("spectrum_size"),
                    )
                    continue
                except Exception:
                    pass

        logger.info(
            "  [%d/%d] Solving %s  (D=%d, FS=%d, time_limit=%ds)",
            idx,
            len(all_instances),
            inst_name,
            nd,
            fs,
            int(tl),
        )

        result: Dict[str, Any] = {
            "generator": generator_name,
            "graph": graph_name,
            "instance": inst_name,
            "num_demands": nd,
            "spectrum_slots": fs,
            "spectrum_size": None,
            "termination_reason": None,
            "status": "error",
            "objective_value": None,
            "objective_raw_value": None,
            "solve_wall_time_sec": None,
            "solver_time_sec": None,
            "max_rss_mb": None,
            "max_rss_delta_mb": None,
            "time_limit_sec": tl,
            "total_hops": None,
            "min_hops": None,
            "mean_hops": None,
            "max_hops": None,
            "total_distinct_arcs_used": None,
            "arcs_reused_by_multiple_demands": None,
            "max_arc_reuse": None,
            "num_candidate_paths": None,
            "num_conflict_pairs": None,
            "num_share_activation_rows": None,
            "num_share_upper_bound_rows": None,
            "num_non_overlap_rows": None,
            "greedy_upper_bound": None,
        }

        solution: Dict[str, Any] = {}

        try:
            instance, _ = load_instance(inst_path, graph_path)
            cfg = _make_path_link_cfg(
                time_limit=tl,
                solver_type=solver_type,
                generator=gen_key,
                max_paths=max_paths,
                solver_threads=solver_threads,
                disjoint=disjoint,
                use_path_length=add_path_length,
            )

            t_start = time.perf_counter()
            solution = _safe_solve(instance, cfg, logger=logger)
            t_elapsed = time.perf_counter() - t_start

            reason = str(solution.get("termination_reason", ""))
            result["termination_reason"] = reason
            result["solve_wall_time_sec"] = round(
                solution.get("solve_wall_time_sec") or t_elapsed, 4
            )
            result["solver_time_sec"] = solution.get("solver_time_sec")
            result["objective_value"] = solution.get("objective_value")
            result["objective_raw_value"] = solution.get("objective_raw_value")
            result["max_rss_mb"] = solution.get("max_rss_mb")
            result["max_rss_delta_mb"] = solution.get("max_rss_delta_mb")
            for key in [
                "num_candidate_paths",
                "num_conflict_pairs",
                "num_share_activation_rows",
                "num_share_upper_bound_rows",
                "num_non_overlap_rows",
                "greedy_upper_bound",
            ]:
                result[key] = solution.get(key)

            if reason in _SUCCESS_REASONS:
                result["spectrum_size"] = solution.get("spectrum_size")
                if reason == "TerminationReason.OPTIMAL":
                    result["status"] = "optimal"
                else:
                    result["status"] = "feasible"

                path_stats = _extract_path_stats(solution)
                for key in [
                    "total_hops",
                    "min_hops",
                    "mean_hops",
                    "max_hops",
                    "total_distinct_arcs_used",
                    "arcs_reused_by_multiple_demands",
                    "max_arc_reuse",
                ]:
                    result[key] = path_stats.get(key)
                result["hops_by_width"] = path_stats.get("hops_by_width")
                result["path_stats"] = path_stats

                solved_count += 1
                logger.info(
                    "    => %s  spectrum=%s  hops=%.1f  time=%.1fs",
                    result["status"].upper(),
                    result["spectrum_size"],
                    result.get("mean_hops") or 0,
                    result["solve_wall_time_sec"],
                )
            elif "ERROR" in reason:
                result["status"] = "error"
                result["error_message"] = solution.get("error_message", "")
                failed_count += 1
                logger.warning(
                    "    => ERROR: %s", solution.get("error_message", reason)
                )
            else:
                result["status"] = "timeout_or_infeasible"
                failed_count += 1
                logger.warning("    => %s", reason)

        except Exception as exc:
            result["status"] = "crash"
            result["termination_reason"] = f"CRASH:{type(exc).__name__}"
            result["error_message"] = str(exc)
            failed_count += 1
            logger.error("    => CRASH: %s: %s", type(exc).__name__, exc)
            logger.debug(traceback.format_exc())

        _save_instance_result(
            output_dir,
            generator_name,
            graph_name,
            inst_name,
            result,
            solution,
            logger=logger,
        )
        results.append(result)

    logger.info(
        "  Generator %s done: solved=%d skipped=%d failed=%d",
        generator_name,
        solved_count,
        skipped_count,
        failed_count,
    )
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Benchmark path-link solver with all path generators."
    )
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--graphs", type=str, default=None, help="Filter graph names.")
    p.add_argument(
        "--sizes",
        type=str,
        default="10,20,40,80,150",
        help="Comma-separated demand sizes (default: 10,20,40,80,150).",
    )
    p.add_argument(
        "--time-limits",
        type=str,
        default=None,
        help="JSON dict mapping demand count to time limit in seconds.",
    )
    p.add_argument(
        "--max-paths",
        type=int,
        default=8,
        help="Number of candidate paths per demand (default: 8).",
    )
    thread_group = p.add_mutually_exclusive_group()
    thread_group.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Solver worker threads. 0 means all available threads.",
    )
    thread_group.add_argument(
        "--cpu-fraction",
        type=float,
        default=None,
        help="Approximate fraction of logical CPU threads to use, in (0, 1].",
    )
    p.add_argument(
        "--generators",
        type=str,
        default=",".join(_ALL_GENERATORS),
        help=(
            "Comma-separated generator names. "
            f"Available: {', '.join(_ALL_GENERATORS)}."
        ),
    )
    p.add_argument(
        "--skip-solved",
        action="store_true",
        help="Skip instances that already have result.json.",
    )
    p.add_argument(
        "--solver-type",
        type=str,
        default="CP_SAT",
        help="Solver backend (default: CP_SAT).",
    )
    p.add_argument(
        "--add-path-length",
        action="store_true",
        help="Enable path length in objective (default: spectrum-only).",
    )
    p.add_argument(
        "--baseline-dir",
        type=str,
        default=None,
        help="Directory with node-link baseline results.",
    )
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    # Resolve output directory
    if args.output_dir:
        output_dir = Path(args.output_dir).resolve()
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = (
            Path(__file__).resolve().parent / "benchmark_path_link_results" / ts
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    log = _setup_logging(output_dir)

    # Parse sizes
    sizes = [int(x) for x in args.sizes.split(",")]

    # Parse time limits
    time_limits = dict(_DEFAULT_TIME_LIMITS)
    if args.time_limits:
        custom = json.loads(args.time_limits)
        for k, v in custom.items():
            time_limits[int(k)] = float(v)

    add_path_length = args.add_path_length
    max_paths = args.max_paths
    try:
        solver_threads = _resolve_solver_threads(
            explicit_threads=args.threads, cpu_fraction=args.cpu_fraction
        )
    except ValueError as exc:
        log.error(str(exc))
        return 2

    # Parse generators
    generators = [g.strip() for g in args.generators.split(",") if g.strip()]
    for g in generators:
        if g not in _ALL_GENERATORS:
            log.error("Unknown generator: %s. Available: %s", g, _ALL_GENERATORS)
            return 1

    # Discover graphs
    graphs = discover_graphs(graph_filter=args.graphs)
    if not graphs:
        log.error("No graphs found.")
        return 1

    # Load baseline
    baseline_dir = (
        Path(args.baseline_dir).resolve()
        if args.baseline_dir
        else _DEFAULT_BASELINE_DIR
    )
    baseline = _load_baseline(baseline_dir, log)

    # Save run config
    run_config = {
        "timestamp": datetime.now().isoformat(),
        "graphs": [g[0] for g in graphs],
        "sizes": sizes,
        "time_limits": {str(k): v for k, v in sorted(time_limits.items())},
        "solver_type": args.solver_type,
        "solver_threads": solver_threads,
        "solver_cpu_fraction": args.cpu_fraction,
        "add_path_length_of": add_path_length,
        "max_paths": max_paths,
        "generators": generators,
        "skip_solved": args.skip_solved,
        "baseline_dir": str(baseline_dir),
        "output_dir": str(output_dir),
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2) + "\n", encoding="utf-8"
    )

    log.info("=" * 70)
    log.info("BENCHMARK PATH-LINK SOLVER")
    log.info("=" * 70)
    log.info("Graphs: %s", [g[0] for g in graphs])
    log.info("Sizes: %s", sizes)
    log.info("Time limits: %s", time_limits)
    log.info("Solver: %s", args.solver_type)
    if solver_threads > 0:
        log.info("Solver threads: %d", solver_threads)
    else:
        log.info("Solver threads: all available")
    log.info("Path length in objective: %s", add_path_length)
    log.info("Max paths per demand: %d", max_paths)
    log.info("Generators: %s", generators)
    log.info("Baseline results: %d instances", len(baseline))
    log.info("Output: %s", output_dir)

    # Collect all instances across graphs
    all_instances: List[Tuple[str, Path, str, Path, int, int]] = []
    for graph_name, graph_path in graphs:
        instances = discover_instances(graph_name, sizes=sizes)
        for inst_name, inst_path, nd, fs in instances:
            all_instances.append((graph_name, graph_path, inst_name, inst_path, nd, fs))

    log.info("Total instances per generator: %d", len(all_instances))
    log.info(
        "Total solves: %d (%d generators x %d instances)",
        len(generators) * len(all_instances),
        len(generators),
        len(all_instances),
    )

    all_gen_results: Dict[str, List[Dict]] = {}
    t_total_start = time.perf_counter()

    for gen_idx, gen_name in enumerate(generators, 1):
        log.info("")
        log.info("-" * 70)
        log.info("GENERATOR [%d/%d]: %s", gen_idx, len(generators), gen_name)
        log.info("-" * 70)

        gen_results = _run_generator(
            gen_name,
            all_instances,
            output_dir=output_dir,
            time_limits=time_limits,
            max_paths=max_paths,
            solver_type=args.solver_type,
            solver_threads=solver_threads,
            add_path_length=add_path_length,
            skip_solved=args.skip_solved,
            logger=log,
        )
        all_gen_results[gen_name] = gen_results

        # Save per-generator CSV and summaries
        gen_dir = output_dir / gen_name
        gen_dir.mkdir(parents=True, exist_ok=True)
        _save_results_csv(gen_results, gen_dir / "results_all.csv")

        graph_summaries = _build_graph_summary(gen_results)
        if graph_summaries:
            cols = list(graph_summaries[0].keys())
            summary_csv_path = gen_dir / "summary_per_graph.csv"
            with open(summary_csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(graph_summaries)

        overall = _build_overall_summary(gen_results, graph_summaries)
        (gen_dir / "summary_overall.json").write_text(
            json.dumps(overall, indent=2, default=str) + "\n", encoding="utf-8"
        )

    t_total = time.perf_counter() - t_total_start

    # Save comparison CSV
    if baseline:
        _save_comparison_csv(all_gen_results, baseline, output_dir)
        log.info("Saved comparison.csv")

    # =====================================================================
    # Final summary
    # =====================================================================
    log.info("")
    log.info("=" * 70)
    log.info("FINAL SUMMARY")
    log.info("=" * 70)

    for gen_name in generators:
        gen_results = all_gen_results[gen_name]
        n_opt = sum(1 for r in gen_results if r["status"] == "optimal")
        n_feas = sum(1 for r in gen_results if r["status"] == "feasible")
        n_fail = sum(
            1 for r in gen_results if r["status"] not in ("optimal", "feasible")
        )
        ok = [r for r in gen_results if r["status"] in ("optimal", "feasible")]
        spectrums = [
            r["spectrum_size"] for r in ok if r.get("spectrum_size") is not None
        ]
        mean_spec = round(sum(spectrums) / len(spectrums), 2) if spectrums else None
        wall_times = [
            r["solve_wall_time_sec"]
            for r in ok
            if r.get("solve_wall_time_sec") is not None
        ]
        mean_time = round(sum(wall_times) / len(wall_times), 2) if wall_times else None

        # Compare with baseline
        spec_diffs = []
        for r in ok:
            bl = baseline.get(r["instance"], {})
            bl_spec = bl.get("spectrum_size")
            if bl_spec is not None and r.get("spectrum_size") is not None:
                spec_diffs.append(r["spectrum_size"] - bl_spec)
        mean_diff = round(sum(spec_diffs) / len(spec_diffs), 2) if spec_diffs else None

        log.info(
            "  %-30s  opt=%3d  feas=%3d  fail=%3d  mean_spec=%-6s  mean_time=%-8s  vs_nl=%-6s",
            gen_name,
            n_opt,
            n_feas,
            n_fail,
            mean_spec if mean_spec is not None else "N/A",
            f"{mean_time:.1f}s" if mean_time is not None else "N/A",
            f"{mean_diff:+.2f}" if mean_diff is not None else "N/A",
        )

    log.info("")
    log.info("Total elapsed: %.1fs (%.1f min)", t_total, t_total / 60)
    log.info("Results in: %s", output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
