"""Benchmark node-link solver: reference solutions for all test_data instances.

Solves every instance in experiments/data/test_data/ using the node-link MILP
formulation with lexicographic objective: minimize spectrum + minimize path length.

Results are saved incrementally (per-instance) so that progress survives crashes.
Instances that raise exceptions are logged and skipped without stopping the run.

Output structure (under experiments/benchmark_node_link_results/<timestamp>/):
    <graph_name>/
        <instance_name>/
            solution.txt          -- solution in standard format
            result.json           -- detailed per-instance result dict
    results_all.csv               -- one row per instance
    summary_per_graph.csv         -- aggregated per-graph statistics
    summary_overall.json          -- cross-graph aggregated statistics
    run_config.json               -- run parameters for reproducibility
    debug.log                     -- full debug log

Usage:
    python experiments/benchmark_node_link.py [OPTIONS]

    --output-dir DIR        Resume/write into an existing output directory
    --graphs PATTERN        Filter graph names by substring
    --sizes LIST            Comma-separated demand sizes (default: 10,20,40,80,150)
    --time-limit JSON       JSON dict mapping demand-count -> seconds
                            (default: {"10":1200,"20":1200,"40":1200,"80":1200,"150":3600})
    --skip-solved           Skip instances whose result.json already exists
    --solver-type TYPE      Solver backend (default: CP_SAT)
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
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
from src.signal_routing.node_link.optimizer import solve_node_link

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DATA_DIR = Path(__file__).resolve().parent / "data"
_TEST_DATA_DIR = _DATA_DIR / "test_data"

_SUCCESS_REASONS = {"TerminationReason.OPTIMAL", "TerminationReason.FEASIBLE"}

_DEFAULT_TIME_LIMITS: Dict[int, float] = {
    10: 1200.0,
    20: 1200.0,
    40: 1200.0,
    80: 1200.0,
    150: 3600.0,
}


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------


def _setup_logging(output_dir: Path) -> logging.Logger:
    """Configure a dedicated logger writing to output_dir/debug.log."""
    log = logging.getLogger("benchmark_node_link")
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


def _make_node_link_cfg(
    *,
    time_limit: float = 1200.0,
    solver_type: str = "CP_SAT",
    use_path_length: bool = True,
):
    """Build a config object understood by solve_node_link()."""

    class Cfg:
        class solver:
            pass

        class model:
            pass

    Cfg.solver.type = solver_type
    Cfg.solver.time_limit_sec = time_limit
    Cfg.solver.threads = 0
    Cfg.solver.relative_gap = 0.0
    Cfg.solver.random_seed = 42
    Cfg.solver.enable_output = False

    Cfg.model.add_degree_constraints = True
    Cfg.model.add_flow_conservation_constraints = True
    Cfg.model.add_spectrum_non_overlap_constraints = True
    Cfg.model.add_makespan_constraints = True
    Cfg.model.add_spectrum_size_of = True
    Cfg.model.add_path_length_of = use_path_length

    return Cfg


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


def discover_instances(
    graph_name: str,
    *,
    sizes: Optional[List[int]] = None,
) -> List[Tuple[str, Path, int, int]]:
    """Find all test_data files for a graph.

    Returns [(instance_name, instance_path, num_demands, spectrum_slots), ...].
    Files are named like: {Graph}_{train|test}_s{seed}_{D}_{FS}.txt
    """
    pattern = f"{graph_name}_*.txt"
    files = sorted(_TEST_DATA_DIR.glob(pattern))
    out: List[Tuple[str, Path, int, int]] = []
    for f in files:
        name = f.stem  # e.g. ARPANET_train_s0_10_40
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
    """Solve node-link; catch all exceptions, return error dict on failure."""
    try:
        return solve_node_link(instance, cfg, logger=logger)
    except Exception as exc:
        logger.error("solve_node_link raised %s: %s", type(exc).__name__, exc)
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
    """Compute path characteristics from a successful node-link solution.

    Returns statistics about the paths chosen by the node-link solver:
    hop counts, path length distribution, arc reuse, etc.
    """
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

    # Arc reuse: how many arcs are used by >1 demand
    reuse_counts = [v for v in arc_usage.values() if v > 1]
    total_arcs_used = len(arc_usage)

    # Hop count stats grouped by width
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
        "total_distinct_arcs_used": total_arcs_used,
        "arcs_reused_by_multiple_demands": len(reuse_counts),
        "max_arc_reuse": max(arc_usage.values()) if arc_usage else 0,
        "hops_by_width": hops_by_width_stats,
    }


# ---------------------------------------------------------------------------
# Per-instance result saving
# ---------------------------------------------------------------------------


def _save_instance_result(
    output_dir: Path,
    graph_name: str,
    instance_name: str,
    result: Dict[str, Any],
    solution: Dict[str, Any],
    *,
    logger: logging.Logger,
) -> None:
    """Save result.json and solution.txt for one instance immediately."""
    inst_dir = output_dir / graph_name / instance_name
    inst_dir.mkdir(parents=True, exist_ok=True)

    # Save result.json
    result_path = inst_dir / "result.json"
    result_path.write_text(
        json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8"
    )

    # Save solution.txt (only if solution has demands)
    if solution.get("demands"):
        sol_path = inst_dir / "solution.txt"
        write_solution_txt(solution, sol_path)
        logger.debug("Saved solution: %s", sol_path)

    logger.debug("Saved result: %s", result_path)


# ---------------------------------------------------------------------------
# CSV / reporting helpers
# ---------------------------------------------------------------------------

_CSV_COLUMNS = [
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
]


def _save_results_csv(results: List[Dict], output_dir: Path) -> None:
    path = output_dir / "results_all.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow(r)


def _build_graph_summary(
    results: List[Dict],
) -> List[Dict[str, Any]]:
    """Aggregate results per graph."""
    from collections import defaultdict

    groups: Dict[str, List[Dict]] = defaultdict(list)
    for r in results:
        groups[r["graph"]].append(r)

    summaries = []
    for graph in sorted(groups):
        group = groups[graph]
        ok = [r for r in group if r["status"] == "optimal" or r["status"] == "feasible"]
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

    # Group by size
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
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Benchmark node-link solver on all test_data instances."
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
        help=(
            "JSON dict mapping demand count to time limit in seconds. "
            'Default: {"10":1200,"20":1200,"40":1200,"80":1200,"150":3600}'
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
        "--no-path-length",
        action="store_true",
        help="Disable path length in objective (spectrum-only).",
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
            Path(__file__).resolve().parent / "benchmark_node_link_results" / ts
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

    add_path_length = not args.no_path_length

    # Discover graphs
    graphs = discover_graphs(graph_filter=args.graphs)
    if not graphs:
        log.error("No graphs found.")
        return 1

    # Save run config
    run_config = {
        "timestamp": datetime.now().isoformat(),
        "graphs": [g[0] for g in graphs],
        "sizes": sizes,
        "time_limits": {str(k): v for k, v in sorted(time_limits.items())},
        "solver_type": args.solver_type,
        "add_path_length_of": add_path_length,
        "skip_solved": args.skip_solved,
        "output_dir": str(output_dir),
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2) + "\n", encoding="utf-8"
    )

    log.info("=" * 70)
    log.info("BENCHMARK NODE-LINK SOLVER")
    log.info("=" * 70)
    log.info("Graphs: %s", [g[0] for g in graphs])
    log.info("Sizes: %s", sizes)
    log.info("Time limits: %s", time_limits)
    log.info("Solver: %s", args.solver_type)
    log.info("Path length in objective: %s", add_path_length)
    log.info("Output: %s", output_dir)

    # Collect all instances across graphs
    all_instances: List[Tuple[str, Path, str, Path, int, int]] = []
    for graph_name, graph_path in graphs:
        instances = discover_instances(graph_name, sizes=sizes)
        for inst_name, inst_path, nd, fs in instances:
            all_instances.append((graph_name, graph_path, inst_name, inst_path, nd, fs))

    log.info("Total instances: %d", len(all_instances))

    all_results: List[Dict[str, Any]] = []
    solved_count = 0
    skipped_count = 0
    failed_count = 0
    t_total_start = time.perf_counter()

    for idx, (graph_name, graph_path, inst_name, inst_path, nd, fs) in enumerate(
        all_instances, 1
    ):
        tl = time_limits.get(nd, 1200.0)

        # Check if already solved
        if args.skip_solved:
            existing_result = output_dir / graph_name / inst_name / "result.json"
            if existing_result.exists():
                try:
                    cached = json.loads(existing_result.read_text(encoding="utf-8"))
                    all_results.append(cached)
                    skipped_count += 1
                    log.info(
                        "[%d/%d] SKIP (cached) %s  spectrum=%s",
                        idx,
                        len(all_instances),
                        inst_name,
                        cached.get("spectrum_size"),
                    )
                    continue
                except Exception:
                    pass  # re-solve if cache is corrupted

        log.info(
            "[%d/%d] Solving %s  (D=%d, FS=%d, time_limit=%ds)",
            idx,
            len(all_instances),
            inst_name,
            nd,
            fs,
            int(tl),
        )

        result: Dict[str, Any] = {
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
        }

        solution: Dict[str, Any] = {}

        try:
            instance, _ = load_instance(inst_path, graph_path)
            cfg = _make_node_link_cfg(
                time_limit=tl,
                solver_type=args.solver_type,
                use_path_length=add_path_length,
            )

            t_start = time.perf_counter()
            solution = _safe_solve(instance, cfg, logger=log)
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

            if reason in _SUCCESS_REASONS:
                result["spectrum_size"] = solution.get("spectrum_size")
                if reason == "TerminationReason.OPTIMAL":
                    result["status"] = "optimal"
                else:
                    result["status"] = "feasible"

                # Extract path characteristics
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
                log.info(
                    "  => %s  spectrum=%s  hops=%.1f  time=%.1fs",
                    result["status"].upper(),
                    result["spectrum_size"],
                    result.get("mean_hops") or 0,
                    result["solve_wall_time_sec"],
                )
            elif "ERROR" in reason:
                result["status"] = "error"
                result["error_message"] = solution.get("error_message", "")
                failed_count += 1
                log.warning("  => ERROR: %s", solution.get("error_message", reason))
            else:
                result["status"] = "timeout_or_infeasible"
                failed_count += 1
                log.warning("  => %s", reason)

        except Exception as exc:
            result["status"] = "crash"
            result["termination_reason"] = f"CRASH:{type(exc).__name__}"
            result["error_message"] = str(exc)
            failed_count += 1
            log.error("  => CRASH: %s: %s", type(exc).__name__, exc)
            log.debug(traceback.format_exc())

        # Save immediately
        _save_instance_result(
            output_dir, graph_name, inst_name, result, solution, logger=log
        )
        all_results.append(result)

    t_total = time.perf_counter() - t_total_start

    # =====================================================================
    # Reporting
    # =====================================================================
    log.info("")
    log.info("=" * 70)
    log.info("REPORTING")
    log.info("=" * 70)

    # CSV with all results
    _save_results_csv(all_results, output_dir)
    log.info("Saved results_all.csv")

    # Per-graph summary CSV
    graph_summaries = _build_graph_summary(all_results)
    summary_csv_path = output_dir / "summary_per_graph.csv"
    if graph_summaries:
        cols = list(graph_summaries[0].keys())
        with open(summary_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(graph_summaries)
        log.info("Saved summary_per_graph.csv")

    # Overall summary
    overall = _build_overall_summary(all_results, graph_summaries)
    overall["total_elapsed_sec"] = round(t_total, 2)
    (output_dir / "summary_overall.json").write_text(
        json.dumps(overall, indent=2, default=str) + "\n", encoding="utf-8"
    )
    log.info("Saved summary_overall.json")

    # Print summary
    log.info("")
    log.info("=" * 70)
    log.info("SUMMARY")
    log.info("=" * 70)
    log.info(
        "Total: %d  Optimal: %d  Feasible: %d  Failed: %d  Skipped: %d",
        len(all_results),
        overall["total_optimal"],
        overall["total_feasible"],
        overall["total_failed"],
        skipped_count,
    )
    log.info("Total elapsed: %.1fs (%.1f min)", t_total, t_total / 60)

    for gs in graph_summaries:
        log.info(
            "  %-25s  optimal=%d  feasible=%d  failed=%d  mean_spectrum=%-6s  mean_time=%-8s",
            gs["graph"],
            gs["optimal"],
            gs["feasible"],
            gs["failed"],
            gs.get("mean_spectrum_size", "N/A"),
            (
                f"{gs['mean_wall_time_sec']:.1f}s"
                if gs.get("mean_wall_time_sec")
                else "N/A"
            ),
        )

    log.info("")
    log.info("Results in: %s", output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
