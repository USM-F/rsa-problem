"""CLI entry point for the RSA solver using node-link formulation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

from omegaconf import DictConfig

from src.signal_routing.config_loader import load_node_link_config
from src.signal_routing.logging_setup import setup_logging
from src.signal_routing.run_manager import (
    RunPaths,
    build_run_paths,
    copy_input_file,
    save_resolved_config,
)
from src.signal_routing.stage_timer import stage
from src.signal_routing.node_link.data.io import load_instance_json
from src.signal_routing.node_link.optimizer import solve_node_link


def main(argv: Optional[List[str]] = None) -> None:
    """CLI entry point for the RSA solver."""
    args = _parse_args(argv)

    if args.command == "solve":
        exit_code = _run_solve(args)
        raise SystemExit(exit_code)

    raise SystemExit(2)


def _parse_args(argv: Optional[List[str]]) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        prog="RSA problem solver",
        description="Routing and Spectrum Allocation (RSA) solver.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    solve = sub.add_parser("solve", help="Solve RSA instance (node-link formulation).")
    solve.add_argument("--input", required=True, help="Path to instance JSON.")
    solve.add_argument(
        "--runs-dir",
        default=None,
        help="Override run.root_dir from Hydra config.",
    )
    solve.add_argument(
        "--run-mode",
        choices=["new", "overwrite"],
        default=None,
        help="Override run.mode from Hydra config.",
    )
    solve.add_argument(
        "--solver-type",
        default=None,
        help="Override solver.type (e.g. CP_SAT, GSCIP, GUROBI).",
    )
    solve.add_argument(
        "--time-limit-sec",
        type=float,
        default=None,
        help="Override solver.time_limit_sec.",
    )
    solve.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Override solver.threads (use 1 for determinism).",
    )
    return parser.parse_args(argv)


def _run_solve(args: argparse.Namespace) -> int:
    """Run the full solve pipeline and persist artifacts."""
    overrides = _build_overrides(args)
    cfg = load_node_link_config(overrides)
    cfg.io.input_path = str(Path(args.input).resolve())

    run_paths = build_run_paths(cfg)
    logger = setup_logging(run_paths.run_dir, cfg)
    logger.info("Run directory: %s", run_paths.run_dir)

    try:
        save_resolved_config(cfg, run_paths.config_file)
        copy_input_file(Path(cfg.io.input_path), run_paths.run_dir)

        with stage(logger, "data-preparation"):
            instance, graph_path = load_instance_json(Path(cfg.io.input_path))
            if bool(cfg.run.copy_graph):
                copy_input_file(graph_path, run_paths.run_dir)

        with stage(logger, "optimization"):
            solution = solve_node_link(instance, cfg, logger)

        with stage(logger, "save-solution"):
            run_paths.solution_file.write_text(
                json.dumps(solution, indent=2, sort_keys=True),
                encoding="utf-8",
            )

        logger.info("Termination: %s", solution["termination_reason"])
        logger.info("Objective: %s", solution["objective_value"])
        logger.info("Solution file: %s", run_paths.solution_file)
        logger.info("Debug log: %s", run_paths.debug_log_file)
        return 0

    except Exception as exc:  # noqa is forbidden; keep explicit handling without suppression.
        logger.error("Run failed: %s", exc)
        logger.debug("Traceback:", exc_info=True)
        return 1


def _build_overrides(args: argparse.Namespace) -> List[str]:
    """Build Hydra override list from CLI arguments."""
    overrides: List[str] = []
    if args.runs_dir is not None:
        overrides.append(f"run.root_dir={args.runs_dir}")
    if args.run_mode is not None:
        overrides.append(f"run.mode={args.run_mode}")
    if args.solver_type is not None:
        overrides.append(f"solver.type={args.solver_type}")
    if args.time_limit_sec is not None:
        overrides.append(f"solver.time_limit_sec={args.time_limit_sec}")
    if args.threads is not None:
        overrides.append(f"solver.threads={args.threads}")
    return overrides