"""Project CLI entry point."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

from src.signal_routing.routing import run_solve


def main(argv: Optional[List[str]] = None) -> None:
    """Run the RSA CLI."""
    args = _parse_args(argv)

    if args.command == "solve-node-link":
        overrides = _build_overrides(args)
        exit_code = run_solve(
            overrides=overrides,
            config_dir=(
                Path(args.config_dir).expanduser().resolve()
                if args.config_dir is not None
                else None
            ),
            config_name=str(args.config_name),
        )
        raise SystemExit(exit_code)

    raise SystemExit(2)


def _make_config_parent_parser() -> argparse.ArgumentParser:
    """Create a parent parser with config-related options."""
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument(
        "--config-dir",
        required=False,
        default=None,
        help="Optional Hydra config directory path (if omitted, built-in defaults are used).",
    )
    parent.add_argument(
        "--config-name",
        default="config",
        help="Hydra config name without extension (only used with --config-dir).",
    )
    return parent


def _parse_args(argv: Optional[List[str]]) -> argparse.Namespace:
    """Parse CLI arguments."""
    cfg_parent = _make_config_parent_parser()

    parser = argparse.ArgumentParser(
        prog="RSA problem solver",
        description="Routing and Spectrum Allocation (RSA) solver.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        parents=[cfg_parent],
    )

    sub = parser.add_subparsers(dest="command", required=True)

    solve = sub.add_parser(
        "solve-node-link",
        help="Solve RSA instance (node-link formulation).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        parents=[cfg_parent],
    )

    solve.add_argument(
        "--requests-dir",
        default=None,
        help="Directory containing request TXT files.",
    )
    solve.add_argument(
        "--request-name",
        default=None,
        help="Request TXT file name inside --requests-dir (e.g. ARPANET_10_20.txt).",
    )

    solve.add_argument(
        "--graphs-dir",
        default=None,
        help="Directory containing graph TXT files.",
    )
    solve.add_argument(
        "--graph-name",
        default=None,
        help="Graph TXT file name inside --graphs-dir (e.g. ARPANET_graph.txt).",
    )

    solve.add_argument(
        "--runs-dir",
        default=None,
        help="Override run.root_dir from config/defaults.",
    )
    solve.add_argument(
        "--run-mode",
        choices=["new", "overwrite"],
        default=None,
        help="Override run.mode from config/defaults.",
    )

    solve.add_argument(
        "--solver-type",
        default=None,
        help="Override solver.type (e.g. CP_SAT, SCIP, GUROBI).",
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
    solve.add_argument(
        "--relative-gap",
        type=float,
        default=None,
        help="Override solver.relative_gap.",
    )
    solve.add_argument(
        "--random-seed",
        type=int,
        default=None,
        help="Override solver.random_seed.",
    )

    out_group = solve.add_mutually_exclusive_group()
    out_group.add_argument(
        "--enable-output",
        action="store_true",
        help="Show solver output on console (forces solver.enable_output=true).",
    )
    out_group.add_argument(
        "--disable-output",
        action="store_true",
        help="Hide solver output on console (forces solver.enable_output=false).",
    )

    viz_group = solve.add_mutually_exclusive_group()
    viz_group.add_argument(
        "--visualize",
        action="store_true",
        help="Enable visualization artifacts (forces run.enable_visualization=true).",
    )
    viz_group.add_argument(
        "--no-visualize",
        action="store_true",
        help="Disable visualization artifacts (forces run.enable_visualization=false).",
    )

    return parser.parse_args(argv)


def _build_overrides(args: argparse.Namespace) -> List[str]:
    """Build override list from CLI arguments."""
    overrides: List[str] = []

    if args.requests_dir is not None:
        overrides.append(
            f"io.requests_dir={Path(args.requests_dir).expanduser().resolve()}"
        )
    if args.request_name is not None:
        overrides.append(f"io.request_name={args.request_name}")

    if args.graphs_dir is not None:
        overrides.append(
            f"io.graphs_dir={Path(args.graphs_dir).expanduser().resolve()}"
        )
    if args.graph_name is not None:
        overrides.append(f"io.graph_name={args.graph_name}")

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
    if args.relative_gap is not None:
        overrides.append(f"solver.relative_gap={args.relative_gap}")
    if args.random_seed is not None:
        overrides.append(f"solver.random_seed={args.random_seed}")

    if bool(args.enable_output):
        overrides.append("solver.enable_output=true")
    if bool(args.disable_output):
        overrides.append("solver.enable_output=false")

    if bool(args.visualize):
        overrides.append("run.enable_visualization=true")
    if bool(args.no_visualize):
        overrides.append("run.enable_visualization=false")

    return overrides


if __name__ == "__main__":
    main()
