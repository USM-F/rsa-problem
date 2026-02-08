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
            config_dir=Path(args.config_dir).expanduser().resolve(),
            config_name=str(args.config_name),
        )
        raise SystemExit(exit_code)

    raise SystemExit(2)


def _parse_args(argv: Optional[List[str]]) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        prog="RSA problem solver",
        description="Routing and Spectrum Allocation (RSA) solver.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config-dir",
        required=True,
        help="Hydra config directory path (required).",
    )
    parser.add_argument(
        "--config-name",
        default="config",
        help="Hydra config name without extension.",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    solve = sub.add_parser(
        "solve-node-link", help="Solve RSA instance (node-link formulation)."
    )

    solve.add_argument(
        "--input",
        default=None,
        help="Request TXT file path (overrides --requests-dir/--request-name).",
    )
    solve.add_argument(
        "--graph",
        default=None,
        help="Graph TXT file path (overrides --graphs-dir/--graph-name).",
    )

    solve.add_argument(
        "--requests-dir",
        default=None,
        help="Directory containing request TXT files (separate from graphs).",
    )
    solve.add_argument(
        "--graphs-dir",
        default=None,
        help="Directory containing graph TXT files (separate from requests).",
    )
    solve.add_argument(
        "--graph-name",
        default=None,
        help="Graph TXT file name inside --graphs-dir (e.g. ARPANET_graph.txt).",
    )
    solve.add_argument(
        "--request-name",
        default=None,
        help="Request TXT file name inside --requests-dir (e.g. ARPANET_10_20.txt).",
    )

    solve.add_argument(
        "--output",
        default=None,
        help="Optional path to write solution TXT in addition to run artifacts.",
    )

    solve.add_argument(
        "--runs-dir",
        default=None,
        help="Override run.root_dir from config.",
    )
    solve.add_argument(
        "--run-mode",
        choices=["new", "overwrite"],
        default=None,
        help="Override run.mode from config.",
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
    solve.add_argument(
        "--enable-output",
        action="store_true",
        help="Show solver output on console (overrides solver.enable_output=true).",
    )
    solve.add_argument(
        "--visualize",
        action="store_true",
        help="Enable visualization artifacts (overrides run.enable_visualization=true).",
    )

    return parser.parse_args(argv)


def _build_overrides(args: argparse.Namespace) -> List[str]:
    """Build Hydra override list from CLI arguments."""
    overrides: List[str] = []

    req_path = _resolve_request_path(args)
    if req_path is not None:
        overrides.append(f"io.input_path={req_path}")

    graph_path = _resolve_graph_path(args)
    if graph_path is not None:
        overrides.append(f"io.graph_path={graph_path}")

    if args.output is not None:
        overrides.append(f"io.output_path={Path(args.output).expanduser().resolve()}")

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
    if bool(args.visualize):
        overrides.append("run.enable_visualization=true")

    return overrides


def _resolve_request_path(args: argparse.Namespace) -> Optional[Path]:
    """Resolve request path from --input or folder+name arguments."""
    if args.input is not None:
        return Path(args.input).expanduser().resolve()

    if args.requests_dir is not None and args.request_name is not None:
        req_dir = Path(args.requests_dir).expanduser().resolve()
        req = Path(args.request_name)
        return req.resolve() if req.is_absolute() else (req_dir / req.name).resolve()

    return None


def _resolve_graph_path(args: argparse.Namespace) -> Optional[Path]:
    """Resolve graph path from --graph or folder+name arguments."""
    if args.graph is not None:
        return Path(args.graph).expanduser().resolve()

    if args.graphs_dir is not None and args.graph_name is not None:
        graphs_dir = Path(args.graphs_dir).expanduser().resolve()
        g = Path(args.graph_name)
        return g.resolve() if g.is_absolute() else (graphs_dir / g.name).resolve()

    return None


if __name__ == "__main__":
    main()
