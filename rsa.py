"""Project CLI entry point."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

from src.signal_routing.routing import run_solve


def main(argv: Optional[List[str]] = None) -> None:
    """Run the RSA CLI."""
    args = _parse_args(argv)
    config_dir, config_name = _resolve_config_spec(args)
    has_external_config = config_dir is not None

    if args.command in ("solve-node-link", "solve-path-link"):
        _validate_required_io_args(args, has_external_config=has_external_config)
        overrides = _build_overrides(args)

        if not has_external_config:
            formulation = (
                "node_link" if args.command == "solve-node-link" else "path_link"
            )
            if formulation == "path_link" and args.run_tag is None:
                overrides.append("run.tag=path_link")
        else:
            formulation = None

        exit_code = run_solve(
            overrides=overrides,
            config_dir=config_dir,
            config_name=config_name,
            formulation=formulation,
        )
        raise SystemExit(exit_code)

    raise SystemExit(2)


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        prog="RSA problem solver",
        description="Routing and Spectrum Allocation (RSA) solver.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_config_args(parser, suppress_defaults=False)

    sub = parser.add_subparsers(dest="command", required=True)

    solve_node = sub.add_parser(
        "solve-node-link",
        help="Solve RSA instance (node-link formulation).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_config_args(solve_node, suppress_defaults=True)
    _add_solve_common_args(solve_node)

    solve_path = sub.add_parser(
        "solve-path-link",
        help="Solve RSA instance (path-link formulation).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_config_args(solve_path, suppress_defaults=True)
    _add_solve_common_args(solve_path)

    return parser.parse_args(argv)


def _add_solve_common_args(parser: argparse.ArgumentParser) -> None:
    """Add common solve args shared by formulations."""
    parser.add_argument(
        "--requests-dir", default=None, help="Directory with request TXT."
    )
    parser.add_argument(
        "--request-name",
        default=None,
        help="Request TXT file name inside --requests-dir (e.g. UKNet_40_110.txt).",
    )

    parser.add_argument("--graphs-dir", default=None, help="Directory with graph TXT.")
    parser.add_argument(
        "--graph-name",
        default=None,
        help="Graph TXT file name inside --graphs-dir (e.g. UKNet_graph.txt).",
    )

    parser.add_argument(
        "--runs-dir",
        default=None,
        help="Override run.root_dir from config/defaults.",
    )
    parser.add_argument(
        "--run-mode",
        choices=["new", "overwrite"],
        default=None,
        help="Override run.mode from config/defaults.",
    )
    parser.add_argument(
        "--run-tag",
        default=None,
        help="Override run.tag from config/defaults.",
    )

    parser.add_argument(
        "--solver-type",
        default=None,
        help="Override solver.type (e.g. CP_SAT, SCIP, GUROBI).",
    )
    parser.add_argument(
        "--time-limit-sec",
        type=float,
        default=None,
        help="Override solver.time_limit_sec.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Override solver.threads (use 1 for determinism).",
    )
    parser.add_argument(
        "--relative-gap",
        type=float,
        default=None,
        help="Override solver.relative_gap.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=None,
        help="Override solver.random_seed.",
    )

    out_group = parser.add_mutually_exclusive_group()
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

    viz_group = parser.add_mutually_exclusive_group()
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


def _add_config_args(
    parser: argparse.ArgumentParser, *, suppress_defaults: bool
) -> None:
    """Add config-related options, optionally suppressing defaults for subparsers."""
    default_dir = argparse.SUPPRESS if suppress_defaults else None
    default_name = argparse.SUPPRESS if suppress_defaults else "config"
    default_file = argparse.SUPPRESS if suppress_defaults else None

    parser.add_argument(
        "--config-dir",
        required=False,
        default=default_dir,
        help="Optional Hydra config directory path (can be passed before or after the subcommand).",
    )
    parser.add_argument(
        "--config-name",
        required=False,
        default=default_name,
        help="Hydra config name without extension (only used with --config-dir).",
    )
    parser.add_argument(
        "--config-file",
        "--config",
        required=False,
        default=default_file,
        help="Convenience: full path to YAML config file (overrides --config-dir/--config-name).",
    )


def _resolve_config_spec(args: argparse.Namespace) -> Tuple[Optional[Path], str]:
    """Resolve (config_dir, config_name) from CLI args."""
    cfg_file = getattr(args, "config_file", None)
    cfg_dir = getattr(args, "config_dir", None)
    cfg_name = getattr(args, "config_name", "config")

    if cfg_file is not None and cfg_dir is not None:
        raise ValueError(
            "Use either --config-file/--config or --config-dir/--config-name, not both."
        )

    if (
        cfg_file is None
        and isinstance(cfg_dir, str)
        and cfg_dir.strip().lower().endswith((".yaml", ".yml"))
    ):
        cfg_file, cfg_dir = cfg_dir, None

    if cfg_file is not None:
        p = Path(str(cfg_file)).expanduser().resolve()
        if p.suffix.lower() not in (".yaml", ".yml"):
            raise ValueError(f"--config-file must be a YAML file, got: {p}")
        if getattr(args, "config_name", None) not in (None, "config"):
            raise ValueError(
                "--config-name is not allowed together with --config-file."
            )
        return p.parent, p.stem

    if cfg_dir is None:
        return None, str(cfg_name)

    return Path(str(cfg_dir)).expanduser().resolve(), str(cfg_name)


def _validate_required_io_args(
    args: argparse.Namespace, *, has_external_config: bool
) -> None:
    """Fail fast on missing IO args when no external config is used."""
    if has_external_config:
        return

    missing = []
    if args.requests_dir is None:
        missing.append("--requests-dir")
    if args.request_name is None:
        missing.append("--request-name")
    if args.graphs_dir is None:
        missing.append("--graphs-dir")
    if args.graph_name is None:
        missing.append("--graph-name")

    if missing:
        joined = ", ".join(missing)
        raise ValueError(
            f"Missing required IO options without config: {joined}. "
            f"Either provide these CLI flags or use --config/--config-dir."
        )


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
        overrides.append(f"run.root_dir={Path(args.runs_dir).expanduser().resolve()}")
    if args.run_mode is not None:
        overrides.append(f"run.mode={args.run_mode}")
    if args.run_tag is not None:
        overrides.append(f"run.tag={args.run_tag}")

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
