"""Production pipeline entry for RSA solve runs."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable, Optional, Tuple

from omegaconf import DictConfig, OmegaConf

from src.helpers.config_loader import load_node_link_config
from src.helpers.instance_io import load_instance
from src.helpers.logging_setup import setup_logging
from src.helpers.run_manager import (
    build_run_paths,
    copy_input_file,
    save_resolved_config,
)
from src.helpers.solution_io import write_solution_txt
from src.helpers.stage_timer import stage
from src.signal_routing.node_link.optimizer import solve_node_link
from src.visualization.network import plot_solution_graph_png
from src.visualization.spectrum import plot_spectrum_usage_png

logger = logging.getLogger(__name__)


def run_solve(
    *,
    overrides: Iterable[str],
    config_dir: Path,
    config_name: str = "config",
) -> int:
    """Run the full solve pipeline and persist artifacts."""
    cfg = load_node_link_config(
        overrides=overrides, config_dir=Path(config_dir), config_name=config_name
    )

    run_paths = build_run_paths(cfg)
    log = setup_logging(run_paths.run_dir, cfg, config_dir=Path(config_dir))
    log.info("Run directory: %s", run_paths.run_dir)
    log.info("Visualization enabled: %s", bool(cfg.run.enable_visualization))

    try:
        with stage(log, "resolve-io"):
            request_path, graph_path_override, output_path = _resolve_io_paths(
                cfg, config_dir=Path(config_dir)
            )
            log.info("Request file: %s", request_path)
            if graph_path_override is not None:
                log.info("Graph file override: %s", graph_path_override)
            if output_path is not None:
                log.info("Extra output file: %s", output_path)

        with stage(log, "data-preparation"):
            instance, resolved_graph_path = load_instance(
                request_path, graph_path_override
            )

        _patch_cfg_io_paths(
            cfg,
            request_path=request_path,
            graph_path=resolved_graph_path,
            output_path=output_path,
        )

        with stage(log, "save-config"):
            save_resolved_config(cfg, run_paths.config_file)

        if bool(cfg.run.copy_inputs):
            with stage(log, "copy-inputs"):
                copy_input_file(request_path, run_paths.run_dir)
                copy_input_file(resolved_graph_path, run_paths.run_dir)

        with stage(log, "optimization"):
            solution = solve_node_link(instance, cfg, logger=log)

        with stage(log, "save-solution"):
            write_solution_txt(solution, run_paths.solution_file)
            if output_path is not None:
                write_solution_txt(solution, output_path)

        if bool(cfg.run.enable_visualization):
            with stage(log, "visualization"):
                plot_solution_graph_png(instance, solution, run_paths.graph_png_file)
                plot_spectrum_usage_png(instance, solution, run_paths.spectrum_png_file)
                _assert_file_created(run_paths.graph_png_file, "graph.png")
                _assert_file_created(run_paths.spectrum_png_file, "spectrum.png")

        log.info("Termination: %s", solution.get("termination_reason"))
        log.info("Objective (primary): %s", solution.get("objective_value"))
        log.info("Objective (raw): %s", solution.get("objective_raw_value"))
        log.info("Spectrum size: %s", solution.get("spectrum_size"))
        log.info("Solution file: %s", run_paths.solution_file)
        return 0

    except Exception as exc:
        log.error("Run failed: %s", exc)
        log.debug("Traceback:", exc_info=True)
        return 1


def _assert_file_created(path: Path, name: str) -> None:
    """Fail fast when visualization is enabled but file is missing."""
    if not path.exists():
        raise RuntimeError(f"Visualization enabled but {name} was not created: {path}")


def _resolve_io_paths(
    cfg: DictConfig, *, config_dir: Path
) -> Tuple[Path, Optional[Path], Optional[Path]]:
    """Resolve request/graph/output paths (relative paths are resolved from config_dir)."""
    graphs_dir_raw = _optional_str(cfg, "io.graphs_dir")
    requests_dir_raw = _optional_str(cfg, "io.requests_dir")

    data_dir_raw = _optional_str(cfg, "io.data_dir")
    request_name = _optional_str(cfg, "io.request_name")
    graph_name = _optional_str(cfg, "io.graph_name")

    input_path_raw = _optional_str(cfg, "io.input_path") or _optional_str(
        cfg, "io.requests_path"
    )
    graph_path_raw = _optional_str(cfg, "io.graph_path")
    output_path_raw = _optional_str(cfg, "io.output_path")

    graphs_dir = (
        _resolve_from_base(config_dir, graphs_dir_raw) if graphs_dir_raw else None
    )
    requests_dir = (
        _resolve_from_base(config_dir, requests_dir_raw) if requests_dir_raw else None
    )
    data_dir = _resolve_from_base(config_dir, data_dir_raw) if data_dir_raw else None

    if input_path_raw is not None:
        request_path = _resolve_from_base(config_dir, input_path_raw)
    elif requests_dir is not None and request_name is not None:
        req = Path(request_name)
        request_path = (
            req.resolve() if req.is_absolute() else (requests_dir / req.name).resolve()
        )
    elif data_dir is not None and request_name is not None:
        req = Path(request_name)
        request_path = (
            req.resolve()
            if req.is_absolute()
            else (data_dir / "request_data" / req.name).resolve()
        )
    else:
        raise ValueError(
            "Missing request input: set io.input_path or (io.requests_dir and io.request_name), "
            "or use legacy (io.data_dir and io.request_name)."
        )

    if not request_path.exists():
        raise FileNotFoundError(f"Request file not found: {request_path}")

    if graph_path_raw is not None:
        graph_path = _resolve_from_base(config_dir, graph_path_raw)
    elif graphs_dir is not None and graph_name is not None:
        g = Path(graph_name)
        graph_path = g.resolve() if g.is_absolute() else (graphs_dir / g.name).resolve()
    elif data_dir is not None and graph_name is not None:
        g = Path(graph_name)
        graph_path = g.resolve() if g.is_absolute() else (data_dir / g.name).resolve()
    else:
        graph_path = None

    if graph_path is not None and not graph_path.exists():
        raise FileNotFoundError(f"Graph file not found: {graph_path}")

    output_path = (
        _resolve_from_base(config_dir, output_path_raw)
        if output_path_raw is not None
        else None
    )
    if output_path is not None and output_path.exists() and output_path.is_dir():
        output_path = output_path / "solution.txt"

    return request_path, graph_path, output_path


def _patch_cfg_io_paths(
    cfg: DictConfig,
    *,
    request_path: Path,
    graph_path: Path,
    output_path: Optional[Path],
) -> None:
    """Patch cfg.io paths as absolute strings for reproducible saved config."""
    OmegaConf.update(cfg, "io.input_path", str(request_path), force_add=True)
    OmegaConf.update(cfg, "io.graph_path", str(graph_path), force_add=True)
    OmegaConf.update(
        cfg,
        "io.output_path",
        str(output_path) if output_path is not None else None,
        force_add=True,
    )


def _optional_str(cfg: DictConfig, dotted: str) -> Optional[str]:
    """Read an optional string dotted key from DictConfig."""
    val = _get_cfg_value(cfg, dotted)
    if val is None:
        return None
    if not isinstance(val, str) or not val.strip():
        return None
    return val.strip()


def _get_cfg_value(cfg: DictConfig, dotted: str) -> Any:
    """Read dotted key from DictConfig."""
    cur: Any = cfg
    for part in dotted.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


def _resolve_from_base(base_dir: Path, rel_or_abs: str) -> Path:
    """Resolve a path relative to base_dir if not absolute."""
    p = Path(rel_or_abs).expanduser()
    return p.resolve() if p.is_absolute() else (base_dir / p).resolve()
