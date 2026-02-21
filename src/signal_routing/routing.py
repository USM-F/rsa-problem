"""Production pipeline entry for RSA solve runs."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Optional, Tuple

from omegaconf import DictConfig, OmegaConf

from src.helpers.config_loader import load_node_link_config
from src.helpers.default_config import default_node_link_config, overrides_to_cfg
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

logger = logging.getLogger("rsa")


def run_solve(
    *,
    overrides: Iterable[str],
    config_dir: Optional[Path] = None,
    config_name: str = "config",
    formulation: Optional[str] = None,
) -> int:
    """Run the full solve pipeline and persist artifacts."""
    ov_list = list(overrides)
    base_dir = (
        Path(config_dir).expanduser().resolve()
        if config_dir is not None
        else Path.cwd()
    )

    cfg = _build_effective_cfg(
        overrides=ov_list,
        config_dir=(Path(config_dir) if config_dir is not None else None),
        config_name=config_name,
    )
    resolved_formulation = _resolve_formulation(cfg, formulation=formulation)
    _patch_run_tag_for_formulation(cfg, resolved_formulation)

    run_paths = build_run_paths(cfg)
    log = setup_logging(run_paths.run_dir, cfg, base_dir=base_dir)
    log.info("Run directory: %s", run_paths.run_dir)
    log.info("Formulation: %s", resolved_formulation)
    log.info("Visualization enabled: %s", bool(cfg.run.enable_visualization))

    try:
        with stage(log, "resolve-io"):
            request_path, graph_path = _resolve_io_paths(cfg, base_dir=base_dir)
            log.info("Request file: %s", request_path)
            log.info("Graph file: %s", graph_path)

        with stage(log, "data-preparation"):
            instance, resolved_graph_path = load_instance(request_path, graph_path)

        _patch_cfg_io(cfg, base_dir=base_dir)

        with stage(log, "save-config"):
            save_resolved_config(cfg, run_paths.config_file)

        if bool(cfg.run.copy_inputs):
            with stage(log, "copy-inputs"):
                copy_input_file(request_path, run_paths.run_dir)
                copy_input_file(resolved_graph_path, run_paths.run_dir)

        solver = _select_solver(resolved_formulation)

        with stage(log, "optimization"):
            solution = solver(instance, cfg, logger=log)

        with stage(log, "save-solution"):
            write_solution_txt(solution, run_paths.solution_file)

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


def _resolve_formulation(cfg: DictConfig, *, formulation: Optional[str]) -> str:
    """Resolve formulation from explicit arg or cfg.solver.model."""
    if formulation is not None:
        f = _normalize_formulation(formulation)
        OmegaConf.update(cfg, "solver.model", f, force_add=True)
        return f

    raw = OmegaConf.select(cfg, "solver.model", default="node_link")
    f = _normalize_formulation(str(raw))
    OmegaConf.update(cfg, "solver.model", f, force_add=True)
    return f


def _normalize_formulation(value: str) -> str:
    """Normalize formulation string to canonical values."""
    v = str(value).strip().lower()
    if v in ("node_link", "nodelink", "node-link"):
        return "node_link"
    if v in ("path_link", "pathlink", "path-link"):
        return "path_link"
    raise ValueError(
        f"Unknown solver.model/formulation: {value!r} (expected 'node_link' or 'path_link')."
    )


def _select_solver(formulation: str) -> Callable[..., Dict[str, Any]]:
    """Select solver function by formulation name."""
    f = str(formulation).strip().lower()
    if f == "node_link":
        return solve_node_link
    if f == "path_link":
        from src.signal_routing.path_link.optimizer import solve_path_link

        return solve_path_link
    raise ValueError(
        f"Unknown formulation: {formulation!r} (expected 'node_link' or 'path_link')."
    )


def _patch_run_tag_for_formulation(cfg: DictConfig, formulation: str) -> None:
    """Patch run.tag when user uses path-link with a node-link config."""
    f = str(formulation).strip().lower()
    if f != "path_link":
        return
    if not hasattr(cfg, "run") or not hasattr(cfg.run, "tag"):
        return
    if str(cfg.run.tag) == "node_link":
        OmegaConf.update(cfg, "run.tag", "path_link", force_add=True)


def _build_effective_cfg(
    *, overrides: list[str], config_dir: Optional[Path], config_name: str
) -> DictConfig:
    """Build cfg from defaults + optional YAML config + optional CLI overrides."""
    base = default_node_link_config()

    if config_dir is None:
        return OmegaConf.merge(base, overrides_to_cfg(overrides))

    loaded = load_node_link_config(
        overrides=[],
        config_dir=Path(config_dir).expanduser().resolve(),
        config_name=config_name,
    )
    merged = OmegaConf.merge(base, loaded)
    return OmegaConf.merge(merged, overrides_to_cfg(overrides))


def _assert_file_created(path: Path, name: str) -> None:
    """Fail fast when visualization is enabled but file is missing."""
    if not path.exists():
        raise RuntimeError(f"Visualization enabled but {name} was not created: {path}")


def _resolve_io_paths(cfg: DictConfig, *, base_dir: Path) -> Tuple[Path, Path]:
    """Resolve request/graph paths from (dir + file name) only."""
    graphs_dir_raw = _required_str(cfg, "io.graphs_dir")
    requests_dir_raw = _required_str(cfg, "io.requests_dir")
    graph_name = _required_file_name(cfg, "io.graph_name")
    request_name = _required_file_name(cfg, "io.request_name")

    graphs_dir = _resolve_from_base(base_dir, graphs_dir_raw)
    requests_dir = _resolve_from_base(base_dir, requests_dir_raw)

    request_path = (requests_dir / request_name).resolve()
    graph_path = (graphs_dir / graph_name).resolve()

    if not request_path.exists():
        raise FileNotFoundError(f"Request file not found: {request_path}")
    if not graph_path.exists():
        raise FileNotFoundError(f"Graph file not found: {graph_path}")

    logger.debug(
        "Resolved IO: requests_dir=%s request_name=%s graphs_dir=%s graph_name=%s",
        requests_dir,
        request_name,
        graphs_dir,
        graph_name,
    )
    return request_path, graph_path


def _patch_cfg_io(cfg: DictConfig, *, base_dir: Path) -> None:
    """Patch cfg.io dirs as absolute strings for reproducible saved config."""
    graphs_dir_raw = _required_str(cfg, "io.graphs_dir")
    requests_dir_raw = _required_str(cfg, "io.requests_dir")

    graphs_dir = _resolve_from_base(base_dir, graphs_dir_raw)
    requests_dir = _resolve_from_base(base_dir, requests_dir_raw)

    OmegaConf.update(cfg, "io.graphs_dir", str(graphs_dir), force_add=True)
    OmegaConf.update(cfg, "io.requests_dir", str(requests_dir), force_add=True)


def _required_str(cfg: DictConfig, dotted: str) -> str:
    """Read a required non-empty string dotted key from DictConfig."""
    val = _get_cfg_value(cfg, dotted)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(
            f"Missing required IO config key: {dotted} (provide CLI options or a config file)."
        )
    return val.strip()


def _required_file_name(cfg: DictConfig, dotted: str) -> str:
    """Read a required file name key and reject paths."""
    name = _required_str(cfg, dotted)
    p = Path(name)
    if p.is_absolute() or str(p) != p.name:
        raise ValueError(
            f"Config key must be a file name only (no directories): {dotted}={name!r}"
        )
    return p.name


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
