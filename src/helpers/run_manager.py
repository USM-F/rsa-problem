"""Run manager for handling run directories and artifacts."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger("rsa")


@dataclass(frozen=True)
class RunPaths:
    """Paths of run artifacts."""

    run_dir: Path
    config_file: Path
    solution_file: Path
    debug_log_file: Path
    graph_png_file: Path
    spectrum_png_file: Path


def create_run_dir(root_dir: Path, mode: str, tag: str) -> Path:
    """Create a run directory based on mode."""
    root_dir.mkdir(parents=True, exist_ok=True)

    if mode == "overwrite":
        run_dir = root_dir / tag
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True, exist_ok=False)
        logger.debug("Run dir created (overwrite): %s", run_dir)
        return run_dir

    if mode == "new":
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        candidate = root_dir / f"{stamp}_{tag}"
        for i in range(1000):
            run_dir = candidate if i == 0 else root_dir / f"{stamp}_{tag}_{i:03d}"
            if not run_dir.exists():
                run_dir.mkdir(parents=True, exist_ok=False)
                logger.debug("Run dir created (new): %s", run_dir)
                return run_dir
        raise RuntimeError("Unable to allocate a unique run directory name.")

    raise ValueError(f"Unknown run.mode: {mode!r} (expected 'new' or 'overwrite').")


def build_run_paths(cfg: DictConfig) -> RunPaths:
    """Build all artifact paths for a run."""
    run_dir = create_run_dir(
        Path(str(cfg.run.root_dir)), str(cfg.run.mode), str(cfg.run.tag)
    )
    return RunPaths(
        run_dir=run_dir,
        config_file=run_dir / "config.yaml",
        solution_file=run_dir / "solution.txt",
        debug_log_file=run_dir / "debug.log",
        graph_png_file=run_dir / "graph.png",
        spectrum_png_file=run_dir / "spectrum.png",
    )


def save_resolved_config(cfg: DictConfig, path: Path) -> None:
    """Persist the resolved configuration to YAML."""
    path.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")


def copy_input_file(src: Path, dst_dir: Path) -> Path:
    """Copy a single input file into the run directory."""
    dst = dst_dir / src.name
    shutil.copy2(src, dst)
    return dst
