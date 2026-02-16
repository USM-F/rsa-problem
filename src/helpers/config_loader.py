"""Config loader for the node-link RSA pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

from omegaconf import DictConfig


def load_node_link_config(
    overrides: Optional[Iterable[str]] = None,
    *,
    config_dir: Path,
    config_name: str = "config",
) -> DictConfig:
    """Load Hydra config for the node-link RSA pipeline."""
    cfg_dir = Path(config_dir).expanduser().resolve()
    if not cfg_dir.exists():
        raise FileNotFoundError(f"Config directory not found: {cfg_dir}")
    if not cfg_dir.is_dir():
        raise NotADirectoryError(f"Config directory is not a directory: {cfg_dir}")

    normalized = _normalize_config_name(config_name)
    _validate_config_exists(cfg_dir, normalized)

    try:
        from hydra import compose, initialize_config_dir
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "hydra-core is required to load config files; install it or run without --config-dir."
        ) from exc

    with initialize_config_dir(config_dir=str(cfg_dir), version_base=None):
        return compose(config_name=normalized, overrides=list(overrides or []))


def _normalize_config_name(name: str) -> str:
    """Normalize Hydra config name by stripping a YAML extension."""
    n = str(name).strip()
    if n.endswith(".yaml"):
        return n[: -len(".yaml")]
    if n.endswith(".yml"):
        return n[: -len(".yml")]
    return n


def _validate_config_exists(cfg_dir: Path, config_name: str) -> None:
    """Validate that config file exists in the directory."""
    cand_yaml = cfg_dir / f"{config_name}.yaml"
    cand_yml = cfg_dir / f"{config_name}.yml"
    if cand_yaml.exists() or cand_yml.exists():
        return

    available = sorted(p.name for p in cfg_dir.glob("*.y*ml"))
    avail_txt = ", ".join(available) if available else "(no *.yaml/*.yml found)"
    raise FileNotFoundError(
        f"Config file not found in {cfg_dir}: {config_name}.yaml/.yml. Available: {avail_txt}"
    )
