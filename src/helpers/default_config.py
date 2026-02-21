"""Default config factory for running without external config files."""

from __future__ import annotations

from typing import Any, Dict

from omegaconf import DictConfig, OmegaConf


def default_node_link_config() -> DictConfig:
    """Return a minimal runnable default config for the node-link pipeline."""
    raw: Dict[str, Any] = {
        "solver": {
            "type": "CP_SAT",
            "time_limit_sec": 120.0,
            "threads": 0,
            "relative_gap": 0.01,
            "random_seed": 42,
            "enable_output": False,
            "model": "node_link",
        },
        "model": {
            "add_degree_constraints": True,
            "add_flow_conservation_constraints": True,
            "add_spectrum_non_overlap_constraints": True,
            "add_makespan_constraints": True,
            "add_path_length_of": True,
            "add_spectrum_size_of": True,
            "path_link": {
                "generator": "shortest",
                "max_paths": 8,
                "max_hops": None,
                "disjoint": False,
            },
        },
        "run": {
            "root_dir": "runs",
            "mode": "new",
            "tag": "node_link",
            "copy_inputs": False,
            "enable_visualization": False,
        },
        "logging": {
            "config_file": "logging/logging.yaml",
            "console_level": "INFO",
            "file_level": "DEBUG",
        },
        "io": {
            "graphs_dir": "",
            "requests_dir": "",
            "graph_name": "",
            "request_name": "",
        },
    }
    return OmegaConf.create(raw)


def overrides_to_cfg(overrides: list[str]) -> DictConfig:
    """Convert dotlist overrides to DictConfig."""
    return OmegaConf.from_dotlist(list(overrides))
