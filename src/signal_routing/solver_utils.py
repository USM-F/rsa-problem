"""Shared solver utilities for node-link and path-link RSA formulations."""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any, Dict, List, Optional

from ortools.math_opt.python import mathopt

from src.helpers.config_access import (
    required_float,
    required_int,
)
from src.signal_routing.instance import RsaInstance

logger = logging.getLogger("rsa")


def extract_solver_time_sec(result: mathopt.SolveResult) -> Optional[float]:
    """Extract backend-reported solve time when available."""
    stats = getattr(result, "solve_stats", None)
    if stats is None:
        return None
    t = getattr(stats, "solve_time", None)
    if t is None:
        return None
    try:
        if hasattr(t, "total_seconds"):
            return float(t.total_seconds())
        return float(t)
    except Exception:
        return None


def validate_instance(instance: RsaInstance) -> None:
    """Fail fast on invalid instance."""
    if instance.spectrum_slots <= 0:
        raise ValueError("spectrum_slots must be positive.")
    if not instance.demands:
        raise ValueError("demands must be non-empty.")
    if instance.graph.num_nodes <= 0:
        raise ValueError("graph must have positive num_nodes.")
    if not instance.graph.arcs:
        raise ValueError("graph must have at least one arc.")


def validate_flag_consistency(flags: Dict[str, bool]) -> None:
    """Validate objective/constraint consistency."""
    if flags["add_spectrum_size_of"] and not flags["add_makespan_constraints"]:
        raise ValueError(
            "Invalid config: model.add_spectrum_size_of=true requires model.add_makespan_constraints=true."
        )
    if not flags["add_spectrum_size_of"] and not flags["add_path_length_of"]:
        raise ValueError("At least one objective term must be enabled.")


def parse_solver_type(name: str) -> mathopt.SolverType:
    """Parse solver type from string."""
    normalized = name.strip().upper()
    try:
        return getattr(mathopt.SolverType, normalized)
    except AttributeError as exc:
        raise ValueError(f"Unknown solver.type: {name!r}") from exc


def build_solve_params(
    cfg: Any, *, emit_solver_output: bool
) -> mathopt.SolveParameters:
    """Build MathOpt SolveParameters from cfg.solver."""
    time_limit_sec = required_float(cfg, "solver.time_limit_sec")
    threads = required_int(cfg, "solver.threads")
    rel_gap = required_float(cfg, "solver.relative_gap")
    random_seed = required_int(cfg, "solver.random_seed")

    params = mathopt.SolveParameters(enable_output=emit_solver_output)

    if time_limit_sec > 0.0:
        params.time_limit = timedelta(seconds=float(time_limit_sec))
    if threads > 0:
        params.threads = int(threads)
    if rel_gap >= 0.0:
        params.relative_gap_tolerance = float(rel_gap)
    if random_seed >= 0:
        params.random_seed = int(random_seed)

    return params


def derive_spectrum_size(
    instance: RsaInstance, demands_out: List[Dict[str, Any]]
) -> int:
    """Compute max(l_d + w_d) from extracted solution values."""
    if not demands_out:
        return 0
    max_end = 0
    for demand in demands_out:
        left_slot = int(demand.get("left_slot", 0))
        width = int(demand.get("width", 0))
        max_end = max(max_end, left_slot + width)
    return min(max_end, int(instance.spectrum_slots))


def empty_solution(reason: str, obj_raw: Optional[float]) -> Dict[str, Any]:
    """Return an empty solution dict for infeasible/no-solution cases."""
    return {
        "termination_reason": reason,
        "objective_value": None,
        "objective_raw_value": obj_raw,
        "spectrum_size": None,
        "demands": [],
    }


def add_left_slot_variables(
    model: mathopt.Model, instance: RsaInstance
) -> Dict[int, mathopt.Variable]:
    """Add l[d] integer left-slot variables with tight bounds."""
    left_slot: Dict[int, mathopt.Variable] = {}
    for d, demand in enumerate(instance.demands):
        ub = instance.spectrum_slots - demand.width
        if ub < 0:
            raise ValueError(f"Demand {demand.demand_id} width exceeds spectrum_slots.")
        left_slot[d] = model.add_integer_variable(
            lb=0.0, ub=float(ub), name=f"l_d{d}"
        )
    logger.debug("Left-slot variables added: %d", len(left_slot))
    return left_slot


def add_makespan_variable(
    model: mathopt.Model, instance: RsaInstance
) -> mathopt.Variable:
    """Add c integer spectrum envelope variable."""
    max_width = max(d.width for d in instance.demands)
    c = model.add_integer_variable(
        lb=float(max_width), ub=float(instance.spectrum_slots), name="c"
    )
    logger.debug(
        "Makespan variable added: lb=%d ub=%d", max_width, instance.spectrum_slots
    )
    return c
