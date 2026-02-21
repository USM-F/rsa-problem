"""Path-link MILP model build/solve for RSA."""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any, Dict, List, Optional, Tuple

from ortools.math_opt.python import mathopt

from src.helpers.resource_usage import ResourceMonitor
from src.helpers.solver_output_capture import capture_solver_output
from src.signal_routing.node_link.instance import Demand, RsaInstance
from src.signal_routing.path_link.constraints import (
    PathLinkIndex,
    add_exactly_one_path,
    add_makespan,
    add_share_activation_and_non_overlap,
    build_index,
)
from src.signal_routing.path_link.objectives import path_length_term, spectrum_size_term
from src.signal_routing.path_link.paths import PathCandidate, generate_candidate_paths
from src.signal_routing.path_link.variables import (
    PathLinkVariables,
    add_left_slot_variables,
    add_makespan_variable,
    add_pair_variables,
    add_path_choice_variables,
)

logger = logging.getLogger("rsa")


def solve_path_link(
    instance: RsaInstance, cfg: Any, logger: Optional[logging.Logger] = None
) -> Dict[str, Any]:
    """Build and solve the path-link RSA MILP and return a JSON-serializable solution."""
    log = logger or logging.getLogger("rsa")
    _validate_instance(instance)
    _validate_cfg(cfg)

    flags = _read_model_flags(cfg)
    _validate_flag_consistency(flags)

    demand_paths = generate_candidate_paths(instance, cfg, log=log)
    idx = build_index(instance, demand_paths)

    model = mathopt.Model(name="rsa_path_link")
    log.info(
        "Building model: demands=%d paths=%d nodes=%d arcs=%d slots=%d conflicts=%d",
        len(instance.demands),
        sum(len(ps) for ps in demand_paths),
        instance.graph.num_nodes,
        len(instance.graph.arcs),
        instance.spectrum_slots,
        len(idx.conflict_pairs),
    )

    num_paths = {d: len(ps) for d, ps in enumerate(demand_paths)}
    x = add_path_choice_variables(model, len(instance.demands), num_paths)
    l = add_left_slot_variables(model, instance)
    c = add_makespan_variable(model, instance)

    s, o = ({}, {})
    if flags["add_spectrum_non_overlap_constraints"] and idx.conflict_pairs:
        s, o = add_pair_variables(model, idx.conflict_pairs)

    var = PathLinkVariables(x=x, l=l, s=s, o=o, c=c)

    add_exactly_one_path(model, instance, var, idx)
    if flags["add_makespan_constraints"]:
        add_makespan(model, instance, var)
    if flags["add_spectrum_non_overlap_constraints"] and idx.conflict_pairs:
        add_share_activation_and_non_overlap(model, instance, var, idx)

    _set_objective(
        model,
        instance,
        var,
        idx,
        add_c=flags["add_spectrum_size_of"],
        add_len=flags["add_path_length_of"],
    )

    solver_type_str = _req_str(cfg, "solver.type")
    solver_type = _parse_solver_type(solver_type_str)
    show_solver_output = _req_bool(cfg, "solver.enable_output")
    params = _build_solve_params(cfg, emit_solver_output=True)
    capture_level = logging.INFO if show_solver_output else logging.DEBUG

    log.info(
        "Solving: solver=%s flags=%s show_output=%s",
        solver_type,
        flags,
        show_solver_output,
    )

    with ResourceMonitor() as mon:
        with capture_solver_output(
            log,
            enabled=True,
            level=capture_level,
            prefix="solver | ",
        ):
            result = mathopt.solve(model, solver_type, params=params)

    solution = _build_solution(
        instance,
        idx,
        var,
        result,
        has_primary_c=flags["add_spectrum_size_of"],
        logger=log,
    )
    solution.update(
        {
            "formulation": "path_link",
            "solver_type": solver_type_str.strip(),
            "solver_time_sec": _extract_solver_time_sec(result),
            **(mon.usage.as_dict() if mon.usage is not None else {}),
        }
    )

    log.info(
        "Solve done: reason=%s primary_obj=%s raw_obj=%s spectrum_size=%s wall_time=%.3fs",
        solution.get("termination_reason"),
        solution.get("objective_value"),
        solution.get("objective_raw_value"),
        solution.get("spectrum_size"),
        float(solution.get("solve_wall_time_sec") or 0.0),
    )
    return solution


def _extract_solver_time_sec(result: mathopt.SolveResult) -> Optional[float]:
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


def _validate_instance(instance: RsaInstance) -> None:
    """Fail fast on invalid instance."""
    if instance.spectrum_slots <= 0:
        raise ValueError("spectrum_slots must be positive.")
    if not instance.demands:
        raise ValueError("demands must be non-empty.")
    if instance.graph.num_nodes <= 0:
        raise ValueError("graph must have positive num_nodes.")
    if not instance.graph.arcs:
        raise ValueError("graph must have at least one arc.")


def _validate_cfg(cfg: Any) -> None:
    """Fail fast on missing config keys used by the mathematical core."""
    _req_str(cfg, "solver.type")
    _req_float(cfg, "solver.time_limit_sec")
    _req_int(cfg, "solver.threads")
    _req_float(cfg, "solver.relative_gap")
    _req_int(cfg, "solver.random_seed")
    _req_bool(cfg, "solver.enable_output")

    _req_bool(cfg, "model.add_spectrum_non_overlap_constraints")
    _req_bool(cfg, "model.add_makespan_constraints")
    _req_bool(cfg, "model.add_spectrum_size_of")
    _req_bool(cfg, "model.add_path_length_of")


def _read_model_flags(cfg: Any) -> Dict[str, bool]:
    """Read model flags from cfg.model deterministically."""
    keys = [
        "add_spectrum_non_overlap_constraints",
        "add_makespan_constraints",
        "add_spectrum_size_of",
        "add_path_length_of",
    ]
    return {k: _req_bool(cfg, f"model.{k}") for k in keys}


def _validate_flag_consistency(flags: Dict[str, bool]) -> None:
    """Validate objective/constraint consistency."""
    if flags["add_spectrum_size_of"] and not flags["add_makespan_constraints"]:
        raise ValueError(
            "Invalid config: model.add_spectrum_size_of=true requires model.add_makespan_constraints=true."
        )
    if not flags["add_spectrum_size_of"] and not flags["add_path_length_of"]:
        raise ValueError("At least one objective term must be enabled.")


def _set_objective(
    model: mathopt.Model,
    instance: RsaInstance,
    var: PathLinkVariables,
    idx: PathLinkIndex,
    *,
    add_c: bool,
    add_len: bool,
) -> None:
    """Set objective with lexicographic-safe weighted sum only when needed."""
    if add_c and add_len:
        max_len = max(
            (len(p.arc_idx) for ps in idx.demand_paths for p in ps), default=0
        )
        big_w = float(len(instance.demands) * max_len + 1)
        model.minimize(big_w * spectrum_size_term(var) + path_length_term(var, idx))
        return
    if add_c:
        model.minimize(spectrum_size_term(var))
        return
    model.minimize(path_length_term(var, idx))


def _parse_solver_type(name: str) -> mathopt.SolverType:
    """Parse solver type from string."""
    normalized = name.strip().upper()
    try:
        return getattr(mathopt.SolverType, normalized)
    except AttributeError as exc:
        raise ValueError(f"Unknown solver.type: {name!r}") from exc


def _build_solve_params(
    cfg: Any, *, emit_solver_output: bool
) -> mathopt.SolveParameters:
    """Build MathOpt SolveParameters from cfg.solver."""
    time_limit_sec = _req_float(cfg, "solver.time_limit_sec")
    threads = _req_int(cfg, "solver.threads")
    rel_gap = _req_float(cfg, "solver.relative_gap")
    random_seed = _req_int(cfg, "solver.random_seed")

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


def _build_solution(
    instance: RsaInstance,
    idx: PathLinkIndex,
    var: PathLinkVariables,
    result: mathopt.SolveResult,
    *,
    has_primary_c: bool,
    logger: logging.Logger,
) -> Dict[str, Any]:
    """Build a JSON-serializable solution dict."""
    reason = str(result.termination.reason)

    obj_raw: Optional[float]
    try:
        obj_raw = float(result.objective_value())
    except Exception:
        obj_raw = None

    try:
        values = result.variable_values()
    except ValueError:
        logger.info("No primal solution available (termination: %s).", reason)
        return _empty_solution(reason, obj_raw)

    if not values:
        return _empty_solution(reason, obj_raw)

    demands_out = [
        _build_demand_solution(instance, idx.demand_paths[d], d, var, values)
        for d in range(len(instance.demands))
    ]
    spectrum_size = _derive_spectrum_size(instance, demands_out)

    primary_obj = float(spectrum_size) if has_primary_c else obj_raw
    return {
        "termination_reason": reason,
        "objective_value": primary_obj,
        "objective_raw_value": obj_raw,
        "spectrum_size": spectrum_size,
        "demands": demands_out,
    }


def _derive_spectrum_size(
    instance: RsaInstance, demands_out: List[Dict[str, Any]]
) -> int:
    """Compute max(l_d + w_d) from extracted solution values."""
    if not demands_out:
        return 0
    max_end = 0
    for d in demands_out:
        l = int(d.get("left_slot", 0))
        w = int(d.get("width", 0))
        max_end = max(max_end, l + w)
    return min(max_end, int(instance.spectrum_slots))


def _empty_solution(reason: str, obj_raw: Optional[float]) -> Dict[str, Any]:
    """Return an empty solution dict for infeasible/no-solution cases."""
    return {
        "termination_reason": reason,
        "objective_value": None,
        "objective_raw_value": obj_raw,
        "spectrum_size": None,
        "demands": [],
    }


def _build_demand_solution(
    instance: RsaInstance,
    paths: Tuple[PathCandidate, ...],
    d: int,
    var: PathLinkVariables,
    values: Dict[mathopt.Variable, float],
) -> Dict[str, Any]:
    """Extract per-demand routing and spectrum decisions."""
    demand = instance.demands[d]
    l_val = int(round(values.get(var.l[d], 0.0)))

    chosen = _choose_path_index(d, len(paths), var, values)
    arcs = list(paths[chosen].arcs) if 0 <= chosen < len(paths) else []

    return {
        "id": demand.demand_id,
        "source": demand.source,
        "target": demand.target,
        "width": demand.width,
        "left_slot": l_val,
        "slots": list(range(l_val, l_val + demand.width)),
        "arcs": arcs,
    }


def _choose_path_index(
    d: int,
    num_paths: int,
    var: PathLinkVariables,
    values: Dict[mathopt.Variable, float],
) -> int:
    """Choose the selected path index by maximum x[d,p]."""
    best_p = 0
    best_v = -1.0
    for p in range(num_paths):
        v = float(values.get(var.x[(d, p)], 0.0))
        if v > best_v:
            best_v = v
            best_p = p
    return int(best_p)


def _walk_attr(cfg: Any, dotted: str) -> Any:
    """Walk attributes by dotted path."""
    cur: Any = cfg
    for part in dotted.split("."):
        if not hasattr(cur, part):
            raise ValueError(f"Missing required config key: {dotted}")
        cur = getattr(cur, part)
    return cur


def _req_str(cfg: Any, dotted: str) -> str:
    """Read a required string config key."""
    v = _walk_attr(cfg, dotted)
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"Config key must be a non-empty string: {dotted}")
    return v.strip()


def _req_bool(cfg: Any, dotted: str) -> bool:
    """Read a required boolean config key."""
    v = _walk_attr(cfg, dotted)
    if not isinstance(v, bool):
        raise ValueError(f"Config key must be a bool: {dotted}")
    return bool(v)


def _req_int(cfg: Any, dotted: str) -> int:
    """Read a required int config key."""
    v = _walk_attr(cfg, dotted)
    if not isinstance(v, int):
        raise ValueError(f"Config key must be an int: {dotted}")
    return int(v)


def _req_float(cfg: Any, dotted: str) -> float:
    """Read a required float config key."""
    v = _walk_attr(cfg, dotted)
    if not isinstance(v, (int, float)):
        raise ValueError(f"Config key must be a float: {dotted}")
    return float(v)
