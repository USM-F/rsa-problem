"""Node-link MILP model build/solve for RSA."""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any, Dict, List, Optional, Tuple

from ortools.math_opt.python import mathopt

from src.helpers.resource_usage import ResourceMonitor
from src.helpers.solver_output_capture import capture_solver_output
from src.signal_routing.node_link.constraints import (
    add_flow_conservation,
    add_makespan,
    add_non_overlap,
    add_ordering_activation,
    add_path_degree_constraints,
)
from src.signal_routing.node_link.instance import Demand, RsaInstance
from src.signal_routing.node_link.objectives import path_length_term, spectrum_size_term
from src.signal_routing.node_link.variables import (
    NodeLinkVariables,
    add_flow_variables,
    add_left_slot_variables,
    add_makespan_variable,
    add_ordering_variables,
)


def solve_node_link(
    instance: RsaInstance, cfg: Any, logger: Optional[logging.Logger] = None
) -> Dict[str, Any]:
    """Build and solve the node-link RSA MILP and return a JSON-serializable solution."""
    log = logger or logging.getLogger("rsa")
    _validate_instance(instance)
    _validate_cfg(cfg)

    flags = _read_model_flags(cfg)
    _validate_flag_consistency(flags)

    model = mathopt.Model(name="rsa_node_link")

    log.info(
        "Building model: demands=%d nodes=%d arcs=%d slots=%d",
        len(instance.demands),
        instance.graph.num_nodes,
        len(instance.graph.arcs),
        instance.spectrum_slots,
    )

    var = NodeLinkVariables(
        y=add_flow_variables(model, instance),
        l=add_left_slot_variables(model, instance),
        o=(
            add_ordering_variables(model, instance)
            if flags["add_spectrum_non_overlap_constraints"]
            else {}
        ),
        c=add_makespan_variable(model, instance),
    )

    _add_constraints(model, instance, var, flags)
    _set_objective(
        model,
        instance,
        var,
        add_c=flags["add_spectrum_size_of"],
        add_len=flags["add_path_length_of"],
    )

    solver_type_str = _req_str(cfg, "solver.type")
    solver_type = _parse_solver_type(solver_type_str)

    show_solver_output = _req_bool(cfg, "solver.enable_output")
    params = _build_solve_params(cfg, emit_solver_output=True)
    capture_level = logging.INFO if show_solver_output else logging.DEBUG

    if not flags["add_path_length_of"] and not flags["add_degree_constraints"]:
        log.warning(
            "Config may allow cycles: add_path_length_of=false and add_degree_constraints=false."
        )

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
        var,
        result,
        has_primary_c=flags["add_spectrum_size_of"],
        logger=log,
    )
    solution.update(
        {
            "formulation": "node_link",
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

    _req_bool(cfg, "model.add_flow_conservation_constraints")
    _req_bool(cfg, "model.add_degree_constraints")
    _req_bool(cfg, "model.add_spectrum_non_overlap_constraints")
    _req_bool(cfg, "model.add_makespan_constraints")

    _req_bool(cfg, "model.add_spectrum_size_of")
    _req_bool(cfg, "model.add_path_length_of")


def _read_model_flags(cfg: Any) -> Dict[str, bool]:
    """Read model flags from cfg.model deterministically."""
    keys = [
        "add_flow_conservation_constraints",
        "add_degree_constraints",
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


def _add_constraints(
    model: mathopt.Model,
    instance: RsaInstance,
    var: NodeLinkVariables,
    flags: Dict[str, bool],
) -> None:
    """Add constraints based on flags."""
    if flags["add_flow_conservation_constraints"]:
        add_flow_conservation(model, instance, var)
    if flags["add_degree_constraints"]:
        add_path_degree_constraints(model, instance, var)
    if flags["add_makespan_constraints"]:
        add_makespan(model, instance, var)
    if flags["add_spectrum_non_overlap_constraints"]:
        add_ordering_activation(model, instance, var)
        add_non_overlap(model, instance, var)


def _set_objective(
    model: mathopt.Model,
    instance: RsaInstance,
    var: NodeLinkVariables,
    *,
    add_c: bool,
    add_len: bool,
) -> None:
    """Set objective with lexicographic-safe weighted sum only when needed."""
    if add_c and add_len:
        big_w = float(len(instance.demands) * len(instance.graph.arcs) + 1)
        model.minimize(big_w * spectrum_size_term(var) + path_length_term(var))
        return
    if add_c:
        model.minimize(spectrum_size_term(var))
        return
    model.minimize(path_length_term(var))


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
    var: NodeLinkVariables,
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
        _build_demand_solution(instance, d, var, values, logger)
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
    d: int,
    var: NodeLinkVariables,
    values: Dict[mathopt.Variable, float],
    logger: logging.Logger,
) -> Dict[str, Any]:
    """Extract per-demand routing and spectrum decisions."""
    demand = instance.demands[d]
    l_val = int(round(values.get(var.l[d], 0.0)))

    used_arcs_idx = [
        e
        for e in range(len(instance.graph.arcs))
        if values.get(var.y[(d, e)], 0.0) > 0.5
    ]
    arcs = _order_arcs_as_path(instance, demand, used_arcs_idx, logger)

    return {
        "id": demand.demand_id,
        "source": demand.source,
        "target": demand.target,
        "width": demand.width,
        "left_slot": l_val,
        "slots": list(range(l_val, l_val + demand.width)),
        "arcs": arcs,
    }


def _order_arcs_as_path(
    instance: RsaInstance,
    demand: Demand,
    used_arcs_idx: List[int],
    logger: logging.Logger,
) -> List[Tuple[int, int]]:
    """Order used arcs into an s->t path when possible."""
    if not used_arcs_idx:
        return []

    outgoing: Dict[int, List[int]] = {}
    for e in used_arcs_idx:
        a = instance.graph.arcs[e]
        outgoing.setdefault(a.tail, []).append(a.head)

    if any(len(v) > 1 for v in outgoing.values()):
        logger.debug(
            "Branching detected for demand=%s; returning unordered arcs.",
            demand.demand_id,
        )
        return [
            (instance.graph.arcs[e].tail, instance.graph.arcs[e].head)
            for e in used_arcs_idx
        ]

    path: List[Tuple[int, int]] = []
    cur = demand.source
    visited = {cur}
    for _ in range(instance.graph.num_nodes + 1):
        nxt_list = outgoing.get(cur, [])
        if not nxt_list:
            break
        nxt = nxt_list[0]
        path.append((cur, nxt))
        cur = nxt
        if cur == demand.target:
            return path
        if cur in visited:
            logger.debug(
                "Cycle detected for demand=%s; returning unordered arcs.",
                demand.demand_id,
            )
            break
        visited.add(cur)

    return [
        (instance.graph.arcs[e].tail, instance.graph.arcs[e].head)
        for e in used_arcs_idx
    ]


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
