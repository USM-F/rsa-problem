"""Path-link MILP model build/solve for RSA."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

from ortools.math_opt.python import mathopt

from src.helpers.config_access import (
    required_bool,
    required_float,
    required_int,
    required_str,
)
from src.helpers.resource_usage import ResourceMonitor
from src.helpers.solver_output_capture import capture_solver_output
from src.signal_routing.instance import RsaInstance
from src.signal_routing.path_link.constraints import (
    PathLinkIndex,
    add_exactly_one_path,
    add_makespan,
    add_share_activation_and_non_overlap,
    build_index,
)
from src.signal_routing.path_link.heuristics import build_greedy_incumbent
from src.signal_routing.path_link.objectives import path_length_term, spectrum_size_term
from src.signal_routing.path_link.paths import PathCandidate, generate_candidate_paths
from src.signal_routing.path_link.variables import (
    PathLinkVariables,
    add_pair_variables,
    add_path_choice_variables,
)
from src.signal_routing.solver_utils import (
    add_left_slot_variables,
    add_makespan_variable,
    build_solve_params,
    derive_spectrum_size,
    empty_solution,
    extract_solver_time_sec,
    parse_solver_type,
    validate_flag_consistency,
    validate_instance,
)

logger = logging.getLogger("rsa")


def solve_path_link(
    instance: RsaInstance, cfg: Any, logger: Optional[logging.Logger] = None
) -> Dict[str, Any]:
    """Build and solve the path-link RSA MILP and return a JSON-serializable solution."""
    log = logger or logging.getLogger("rsa")
    validate_instance(instance)
    _validate_cfg(cfg)

    flags = _read_model_flags(cfg)
    validate_flag_consistency(flags)

    demand_paths = generate_candidate_paths(instance, cfg, log=log)
    idx = build_index(instance, demand_paths)
    greedy_incumbent = build_greedy_incumbent(instance, demand_paths, log=log)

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
    log.info(
        "Conflict rows: share_lb=%d share_ub=%d non_overlap=%d greedy_ub=%s",
        idx.num_share_activation_rows,
        idx.num_share_upper_bound_rows,
        idx.num_non_overlap_rows,
        (
            str(greedy_incumbent.spectrum_size)
            if greedy_incumbent is not None
            else "N/A"
        ),
    )

    num_paths = {d: len(ps) for d, ps in enumerate(demand_paths)}
    x = add_path_choice_variables(model, len(instance.demands), num_paths)
    left_slot = add_left_slot_variables(model, instance)
    c = add_makespan_variable(model, instance)
    greedy_upper_bound = _apply_greedy_upper_bound(
        instance, left_slot, c, greedy_incumbent, logger=log
    )

    s, o = ({}, {})
    if flags["add_spectrum_non_overlap_constraints"] and idx.conflict_pairs:
        s, o = add_pair_variables(model, idx.conflict_pairs)

    var = PathLinkVariables(x=x, left_slot=left_slot, s=s, o=o, c=c)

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

    solver_type_str = required_str(cfg, "solver.type")
    solver_type = parse_solver_type(solver_type_str)
    show_solver_output = required_bool(cfg, "solver.enable_output")
    params = build_solve_params(cfg, emit_solver_output=show_solver_output)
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
            enabled=show_solver_output,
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
            "solver_time_sec": extract_solver_time_sec(result),
            "num_candidate_paths": sum(len(ps) for ps in demand_paths),
            "num_conflict_pairs": len(idx.conflict_pairs),
            "num_share_activation_rows": idx.num_share_activation_rows,
            "num_share_upper_bound_rows": idx.num_share_upper_bound_rows,
            "num_non_overlap_rows": idx.num_non_overlap_rows,
            "greedy_upper_bound": greedy_upper_bound,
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


def _validate_cfg(cfg: Any) -> None:
    """Fail fast on missing config keys used by the mathematical core."""
    required_str(cfg, "solver.type")
    required_float(cfg, "solver.time_limit_sec")
    required_int(cfg, "solver.threads")
    required_float(cfg, "solver.relative_gap")
    required_int(cfg, "solver.random_seed")
    required_bool(cfg, "solver.enable_output")

    required_bool(cfg, "model.add_spectrum_non_overlap_constraints")
    required_bool(cfg, "model.add_makespan_constraints")
    required_bool(cfg, "model.add_spectrum_size_of")
    required_bool(cfg, "model.add_path_length_of")


def _read_model_flags(cfg: Any) -> Dict[str, bool]:
    """Read model flags from cfg.model deterministically."""
    keys = [
        "add_spectrum_non_overlap_constraints",
        "add_makespan_constraints",
        "add_spectrum_size_of",
        "add_path_length_of",
    ]
    return {k: required_bool(cfg, f"model.{k}") for k in keys}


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
        return empty_solution(reason, obj_raw)

    if not values:
        return empty_solution(reason, obj_raw)

    demands_out = [
        _build_demand_solution(instance, idx.demand_paths[d], d, var, values)
        for d in range(len(instance.demands))
    ]
    spectrum_size = derive_spectrum_size(instance, demands_out)

    primary_obj = float(spectrum_size) if has_primary_c else obj_raw
    return {
        "termination_reason": reason,
        "objective_value": primary_obj,
        "objective_raw_value": obj_raw,
        "spectrum_size": spectrum_size,
        "demands": demands_out,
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
    left_slot_val = int(round(values.get(var.left_slot[d], 0.0)))

    chosen = _choose_path_index(d, len(paths), var, values)
    arcs = list(paths[chosen].arcs) if 0 <= chosen < len(paths) else []

    return {
        "id": demand.demand_id,
        "source": demand.source,
        "target": demand.target,
        "width": demand.width,
        "left_slot": left_slot_val,
        "slots": list(range(left_slot_val, left_slot_val + demand.width)),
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


def _apply_greedy_upper_bound(
    instance: RsaInstance,
    left_slot: Dict[int, mathopt.Variable],
    c: mathopt.Variable,
    greedy_incumbent: Optional[Any],
    *,
    logger: logging.Logger,
) -> Optional[int]:
    """Tighten c and l upper bounds from a feasible greedy incumbent."""
    if greedy_incumbent is None:
        logger.info("Greedy upper bound not applied.")
        return None

    upper_bound = int(greedy_incumbent.spectrum_size)
    c.upper_bound = min(float(c.upper_bound), float(upper_bound))
    for d, demand in enumerate(instance.demands):
        left_slot[d].upper_bound = min(
            float(left_slot[d].upper_bound), float(upper_bound - demand.width)
        )

    logger.info("Greedy upper bound applied: c<=%d", upper_bound)
    return upper_bound
