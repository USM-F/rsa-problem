from __future__ import annotations

from datetime import timedelta
from typing import Any, Dict, List, Tuple

import logging

from ortools.math_opt.python import mathopt

from src.signal_routing.node_link.constraints.flow_conservation import (
    add_flow_conservation,
)
from src.signal_routing.node_link.constraints.makespan import add_makespan
from src.signal_routing.node_link.constraints.non_overlap import add_non_overlap
from src.signal_routing.node_link.constraints.path_degree import (
    add_path_degree_constraints,
)
from src.signal_routing.node_link.data.instance import RsaInstance
from src.signal_routing.node_link.objectives.path_length import path_length_term
from src.signal_routing.node_link.objectives.spectrum_size import spectrum_size_term
from src.signal_routing.node_link.variables import NodeLinkVariables
from src.signal_routing.node_link.variables.flow import add_flow_variables
from src.signal_routing.node_link.variables.makespan import add_makespan_variable
from src.signal_routing.node_link.variables.ordering import add_ordering_variables
from src.signal_routing.node_link.variables.spectrum import add_left_slot_variables


def solve_node_link(
    instance: RsaInstance, cfg: Any, logger: logging.Logger
) -> Dict[str, Any]:
    """Build and solve the node-link RSA model, returning a JSON-serializable solution."""
    model, var = _build_model(instance, cfg, logger)
    result = _solve_model(model, cfg, logger)
    return _extract_solution(instance, var, result)


def _build_model(
    instance: RsaInstance, cfg: Any, logger: logging.Logger
) -> Tuple[mathopt.Model, NodeLinkVariables]:
    """Build the MathOpt model and return it with variables."""
    model = mathopt.Model(name="rsa_node_link")
    y = add_flow_variables(model, instance)
    l = add_left_slot_variables(model, instance)
    o = add_ordering_variables(model, instance)
    c = add_makespan_variable(model, instance)
    var = NodeLinkVariables(y=y, l=l, o=o, c=c)

    add_flow_conservation(model, instance, var)
    if bool(cfg.model.add_degree_constraints):
        add_path_degree_constraints(model, instance, var)
    add_non_overlap(model, instance, var)
    add_makespan(model, instance, var)

    big_w = len(instance.demands) * len(instance.graph.arcs) + 1
    obj = float(big_w) * spectrum_size_term(var) + path_length_term(var)
    model.minimize(obj)

    logger.debug(
        "Model built: |V|=%d |E|=%d |D|=%d vars=%d cons=%d",
        instance.graph.num_nodes,
        len(instance.graph.arcs),
        len(instance.demands),
        model.get_num_variables(),
        model.get_num_linear_constraints(),
    )
    return model, var


def _solve_model(
    model: mathopt.Model, cfg: Any, logger: logging.Logger
) -> mathopt.SolveResult:
    """Solve the model with configured backend."""
    solver_type = _parse_solver_type(str(cfg.solver.type))
    params = mathopt.SolveParameters(
        enable_output=bool(cfg.solver.enable_output),
        threads=int(cfg.solver.threads),
        random_seed=int(cfg.solver.random_seed),
        relative_gap_tolerance=float(cfg.solver.relative_gap),
        time_limit=timedelta(seconds=float(cfg.solver.time_limit_sec)),
    )

    msg_cb = _make_solver_msg_cb(logger) if bool(cfg.solver.enable_output) else None
    result = mathopt.solve(model, solver_type, params=params, msg_cb=msg_cb)

    if result.termination.reason not in (
        mathopt.TerminationReason.OPTIMAL,
        mathopt.TerminationReason.FEASIBLE,
    ):
        raise RuntimeError(f"Model failed to solve: {result.termination}")

    logger.debug("Solve termination: %s", result.termination)
    return result


def _parse_solver_type(name: str) -> mathopt.SolverType:
    """Parse solver type from string."""
    try:
        return getattr(mathopt.SolverType, name)
    except AttributeError as exc:
        raise ValueError(f"Unknown solver.type: {name!r}") from exc


def _make_solver_msg_cb(logger: logging.Logger):
    """Create a MathOpt message callback that logs to DEBUG."""

    def cb(messages):
        for msg in messages:
            logger.debug("[solver] %s", str(msg).rstrip())

    return cb


def _extract_solution(
    instance: RsaInstance, var: NodeLinkVariables, result: mathopt.SolveResult
) -> Dict[str, Any]:
    """Extract a JSON-serializable solution."""
    values = result.variable_values()
    arcs = instance.graph.arcs

    c_val = int(round(values[var.c]))
    demands_out: List[Dict[str, Any]] = []
    for d, demand in enumerate(instance.demands):
        l_val = int(round(values[var.l[d]]))
        used_e = [e for e in range(len(arcs)) if values[var.y[(d, e)]] > 0.5]
        used_arcs = [(arcs[e].tail, arcs[e].head) for e in used_e]
        path_nodes = _reconstruct_path(demand.source, demand.target, used_arcs)

        demands_out.append(
            {
                "id": demand.demand_id,
                "source": demand.source,
                "target": demand.target,
                "width": demand.width,
                "left_slot": l_val,
                "arcs": used_arcs,
                "path": path_nodes,
            }
        )

    return {
        "termination_reason": str(result.termination.reason),
        "objective_value": result.objective_value(),
        "spectrum_size": c_val,
        "demands": demands_out,
    }


def _reconstruct_path(
    source: int, target: int, used_arcs: List[Tuple[int, int]]
) -> List[int]:
    """Reconstruct a node path from selected arcs (fails fast if inconsistent)."""
    nxt: Dict[int, int] = {}
    for u, v in used_arcs:
        if u in nxt and nxt[u] != v:
            raise ValueError(f"Non-simple path: node {u} has multiple outgoing arcs.")
        nxt[u] = v

    path = [source]
    seen = {source}
    cur = source
    for _ in range(len(used_arcs) + 1):
        if cur == target:
            return path
        if cur not in nxt:
            raise ValueError("Selected arcs do not form an s->t path.")
        cur = nxt[cur]
        if cur in seen:
            raise ValueError("Cycle detected in selected arcs.")
        seen.add(cur)
        path.append(cur)

    raise ValueError("Path reconstruction exceeded expected length.")
