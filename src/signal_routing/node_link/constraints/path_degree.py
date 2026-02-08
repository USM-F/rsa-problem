from __future__ import annotations

import logging

from ortools.math_opt.python import mathopt

from src.signal_routing.node_link.data.instance import RsaInstance
from src.signal_routing.node_link.variables import NodeLinkVariables

logger = logging.getLogger(__name__)


def add_path_degree_constraints(
    model: mathopt.Model, instance: RsaInstance, var: NodeLinkVariables
) -> None:
    """Add degree constraints to enforce simple paths (no branching/cycles)."""
    g = instance.graph
    count = 0
    for d, demand in enumerate(instance.demands):
        s = demand.source
        t = demand.target

        in_s = sum(var.y[(d, e)] for e in g.incoming[s])
        out_s = sum(var.y[(d, e)] for e in g.outgoing[s])
        model.add_linear_constraint(
            expr=in_s, lb=0.0, ub=0.0, name=f"deg_in_source_d{d}"
        )
        model.add_linear_constraint(
            expr=out_s, lb=1.0, ub=1.0, name=f"deg_out_source_d{d}"
        )

        in_t = sum(var.y[(d, e)] for e in g.incoming[t])
        out_t = sum(var.y[(d, e)] for e in g.outgoing[t])
        model.add_linear_constraint(
            expr=out_t, lb=0.0, ub=0.0, name=f"deg_out_target_d{d}"
        )
        model.add_linear_constraint(
            expr=in_t, lb=1.0, ub=1.0, name=f"deg_in_target_d{d}"
        )
        count += 4

        for v in range(1, g.num_nodes + 1):
            if v in (s, t):
                continue
            in_v = sum(var.y[(d, e)] for e in g.incoming[v])
            out_v = sum(var.y[(d, e)] for e in g.outgoing[v])
            model.add_linear_constraint(expr=in_v, ub=1.0, name=f"deg_in_d{d}_v{v}")
            model.add_linear_constraint(expr=out_v, ub=1.0, name=f"deg_out_d{d}_v{v}")
            count += 2

    logger.debug("Path degree constraints added: %d", count)
