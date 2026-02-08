from __future__ import annotations

import logging

from ortools.math_opt.python import mathopt

from src.signal_routing.node_link.data.instance import RsaInstance
from src.signal_routing.node_link.variables import NodeLinkVariables

logger = logging.getLogger(__name__)


def add_flow_conservation(
    model: mathopt.Model, instance: RsaInstance, var: NodeLinkVariables
) -> None:
    """Add flow conservation equalities for each demand and node."""
    g = instance.graph
    count = 0
    for d, demand in enumerate(instance.demands):
        for v in range(1, g.num_nodes + 1):
            inflow = sum(var.y[(d, e)] for e in g.incoming[v])
            outflow = sum(var.y[(d, e)] for e in g.outgoing[v])

            rhs = -1.0 if v == demand.source else 1.0 if v == demand.target else 0.0
            model.add_linear_constraint(
                expr=inflow - outflow,
                lb=rhs,
                ub=rhs,
                name=f"flow_d{d}_v{v}",
            )
            count += 1
    logger.debug("Flow conservation constraints added: %d", count)
