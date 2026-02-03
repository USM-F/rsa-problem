from __future__ import annotations

from ortools.math_opt.python import mathopt

from src.signal_routing.node_link.data.instance import RsaInstance
from src.signal_routing.node_link.variables import NodeLinkVariables


def add_makespan(
    model: mathopt.Model, instance: RsaInstance, var: NodeLinkVariables
) -> None:
    """Add c >= l[d] + w[d] constraints."""
    for d, demand in enumerate(instance.demands):
        model.add_linear_constraint(
            var.l[d] + float(demand.width) <= var.c,
            name=f"makespan_d{d}",
        )
