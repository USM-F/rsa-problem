"""Node-link constraints for the RSA MILP."""

from __future__ import annotations

import logging

from ortools.math_opt.python import mathopt

from src.signal_routing.node_link.instance import RsaInstance
from src.signal_routing.node_link.variables import NodeLinkVariables

logger = logging.getLogger("rsa")


def add_flow_conservation(
    model: mathopt.Model, instance: RsaInstance, var: NodeLinkVariables
) -> None:
    """Add flow conservation equalities for each demand and node."""
    g = instance.graph
    y = var.y
    count = 0
    for d, demand in enumerate(instance.demands):
        s = demand.source
        t = demand.target
        for v in range(1, g.num_nodes + 1):
            inflow = sum(y[(d, e)] for e in g.incoming[v])
            outflow = sum(y[(d, e)] for e in g.outgoing[v])
            rhs = -1.0 if v == s else 1.0 if v == t else 0.0
            model.add_linear_constraint(
                expr=inflow - outflow,
                lb=rhs,
                ub=rhs,
                name=f"flow_d{d}_v{v}",
            )
            count += 1
    logger.debug("Flow conservation constraints added: %d", count)


def add_makespan(
    model: mathopt.Model, instance: RsaInstance, var: NodeLinkVariables
) -> None:
    """Add c >= l[d] + w[d] constraints."""
    for d, demand in enumerate(instance.demands):
        model.add_linear_constraint(
            var.l[d] + float(demand.width) <= var.c,
            name=f"makespan_d{d}",
        )
    logger.debug("Makespan constraints added: %d", len(instance.demands))


def add_ordering_activation(
    model: mathopt.Model, instance: RsaInstance, var: NodeLinkVariables
) -> None:
    """Link ordering binaries to arc usage to reduce free symmetry."""
    num_d = len(instance.demands)
    num_e = len(instance.graph.arcs)
    y = var.y
    o = var.o
    count = 0

    for e in range(num_e):
        for d1 in range(num_d):
            y1 = y[(d1, e)]
            for d2 in range(d1 + 1, num_d):
                y2 = y[(d2, e)]
                od = o[(d1, d2, e)]
                model.add_linear_constraint(od <= y1)
                model.add_linear_constraint(od <= y2)
                count += 2

    logger.debug("Ordering activation constraints added: %d", count)


def add_non_overlap(
    model: mathopt.Model, instance: RsaInstance, var: NodeLinkVariables
) -> None:
    """Add arc-wise non-overlap constraints with Big-M activation."""
    num_d = len(instance.demands)
    num_e = len(instance.graph.arcs)
    f = float(instance.spectrum_slots)
    y = var.y
    l = var.l
    o = var.o
    widths = [float(d.width) for d in instance.demands]
    count = 0

    for e in range(num_e):
        for d1 in range(num_d):
            w1 = widths[d1]
            y1 = y[(d1, e)]
            for d2 in range(d1 + 1, num_d):
                w2 = widths[d2]
                y2 = y[(d2, e)]
                od = o[(d1, d2, e)]

                model.add_linear_constraint(
                    l[d1] + w1 <= l[d2] + f * (1.0 - od) + f * (2.0 - y1 - y2),
                    name=f"noov_fwd_d{d1}_d{d2}_e{e}",
                )
                model.add_linear_constraint(
                    l[d2] + w2 <= l[d1] + f * od + f * (2.0 - y1 - y2),
                    name=f"noov_bwd_d{d1}_d{d2}_e{e}",
                )
                count += 2

    logger.debug("Non-overlap constraints added: %d", count)


def add_path_degree_constraints(
    model: mathopt.Model, instance: RsaInstance, var: NodeLinkVariables
) -> None:
    """Add degree constraints to enforce simple paths (no branching/cycles)."""
    g = instance.graph
    y = var.y
    count = 0
    for d, demand in enumerate(instance.demands):
        s = demand.source
        t = demand.target

        in_s = sum(y[(d, e)] for e in g.incoming[s])
        out_s = sum(y[(d, e)] for e in g.outgoing[s])
        model.add_linear_constraint(
            expr=in_s, lb=0.0, ub=0.0, name=f"deg_in_source_d{d}"
        )
        model.add_linear_constraint(
            expr=out_s, lb=1.0, ub=1.0, name=f"deg_out_source_d{d}"
        )

        in_t = sum(y[(d, e)] for e in g.incoming[t])
        out_t = sum(y[(d, e)] for e in g.outgoing[t])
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
            in_v = sum(y[(d, e)] for e in g.incoming[v])
            out_v = sum(y[(d, e)] for e in g.outgoing[v])
            model.add_linear_constraint(expr=in_v, ub=1.0, name=f"deg_in_d{d}_v{v}")
            model.add_linear_constraint(expr=out_v, ub=1.0, name=f"deg_out_d{d}_v{v}")
            count += 2

    logger.debug("Path degree constraints added: %d", count)
