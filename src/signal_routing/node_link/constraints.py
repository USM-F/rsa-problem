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


def add_non_overlap(
    model: mathopt.Model, instance: RsaInstance, var: NodeLinkVariables
) -> None:
    """Add arc-wise non-overlap constraints with Big-M activation."""
    num_d = len(instance.demands)
    num_e = len(instance.graph.arcs)
    f = float(instance.spectrum_slots)
    count = 0

    for e in range(num_e):
        for d1 in range(num_d):
            w1 = float(instance.demands[d1].width)
            y1 = var.y[(d1, e)]
            for d2 in range(d1 + 1, num_d):
                w2 = float(instance.demands[d2].width)
                y2 = var.y[(d2, e)]
                o = var.o[(d1, d2, e)]

                m_fwd = f
                m_bwd = f

                model.add_linear_constraint(
                    var.l[d1] + w1
                    <= var.l[d2] + m_fwd * (1.0 - o) + f * (2.0 - y1 - y2),
                    name=f"noov_fwd_d{d1}_d{d2}_e{e}",
                )
                model.add_linear_constraint(
                    var.l[d2] + w2 <= var.l[d1] + m_bwd * o + f * (2.0 - y1 - y2),
                    name=f"noov_bwd_d{d1}_d{d2}_e{e}",
                )
                count += 2

    logger.debug("Non-overlap constraints added: %d", count)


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
