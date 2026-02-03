from __future__ import annotations

from ortools.math_opt.python import mathopt

from src.signal_routing.node_link.data.instance import RsaInstance
from src.signal_routing.node_link.variables import NodeLinkVariables


def add_non_overlap(
    model: mathopt.Model, instance: RsaInstance, var: NodeLinkVariables
) -> None:
    """Add arc-wise non-overlap constraints with Big-M activation."""
    num_d = len(instance.demands)
    num_e = len(instance.graph.arcs)
    m = float(instance.spectrum_slots)

    for e in range(num_e):
        for d1 in range(num_d):
            w1 = float(instance.demands[d1].width)
            y1 = var.y[(d1, e)]
            for d2 in range(d1 + 1, num_d):
                w2 = float(instance.demands[d2].width)
                y2 = var.y[(d2, e)]
                o = var.o[(d1, d2, e)]

                # Link ordering var to arc usage to reduce symmetry.
                model.add_linear_constraint(o <= y1, name=f"ord_link1_d{d1}_d{d2}_e{e}")
                model.add_linear_constraint(o <= y2, name=f"ord_link2_d{d1}_d{d2}_e{e}")

                relax = m * (2.0 - y1 - y2)

                model.add_linear_constraint(
                    var.l[d1] + w1 <= var.l[d2] + m * (1.0 - o) + relax,
                    name=f"noov_1_d{d1}_d{d2}_e{e}",
                )
                model.add_linear_constraint(
                    var.l[d2] + w2 <= var.l[d1] + m * o + relax,
                    name=f"noov_2_d{d1}_d{d2}_e{e}",
                )
