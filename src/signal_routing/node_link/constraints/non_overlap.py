from __future__ import annotations

import logging

from ortools.math_opt.python import mathopt

from src.signal_routing.node_link.data.instance import RsaInstance
from src.signal_routing.node_link.variables import NodeLinkVariables

logger = logging.getLogger(__name__)


def add_non_overlap(
    model: mathopt.Model, instance: RsaInstance, var: NodeLinkVariables
) -> None:
    """Add arc-wise non-overlap constraints with tightened Big-M activation."""
    num_d = len(instance.demands)
    num_e = len(instance.graph.arcs)
    f = float(instance.spectrum_slots)
    count = 0

    for e in range(num_e):
        for d1 in range(num_d):
            w1 = float(instance.demands[d1].width)
            ub1 = f - w1
            y1 = var.y[(d1, e)]
            for d2 in range(d1 + 1, num_d):
                w2 = float(instance.demands[d2].width)
                ub2 = f - w2
                y2 = var.y[(d2, e)]
                o = var.o[(d1, d2, e)]

                # Tightened Big-M values per constraint direction.
                # When o=1 and both use arc: l[d1] + w1 <= l[d2].
                # Relaxation needed: max(l[d1] + w1 - l[d2]) = ub1 + w1 - 0 = F.
                m_fwd = f
                # When o=0 and both use arc: l[d2] + w2 <= l[d1].
                # Relaxation needed: max(l[d2] + w2 - l[d1]) = ub2 + w2 - 0 = F.
                m_bwd = f

                # Relaxation for inactive arcs: 2*F suffices (y1+y2 <= 2).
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
