from __future__ import annotations

from ortools.math_opt.python import mathopt

from src.signal_routing.node_link.variables import NodeLinkVariables


def path_length_term(var: NodeLinkVariables) -> mathopt.LinearExpression:
    """Secondary objective term: minimize total used arcs to remove cycles and symmetry."""
    return sum(var.y.values())
