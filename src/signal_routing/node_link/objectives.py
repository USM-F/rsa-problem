"""Node-link objectives for the RSA MILP."""

from __future__ import annotations

from ortools.math_opt.python import mathopt

from src.signal_routing.node_link.variables import NodeLinkVariables


def spectrum_size_term(var: NodeLinkVariables) -> mathopt.LinearExpression:
    """Return the primary objective term (minimize spectrum envelope c)."""
    return var.c


def path_length_term(var: NodeLinkVariables) -> mathopt.LinearExpression:
    """Return the secondary objective term (minimize total used arcs)."""
    return sum(var.y.values())
