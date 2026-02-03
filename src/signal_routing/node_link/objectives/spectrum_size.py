from __future__ import annotations

from ortools.math_opt.python import mathopt

from src.signal_routing.node_link.variables import NodeLinkVariables


def spectrum_size_term(var: NodeLinkVariables) -> mathopt.LinearExpression:
    """Primary objective term: minimize spectrum envelope c."""
    return var.c
