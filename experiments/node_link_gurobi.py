"""Build node-link RSA model via src/signal_routing/node_link, convert to gurobipy,
export LP/MPS, and solve with Gurobi.

Uses the same config format as the main pipeline (config/node_link/config.yaml).
Saves results into runs/ with full benchmark metadata for solver comparison.

Usage examples:
    # Solve using config (reads graph/request from io.* keys)
    python -m experiments.node_link_gurobi \
        --config config/node_link/config.yaml --solve

    # Override instance and solver params
    python -m experiments.node_link_gurobi \
        --config config/node_link/config.yaml --solve \
        --override io.graph_name=NSFNET_graph.txt \
                   io.request_name=NSFNET_10_20.txt \
                   solver.time_limit_sec=300 \
                   solver.relative_gap=0.0 \
                   solver.gurobi.method=-1 \
                   solver.gurobi.mip_focus=0

    # Shorthand overrides
    python -m experiments.node_link_gurobi \
        --config config/node_link/config.yaml \
        --graph NSFNET_graph.txt --request NSFNET_10_20.txt \
        --solve --time-limit 300 --mip-gap 0.0

    # Export model without solving
    python -m experiments.node_link_gurobi \
        --config config/node_link/config.yaml \
        --graph NSFNET_graph.txt --request NSFNET_10_20.txt \
        --export-lp --export-mps

    # Batch: solve all request files for a graph
    python -m experiments.node_link_gurobi \
        --config config/node_link/config.yaml \
        --graph NSFNET_graph.txt \
        --request-dir experiments/data/request_data --prefix NSFNET \
        --solve

    # Solve a previously exported model file
    python -m experiments.node_link_gurobi \
        --solve-file runs/20260228_node_link_gurobi/model.lp
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gurobipy as gp
from gurobipy import GRB
from omegaconf import DictConfig, OmegaConf
from ortools.math_opt.python import mathopt

from src.helpers.config_access import (
    required_bool,
    required_float,
    required_int,
    resolve_from_base,
)
from src.helpers.default_config import default_config
from src.helpers.instance_io import load_instance
from src.helpers.resource_usage import ResourceMonitor
from src.helpers.run_manager import (
    copy_input_file,
    create_run_dir,
    save_resolved_config,
)
from src.helpers.solution_io import write_solution_txt
from src.signal_routing.instance import Demand, RsaInstance
from src.signal_routing.node_link.constraints import (
    add_flow_conservation,
    add_makespan,
    add_non_overlap,
    add_path_degree_constraints,
)
from src.signal_routing.node_link.objectives import path_length_term, spectrum_size_term
from src.signal_routing.node_link.variables import (
    NodeLinkVariables,
    add_flow_variables,
    add_ordering_variables,
)
from src.signal_routing.solver_utils import (
    add_left_slot_variables,
    add_makespan_variable,
    validate_flag_consistency,
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

_MODEL_FLAG_KEYS = [
    "add_flow_conservation_constraints",
    "add_degree_constraints",
    "add_spectrum_non_overlap_constraints",
    "add_makespan_constraints",
    "add_spectrum_size_of",
    "add_path_length_of",
]


def load_cfg(
    config_path: Optional[Path] = None,
    cli_overrides: Optional[List[str]] = None,
) -> DictConfig:
    """Load config: defaults -> YAML file -> CLI overrides."""
    cfg = default_config()
    if config_path is not None:
        loaded = OmegaConf.load(config_path)
        cfg = OmegaConf.merge(cfg, loaded)
    if cli_overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(cli_overrides))
    return cfg


def read_model_flags(cfg: DictConfig) -> Dict[str, bool]:
    """Read model flags from config."""
    return {k: required_bool(cfg, f"model.{k}") for k in _MODEL_FLAG_KEYS}


# ---------------------------------------------------------------------------
# Build model via existing node-link code
# ---------------------------------------------------------------------------


def build_mathopt_model(
    instance: RsaInstance,
    cfg: DictConfig,
) -> Tuple[mathopt.Model, NodeLinkVariables]:
    """Build the node-link RSA model using src/signal_routing/node_link.

    Respects model.* config flags for constraints and objectives.
    """
    flags = read_model_flags(cfg)
    validate_flag_consistency(flags)

    model = mathopt.Model(name="rsa_node_link")

    var = NodeLinkVariables(
        y=add_flow_variables(model, instance),
        l=add_left_slot_variables(model, instance),
        o=(
            add_ordering_variables(model, instance)
            if flags["add_spectrum_non_overlap_constraints"]
            else {}
        ),
        c=add_makespan_variable(model, instance),
    )

    if flags["add_flow_conservation_constraints"]:
        add_flow_conservation(model, instance, var)
    if flags["add_degree_constraints"]:
        add_path_degree_constraints(model, instance, var)
    if flags["add_makespan_constraints"]:
        add_makespan(model, instance, var)
    if flags["add_spectrum_non_overlap_constraints"]:
        add_non_overlap(model, instance, var)

    add_c = flags["add_spectrum_size_of"]
    add_len = flags["add_path_length_of"]
    if add_c and add_len:
        big_w = float(len(instance.demands) * len(instance.graph.arcs) + 1)
        model.minimize(big_w * spectrum_size_term(var) + path_length_term(var))
    elif add_c:
        model.minimize(spectrum_size_term(var))
    else:
        model.minimize(path_length_term(var))

    return model, var


# ---------------------------------------------------------------------------
# MathOpt -> gurobipy conversion via proto
# ---------------------------------------------------------------------------


def mathopt_to_gurobipy(
    mathopt_model: mathopt.Model,
) -> Tuple[gp.Model, Dict[int, gp.Var]]:
    """Convert a MathOpt model to a gurobipy model via proto export.

    Returns (grb_model, var_map) where var_map maps mathopt variable id
    to the corresponding gurobipy variable.
    """
    proto = mathopt_model.export_model()
    grb = gp.Model(proto.name)

    var_map: Dict[int, gp.Var] = {}
    for i, var_id in enumerate(proto.variables.ids):
        lb = proto.variables.lower_bounds[i]
        ub = proto.variables.upper_bounds[i]
        is_int = proto.variables.integers[i]
        name = proto.variables.names[i]

        if is_int:
            vtype = GRB.BINARY if lb == 0.0 and ub == 1.0 else GRB.INTEGER
        else:
            vtype = GRB.CONTINUOUS

        grb_lb = -GRB.INFINITY if not math.isfinite(lb) else lb
        grb_ub = GRB.INFINITY if not math.isfinite(ub) else ub
        var_map[var_id] = grb.addVar(lb=grb_lb, ub=grb_ub, vtype=vtype, name=name)

    grb.update()

    constr_coeffs: Dict[int, List[Tuple[int, float]]] = {}
    for row_id, col_id, coeff in zip(
        proto.linear_constraint_matrix.row_ids,
        proto.linear_constraint_matrix.column_ids,
        proto.linear_constraint_matrix.coefficients,
    ):
        constr_coeffs.setdefault(row_id, []).append((col_id, coeff))

    for i, constr_id in enumerate(proto.linear_constraints.ids):
        lb = proto.linear_constraints.lower_bounds[i]
        ub = proto.linear_constraints.upper_bounds[i]
        name = proto.linear_constraints.names[i]

        expr = gp.LinExpr()
        for vid, coeff in constr_coeffs.get(constr_id, []):
            expr.addTerms(coeff, var_map[vid])

        has_lb = math.isfinite(lb)
        has_ub = math.isfinite(ub)

        if has_lb and has_ub:
            if lb == ub:
                grb.addConstr(expr == lb, name=name)
            else:
                grb.addConstr(expr >= lb, name=f"{name}_lb")
                grb.addConstr(expr <= ub, name=f"{name}_ub")
        elif has_lb:
            grb.addConstr(expr >= lb, name=name)
        elif has_ub:
            grb.addConstr(expr <= ub, name=name)

    obj = gp.LinExpr(proto.objective.offset)
    for var_id, coeff in zip(
        proto.objective.linear_coefficients.ids,
        proto.objective.linear_coefficients.values,
    ):
        obj.addTerms(coeff, var_map[var_id])

    sense = GRB.MAXIMIZE if proto.objective.maximize else GRB.MINIMIZE
    grb.setObjective(obj, sense)

    # Finalize internal structures so model stats/export are correct.
    grb.update()

    return grb, var_map


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def export_model(model: gp.Model, path: Path, fmt: str = "lp") -> Path:
    """Write model to LP or MPS file."""
    path = path.with_suffix(f".{fmt}")
    path.parent.mkdir(parents=True, exist_ok=True)
    model.write(str(path))
    print(f"  Exported {fmt.upper()}: {path}")
    return path


# ---------------------------------------------------------------------------
# Solve
# ---------------------------------------------------------------------------

_GRB_TO_TERMINATION = {
    GRB.OPTIMAL: "TerminationReason.OPTIMAL",
    GRB.INFEASIBLE: "TerminationReason.INFEASIBLE",
    GRB.INF_OR_UNBD: "TerminationReason.INFEASIBLE",
    GRB.UNBOUNDED: "TerminationReason.UNBOUNDED",
    GRB.TIME_LIMIT: "TerminationReason.FEASIBLE",
    GRB.SOLUTION_LIMIT: "TerminationReason.FEASIBLE",
    GRB.NODE_LIMIT: "TerminationReason.FEASIBLE",
    GRB.ITERATION_LIMIT: "TerminationReason.FEASIBLE",
    GRB.SUBOPTIMAL: "TerminationReason.FEASIBLE",
}


def solve_grb_model(
    model: gp.Model,
    cfg: DictConfig,
) -> Dict[str, Any]:
    """Solve a gurobipy model using params from config."""
    time_limit = required_float(cfg, "solver.time_limit_sec")
    mip_gap = required_float(cfg, "solver.relative_gap")
    threads = required_int(cfg, "solver.threads")

    # Optional extra Gurobi parameters.
    # These keys are not part of the base config, but can be supplied via
    # YAML or `--override solver.gurobi.<param>=...`.
    grb_params: Dict[str, Any] = {}
    for key in (
        "method",
        "mip_focus",
        "presolve",
        "cuts",
        "heuristics",
        "concurrent_mip",
        "output_flag",
        "seed",
        "no_rel_heur_time",
        "symmetry",
    ):
        val = OmegaConf.select(cfg, f"solver.gurobi.{key}", default=None)
        if val is not None:
            grb_params[key] = val

    if time_limit > 0:
        model.Params.TimeLimit = time_limit
    model.Params.MIPGap = mip_gap
    if threads > 0:
        model.Params.Threads = threads

    # Apply optional params when provided.
    # Gurobi expects specific param names/casing.
    if "method" in grb_params:
        model.Params.Method = int(grb_params["method"])

    # Prefer top-level solver.mip_focus if set; allow override by solver.gurobi.mip_focus.
    mip_focus = OmegaConf.select(cfg, "solver.mip_focus", default=None)
    if mip_focus is not None:
        model.Params.MIPFocus = int(mip_focus)
    if "mip_focus" in grb_params:
        model.Params.MIPFocus = int(grb_params["mip_focus"])

    if "presolve" in grb_params:
        model.Params.Presolve = int(grb_params["presolve"])

    # Prefer top-level solver.cuts if set; allow override by solver.gurobi.cuts.
    cuts = OmegaConf.select(cfg, "solver.cuts", default=None)
    if cuts is not None:
        model.Params.Cuts = int(cuts)
    if "cuts" in grb_params:
        model.Params.Cuts = int(grb_params["cuts"])

    # Prefer top-level solver.heuristics if set; allow override by solver.gurobi.heuristics.
    heuristics = OmegaConf.select(cfg, "solver.heuristics", default=None)
    if heuristics is not None:
        model.Params.Heuristics = float(heuristics)
    if "heuristics" in grb_params:
        model.Params.Heuristics = float(grb_params["heuristics"])

    if "concurrent_mip" in grb_params:
        model.Params.ConcurrentMIP = int(grb_params["concurrent_mip"])
    if "output_flag" in grb_params:
        model.Params.OutputFlag = int(grb_params["output_flag"])

    # Prefer top-level solver.symmetry if set; allow override by solver.gurobi.symmetry.
    symmetry = OmegaConf.select(cfg, "solver.symmetry", default=None)
    if symmetry is not None:
        model.Params.Symmetry = int(symmetry)
    if "symmetry" in grb_params:
        model.Params.Symmetry = int(grb_params["symmetry"])
    # Prefer top-level solver.no_rel_heur_time if set; allow override by solver.gurobi.no_rel_heur_time.
    no_rel_heur_time = OmegaConf.select(cfg, "solver.no_rel_heur_time", default=None)
    if no_rel_heur_time is not None:
        model.Params.NoRelHeurTime = float(no_rel_heur_time)
    if "no_rel_heur_time" in grb_params:
        model.Params.NoRelHeurTime = float(grb_params["no_rel_heur_time"])

    # Prefer the top-level solver.random_seed if set; allow override by solver.gurobi.seed.
    seed = OmegaConf.select(cfg, "solver.random_seed", default=None)
    if seed is not None:
        try:
            model.Params.Seed = int(seed)
        except Exception:
            pass
    if "seed" in grb_params:
        model.Params.Seed = int(grb_params["seed"])

    with ResourceMonitor() as mon:
        model.optimize()

    status = model.Status
    termination = _GRB_TO_TERMINATION.get(status, "TerminationReason.OTHER_ERROR")
    if (
        status
        in (
            GRB.TIME_LIMIT,
            GRB.SOLUTION_LIMIT,
            GRB.NODE_LIMIT,
            GRB.ITERATION_LIMIT,
            GRB.SUBOPTIMAL,
        )
        and model.SolCount == 0
    ):
        termination = "TerminationReason.NO_SOLUTION_FOUND"

    result: Dict[str, Any] = {
        "formulation": "node_link",
        "solver_type": "GUROBI",
        "termination_reason": termination,
        "objective_value": None,
        "objective_raw_value": None,
        "spectrum_size": None,
        "solver_time_sec": model.Runtime,
        "demands": [],
        "gurobi_status": _status_name(status),
        "obj_bound": None,
        "mip_gap": None,
        "solution_method": None,
        "gurobi": {
            "params": {
                "TimeLimit": float(model.Params.TimeLimit)
                if hasattr(model.Params, "TimeLimit")
                else None,
                "MIPGap": float(model.Params.MIPGap)
                if hasattr(model.Params, "MIPGap")
                else None,
                "Threads": int(model.Params.Threads)
                if hasattr(model.Params, "Threads")
                else None,
                "Method": int(model.Params.Method)
                if hasattr(model.Params, "Method")
                else None,
                "MIPFocus": int(model.Params.MIPFocus)
                if hasattr(model.Params, "MIPFocus")
                else None,
                "Presolve": int(model.Params.Presolve)
                if hasattr(model.Params, "Presolve")
                else None,
                "Cuts": int(model.Params.Cuts)
                if hasattr(model.Params, "Cuts")
                else None,
                "Heuristics": float(model.Params.Heuristics)
                if hasattr(model.Params, "Heuristics")
                else None,
                "ConcurrentMIP": int(model.Params.ConcurrentMIP)
                if hasattr(model.Params, "ConcurrentMIP")
                else None,
                "OutputFlag": int(model.Params.OutputFlag)
                if hasattr(model.Params, "OutputFlag")
                else None,
                "Seed": int(model.Params.Seed)
                if hasattr(model.Params, "Seed")
                else None,
                "NoRelHeurTime": float(model.Params.NoRelHeurTime)
                if hasattr(model.Params, "NoRelHeurTime")
                else None,
                "Symmetry": int(model.Params.Symmetry)
                if hasattr(model.Params, "Symmetry")
                else None,
            },
            "stats": {
                "sol_count": int(getattr(model, "SolCount", 0)),
                "node_count": float(getattr(model, "NodeCount", 0.0)),
                "iter_count": float(getattr(model, "IterCount", 0.0)),
                "bar_iter_count": float(getattr(model, "BarIterCount", 0.0)),
            },
            "model": {
                "num_vars": int(getattr(model, "NumVars", 0)),
                "num_constrs": int(getattr(model, "NumConstrs", 0)),
                "num_int_vars": int(getattr(model, "NumIntVars", 0)),
                "num_bin_vars": int(getattr(model, "NumBinVars", 0)),
                "num_nz": int(getattr(model, "NumNZs", 0)),
            },
        },
    }

    if mon.usage is not None:
        result.update(mon.usage.as_dict())

    if model.SolCount == 0:
        print(f"  No solution found (status={result['gurobi_status']})")
        return result

    result["objective_raw_value"] = model.ObjVal
    result["obj_bound"] = model.ObjBound
    try:
        result["mip_gap"] = model.MIPGap
    except Exception:
        pass

    # A human-friendly tag for how the run was solved.
    # For MIPs, Method governs the root relaxation algorithm.
    try:
        is_mip = (
            bool(getattr(model, "IsMIP", 0)) or int(getattr(model, "NumIntVars", 0)) > 0
        )
    except Exception:
        is_mip = int(getattr(model, "NumIntVars", 0)) > 0
    method = None
    try:
        method = int(model.Params.Method)
    except Exception:
        pass

    if is_mip:
        result["solution_method"] = (
            f"MIP(root_method={method})" if method is not None else "MIP"
        )
    else:
        result["solution_method"] = (
            f"LP(method={method})" if method is not None else "LP"
        )

    return result


def solve_file(path: Path, cfg: DictConfig) -> Dict[str, Any]:
    """Load and solve a previously exported LP/MPS file."""
    model = gp.read(str(path))
    return solve_grb_model(model, cfg)


# ---------------------------------------------------------------------------
# Solution extraction
# ---------------------------------------------------------------------------


def extract_solution(
    instance: RsaInstance,
    nl_var: NodeLinkVariables,
    var_map: Dict[int, gp.Var],
    *,
    has_primary_c: bool,
) -> Dict[str, Any]:
    """Extract per-demand routing and spectrum from solved gurobipy variables."""
    spectrum_size = int(round(var_map[nl_var.c.id].X))

    demands_out = []
    for d, demand in enumerate(instance.demands):
        l_val = int(round(var_map[nl_var.l[d].id].X))

        used_arcs_idx = [
            e
            for e in range(len(instance.graph.arcs))
            if var_map[nl_var.y[(d, e)].id].X > 0.5
        ]
        arcs = _order_arcs_as_path(instance, demand, used_arcs_idx)

        demands_out.append(
            {
                "id": demand.demand_id,
                "source": demand.source,
                "target": demand.target,
                "width": demand.width,
                "left_slot": l_val,
                "slots": list(range(l_val, l_val + demand.width)),
                "arcs": arcs,
            }
        )

    primary_obj = float(spectrum_size) if has_primary_c else None
    return {
        "objective_value": primary_obj,
        "spectrum_size": spectrum_size,
        "demands": demands_out,
    }


def _order_arcs_as_path(
    instance: RsaInstance, demand: Demand, used_arcs_idx: List[int]
) -> List[Tuple[int, int]]:
    """Order used arcs into an s->t path."""
    if not used_arcs_idx:
        return []

    g = instance.graph
    outgoing: Dict[int, int] = {}
    for e in used_arcs_idx:
        a = g.arcs[e]
        outgoing[a.tail] = a.head

    path = []
    cur = demand.source
    for _ in range(len(used_arcs_idx) + 1):
        nxt = outgoing.get(cur)
        if nxt is None:
            break
        path.append((cur, nxt))
        cur = nxt
        if cur == demand.target:
            break

    return path


def _status_name(status: int) -> str:
    """Map Gurobi status code to name."""
    names = {
        1: "LOADED",
        2: "OPTIMAL",
        3: "INFEASIBLE",
        4: "INF_OR_UNBD",
        5: "UNBOUNDED",
        6: "CUTOFF",
        7: "ITERATION_LIMIT",
        8: "NODE_LIMIT",
        9: "TIME_LIMIT",
        10: "SOLUTION_LIMIT",
        11: "INTERRUPTED",
        12: "NUMERIC",
        13: "SUBOPTIMAL",
    }
    return names.get(status, f"UNKNOWN({status})")


# ---------------------------------------------------------------------------
# Solution JSON I/O
# ---------------------------------------------------------------------------


def write_solution_json(solution: Dict[str, Any], path: Path) -> None:
    """Write solution as JSON for programmatic comparison."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = dict(solution)
    serializable["demands"] = [
        {**d, "arcs": [list(a) for a in d.get("arcs", [])]}
        for d in solution.get("demands", [])
    ]
    with open(path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"  Solution JSON: {path}")


# ---------------------------------------------------------------------------
# IO resolution
# ---------------------------------------------------------------------------


def resolve_io_paths(cfg: DictConfig, base_dir: Path) -> Tuple[Path, Path]:
    """Resolve graph and request paths from cfg.io."""
    graphs_dir_raw = str(OmegaConf.select(cfg, "io.graphs_dir", default=""))
    requests_dir_raw = str(OmegaConf.select(cfg, "io.requests_dir", default=""))
    graph_name = str(OmegaConf.select(cfg, "io.graph_name", default=""))
    request_name = str(OmegaConf.select(cfg, "io.request_name", default=""))

    if not graph_name or not request_name:
        raise ValueError(
            "io.graph_name and io.request_name must be set in config or via overrides"
        )

    graphs_dir = (
        resolve_from_base(base_dir, graphs_dir_raw) if graphs_dir_raw else base_dir
    )
    requests_dir = (
        resolve_from_base(base_dir, requests_dir_raw) if requests_dir_raw else base_dir
    )

    graph_path = (graphs_dir / graph_name).resolve()
    request_path = (requests_dir / request_name).resolve()

    if not graph_path.exists():
        raise FileNotFoundError(f"Graph file not found: {graph_path}")
    if not request_path.exists():
        raise FileNotFoundError(f"Request file not found: {request_path}")

    return graph_path, request_path


# ---------------------------------------------------------------------------
# High-level runners
# ---------------------------------------------------------------------------


def run_single(
    cfg: DictConfig,
    *,
    graph_path: Path,
    request_path: Path,
    do_solve: bool = True,
    export_lp: bool = False,
    export_mps: bool = False,
) -> Optional[Dict[str, Any]]:
    """Build model for one instance, optionally export and/or solve.

    Creates a run directory under runs/ with config, solution, and model files.
    """
    instance, resolved_graph_path = load_instance(request_path, graph_path)

    tag = f"node_link_gurobi_{request_path.stem}"
    runs_root = Path(str(OmegaConf.select(cfg, "run.root_dir", default="runs")))
    run_mode = str(OmegaConf.select(cfg, "run.mode", default="new"))
    run_dir = create_run_dir(runs_root, run_mode, tag)

    print(f"\n{'=' * 60}")
    print(f"Instance: {request_path.stem}")
    print(f"  Run dir: {run_dir}")
    print(
        f"  Demands: {len(instance.demands)}, Arcs: {len(instance.graph.arcs)}, "
        f"Nodes: {instance.graph.num_nodes}, Slots: {instance.spectrum_slots}"
    )

    # Build via existing node-link code, then convert to gurobipy
    mathopt_model, nl_var = build_mathopt_model(instance, cfg)
    grb_model, var_map = mathopt_to_gurobipy(mathopt_model)

    print(
        f"  Model: {grb_model.NumVars} vars, {grb_model.NumConstrs} constrs, "
        f"{grb_model.NumIntVars} int vars"
    )

    # Save config
    save_resolved_config(cfg, run_dir / "config.yaml")

    # Copy inputs
    if bool(OmegaConf.select(cfg, "run.copy_inputs", default=False)):
        copy_input_file(request_path, run_dir)
        copy_input_file(resolved_graph_path, run_dir)

    # Export model
    if export_lp:
        export_model(grb_model, run_dir / "model", fmt="lp")
    if export_mps:
        export_model(grb_model, run_dir / "model", fmt="mps")

    if not do_solve:
        print("  Model exported (solve skipped)")
        return None

    # Solve
    flags = read_model_flags(cfg)
    print("  Solving with Gurobi...")
    solution = solve_grb_model(grb_model, cfg)

    if grb_model.SolCount > 0:
        solution.update(
            extract_solution(
                instance, nl_var, var_map, has_primary_c=flags["add_spectrum_size_of"]
            )
        )

    print(
        f"  Status: {solution['gurobi_status']}, "
        f"Spectrum: {solution['spectrum_size']}, "
        f"Time: {solution['solver_time_sec']:.2f}s"
    )

    # Save solution in pipeline-compatible format
    if solution.get("spectrum_size") is not None:
        write_solution_txt(solution, run_dir / "solution.txt")
        print(f"  Solution TXT: {run_dir / 'solution.txt'}")
    write_solution_json(solution, run_dir / "solution.json")

    return solution


def run_batch(
    cfg: DictConfig,
    *,
    graph_path: Path,
    request_dir: Path,
    prefix: str,
    do_solve: bool = True,
    export_lp: bool = False,
    export_mps: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Run solve for all request files matching a prefix."""
    request_files = sorted(request_dir.glob(f"{prefix}_*.txt"))
    if not request_files:
        print(f"No request files found matching '{prefix}_*.txt' in {request_dir}")
        return {}

    print(f"Found {len(request_files)} request files for prefix '{prefix}'")

    results = {}
    for rfile in request_files:
        run_cfg = OmegaConf.merge(
            cfg, OmegaConf.from_dotlist([f"io.request_name={rfile.name}"])
        )
        sol = run_single(
            run_cfg,
            graph_path=graph_path,
            request_path=rfile,
            do_solve=do_solve,
            export_lp=export_lp,
            export_mps=export_mps,
        )
        if sol is not None:
            results[rfile.stem] = sol

    if results:
        runs_root = Path(str(OmegaConf.select(cfg, "run.root_dir", default="runs")))
        summary_path = runs_root / f"{prefix}_gurobi_summary.json"
        summary = {
            name: {
                "gurobi_status": r["gurobi_status"],
                "termination_reason": r["termination_reason"],
                "spectrum_size": r["spectrum_size"],
                "objective_value": r["objective_value"],
                "objective_raw_value": r["objective_raw_value"],
                "obj_bound": r["obj_bound"],
                "mip_gap": r["mip_gap"],
                "solver_time_sec": r["solver_time_sec"],
                "solve_wall_time_sec": r.get("solve_wall_time_sec"),
            }
            for name, r in results.items()
        }
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nBatch summary: {summary_path}")

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build node-link RSA models via src/signal_routing/node_link, "
        "convert to gurobipy, export LP/MPS, and solve with Gurobi.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Config
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to config YAML (e.g. config/node_link/config.yaml)",
    )
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="Config overrides in dotlist format (e.g. solver.time_limit_sec=300)",
    )

    # IO shortcuts (override io.* config keys)
    parser.add_argument(
        "--graph", type=str, help="Graph file name (overrides io.graph_name)"
    )
    parser.add_argument(
        "--request", type=str, help="Request file name (overrides io.request_name)"
    )
    parser.add_argument(
        "--graphs-dir", type=str, help="Graphs directory (overrides io.graphs_dir)"
    )
    parser.add_argument(
        "--requests-dir",
        type=str,
        help="Requests directory (overrides io.requests_dir)",
    )

    # Batch mode
    parser.add_argument(
        "--request-dir", type=Path, help="Directory with request files (batch mode)"
    )
    parser.add_argument(
        "--prefix", type=str, help="Request file prefix for batch mode (e.g. NSFNET)"
    )

    # Actions
    parser.add_argument(
        "--solve", action="store_true", help="Solve the model with Gurobi"
    )
    parser.add_argument(
        "--solve-file", type=Path, help="Solve a previously exported LP/MPS file"
    )
    parser.add_argument("--export-lp", action="store_true", help="Export model as .lp")
    parser.add_argument(
        "--export-mps", action="store_true", help="Export model as .mps"
    )

    # Solver shortcuts (override solver.* config keys)
    parser.add_argument("--time-limit", type=float, help="Solver time limit in seconds")
    parser.add_argument("--mip-gap", type=float, help="Relative MIP gap tolerance")
    parser.add_argument("--threads", type=int, help="Number of solver threads (0=auto)")
    parser.add_argument(
        "--no-rel-heur-time", type=float,
        help="Time spent in NoRelHeurTime phase (seconds, 0=disable)",
    )

    args = parser.parse_args()

    # Build overrides from shorthand args
    overrides = list(args.override)
    if args.graph:
        overrides.append(f"io.graph_name={args.graph}")
    if args.request:
        overrides.append(f"io.request_name={args.request}")
    if args.graphs_dir:
        overrides.append(f"io.graphs_dir={args.graphs_dir}")
    if args.requests_dir:
        overrides.append(f"io.requests_dir={args.requests_dir}")
    if args.time_limit is not None:
        overrides.append(f"solver.time_limit_sec={args.time_limit}")
    if args.mip_gap is not None:
        overrides.append(f"solver.relative_gap={args.mip_gap}")
    if args.threads is not None:
        overrides.append(f"solver.threads={args.threads}")
    if args.no_rel_heur_time is not None:
        overrides.append(f"solver.no_rel_heur_time={args.no_rel_heur_time}")

    # Load config
    config_base_dir = args.config.parent.resolve() if args.config else Path.cwd()
    cfg = load_cfg(args.config, overrides)

    # Solve file mode (no instance needed)
    if args.solve_file:
        print(f"Solving file: {args.solve_file}")
        result = solve_file(args.solve_file, cfg)
        print(
            f"Status: {result['gurobi_status']}, "
            f"ObjVal: {result['objective_raw_value']}, "
            f"Time: {result['solver_time_sec']:.2f}s"
        )
        return

    # Resolve IO paths
    graph_path, request_path = resolve_io_paths(cfg, base_dir=config_base_dir)

    if args.request_dir and args.prefix:
        run_batch(
            cfg,
            graph_path=graph_path,
            request_dir=args.request_dir,
            prefix=args.prefix,
            do_solve=args.solve,
            export_lp=args.export_lp,
            export_mps=args.export_mps,
        )
    else:
        run_single(
            cfg,
            graph_path=graph_path,
            request_path=request_path,
            do_solve=args.solve,
            export_lp=args.export_lp,
            export_mps=args.export_mps,
        )


if __name__ == "__main__":
    main()
