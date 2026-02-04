# RSA Problem Solver

Routing and Spectrum Allocation (RSA) solver.

This repository contains a **node-link** MILP model implemented with **Google OR-Tools MathOpt**
(with backends like **CP-SAT**, **SCIP**, **Gurobi**, depending on availability).

## CLI

### Solve

```bash
python3 rsa.py solve --input path/to/instance.json
```

Artifacts for every run are stored in `runs/`:
- resolved config (`config.yaml`)
- copied input instance file (`<instance>.json`)
- copied graph file (`<graph>.txt`)
- solution (`solution.json`)
- debug log (`debug.log`)

### Input format (JSON)

```json
{
  "graph_file": "ARPANET_graph.txt",
  "spectrum_slots": 40,
  "demands": [
    {"id": "d0", "source": 0, "target": 10, "width": 3}
  ]
}
```

Graph file format (TXT):
- first line: `<num_nodes> <num_arcs>`
- then `<num_arcs>` lines: `u v` (directed arcs)

## Testing

```bash
python3 -m unittest discover
```