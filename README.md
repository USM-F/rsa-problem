# RSA Problem Solver (Node-Link MILP) — OR-Tools MathOpt / Gurobi-ready

Routing and Spectrum Allocation (RSA) solver using a **node-link MILP** formulation implemented with **Google OR-Tools MathOpt**.

MathOpt can solve the same model with multiple backends (e.g. **CP-SAT**, **SCIP**, **Gurobi** if installed and licensed).


## Project layout

- `rsa.py` — CLI entry point.
- `config/node_link/config.yaml` — example YAML config.
- `logging/logging.yaml` — default logging config (YAML dictConfig).
- `src/`
  - `src/signal_routing/routing.py` — production pipeline (config → IO → model → solve → artifacts).
  - `src/signal_routing/node_link/` — MILP model (variables/constraints/objective/optimizer).
  - `src/helpers/` — config loading, IO parsing, run directory management, logging setup, etc.
  - `src/visualization/` — optional PNG artifacts.
- `test/` — unit and end-to-end tests (unittest).
- `experiments/` — request data generator utilities.


## Configs: built-in defaults vs optional YAML config

This project supports **two config sources**:

1) **Built-in defaults (always available)**  
   Implemented in `src/helpers/default_config.py`.  
   These defaults are intentionally minimal and **do not define IO paths**, so if you run without a YAML config you must provide IO via CLI overrides.

2) **Optional YAML config**  
   Example: `config/node_link/config.yaml`.  
   When a config is provided, it is merged on top of the built-in defaults.

### CLI overrides

CLI flags are converted into **dotlist overrides** (e.g. `solver.type=GUROBI`) and applied **after** defaults/config are loaded, so CLI always wins.


## Input format (TXT)

### Request file

- first line: `<num_demands> <spectrum_slots>`
- then `<num_demands>` lines: `source target width`

**Node IDs are 1-based everywhere**.

Example:
```text
2 10
1 5 2
3 7 4
```

### Graph file

- first line: `<num_nodes> <num_links>`
- then `<num_links>` lines: `u v` (undirected links)
- loader adds both arcs `u->v` and `v->u`

Example:
```text
7 6
1 2
2 3
3 4
4 5
5 6
6 7
```


## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Optional: Gurobi backend
To use `solver.type=GUROBI` you must have:
- a working Gurobi installation + license
- `gurobipy` importable in the same Python environment

If `gurobipy` is missing, the solver will fail fast with a clear error.


## Running

Note: `--config*` options can be passed **before or after** the subcommand:
- `python3 rsa.py --config ... solve-node-link ...`
- `python3 rsa.py solve-node-link --config ...`

### 1) Run with a config file (recommended)
Use the YAML values as-is:

```bash
python3 rsa.py solve-node-link --config config/node_link/config.yaml
```

Equivalent (Hydra-style dir + name):
```bash
python3 rsa.py solve-node-link --config-dir config/node_link --config-name config
```

### 2) Run with a config file + CLI overrides
Example overriding IO and solver settings:

```bash
python3 rsa.py solve-node-link --config config/node_link/config.yaml \
  --requests-dir experiments/data/request_data --request-name UKNet_40_110.txt \
  --graphs-dir experiments/data --graph-name UKNet_graph.txt \
  --run-mode overwrite \
  --solver-type CP_SAT --time-limit-sec 60 --threads 0 --relative-gap 0.0
```

### 3) Run without a config file (built-in defaults) + CLI overrides
In this mode **you must provide IO paths** (built-in defaults are empty):

```bash
python3 rsa.py solve-node-link \
  --requests-dir experiments/data/request_data --request-name UKNet_40_110.txt \
  --graphs-dir experiments/data --graph-name UKNet_graph.txt \
  --runs-dir runs --run-mode overwrite \
  --solver-type CP_SAT --time-limit-sec 30 --threads 1 --relative-gap 0.0
```


## Artifacts

Each run creates a directory under `run.root_dir` (default `runs/`), containing:

- `config.yaml` — resolved config snapshot
- `debug.log` — full log including captured solver stdout/stderr
- `solution.txt` — deterministic human-readable solution
- copied inputs (`*.txt`) if `run.copy_inputs=true`
- `graph.png`, `spectrum.png` if `run.enable_visualization=true`


## Solver logs and output

- Native solver stdout/stderr are **always captured** into `debug.log`.
- If `solver.enable_output=true`, captured solver output is also visible on console (via logging).


## Testing

```bash
python3 -m unittest discover
```


## Formatting (Black)

```bash
python3 -m black .
python3 -m black --check .
```


## CLI help

```bash
python3 rsa.py --help
python3 rsa.py solve-node-link --help
```