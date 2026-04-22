# RSA Problem Solver — OR-Tools MathOpt

Routing and Spectrum Allocation (RSA) solver for optical networks using Mixed-Integer Linear Programming (MILP). Implements two complementary formulations — **node-link** and **path-link** — via **Google OR-Tools MathOpt**, which provides a unified interface to multiple solver backends.

**Supported backends:** CP-SAT (default), SCIP, Gurobi (with license).


## Table of contents

- [Background](#background)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Configuration system](#configuration-system)
- [Config reference](#config-reference)
- [CLI reference](#cli-reference)
- [Input formats](#input-formats)
- [Output and artifacts](#output-and-artifacts)
- [Formulations](#formulations)
- [Path generation strategies](#path-generation-strategies)
- [Visualization](#visualization)
- [Testing](#testing)
- [Code formatting](#code-formatting)


## Background

The RSA problem asks: given an optical network (graph) and a set of traffic demands, route each demand along a path and assign a contiguous block of spectrum slots such that demands sharing a network link use non-overlapping spectrum blocks.

This solver minimizes the **spectrum envelope** — the smallest number of spectrum slots that accommodates all demands — which directly translates to optical bandwidth efficiency.


## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Requirements:**

| Package | Role |
|---|---|
| `ortools==9.15.6755` | OR-Tools with MathOpt (CP-SAT, SCIP backends) |
| `scipy==1.17.1` | Used for Path Clustering (Mori & Shigeno method) |
| `hydra-core>=1.3,<2.0` | YAML config loading and override merging |
| `omegaconf>=2.3,<3.0` | Config object management |
| `PyYAML>=6.0,<7.0` | YAML parsing |
| `matplotlib>=3.8,<4.0` | Graph and spectrum visualization |
| `networkx>=3.2,<4.0` | Network data structures |
| `black==26.1.0` | Code formatter |


## Quick start

Run the bundled UKNet example with the node-link formulation:

```bash
python3 rsa.py solve-node-link --config config/node_link/config.yaml
```

Or the path-link formulation:

```bash
python3 rsa.py solve-path-link --config config/path_link/config.yaml
```

Results are written to a timestamped directory under `runs/`.


## Configuration system

Configuration is resolved in three layers, applied in order (later layers override earlier ones):

```
1. Built-in defaults  (src/helpers/default_config.py)
       ↓
2. YAML config file   (--config / --config-dir + --config-name)
       ↓
3. CLI flag overrides (e.g. --solver-type, --time-limit-sec)
```

**Layer 1 — Built-in defaults** are always active. They intentionally leave IO paths empty, so you must supply paths via a config file or CLI flags.

**Layer 2 — YAML config** is optional. Pass the file with `--config path/to/config.yaml` or with the Hydra-style pair `--config-dir dir --config-name name`.

**Layer 3 — CLI overrides** always take precedence. Use them to override individual settings without editing the config file. See [CLI reference](#cli-reference) for all available flags.

### Usage patterns

**Pattern A: Config file only (recommended)**
```bash
python3 rsa.py solve-node-link --config config/node_link/config.yaml
```

**Pattern B: Config file + CLI overrides**
```bash
python3 rsa.py solve-node-link --config config/node_link/config.yaml \
  --solver-type SCIP \
  --time-limit-sec 120 \
  --relative-gap 0.0
```

**Pattern C: No config file — built-in defaults + CLI overrides**

IO paths are required in this mode:
```bash
python3 rsa.py solve-node-link \
  --requests-dir experiments/data/request_data \
  --request-name UKNet_40_110.txt \
  --graphs-dir experiments/data \
  --graph-name UKNet_graph.txt \
  --runs-dir runs \
  --run-mode overwrite \
  --solver-type CP_SAT \
  --time-limit-sec 60
```

> **Note:** `--config` (and `--config-dir`/`--config-name`) can be placed before or after the subcommand.


## Config reference

Full YAML structure with defaults. Annotated reference files are at `config/node_link_config_options.yaml` and `config/path_link_config_options.yaml`.

```yaml
solver:
  type: CP_SAT          # Backend: CP_SAT | SCIP | GUROBI
  time_limit_sec: 120.0 # Wall-clock limit in seconds; 0 or negative = no limit
  threads: 0            # Worker threads; 0 = backend decides; 1 = deterministic
  relative_gap: 0.01    # MIP optimality gap tolerance; 0.0 forces proven optimality
  random_seed: 42       # Fixed seed for reproducibility (backend-dependent)
  enable_output: false  # Show native solver logs on console (always saved to debug.log)
  model: node_link      # Formulation: node_link | path_link

model:
  # Node-link and path-link shared:
  add_spectrum_non_overlap_constraints: true  # Core RSA non-overlap (required for feasibility)
  add_makespan_constraints: true              # Ties spectrum slots to objective (required for spectrum-size obj.)
  add_spectrum_size_of: true                  # Primary objective: minimize spectrum envelope
  add_path_length_of: false                   # Secondary objective: minimize total arc usage

  # Node-link only:
  add_degree_constraints: true               # Enforce simple paths (prevents cycles/branching)
  add_flow_conservation_constraints: true    # Standard flow conservation at each node

  # Path-link only:
  path_link:
    generator: shortest     # Path algorithm: shortest | all_simple | penalized | json
    max_paths: 8            # Maximum candidate paths per demand (Yen's K)
    max_hops: null          # Maximum hops per path; nusll = unlimited
    disjoint: false         # Require arc-disjoint candidate paths
    pool_size: 50           # Pool size for 'clustered' generator
    linkage: average        # Linkage for 'clustered': average | single | complete

run:
  root_dir: runs        # Parent directory for all run outputs
  mode: new             # new = unique timestamped dir; overwrite = reuse and overwrite
  tag: node_link        # Label appended to the run directory name
  copy_inputs: false    # Copy input TXT files into the run directory
  enable_visualization: false  # Save graph.png and spectrum.png

logging:
  config_file: logging/logging.yaml  # Python dictConfig file
  console_level: INFO                # Console log level (DEBUG | INFO | WARNING | ERROR)
  file_level: DEBUG                  # File log level

io:
  graphs_dir: ""        # Directory containing the graph TXT file
  requests_dir: ""      # Directory containing the request TXT file
  graph_name: ""        # Graph file name (e.g. UKNet_graph.txt)
  request_name: ""      # Request file name (e.g. UKNet_40_110.txt)
```

## CLI reference

### Subcommands

| Subcommand | Description |
|---|---|
| `solve-node-link` | Solve using the node-link MILP formulation |
| `solve-path-link` | Solve using the path-link MILP formulation |

### Config arguments (both subcommands)

| Flag | Description |
|---|---|
| `--config FILE` / `--config-file FILE` | Full path to YAML config file |
| `--config-dir DIR` | Hydra config directory |
| `--config-name NAME` | Config file name without extension (used with `--config-dir`, default: `config`) |

### IO arguments (both subcommands)

| Flag | Description |
|---|---|
| `--requests-dir DIR` | Directory containing the request TXT file |
| `--request-name NAME` | Request file name (e.g. `UKNet_40_110.txt`) |
| `--graphs-dir DIR` | Directory containing the graph TXT file |
| `--graph-name NAME` | Graph file name (e.g. `UKNet_graph.txt`) |

### Solver arguments (both subcommands)

| Flag | Default | Description |
|---|---|---|
| `--solver-type TYPE` | `CP_SAT` | Backend: `CP_SAT`, `SCIP`, `GUROBI` |
| `--time-limit-sec N` | `120.0` | Wall-clock time limit in seconds |
| `--threads N` | `0` | Worker threads; `0` = backend decides |
| `--relative-gap G` | `0.01` | MIP gap tolerance |
| `--random-seed S` | `42` | Random seed |
| `--enable-output` / `--disable-output` | disabled | Show/hide solver output on console |

### Run arguments (both subcommands)

| Flag | Default | Description |
|---|---|---|
| `--runs-dir DIR` | `runs` | Root directory for run outputs |
| `--run-mode MODE` | `new` | `new` (unique dir) or `overwrite` |
| `--run-tag TAG` | formulation name | Label appended to run directory name |
| `--copy-inputs` / `--no-copy-inputs` | no copy | Copy input files into run directory |
| `--visualize` / `--no-visualize` | disabled | Enable/disable PNG artifacts |

### Logging arguments (both subcommands)

| Flag | Description |
|---|---|
| `--logging-config-file FILE` | Path to logging dictConfig YAML |
| `--console-level LEVEL` | Console log level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `--file-level LEVEL` | File log level |

### Node-link model arguments (`solve-node-link` only)

| Flag | Default | Description |
|---|---|---|
| `--add-degree-constraints` / `--no-add-degree-constraints` | enabled | Enforce simple paths |
| `--add-flow-conservation-constraints` / `--no-...` | enabled | Flow conservation |
| `--add-spectrum-non-overlap-constraints` / `--no-...` | enabled | Non-overlap constraint |
| `--add-makespan-constraints` / `--no-...` | enabled | Makespan (required for spectrum objective) |
| `--add-spectrum-size-of` / `--no-...` | enabled | Primary objective (minimize spectrum) |
| `--add-path-length-of` / `--no-...` | disabled | Secondary objective (minimize arc usage) |

### Path-link model arguments (`solve-path-link` only)

| Flag | Default | Description |
|---|---|---|
| `--add-spectrum-non-overlap-constraints` / `--no-...` | enabled | Non-overlap constraint |
| `--add-makespan-constraints` / `--no-...` | enabled | Makespan |
| `--add-spectrum-size-of` / `--no-...` | enabled | Primary objective |
| `--add-path-length-of` / `--no-...` | disabled | Secondary objective |
| `--path-generator TYPE` | `shortest` | Path algorithm: `shortest`, `all_simple`, `penalized_additive`, `penalized_multiplicative`, `clustered` |
| `--path-max-paths N` | `8` | Maximum candidate paths per demand |
| `--path-max-hops N` | unlimited | Maximum hops per path (`-1` = unlimited) |
| `--path-disjoint` / `--path-not-disjoint` | not disjoint | Require arc-disjoint paths |
| `--path-pool-size N` | `50` | Pool size for `clustered` generator |
| `--path-linkage MODE` | `average` | Linkage for `clustered`: `average`, `single`, `complete` |


### Help

```bash
python3 rsa.py --help
python3 rsa.py solve-node-link --help
python3 rsa.py solve-path-link --help
```


## Input formats

All input files are plain text. **Node IDs are 1-based throughout.**

### Graph file

```
<num_nodes> <num_links>
<u1> <v1>
<u2> <v2>
...
```

- Links are undirected; the loader adds both arcs `u→v` and `v→u`.
- Validated: no self-loops, no duplicate links, all node IDs in `[1, num_nodes]`.

Example (`UKNet_graph.txt` excerpt):
```
7 6
1 2
2 3
3 4
4 5
5 6
6 7
```

### Request file

```
<num_demands> <num_spectrum_slots>
<source1> <target1> <width1>
<source2> <target2> <width2>
...
```

- `width` is the number of contiguous spectrum slots required by the demand.
- Validated: `source ≠ target`, nodes in range, `width ≤ num_spectrum_slots`.

Example:
```
2 10
1 5 2
3 7 4
```


## Output and artifacts

Each run creates a timestamped directory under `run.root_dir` (default: `runs/`), named `YYYYMMDD_HHMMSS_<tag>/`.

| File | Description |
|---|---|
| `config.yaml` | Resolved config snapshot (merged defaults + YAML + CLI) |
| `debug.log` | Full execution log including captured solver stdout/stderr |
| `solution.txt` | Human-readable solution (deterministic ordering) |
| `*.txt` | Copies of input files (if `run.copy_inputs=true`) |
| `graph.png` | Network diagram with highlighted demand paths (if `enable_visualization=true`) |
| `spectrum.png` | Spectrum slot usage heatmap (if `enable_visualization=true`) |

If the solve fails or produces no primal solution, the run directory is removed automatically.

### Solution file format

```
formulation: node_link
solver_type: CP_SAT
termination_reason: TerminationReason.OPTIMAL
objective_value: 12.0
objective_raw_value: 12.0
spectrum_size: 12
solve_wall_time_sec: 3.42
solver_time_sec: 3.40
max_rss_mb: 512.0
max_rss_delta_mb: 48.3

d1 width=2 left_slot=0 slots=[0, 1] nodes=[1, 2, 3] arcs=[(1,2), (2,3)]
d2 width=4 left_slot=2 slots=[2, 3, 4, 5] nodes=[3, 5, 7] arcs=[(3,5), (5,7)]
```

Each demand line lists:
- `left_slot`: first (lowest-index) spectrum slot assigned
- `slots`: all assigned spectrum slots
- `nodes`: routed path as a node sequence
- `arcs`: routed path as an arc sequence


## Formulations

### Node-link formulation

The node-link model operates directly on network arcs. No candidate path enumeration is required — routing and spectrum assignment are solved simultaneously.

**Variables:**

| Variable | Type | Description |
|---|---|---|
| `y[d, e]` | binary | Demand `d` uses arc `e` |
| `l[d]` | integer `[0, S]` | Left spectrum slot for demand `d` |
| `o[d1, d2]` | binary | Demand `d1` is ordered before `d2` in spectrum |
| `c` | integer | Spectrum envelope (objective) |

**Constraints:**

| Constraint | Toggle | Description |
|---|---|---|
| Flow conservation | `add_flow_conservation_constraints` | `∑in = ∑out` at each intermediate node |
| Degree / simple path | `add_degree_constraints` | Prevents branching and reduces cycles |
| Non-overlap (Big-M) | `add_spectrum_non_overlap_constraints` | Demands sharing an arc get disjoint slots |
| Makespan | `add_makespan_constraints` | `c ≥ l[d] + width[d]` for all `d` |

**Objectives:**

- Primary: minimize `c` (spectrum envelope), active when `add_spectrum_size_of=true`
- Secondary: minimize `∑∑ y[d,e]` (total arc usage), active when `add_path_length_of=true`

**Tradeoffs:** No path pre-enumeration needed (works on arbitrary instances), but the Big-M non-overlap constraints may produce weak LP relaxations on large dense networks.

### Path-link formulation

The path-link model pre-generates a candidate set of paths for each demand and chooses one per demand while assigning spectrum.

**Path generation** (configured via `model.path_link`):

| Generator | Description |
|---|---|
| `shortest` | K-shortest paths via Yen's algorithm |
| `all_simple` | All simple (cycle-free) paths by DFS enumeration |
| `penalized` | Shortest paths with arc-penalization to diversify |
| `clustered` | Path selection using Mori & Shigeno's clustering method |
| `json` | Paths loaded from an external JSON file |

**Variables:**

| Variable | Type | Description |
|---|---|---|
| `x[d, p]` | binary | Demand `d` uses path `p` |
| `l[d]` | integer | Left spectrum slot for demand `d` |
| `s[d1, d2]` | binary | Demands `d1` and `d2` share at least one arc |
| `o[d1, d2]` | binary | Ordering for conflicting pairs |
| `c` | integer | Spectrum envelope (objective) |

**Constraints:**

| Constraint | Toggle | Description |
|---|---|---|
| Path selection | always | Exactly one path selected per demand |
| Share activation | always | Links `s[d1,d2]` to path selections |
| Non-overlap | `add_spectrum_non_overlap_constraints` | Non-overlap for pairs where `s[d1,d2]=1` |
| Makespan | `add_makespan_constraints` | `c ≥ l[d] + width[d]` for all `d` |

**Tradeoffs:** Fewer binary variables than node-link (path-indexed vs arc-indexed), and the non-overlap constraints are tighter. However, the quality of the solution is bounded by the candidate path set — demands with no optimal path in the set cannot be optimally routed.


## Path generation strategies

Path generation is used by the path-link formulation and various utilities.

| Strategy | CLI value | Algorithm | Notes |
|---|---|---|---|
| K-shortest (Yen's) | `shortest` | Yen's algorithm | Diverse shortest paths; configurable K via `max_paths` |
| All simple paths | `all_simple` | DFS with cycle detection | Exhaustive; may be large for dense graphs |
| Penalized paths | `penalized` | Iterative Dijkstra with penalization | Produces diversity without full enumeration |
| Path Clustering | `clustered` | Hierarchical Clustering | Based on Mori & Shigeno (2025). Selects the shortest path from $K$ structural clusters |
| JSON | `json` | Load from file | Inject externally computed paths |

Control options:
- `max_paths`: caps the number of candidate paths per demand (Yen's K)
- `max_hops`: prunes paths exceeding this hop count
- `disjoint`: restricts candidate set to arc-disjoint paths


## Visualization

When `run.enable_visualization=true` (or `--visualize`), two PNG files are saved:

**`graph.png`** — Network topology with each demand's routed path highlighted in a distinct color. Node positions use spring layout.

**`spectrum.png`** — Heatmap of spectrum slot assignments. Rows are demands, columns are spectrum slots. Each assigned block is colored by demand.


## Testing

Run the full test suite:

```bash
python3 -m unittest discover
```

Test categories:

| Category | Files |
|---|---|
| MILP model correctness | `test_node_link_optimizer.py`, `test_path_link_optimizer.py` |
| Formulation consistency | `test_node_link_to_path_link_consistency_small.py` |
| End-to-end pipeline | `test_pipeline_end_to_end.py` |
| Input validation | `test_graph_reader_validation.py`, `test_instance_io_validation.py` |
| Path generators | `test_path_generators.py`, `test_all_simple_paths_generator.py` |
| Config & CLI | `test_config_loader.py`, `test_cli.py` |
| Utilities | `test_run_manager.py`, `test_stage_timer.py`, `test_solver_output_capture.py`, `test_solution_io_extra.py` |


## Code formatting

This project uses [Black](https://black.readthedocs.io/):

```bash
# Format in place
python3 -m black .

# Check only (no changes)
python3 -m black --check .
```
