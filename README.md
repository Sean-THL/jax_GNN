# Graph Robustness Classifier

This project trains JAX/Flax graph attention networks to classify a graph's
`robustness` value. It preserves Joon's original GAT workflow and adds GATv2,
compact graph batching, independent evaluation data, consistent checkpointing,
and optional conformal uncertainty estimates.

The supplied labels are precomputed integer classes from 0 through 25. This
repository trains and evaluates classifiers; it does not calculate
r-robustness labels from first principles.

## Quick start

```bash
python -m gnn                         # command overview
python -m gnn test --model gatv2      # evaluate the maintained GATv2 model
python -m planning --help             # planner options
```

See [docs/REPOSITORY_LAYOUT.md](docs/REPOSITORY_LAYOUT.md) for the boundary
between maintained code, historical baselines, data, and generated artifacts.

## Drone dynamics and spatial scale

The default planner demo now uses a planar double integrator: position and
velocity are rolled forward from bounded acceleration inputs. Sampling time
is 0.05 s, the hard acceleration-norm bound is 1 m/s², and communication radius
is 3 m. Robot body radius is 0.2 m, with a soft center-separation target
of 0.45 m (0.05 m between surfaces). Input bounds are separate from the soft speed cost.

Three scenarios provide 10 m, 25 m, and 50 m start-to-goal transfers, with
10 s, 20 s, and 32 s horizons. `python -m planning` takes its default horizon
from the scenario. Historical direct-waypoint experiments are preserved in
`planning/examples/legacy_waypoint_scenario.json`. See the
[planning README](planning/README.md#double-integrator-dynamics-and-larger-scenarios)
for equations, run commands, and current constraint limitations.

## Planner comparison

The planner defaults to `gnn_cp_autodiff`, smooth connectivity, and soft goal
arrival (`fixed_goal=false`). Its full cost includes goal, motion, collision,
speed, smooth degree, terminal velocity, input effort, and the continuous GNN
robustness surrogate. Four methods are available:

| Result key | Method |
| --- | --- |
| `simple` | Goal, motion, collision, and speed costs, followed by CP acceptance |
| `soft_degree` | Smooth degree-shortfall guidance, followed by CP acceptance |
| `gnn_cp_spsa` | The same guidance plus a learned CP-bound penalty with an SPSA gradient; previously `gnn_cp` |
| `gnn_cp_autodiff` | Smooth graph and GNN expected-class surrogate with direct position gradients, followed by CP acceptance |

`soft_degree` uses `degree_weight` for the smooth penalty and sets `cp_weight`
to zero. It computes hard-graph CP bounds for acceptance, rather than using
those bounds to guide movement. `gnn_cp_spsa` also uses `cp_weight` to guide
movement through SPSA. All methods select the cheapest candidate whose CP
bound meets the target at every future waypoint, or return no feasible trajectory.
Goal arrival and robot-to-robot collision avoidance are soft costs.
The robot-pair collision filter is disabled by default (`collision_filter=false`).
The obstacle study retains hard obstacle clearance and graph sanity checks. The first three retain their existing behavior. The fourth adds a continuous
GNN surrogate; it does not differentiate the discrete CP lower bound itself.
See [planning/README.md](planning/README.md) for the pipeline and run commands.
Existing result files keep their historical method names. Some use the temporary
name `cp_penalty` for what is now called `soft_degree`.

## Single-integrator obstacle experiment

The [updated soft-collision study](reports/trials/11-15/single_integrator_obstacle_soft_collision/REPORT.md)
compares required robustness 10, 20 and 25 with a 3 m circular obstacle that
blocks motion and communication. It uses 50 robots, 100 particles, collision
weight 1000 and soft goals. See the [run commands](planning/README.md#single-integrator-circle-obstacle-study-1115).
New obstacle runs use collision avoidance only as a soft cost (weight 1000),
with results saved separately under `single_integrator_obstacle_soft_collision`.
The [previous hard-filter experiment](reports/trials/11-15/single_integrator_obstacle/REPORT.md) is preserved separately.
Earlier 11/12 single-integrator optimization results are superseded because
their base objective used the wrong rollout; this study uses the corrected SI
cost and corrected no-obstacle baselines.

## Code layout

| Folder | Purpose |
| --- | --- |
| `gnn/` | Current integrated dataset, batching, training, inference, and GAT/GATv2 models |
| `conformal/` | CP scores, prediction sets, and lower bounds |
| `planning/` | SVGD prototype, [runnable demo](planning/README.md), visualization, and example scenario |
| `legacy/` | Historical padded pipeline, fixed original baseline, and prefetch-era variant |
| `scripts/` | Reproducible multi-model experiment scripts |
| `reports/` | Saved reports and representative experiment output |
| `tests/` | Unit and integration checks |

There are two maintained command surfaces: `python -m gnn` for classifiers and
`python -m planning` for the planner. Historical implementations are available
under `legacy/`; they no longer create duplicate modules in the repository root.
Data remain at the root because the existing datasets and checkpoint metadata
refer to those locations. Generated model checkpoints live under the ignored
`checkpoints/` directory.

## Highlights

- Four supported model configurations: historical and integrated pipelines,
  each with GAT or GATv2 convolution layers.
- Reproducible train/validation splitting with a configurable seed.
- Best-validation checkpointing for the integrated pipelines.
- Independent test-set evaluation for the integrated pipelines.
- Optional conformal prediction sets and one-sided robustness lower bounds.
- Optional equation-(7) smooth communication weights in the experimental
  planner; hard binary connectivity remains the default.
- JIT-friendly compact batching with disconnected padding and reusable edge
  buckets.

## Pipeline comparison

| Pipeline | Convolution | Graph representation | Data split | Training behavior | Saved checkpoint | Evaluation set |
| --- | --- | --- | --- | --- | --- | --- |
| Historical GAT | `GATConv` | 50 nodes and 2,500 edge slots per graph, including placeholders | 80/20 split of `testing_data.json` | Fixed order, one-hot cross-entropy, up to 500 epochs | Final model and optimizer | The 20 graphs also used for early stopping |
| Historical GATv2 | `GATv2Conv` | 50 nodes and 2,500 edge slots per graph, including placeholders | 80/20 split of `testing_data.json` | Fixed order, one-hot cross-entropy, up to 500 epochs | Final model and optimizer | The 20 graphs also used for early stopping |
| Integrated GAT | `GATConv` | Actual nodes and edges with disconnected batch padding | 90/10 split of `training_data.json` | Shuffled batches, integer cross-entropy, up to 100 epochs | Best validation model | All graphs in the independent `testing_data.json` |
| Integrated GATv2 | `GATv2Conv` | Actual nodes and edges with disconnected batch padding | 90/10 split of `training_data.json` | Shuffled batches, integer cross-entropy, up to 100 epochs | Best validation model | All graphs in the independent `testing_data.json` |

The historical evaluation metrics are validation results because the same 20
graphs control early stopping. They should not be compared directly with the
integrated pipelines' independent test metrics.

Joon's original `main` pipeline introduced actual-graph processing with
`GATConv` and a fixed 70/10/20 split of the 100-graph dataset. The integrated
pipeline retains that actual-node and actual-edge representation, adds GATv2,
uses the larger `training_data.json` for training and validation, and reserves
all of `testing_data.json` for independent evaluation.

## Model architecture

All four configurations use the same high-level classifier design so that the
representation and attention layer can be compared fairly:

- two node features: node degree and a constant value of 1;
- one edge feature: binary 1 on graph edges by default, or equation-(7)
  connectivity weights in the planner's smooth mode;
- three graph attention layers with four attention heads;
- 100 hidden features and layer normalization after each attention layer;
- global mean pooling; and
- a three-layer multilayer perceptron with 26 output classes.

The integrated representation operates on each graph's real nodes and directed
edges. Extra batch edges connect only to a dummy node, and extra nodes are
excluded from graph pooling. This keeps padding from affecting attention or
predictions while allowing JAX to reuse compiled functions.

## Setup

Use Python 3.12 and run the following commands from the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
unset PYTHONPATH  # useful when a ROS environment is active
python -m pip install -r requirements.txt
```

The requirements install CPU JAX 0.8.0. NVIDIA GPU users should install the
matching CUDA-enabled JAX package by following the
[JAX installation guide](https://docs.jax.dev/en/latest/installation.html).

## Data

| File | Purpose | Tracked by Git |
| --- | --- | --- |
| `training_data.json` | Training and validation for the integrated pipelines | No; place it in the repository root |
| `testing_data.json` | Independent evaluation for the integrated pipelines and the source of the historical 80/20 split | Yes |
| `calib_data.json` | Optional conformal calibration | Yes |

The tracked test file contains 100 graphs with 9–47 actual nodes. The larger
training file is ignored by Git because of its size and must be supplied
separately before an integrated training run.

Each record must provide `degree`, `edge_index`, and `robustness`. Robustness
labels must be integers in `[0, 25]`; values within 0.001 of an integer are
rounded during loading. Input JSON files are never modified.

## Train and evaluate

### Integrated pipelines

Train and test the compact GAT pipeline:

```bash
python -m gnn train --model gat
python -m gnn test --model gat
```

Train and test the compact GATv2 pipeline:

```bash
python -m gnn train --model gatv2
python -m gnn test --model gatv2
```

The default integrated configuration uses batch size 10, learning rate 0.005,
seed 42, a 90/10 train/validation split, a 100-epoch limit, and early stopping
patience of 15 epochs. It writes the best models to
`checkpoints/new_gat.msgpack` and `checkpoints/new_gatv2.msgpack` with JSON
metadata beside each checkpoint.

For a quick end-to-end check with a subset of the training data:

```bash
python -m gnn train --model gatv2 --epochs 1 --limit 100
python -m gnn test --model gatv2
```

Common training options include `--epochs`, `--patience`, `--batch-size`,
`--learning-rate`, `--validation-fraction`, `--seed`, `--train-data`,
`--checkpoint`, `--limit`, and `--no-jit`. Test scripts accept `--test-data`,
`--checkpoint`, and `--batch-size`. Run a script with `--help` for the complete
CLI reference.

### Historical baselines

The original padded GAT entry points remain available:

```bash
python -m gnn train --pipeline historical --model gat
python -m gnn test --pipeline historical --model gat
```

The corresponding GATv2 baseline changes only the attention convolution:

```bash
python -m gnn train --pipeline historical --model gatv2
python -m gnn test --pipeline historical --model gatv2
```

Their checkpoints are `checkpoints/historical_gat.msgpack` and
`checkpoints/historical_gatv2.msgpack`; separate `.optimizer.msgpack` files
contain their final optimizer states.

Joon's fixed original pipeline is also retained. It keeps the original padded
representation and 80/20 experiment design while correcting checkpoint and
test-batching consistency:

```bash
python -m legacy.old_fixed_train
python -m legacy.old_fixed_test
```

It saves its best validation checkpoint as
`checkpoints/old_fixed_model.msgpack`. Its evaluation subset is also used for
early stopping, so the reported result is not an independent test score.

## Run the complete comparison

Run the four public configurations sequentially:

```bash
mkdir -p checkpoints
bash scripts/run_all_variants.sh
```

The script creates a unique directory under `checkpoints/full_run_*` and saves
checkpoints and logs for every configuration. It defaults to CUDA; on a
CPU-only system, run:

```bash
JAX_PLATFORMS=cpu bash scripts/run_all_variants.sh
```

Environment variables can override the shared settings:

```bash
BATCH_SIZE=32 BASELINE_EPOCHS=200 EPOCHS=200 bash scripts/run_all_variants.sh
```

For a controlled four-way experiment in which every model uses the integrated
training engine and the same dataset split, run:

```bash
bash scripts/run_shared_variants.sh
```

## Conformal evaluation

The integrated test scripts can report calibrated uncertainty through LAC
prediction sets and one-sided lower bounds. For 90% desired marginal coverage:

```bash
python -m gnn test --model gat --conformal-coverage 0.9
python -m gnn test --model gatv2 --conformal-coverage 0.9
```

Use `--calibration-data PATH` to select a different independent calibration
file. The report includes calibration and test coverage, mean prediction-set
size, one-sided lower-bound coverage, and any examples missed by the prediction
sets. The coverage interpretation requires calibration and future graphs to be
exchangeable.

## Reported metrics

Evaluation scripts report:

- exact robustness accuracy;
- the fraction of predictions less than or equal to the true robustness;
- mean signed deviation (`actual - predicted`); and
- accuracy within one and two robustness classes.

The observed lower-bound rate is an empirical metric, not a mathematical
guarantee. Use the conformal option when calibrated uncertainty bounds are
required.

## Repository structure

| Path | Description |
| --- | --- |
| `gnn/variants.py` | Integrated training, evaluation, batching, and checkpointing |
| `gnn/models/` | Current compact GAT and GATv2 models |
| `gnn/dataset.py` | Current graph construction helper |
| `conformal/scores.py` | Conformal prediction sets and one-sided lower bounds |
| `planning/` | SVGD planner, experiment runner, example scenario, and pipeline diagram |
| `legacy/` | Historical padded pipeline, fixed original baseline, and older variant |
| `tests/` | Tests grouped away from runtime modules |
| `scripts/run_all_variants.sh` | End-to-end comparison using public entry points |
| `scripts/run_shared_variants.sh` | Matched-settings comparison using the integrated engine |

## Notes on performance

Integrated records are converted once to compact NumPy arrays in host memory.
A background thread prepares the next batch while the current batch runs on the
device, and only complete batches are transferred to the device. Power-of-two
edge capacities reduce the number of JAX compilations, although a new edge
bucket, validation shape, or partial batch can still trigger compilation.

The initial JSON parse loads the complete source file into host memory. Use
`--limit` for smoke tests and `--no-jit` only for debugging. Check the printed
`Devices:` line at startup to confirm whether JAX selected CPU or GPU.

The [larger-circle visualization](reports/trials/11-15/single_integrator_obstacle_radius5_soft_collision/REPORT.md)
uses a 5 m obstacle and natural individual side choices, with no fixed group sizes.
It shows selected trajectories separately from two-sided candidates rejected
by the robustness checks.

The [current r=10 waiting study](reports/trials/11-15/r10_staggered_small_robots/paper/README.md)
uses 0.10 m robot radii, a 0.25 m soft separation target and staggered cohort
proposals. It exports publication figures and supplementary videos; see the
[active workflow](planning/README.md#current-r10-waiting-experiment-and-publication-exports).

[Experiment wrap-up — soft robot-to-robot collision avoidance only](reports/experiment_wrapup/11-16/SUMMARY.md)
collects the saved studies, full results tables, solving times and visualization
links. Hard robot-pair-filter outcomes are excluded; superseded SI results are
kept in a separate audit appendix.

## Narrow corridor and optimizer comparison (11-23 queued)

The 11-23 single-integrator corridor trial keeps SVGD as the baseline and adds
MPPI-style control sampling with the same cost and final filters. Its defaults
are 50 robots, required r=10, 320 steps at 0.05 s (16 s), 100 particles, 10
updates, and a 0.80 m passage. Robot radius is 0.10 m; robot-pair separation and
goals remain soft costs. Walls block motion and communication. Waiting is
seeded in open-loop proposals, not implemented as a reactive controller.

See [configuration](planning/examples/narrow_corridor.json),
[run commands and limitations](planning/README.md#narrow-corridor-matched-svgd-and-mppi-trial),
and [local playback](reports/trials/11-23/corridor/playback.html).

## Normal-flow 3D corridor playback (11-24)

The latest visualization uses continuous single-integrator motion with no
prescribed waiting or regrouping. Its full-screen 3D view includes drone models,
group tracking, passage and first-person cameras, links, trails, goals, and compact
network/separation charts. See [playback](reports/trials/11-24/corridor_flow/playback.html),
[configuration](planning/examples/narrow_corridor_flow.json), and
[run/export commands](planning/README.md#normal-corridor-flow-and-full-screen-3d-visualization-11-24).
The 11-23 results above remain the historical queued experiment.

## Professional light-theme demonstration (12-02)

The latest presentation uses an off-white 3D scene, subtle grey grid, white
panels and compact controls, with extra details expandable. Open the
[interactive demo](reports/demos/12-02/light_corridor/playback.html), or the
[SVGD](reports/demos/12-02/light_corridor/svgd_light.mp4) and
[MPPI](reports/demos/12-02/light_corridor/mppi_light.mp4) 1080p/30 fps videos.
The saved normal-flow trajectories and single-integrator dynamics are unchanged.
[Rebuild/export instructions](planning/README.md#professional-light-theme-demonstration-12-02).

## V1 and V2 demonstration library

[V1](reports/demos/V1/playback.html) preserves the approved corridor demo,
including videos, renderer sources and checksums.
[V2](reports/demos/V2/playback.html) adds seven scattered circular pillars and
persistent, individually colored robot flight paths. Its
[video](reports/demos/V2/svgd_v2.mp4) uses the full-environment camera.
[Open the version library](reports/demos/index.html).
V2 retains the 50-robot single-integrator SVGD baseline, r=10, R=3 m,
soft goals and soft robot-pair avoidance.
Configuration: [scattered_obstacles_v2_through.json](planning/examples/scattered_obstacles_v2_through.json).

The current V2 closes the upper and lower outside lanes with solid border
obstacles. All 50 robots are verified to cross the internal passages and exit
on the goal side; the earlier outer-detour presentation is archived separately.
Configuration: [scattered_obstacles_v2_through.json](planning/examples/scattered_obstacles_v2_through.json).
