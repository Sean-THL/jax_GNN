# GNN–CP Multi-Robot Trajectory Planning

Plan multi-robot motion while encouraging communication robustness. A trained
GNN estimates graph robustness, conformal prediction (CP) supplies a calibrated
lower-bound rule, and SVGD or MPPI searches candidate control sequences. A final
hard-graph filter selects the lowest-cost candidate that passes the checks.

[Project overview report — PDF](reports/project_overview/2026-12-05/GNN_CP_MULTI_ROBOT_PROJECT_OVERVIEW.pdf)
· [Self-contained HTML](reports/project_overview/2026-12-05/GNN_CP_MULTI_ROBOT_PROJECT_OVERVIEW.html)
explains the full pipeline, training, CP, dynamics, costs, optimizers and acceptance checks.

## Run your own environment with Matplotlib

The demo website replays saved experiments. To **run the planner, costs and final
filters again**, then open an interactive Matplotlib view of that new result:

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning.interactive_experiment \
  --scenario planning/examples/interactive_corridor.json
```

Edit that JSON to change obstacles, communication radius, robustness, or the
planning budget. Each run saves its exact configuration and result in a new
`reports/interactive/` directory. Failed searches display no accepted motion;
a proven workspace-spanning blockage displays **NO FEASIBLE START-TO-GOAL ROUTE**
and explicitly skips optimization. Goals and robot-pair avoidance stay soft.
See [the run/edit/replay guide](planning/INTERACTIVE_EXPERIMENT.md), including the
[fully blocked example](planning/examples/interactive_blocked.json).

## Watch the demonstrations

Click a preview to open the MP4 video.

| V1 · Single narrow corridor | V3 · Two-layer narrow corridor |
| --- | --- |
| [![V1 corridor video](reports/demos/V1/svgd_poster.png)](https://raw.githubusercontent.com/Sean-THL/jax_GNN/cleanup-repository-layout/reports/demos/V1/svgd_light.mp4) | [![V3 two-layer corridor video](reports/demos/V3/poster.png)](https://raw.githubusercontent.com/Sean-THL/jax_GNN/cleanup-repository-layout/reports/demos/V3/svgd_v3.mp4) |
| [Video](reports/demos/V1/svgd_light.mp4) · [Playback file](reports/demos/V1/playback.html) | [Video](reports/demos/V3/svgd_v3.mp4) · [Playback file](reports/demos/V3/playback.html) |

Both show **50 single-integrator robots**, required robustness **r = 10**,
communication radius **R = 3 m**, and a **16 s horizon** (320 steps × 0.05 s).
V3 has two 0.80 m openings at x = −2 m and +2 m. These are 3D views of planar
motion. Goals and robot-pair avoidance are soft costs; overlaps can occur.
The [demo library](reports/demos/index.html) also contains V2's pillar field.

**V4** revisits the original corridor trial, with staggered-entry/queued
initial proposals. It presents the saved SVGD (369 s) and MPPI (410 s) results
in the current light 3D viewer. This differs from V1's continuous-flow proposals:
waiting is seeded into the original proposals, rather than decided by a reactive
controller. Open [V4 playback](reports/demos/V4/playback.html), or watch the
[SVGD video](reports/demos/V4/svgd_v4.mp4) and
[MPPI video](reports/demos/V4/mppi_v4.mp4).
V4 retains the original 100 particles and 10 updates; its saved trajectories
are reused without a new optimization run.

**[V4 smooth](reports/demos/V4_smooth/playback.html)** is a separate new SI run
with gentler approach/departure ramps, 0.25 s Gaussian temporal smoothing of
queued proposals, and `control_rate_weight: 1`. Its
[video](reports/demos/V4_smooth/svgd_smooth.mp4) uses a newly optimized and
rechecked trajectory, rather than smoothing only the displayed positions.
The maximum velocity jump between consecutive controls decreases from 2.43
to 0.21 m/s per 0.05 s step (0.46 m/s when start/stop transitions from rest
are also included). All 50 robots reach their goal tolerance and the current
filters pass.
This quick variant uses 16 particles and 3 updates, so its runtime is not a
matched-budget comparison with original V4. The original result is preserved.

**[V7 three-panel robustness comparison](reports/demos/V7_robustness_comparison/playback.html)**
shows new matched CUDA runs at required r = 10, 15 and 20. All use the same
50 robots, initial proposals, targets, weights and budget (40 particles,
8 updates). Final footprint areas are 13.21, 10.50 and 4.35 m², respectively.
The fixed views include all shared soft targets. Watch the
[1080p video](reports/demos/V7_robustness_comparison/robustness_10_15_20.mp4)
or read the [results and reproduction guide](reports/demos/V7_robustness_comparison/README.md).

### Start the demo website

From a checkout of this branch:

```bash
git clone --branch cleanup-repository-layout https://github.com/Sean-THL/jax_GNN.git
cd jax_GNN
python3 -m http.server 8080 --bind 127.0.0.1
```

If the repository is already on your machine, enter its `jax_GNN` directory and
run only the server command. Leave that terminal running, then open:

- **Library:** http://localhost:8080/reports/demos/
- **V1:** http://localhost:8080/reports/demos/V1/playback.html
- **V3:** http://localhost:8080/reports/demos/V3/playback.html
- **V4:** http://localhost:8080/reports/demos/V4/playback.html
- **V5:** http://localhost:8080/reports/demos/V5/playback.html
- **V6:** http://localhost:8080/reports/demos/V6/playback.html
- **V7:** http://localhost:8080/reports/demos/V7/playback.html

Press **Play**. Drag to orbit, scroll to zoom, or select a camera. Display options
control communication links, robot IDs, flight paths and expanded metrics.
Stop the server with `Ctrl+C`. Saved playback needs no GPU or model checkpoint;
the browser needs internet access to load Three.js. GitHub's file view displays
HTML source; use the local server to run the interactive page.

### Publish a public website with GitHub Pages

In this repository's **Settings → Pages**, choose **Deploy from a branch**,
select **cleanup-repository-layout** and **/(root)**, then click **Save**.
The root `.nojekyll` file serves the saved demos as static files.
See [GitHub's publishing-source instructions](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site).

After the Pages deployment succeeds, the public library address will be
https://sean-thl.github.io/jax_GNN/reports/demos/ . V4 will be at
https://sean-thl.github.io/jax_GNN/reports/demos/V4/playback.html .
These addresses require Pages to be enabled; pushing files alone does not
activate hosting. Visitors need only a browser, not a terminal or GPU.

## V7: every drone seeks outward coverage

[Open V7](reports/demos/V7/playback.html) · [Watch V7](reports/demos/V7/svgd_v7.mp4).
All 50 robots share the same outward objective and four soft target regions.
There are no assigned leaders, followers or per-robot destinations. Crowding,
centering and target-balance costs encourage spreading across the four directions.
SI dynamics, R = 3 m, global r = 10 checks and soft pair avoidance remain active.

In this CUDA run, 50/50 robots gain over 0.1 m in radius;
hull area grows from 4.81 to 13.21 m².
The selected path has continuous certified r ≥ 10 and
1 measured body-overlap pairs. V1–V6 remain preserved.
[New configuration](planning/examples/outward_coverage_v7.json) ·
[Objective, results and run commands](reports/trials/12-07/outward_coverage_v7/REPORT.md).

## V6: leaders pull outward, followers rearrange

[Open V6](reports/demos/V6/playback.html) ·
[Watch V6](reports/demos/V6/svgd_v6.mp4).
Four **blue leaders** have outward goals; 46 **coral followers** have no terminal
position targets. This adapts the leader–follower behavior of the
[reference's Spread out scene](https://joonlee16.github.io/playground/strong-r-cbf),
while retaining our SI dynamics, one-shot SVGD planner, GNN–CP guidance and
**global r = 10** requirement. It does not reproduce the reference's DI CBF
controller or its leader-relative strong-r metric.

V6 removes V5's fixed core identities. A conservative certificate may choose
different certifying clique members on every SI interval; no robot is pinned
to a position. In the recorded run, leaders move outward by 1.94 m on average,
followers reposition by 0.73 m RMS, and 46 different relay-core sets certify
the path. The network stays connected, minimum CP prediction is 18, continuous
global r >= 10 is certified, and no body overlaps occur in this trial.
Leader goals and pair avoidance remain soft. The unconstrained **REFERENCE**
option is explicitly not an accepted plan.
[Configuration](planning/examples/leader_follower_spread_v6.json) ·
[Performance report](reports/trials/12-04/leader_follower_spread_v6/REPORT.md).

## V5: spread toward four directions while preserving robustness

[Open V5](reports/demos/V5/playback.html) ·
[Watch the constrained animation](reports/demos/V5/svgd_v5.mp4) ·
[Watch the unconstrained reference](reports/demos/V5/reference_v5.mp4).

Fifty SI robots start as one compact group. Their soft goals pull east, north,
west and south, about 6 m from the center. A negative terminal-variance cost
rewards wider spread. CP, connectivity and a conservative **continuous-time
r ≥ 10 certificate** limit how far they may separate. Robot-pair avoidance
remains soft. A central group acts as a moving relay core; its positions are
free, but its clique connectivity is required by this sufficient certificate.

The strong-reward run grows the swarm diameter from **2.82 to 6.53 m** and
its convex-hull area from **3.73 to 26.25 m²**. It stays connected, passes CP
with minimum bound 10, and has no body overlaps in this trial. It does not reach
the distant goals. The viewer's **REFERENCE** option ignores acceptance and
splits into four disconnected groups; it is not an accepted planner result.
The displayed expansion is the best found in the search, not a globally optimal
spread proof. [Configuration](planning/examples/four_way_spread_v5.json) ·
[Results and certificate details](reports/trials/12-03/four_way_spread_v5_w200/REPORT.md).

## The whole pipeline

There are two stages: **train and calibrate once**, then **search trajectories
with the frozen model**. Planning does not retrain the GNN.

```mermaid
flowchart TD
    subgraph Offline[Offline: learn graph robustness]
        A[Externally generated graphs with precomputed r labels] --> B[Prepare degree features and graph edges]
        B --> C[Train / validation split]
        C --> D[Train GATv2 classifier and save best validation checkpoint]
        D --> E[Evaluate on independent test graphs]
        D --> F[Predict on separate calibration graphs]
        G[Calibration labels] --> F
        F --> Q[Fit one-sided CP correction q]
    end
    subgraph Online[Online: one-shot trajectory planning]
        H[Scenario: starts, goals, obstacles, dynamics and required r] --> I[Sample joint control sequences: particles]
        I --> J[Project input bounds and roll out SI or DI dynamics]
        J --> K[Build smooth graphs at future waypoints]
        D --> K
        Q --> K
        K --> L[Evaluate motion costs and smooth GNN-CP penalty]
        L --> M[Update particles using SVGD or MPPI]
        M --> J
        J --> N[Build hard graphs and predict CP lower bounds]
        D --> N
        Q --> N
        N --> O[Reject candidates failing CP or enabled geometry checks]
        O --> P[Archive passing candidates and their costs]
        P --> R[After search: choose cheapest passing candidate]
        R --> S[Trajectory and metrics, or no feasible trajectory]
        S --> T[Recorded 2D / 3D playback]
    end
```

The acceptance checks run on each evaluated population, including the initial
one. The planner retains the cheapest passing candidate across the search.
Thus, the final selection applies the robustness requirement **before** choosing
the cheapest result. The current experiments are one-shot plans, not receding-horizon MPC.

### 1. Graph data, training and calibration

The training input is a collection of labeled graphs. Each record supplies
`degree`, directed `edge_index`, and integer `robustness` in **0–25**. The
repository loads existing labels; it does not generate the original graph
samples or compute their exact r-robustness labels from first principles.

Each robot/node has two features: **degree and a constant 1**. Binary training
graphs use unit edge weights. The maintained GATv2 model has three attention
layers, graph mean pooling and an MLP producing probabilities for 26 robustness
classes. Training uses Adam and classification cross-entropy, shuffles batches,
and saves the checkpoint with the best validation loss.

| Data | Role |
| --- | --- |
| `training_data.json` | 90% training / 10% validation by default; supplied separately |
| `testing_data.json` | Independent classifier evaluation |
| `calib_data.json` | Separate labeled graphs for CP calibration |

For the one-sided CP method, let `pred` be the GNN's highest-probability class.
Calibration scores are `pred − true_r`. A finite-sample quantile gives correction
`q`, and the deployed hard-graph lower bound is:

$$
L_{CP}(G)=\operatorname{clip}\!\left(\left\lceil
\operatorname{argmax}_c P_\theta(c\mid G)-q
\right\rceil,0,25\right).
$$

The usual target is 90% **marginal graph-level coverage**, under exchangeability
of calibration and future graphs. This is not a deterministic guarantee for a
trajectory selected by optimization. Occluded obstacle graphs and larger robot
counts can differ from calibration data; current obstacle-demo CP predictions
are unvalidated for that distribution. Robustness is checked at sampled states,
not continuously between them. Exact r is only evaluated for small teams in the
experiment runner (at most 10 robots).

### 2. Sample candidate controls and apply dynamics

A **particle is one joint control sequence for every robot**, not one robot.
With P particles, T intervals and N robots, controls have shape `P × T × N × 2`.
Each sequence rolls out into a candidate joint trajectory.

- Generic SI/DI initialization starts from goal-directed controls and adds seeded
  noise, then projects controls to the input bounds.
- Obstacle and corridor studies use geometry-aware route proposals with varied
  lanes/timing. Normal-flow demos impose no waiting schedule. Proposal endpoints
  can reach the goals initially, but optimization is free to change them.

| Dynamics | Meaning of u | Discrete update | Hard input bound |
| --- | --- | --- | --- |
| Single integrator (SI) | Velocity, m/s | `p[k+1] = p[k] + dt*u[k]` | `norm(u) <= maximum_speed` |
| Double integrator (DI) | Acceleration, m/s² | `p[k+1] = p[k] + dt*v[k] + 0.5*dt²*u[k]`; `v[k+1] = v[k] + dt*u[k]` | `norm(u) <= maximum_acceleration` |

The horizon duration is `steps × sampling_time`. Optimizer iterations refine
that complete horizon; they are separate from simulated time steps. For DI,
speed is a soft cost. For SI, the bounded control is the velocity itself.
See [dynamics.py](planning/dynamics.py).

### 3. Evaluate the cost

For each candidate, the shared SI/DI engine evaluates:

$$
J=J_{goal}+J_{path}+J_{collision}+J_{speed}+J_{degree}
 +J_{obstacle}+J_{terminal\ velocity}+J_{control}+J_{GNN\text{-}CP}.
$$

Each term includes its configured weight. Position, velocity and input terms
use means over their relevant coordinates, robots or intervals; pair penalties
exclude self-pairs. Raising a weight increases that term's influence, rather
than making it a hard constraint.

| Term | What it encourages | V3 weight / setting |
| --- | --- | --- |
| Goal | Small squared terminal position error | `goal_weight: 10` |
| Path | Small squared position changes between waypoints | `path_weight: 0.05` |
| Robot collision | Penalize squared shortfall below the pair separation target | `collision_weight: 1000`; target 0.25 m |
| Speed | Penalize squared excess above maximum speed | `speed_weight: 10`; maximum 3 m/s |
| Soft degree | Penalize smooth weighted degree below required r | `degree_weight: 2`; r = 10 |
| Obstacles | Penalize insufficient clearance from pillars, walls and boundaries | `obstacle_weight: 1000`; margin 0.05 m |
| Terminal velocity | Small squared final velocity error | `terminal_velocity_weight: 2`; target zero |
| Control effort | Small squared control inputs | `control_weight: 0.01` |
| GNN–CP guidance | Penalize the worst predicted robustness shortfall | `cp_weight: 5` |

An optional `control_rate_weight` adds
`weight * mean(((u[k+1] - u[k]) / dt)^2)` in the shared control engine.
It discourages abrupt velocity changes for SI and abrupt acceleration changes
for DI. Its default is zero; V4 smooth sets it to 1. This rate penalty is soft,
while the existing SI speed or DI acceleration input bounds remain hard.

**Smooth graphs guide movement.** Off-diagonal communication weights vary with
robot separation and vanish outside R. Their row sums give soft degree. With
communication blocking enabled, a smooth visibility factor also accounts for
obstacles. Soft degree is a local connection-strength heuristic; it is not the
GNN's graph-level robustness prediction.

For the default learned guidance, the frozen GNN processes each smooth graph.
The continuous estimate uses its expected class, minus the calibration correction:

$$
\widetilde L_t=\sum_{c=0}^{25}c\,P_\theta(c\mid G_t^{smooth})-q,
\qquad
J_{GNN\text{-}CP}=w_{CP}\left[\max\left(r_{required}
-\min_{t=1,\ldots,T}\widetilde L_t,0\right)\right]^2.
$$

This expected-class value is a differentiable **surrogate**, not the discrete
CP lower bound. It helps search find candidates likely to pass the hard filter.
Implementation: [base costs](planning/svgd_cp_planner.py),
[control objective](planning/control_integrator_planner.py),
[smooth connectivity](planning/connectivity.py).

### 4. Improve particles with SVGD or MPPI

| Optimizer | How it chooses the next controls |
| --- | --- |
| SVGD baseline | Differentiate cost through the frozen GNN, smooth graph and dynamics; combine downhill movement with kernel repulsion between particles. |
| MPPI-style search | Score sampled controls, give lower-cost candidates higher softmax weights, and sample around their weighted mean; retain an elite candidate. No movement gradients are required. |

Both use the same learned guidance, dynamics and acceptance checks in the shared
engine. Rollouts and GNN evaluation use JAX/CUDA when enabled. Both also have
NumPy/CPU particle-update components. MPPI here is a one-shot MPPI-style optimizer,
not an implemented receding-horizon controller.

The separate `python -m planning` comparison runner uses SVGD to compare four
**cost methods**: `simple`, `soft_degree`, `gnn_cp_spsa`, and `gnn_cp_autodiff`.
These names are cost/guidance choices, separate from the SVGD/MPPI optimizer
choice. SPSA estimates movement gradients by perturbing trajectories and
rescoring discrete hard-graph CP penalties; autodiff uses the smooth surrogate.
See the [method comparison](planning/README.md#use-the-planner-as-a-python-module).

### 5. Apply the final acceptance filter, then select

Every candidate is checked with **hard binary graphs**, using the communication
radius and hard line-of-sight blocking when enabled. The scorer computes a CP
lower bound for the fixed start and every future waypoint. A candidate must meet:

$$
\min_{t=0,\ldots,T}L_{CP}(G_t^{hard})\ge r_{required}.
$$

The SI obstacle demos additionally require continuous held-velocity obstacle
clearance and workspace containment. When communication blocking is enabled,
they reject hard graphs that are disconnected or have minimum degree below r;
these graph checks are necessary conditions, not sufficient proofs of r-robustness.

**Robot-pair avoidance and goal arrival remain soft.** The pair-collision filter
is disabled in V1/V3 (`collision_filter=false`), and terminal goals are free
(`fixed_goal=false`). Passing the filter does not imply collision-free motion
or successful goal arrival; the reports show those separately.

The planner returns the **lowest-cost passing candidate seen during search**.
If none passes, it returns **no feasible trajectory**. Any rejected diagnostic
shown for a failed run is labeled and is not an accepted plan. Changing
`cp_weight` affects guidance; it does not turn off the final CP filter.

## Train or run your own experiment

### Install

Use Python 3.12, from the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The requirements pin CPU JAX. For CUDA, install the compatible CUDA-enabled JAX
package for your machine; the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html)
covers the supported environments. Set `JAX_PLATFORMS=cuda` for the commands below.

### Train, test and calibrate GATv2

Supply `training_data.json` in the root before training. It is not tracked in Git.
Test and calibration files are included.

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m gnn train --model gatv2 \
  --train-data training_data.json --checkpoint checkpoints/new_gatv2.msgpack
JAX_PLATFORMS=cuda .venv/bin/python -m gnn test --model gatv2 \
  --checkpoint checkpoints/new_gatv2.msgpack \
  --calibration-data calib_data.json --conformal-coverage 0.9
```

Calibration is recomputed by the planner scorer from the selected frozen
checkpoint and calibration file. The checkpoint and its companion JSON metadata
must both exist. Demo scenario files refer to a local training-run checkpoint;
replace their `checkpoint` field with your own path before planning. Models are
ignored by Git and are not required to view saved demos.

### Run V3, then open the website

In [two_layer_corridor_v3.json](planning/examples/two_layer_corridor_v3.json),
set `checkpoint` and `calibration` to your files. Configure robot count,
particles, iterations, steps, dt and required robustness under `experiment`.
`planner` holds the cost weights and physical bounds; `passage_centers` holds
the two wall-layer x coordinates. `experiment.corridor_width` is the opening width.

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_corridor \
  --scenario planning/examples/two_layer_corridor_v3.json \
  --optimizers svgd mppi --output reports/trials/local/v3_comparison
.venv/bin/python -m planning.publish_corridor \
  --input reports/trials/local/v3_comparison --html-only
python3 -m http.server 8080 --bind 127.0.0.1
```

Open http://localhost:8080/reports/trials/local/v3_comparison/playback.html.
Use a new output directory after changing settings. V3 defaults to 16 particles
and 3 updates; the earlier full-budget corridor study used 100 particles and
10 updates. `run_corridor` runs SI obstacle scenes. Generic SI/DI cost comparisons
use `python -m planning`; its scenarios use `config.adversary_bound = F`, from
which `required_robustness = 2F+1` is derived, unlike the explicit r in corridor
scenarios. The shared control engine supports SVGD/MPPI with SI/DI, but the
public corridor CLI fixes SI and the generic comparison CLI uses SVGD.

For 2D output first:

```bash
.venv/bin/python -m planning.publish_corridor \
  --input reports/trials/local/v3_comparison --2d-only
```

For a 1080p 3D MP4 (requires Chrome/Chromium, Node ≥22, FFmpeg and internet):

```bash
.venv/bin/python -m planning.render_corridor_3d \
  --input reports/trials/local/v3_comparison/playback.html \
  --camera overview --fps 30 --output reports/trials/local/v3_comparison/svgd_3d.mp4
```

## Code and further reading

| Location | Purpose |
| --- | --- |
| [gnn/](gnn/) | Data loading, training, evaluation and GAT/GATv2 models |
| [conformal/scores.py](conformal/scores.py) | Calibration scores, quantiles and lower bounds |
| [planning/dynamics.py](planning/dynamics.py) | SI/DI rollouts, input projection and generic control sampling |
| [planning/control_integrator_planner.py](planning/control_integrator_planner.py) | Shared costs, optimization and acceptance archive |
| [planning/svgd_cp_planner.py](planning/svgd_cp_planner.py) | GNN scorer, smooth guidance, hard CP scoring and SVGD update |
| [planning/mppi.py](planning/mppi.py) | MPPI-style weights and sampling |
| [planning/examples/](planning/examples/) | Scenario settings and obstacle geometry |
| [planning/README.md](planning/README.md) | Detailed planner workflows and experiments |
| [docs/CLASSIFIER_REFERENCE.md](docs/CLASSIFIER_REFERENCE.md) | Model architecture, training settings, historical baselines and CP evaluation |
| [docs/REPOSITORY_LAYOUT.md](docs/REPOSITORY_LAYOUT.md) | Maintained code versus historical implementations |
| [Experiment wrap-up](reports/experiment_wrapup/11-16/SUMMARY.md) | Saved studies and results; excludes hard robot-pair-filter outcomes |

The checkpoint's original scope is up to 50-node graphs and robustness classes
0–25. The planner accepts experimental larger teams, but that does not extend
calibration validity. Scaling the robot count or changing the graph distribution
requires separate evaluation and, where appropriate, new training/calibration data.
