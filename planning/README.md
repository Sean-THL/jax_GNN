# Experimental SVGD + conformal GATv2 planner

## V6: leader-only outward goals and adaptive relays

[V6 playback](../reports/demos/V6/playback.html) distinguishes four blue leaders
from 46 coral followers. Only leaders receive directional terminal goals.
The runner generates a `goal_mask` with weight 1 for leaders and 0 for followers;
the goal error is normalized over the active robots. Followers' stored goal
coordinates are placeholders and are excluded from the goal objective and
rendered goal markers. Goal-arrival metrics count the four leaders only.
`goal_weight=100`, `spread_weight=0`, collision weight 1000 and control-rate
weight 1. Followers have no independent spreading reward or fixed endpoints;
the coupled GNN, degree, collision and motion costs can reposition them.

`adaptive_robust_core=true` replaces fixed core membership. For each common
interval-support graph, a bounded greedy search looks for a sufficiently large
clique and verifies r-neighbor growth to all robots. Every accepted certificate
uses the same continuous SI proof as V5; the search may conservatively reject a
robust graph it cannot certify. Chosen clique IDs can differ between intervals.
Results record these IDs and the number of distinct core sets. Both fixed and
adaptive certificates require obstacle-free SI motion. CP filtering remains on
and uses the global graph classifier. No leader-relative strong-r value or CBF
controller is substituted for that metric.

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_corridor \
  --scenario planning/examples/leader_follower_spread_v6.json \
  --output reports/trials/local/leader_follower_v6
.venv/bin/python -m planning.publish_corridor \
  --input reports/trials/local/leader_follower_v6 \
  --results svgd reference --html-only
```

This is a one-shot 16 s plan, with 40 particles and 8 SVGD updates. Start a local
server as described in the main README and open
`http://localhost:8080/reports/trials/local/leader_follower_v6/playback.html`.
[Recorded performance](../reports/trials/12-04/leader_follower_spread_v6/REPORT.md).

## V5: four-direction dispersion with continuous robustness certification

[Interactive V5](../reports/demos/V5/playback.html) includes a constrained SVGD
trajectory and an explicitly unconstrained reference. Fifty compactly grouped
SI robots are assigned soft goals in four cardinal directions. The reward is
`-spread_weight * mean(norm(p_final - centroid_final)^2)` in addition to the
existing goal, collision, effort, rate, soft-degree and learned GNN–CP terms.
Default `spread_weight=0` keeps earlier scenarios' objectives unchanged; V5
compares weights 5 and 200 at 32 particles, 8 updates and a 16 s horizon.

Its final acceptance requires CP >= 10 at every sampled state, connected hard
graphs, and a conservative graph certificate throughout each SI interval.
Nineteen initial central robot IDs form a clique core (`2r-1` for r=10).
Repeatedly attach nodes having at least r neighbors in the certified portion.
If every node can be reached, the graph is r-robust. This is a sufficient
construction, not an exact test of arbitrary graphs: failure is inconclusive.
The growth rule follows [LeBlanc et al., HiCoNS 2012, Theorem 1 with s=1](https://cps-vo.org/sites/cps-vo.org/files/cpsvo_file_nodes/Consensus_of_Multi-Agent_Networks_in_the_Presence_of_Adversaries_Using_Only_Local_Information.pdf).

For obstacle-free held-velocity SI motion, an edge within R at both ends stays
within R for the full interval, by convexity of Euclidean distance. Applying
the growth certificate to each pair of endpoint graphs' intersection therefore
certifies r >= 10 continuously. This optional `robust_core` filter is restricted
to obstacle-free SI; DI and occluded graphs are rejected for this certificate.
It is disabled by default in previous scenarios. The core positions are not
fixed; their mutual communication links must remain present. Goals and
robot-pair avoidance remain soft, and CP predictions remain distinct from the
separate deterministic certificate.

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_corridor \
  --scenario planning/examples/four_way_spread_v5.json \
  --output reports/trials/local/four_way_spread_v5
.venv/bin/python -m planning.publish_corridor \
  --input reports/trials/local/four_way_spread_v5 \
  --results svgd reference --html-only
```

Serve the repository with `python3 -m http.server 8080 --bind 127.0.0.1`, then
open `http://localhost:8080/reports/trials/local/four_way_spread_v5/playback.html`.
Configure the four-way goals via `goal_distance`, proposal range via
`maximum_extension`, and spreading reward via `planner.spread_weight` in
[`examples/four_way_spread_v5.json`](examples/four_way_spread_v5.json).
The search returns the lowest-cost passing candidate, not a proof of maximum
possible spatial coverage. [Recorded performance](../reports/trials/12-03/four_way_spread_v5_w200/REPORT.md).

## Demonstration versions: V1, V2, V3 and V4

**[V4 smooth](../reports/demos/V4_smooth/playback.html)** is a separate SI trial
addressing the original queued trajectory's sudden turns and starts/stops.
The proposal uses smooth velocity ramps plus 0.25 s Gaussian temporal smoothing,
with an extended straight throat to retain wall clearance. The optimizer adds
`control_rate_weight * mean((diff(u) / dt)^2)`; the weight is 1 in this trial
and defaults to 0 for older configurations. CP, continuous obstacle and graph
checks are rerun on the new candidate paths. The viewer also retains a stopped
robot's heading. SI speed remains hard bounded, while the rate penalty, goal
and pair-collision costs are soft.

Configuration: [`examples/original_corridor_v4_smooth.json`](examples/original_corridor_v4_smooth.json).
The run uses 16 particles and 3 updates; its solve time should not be compared
directly with the original 100-particle/10-update timing benchmark.

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_corridor \
  --scenario planning/examples/original_corridor_v4_smooth.json \
  --output reports/trials/local/v4_smooth
.venv/bin/python -m planning.publish_corridor \
  --input reports/trials/local/v4_smooth --html-only
```

**V4** presents the original 11-23 queued corridor results in the current light
3D viewer. Open [V4](../reports/demos/V4/playback.html), with SVGD and MPPI
available in the planner selector, or watch the
[SVGD](../reports/demos/V4/svgd_v4.mp4) and
[MPPI](../reports/demos/V4/mppi_v4.mp4) videos. It reuses the saved trajectories,
including seeded waiting, without rerunning optimization. The reproducing
scenario is [`examples/original_corridor_v4.json`](examples/original_corridor_v4.json).
This trial used 100 particles, 10 updates, 50 SI robots and r=10. Waiting comes
from the queued initial proposals; there is no reactive scheduling controller.

To rebuild the presentation from the saved original trial:

```bash
.venv/bin/python -m planning.publish_corridor \
  --input reports/trials/11-23/corridor --html-only \
  --destination reports/demos/V4/playback.html \
  --version V4 --title "Original corridor: staggered entry" --persistent-paths
```

**V3** places two 0.80 m narrow openings in series at x = −2 m and +2 m.
Open [V3 playback](../reports/demos/V3/playback.html) or watch the
[V3 video](../reports/demos/V3/svgd_v3.mp4). It uses 50 SI robots, r=10,
R=3 m, 320 steps at 0.05 s, 16 particles and 3 updates. Goals and robot-pair
avoidance remain soft. Configure it in
[`examples/two_layer_corridor_v3.json`](examples/two_layer_corridor_v3.json).
For the complete project pipeline and local website launch commands, see the
[main README](../README.md).

**V1** is the approved light-theme corridor demo, preserved byte-for-byte in
[`reports/demos/V1`](../reports/demos/V1/playback.html), with its videos,
renderer source snapshot and checksums in `version.json`.

**V2** adds seven scattered circular pillars, solid border obstacles that close
both outside lanes, and a persistent
colored flight path for each robot. The solid paths grow from each robot's
start to its current position. They do not show future motion, and rewinding
hides later segments. Select a robot to emphasize its path and dim the others;
toggle paths in **Display options**. Dashed grey lines remain communication links.

Open [V2](../reports/demos/V2/playback.html) or watch
[the V2 video](../reports/demos/V2/svgd_v2.mp4).
The full-environment camera shows the field and accumulated paths; group tracking
and first-person views are also available.

The V2 run uses the SVGD baseline, 50 planar single-integrator robots, required
r=10, communication radius 3 m, 100 particles, 10 updates, and 320 steps at
0.05 s (16 s). The workspace is 28×12 m, with start/goal centers 20 m apart.
Circular pillars block both motion and line-of-sight communication. Goals and
robot-pair avoidance remain soft costs; there is no prescribed waiting schedule.
The final CP, necessary graph, continuous obstacle and workspace checks remain
in place. CP predictions on occluded graphs are not calibrated guarantees.

Configuration: [`examples/scattered_obstacles_v2_through.json`](examples/scattered_obstacles_v2_through.json).
`obstacle_count` and `experiment.seed` control the reproducible field. The actual
pillar centers/radii are stored in each result's `config.circular_obstacles`.
Route proposals use an inflated-obstacle visibility graph and continuously
deform the formation near obstacles; optimization still updates free velocity
controls, including endpoints. Goal arrival remains soft.

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_corridor \
  --scenario planning/examples/scattered_obstacles_v2_through.json \
  --output reports/trials/12-02/scattered_obstacles_v2_through

.venv/bin/python -m planning.publish_corridor \
  --input reports/trials/12-02/scattered_obstacles_v2_through --html-only \
  --destination reports/demos/V2/playback.html

.venv/bin/python -m planning.render_corridor_3d \
  --input reports/demos/V2/playback.html --camera overview --fps 30 \
  --output reports/demos/V2/svgd_v2.mp4
```

Choose a new output path for a different experiment or video export. Browser
checks verify seven actual pillar meshes, 50 independent colored paths, complete
history, rewind behavior, focus and visibility controls. The full unit suite
passes 106 tests. The saved V2 selection passes the current filters and all 50
robots finish within 0.5 m of their goals; robot-pair overlaps remain because
pair avoidance is soft.

### Through-field verification

The updated V2 has border obstacles spanning x ∈ [−8, 8] m and closing the
upper y ∈ [3, 6] m and lower y ∈ [−6, −3] m lanes. One upper edge pillar is moved
onto the border. These are real planner obstacles: they affect costs, hard
continuous collision checks and line-of-sight communication. The old detour
is now rejected by the obstacle filter.

`field_traversal` verifies each robot crosses every internal gate in the
left-to-right direction, remains within its allowed gap and exits beyond the
right edge. The saved updated V2 has **50/50 robots through all seven gates,
zero outer-passage violations, and all 50 finishing within 0.5 m of their goals**.
This verification reports the result; it does not turn the soft goal cost into
an endpoint constraint. The full suite passes **106 tests**.

The earlier outer-detour presentation is preserved locally in
`reports/demos/V2_detour_archive`. V1 is unchanged.

## Professional light-theme demonstration (12-02)

The presentation now uses an off-white scene, subtle grey grid, white floating
panels, compact metrics, and a single bottom control bar. It follows the
[reference playground's](https://joonlee16.github.io/playground/strong-r-cbf.html)
full-screen 3D layout. Planner tabs switch between the saved SVGD and MPPI
results. IDs, trails, robot focus, velocity arrows and expanded metrics are in
**Display options**; run details and full outcome counts remain expandable.
The live separation readout and overlap indicator remain visible.

This is a presentation update to the saved 11-24 normal-flow trajectories.
It does not rerun optimization, change dynamics, add waits, or alter coordinates.
The earlier dark-theme exports remain in their original experiment folder.

Open [the light-theme viewer](../reports/demos/12-02/light_corridor/playback.html).
Videos are [SVGD](../reports/demos/12-02/light_corridor/svgd_light.mp4) and
[MPPI](../reports/demos/12-02/light_corridor/mppi_light.mp4).

Rebuild the presentation separately from the experiment data:

```bash
.venv/bin/python -m planning.publish_corridor \
  --input reports/trials/11-24/corridor_flow --html-only \
  --destination reports/demos/12-02/light_corridor/playback.html

.venv/bin/python -m planning.render_corridor_3d \
  --input reports/demos/12-02/light_corridor/playback.html \
  --method 0 --fps 30 --output reports/demos/12-02/light_corridor/svgd_light.mp4
```

Use `--method 1` and a different output filename for MPPI. Existing videos are
protected against overwriting. The export supports `--fps 1` through `--fps 60`;
30 fps produces smooth playback of the exact held-velocity motion between
saved waypoints. Browser controls and layout are checked at 1920×1080 and
1366×768. Styling lives in `corridor_demo.css`; Three.js scene materials and
lighting live in `corridor_scene.js`.

## Normal corridor flow and full-screen 3D visualization (11-24)

The current corridor defaults use **normal continuous motion**, with no
prescribed waiting, launch delays or regrouping phases. Geometry, single-integrator
dynamics, 50 robots, r=10, R=3 m, collision weight 1000, body radius 0.10 m,
soft pair threshold 0.25 m, and the 320 × 0.05 s budget remain the same.
The optimizer can change velocity controls freely. The initial routes make
continuous progress through the passage; they do not schedule holds.

Edit [`examples/narrow_corridor_flow.json`](examples/narrow_corridor_flow.json).
The historical queued experiment below remains available with
`--scenario planning/examples/narrow_corridor.json --motion-mode queued`.

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_corridor \
  --scenario planning/examples/narrow_corridor_flow.json --motion-mode flow \
  --optimizers svgd mppi --output reports/trials/11-24/corridor_flow

.venv/bin/python -m planning.publish_corridor \
  --input reports/trials/11-24/corridor_flow --html-only

xdg-open reports/trials/11-24/corridor_flow/playback.html
```

The playback opens directly into a full-screen 3D scene. It offers group
tracking, a fixed passage view, a full-route view, a first-person camera,
robot focus, velocity arrows, trails, IDs and communication-link toggles.
Compact overlay charts show CP prediction, degree and minimum separation.
There are no waiting-time readouts. Red quadrotor models follow the saved
planar positions; the fixed visual height is decorative, not a 3D dynamics
model. The camera can track motion without changing trajectories or time.
The presentation follows the [reference playground](https://joonlee16.github.io/playground/strong-r-cbf.html).
Its CBF controller and leader-relative strong-r metric are not part of this planner.

Export an actual video of the 3D browser view (requires Chrome/Chromium,
Node ≥22, FFmpeg, and internet access for the pinned Three.js modules):

```bash
.venv/bin/python -m planning.render_corridor_3d \
  --input reports/trials/11-24/corridor_flow/playback.html \
  --method 0 --output reports/trials/11-24/corridor_flow/svgd_3d.mp4

.venv/bin/python -m planning.render_corridor_3d \
  --input reports/trials/11-24/corridor_flow/playback.html \
  --method 1 --output reports/trials/11-24/corridor_flow/mppi_3d.mp4
```

Video frames sample the saved motion at 20 fps, producing 1920×1080 MP4s.
The 2D figures and movies produced by `publish_corridor` remain a separate
scientific view. The new videos use the browser's 3D scene.

Each optimizer now saves an atomic `*_restart.npz` after every population.
Rerunning the identical command resumes interrupted work, including controls,
gradients, RNG state, accepted candidates and counters. Completed matching
optimizer results are reused. Changed inputs, model or settings are rejected;
choose a new output directory for a different experiment. Resumed solving
time includes completed checkpointed work and subsequent restart compilation.

## Narrow corridor: matched SVGD and MPPI trial

The historical 11-23 queued experiment uses its own configuration,
[`examples/narrow_corridor.json`](examples/narrow_corridor.json), and runner.
It keeps SVGD as the baseline and adds a centralized **MPPI-style** optimizer.
Both minimize the same base costs plus the continuous GNN robustness surrogate,
use the same initial population, and apply the same final acceptance checks.
MPPI evaluates costs without derivatives and forms a softmax-weighted control
mean, then samples temporally correlated perturbations. It retains the best
sample and the weighted mean. The normalized-cost weighting follows the
[MPPI baseline in the official MBD repository](https://github.com/LeCAR-Lab/model-based-diffusion/blob/main/mbd/planners/path_integral.py).
MBD is a separate possible extension; it is not implemented or benchmarked here.

| Corridor setting | Default |
|---|---:|
| Robots / required r | 50 / 10 |
| Future steps (horizon steps) | 320 |
| Sampling time / physical horizon | 0.05 s / 16 s |
| Optimizer updates / particles | 10 / 100 |
| Communication radius | 3 m |
| Passage width / wall thickness | 0.80 m / 0.80 m |
| Body radius / soft pair-separation threshold | 0.10 m / 0.25 m |
| Collision cost weight | 1000 |
| Start-to-goal center distance | 20 m |

**Steps and horizon steps mean the same thing.** An iteration is an optimizer
update, not physical time. The general `python -m planning` command retains its
own defaults (16 particles, 5 iterations, horizon from its selected scenario).
The new runner does not change those defaults or any historical result.

Run from `jax_GNN` in your terminal:

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_corridor \
  --scenario planning/examples/narrow_corridor.json \
  --optimizers svgd mppi --particles 100 --iterations 10 \
  --steps 320 --sampling-time 0.05 --corridor-width 0.8 \
  --output reports/trials/11-23/corridor_rerun

.venv/bin/python -m planning.publish_corridor \
  --input reports/trials/11-23/corridor_rerun

xdg-open reports/trials/11-23/corridor_rerun/playback.html
```

Choose a new output directory for a rerun: existing optimizer result files are
protected against overwriting. The publisher creates local HTML playback,
MP4 movies, PDF snapshots and PNG previews. HTML has a trajectory selector,
play/pause/reset, speed and time controls, robot focus, links, IDs, trails and
live network charts. The optional 3D orbit/follow view loads Three.js from a CDN;
the 2D playback works offline. Layout and controls are inspired by the
[strong-r CBF demo](https://joonlee16.github.io/playground/strong-r-cbf.html),
but this experiment does not implement that demo's CBF controller or its
leader-relative strong-r metric.

`corridor.py` generates room geometry and initial queued controls: approach the
entrance, stagger passage times, regroup, then depart toward independent assigned
goals. Some seeds are nearly simultaneous and others have longer delays. This is
**one-shot planning**, with open-loop waiting proposals; there is no reactive
priority controller or receding-horizon replanning. All velocity controls remain
free during optimization, including the proposed holds. Queuing is encouraged by
the geometry, proposals and soft costs; it is not guaranteed by a scheduling rule.

The walls reach the workspace boundaries, so routes cannot bypass the passage.
`rectangles.py` uses exact segment/box intersections to check held-velocity motion
against conservatively inflated walls (body radius plus 0.05 m margin). Smooth
wall/visibility penalties guide optimization; exact hard visibility determines
the final communication graph. Wall and workspace clearance are hard filters.
**Robot-to-robot collision rejection remains disabled, and goals remain soft.**

Final acceptance checks every sampled state, including the fixed initial state:
hard-graph CP prediction at least r, connected hard graph, minimum degree at
least r, plus continuous wall/workspace clearance. These graph conditions are
necessary, not sufficient, for actual r-robustness. The checkpoint's calibration
does not establish coverage for wall-occluded graphs or adaptively selected
trajectories. Accepted candidates can still have robot-pair collisions; results
report continuous minimum separation and unique body-overlap pairs explicitly.
No exact r is computed for 50 robots.

Solving time includes optimizer work and final candidate filtering, including
JAX compilation encountered in that solve. Scorer initialization, route seeding,
post-run metrics and movie generation are excluded. The paired trial uses one
seed and runs SVGD before MPPI in a shared process; caches and compilation may
affect timings. A single trial is not a general speed or success-rate benchmark.

Measured CUDA results, saved in `reports/trials/11-23/corridor`:

| Optimizer | Solve (s) | Cost | Minimum CP prediction / degree | Unique overlapping body pairs | Mean goal error (m) |
|---|---:|---:|---:|---:|---:|
| SVGD baseline | 369.21 | 20.477 | 22 / 34 | 178 | 0.00953 |
| MPPI-style | 410.35 | 24.639 | 22 / 31 | 173 | 0.0000164 |

Both selections pass the current filters, remain connected at all sampled
states, respect wall clearance and the velocity bound, and put all 50 robots
within 0.5 m of their assigned goals. Neither is collision-free. Both have
17.25 robot-seconds of waiting before the passage (summed across robots).
MPPI retained an initial-population trajectory; none of its refinement samples
improved the accepted result. Median update times were 32.17 s for SVGD and
38.40 s for MPPI. This MPPI trial does not justify replacing SVGD on speed or
optimization quality. Model-free cost sampling removes the guidance gradient
but still pays for hard-graph GNN/CP evaluation and filtering.

`validation.json` checks saved dynamics against controls, speed bounds,
continuous wall clearance and degree metrics. Movies and the interactive
playback show the selected paths, including their overlaps.

Core tests:

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m unittest discover -s tests -q
```

The corridor runner defaults above are specific to this experiment. The normal
planner behavior below continues to apply to its other scenarios.

Normal planning and visualization runs default to **`gnn_cp_autodiff`**.
Goal arrival is a **soft cost**, with `fixed_goal=false` explicitly recorded
in the double-integrator scenarios. Its default cost includes goal, motion,
collision, speed, smooth degree, terminal velocity, control effort, and the
continuous GNN robustness surrogate. Final acceptance checks hard-graph CP bounds. Robot-to-robot separation is a soft cost
by default (`collision_filter=false`); hard separation filtering is an optional historical variant. Alternate methods require an explicit `--methods` selection.

The default demonstration now uses a **planar double integrator in SI units**.
Historical waypoint-only results are reproducible using
`planning/examples/legacy_waypoint_scenario.json`.

## Double-integrator dynamics and larger scenarios

The optimization variables are acceleration sequences, not independently
movable positions. Each robot starts at its configured position and velocity:

```text
p[k+1] = p[k] + dt*v[k] + 0.5*dt^2*u[k]
v[k+1] = v[k] + dt*u[k]
```

Acceleration is held constant over each interval. All candidate acceleration
vectors are projected onto `||u||_2 <= maximum_acceleration` at initialization
and after every update. Positions and velocities are generated by the dynamics
and cannot be overwritten to force an endpoint. The default input bound is
**1 m/s²**, sampling time **0.05 s**, and communication radius **3 m**.
This is a planar translational drone approximation, not attitude, motor, or
full quadrotor dynamics.

| Scenario | Start-to-goal translation | Steps | Horizon | Plotting workspace |
| --- | ---: | ---: | ---: | --- |
| `demo_scenario.json` / `double_integrator_large.json` | 10 m | 200 | 10 s | 20 × 10 m |
| `double_integrator_larger.json` | 25 m | 400 | 20 s | 35 × 10 m |
| `double_integrator_largest.json` | 50 m | 640 | 32 s | 60 × 10 m |

Starts are sampled within `[1,9] × [1,9]` m, subject to separation and degree
conditions, rather than the former 0.75-unit box. Prefixes of one reproducible
50-robot pool support different team sizes. The first ten robots form a compact
seed; the sampling constraints can concentrate robots, so the start box is a
sampling region, not a claim that every team fills the entire box. Goals move
the formation 10/25/50 m along x. Workspace bounds are reference extents and
are not hard walls or obstacle constraints. These are unobstructed formation
transfer demonstrations, not difficult obstacle-avoidance benchmarks.

Seeds use minimum-energy acceleration profiles with target terminal position
and zero terminal velocity; noise is added in control space. After projection,
arrival is encouraged by terminal costs, not imposed. Initial and goal
velocities default to `[0,0]` m/s. `maximum_speed = 3 m/s` remains a **soft**
cost separate from the **hard** acceleration-input bound of 1 m/s². Collision separation has a soft optimization penalty plus hard final
acceptance at 0.45 m. Goal completion and stopping at the goal remain soft.
`fixed_goal=True` is rejected for this model because clamping positions would
break the equations. All four planners retain the hard-graph CP filter; CP
acceptance alone is not full task success.

The autodiff planner backpropagates its GNN position gradient through the
rollout into acceleration controls. SPSA probes bounded acceleration sequences
and rolls them out before GNN scoring. There is no optimization loop that
changes positions independently of velocity/control states.

From `jax_GNN/`:

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning \
  --scenario planning/examples/double_integrator_large.json \
  --robots 10 --particles 8 --iterations 5 \
  --methods gnn_cp_autodiff \
  --output reports/filtered_results/11-02/di_10m.json
```

Use `double_integrator_larger.json` or `double_integrator_largest.json` to
increase travel distance. Omit `--steps` to use each scenario's horizon. A
5-step horizon at dt=0.05 s is only 0.25 s; it cannot cover these transfers
from rest under the input bound. Solving cost grows with the number of graphs.
Use `--robots 50` for a larger team. The default method is `gnn_cp_autodiff`.
To compare all four, pass `--methods simple soft_degree gnn_cp_spsa gnn_cp_autodiff`.
Results include accelerations, velocities, their norms, terminal velocity,
and the original CP/trajectory metrics.

For a new single-plot video:

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning.visualize_trajectory_updates \
  --scenario planning/examples/double_integrator_large.json \
  --robots 10 --particles 8 --iterations 5 --methods gnn_cp_autodiff \
  --record-only --output reports/visualizations/11-02/double_integrator_10m
.venv/bin/python -m planning.visualize_red_robots \
  --input reports/visualizations/11-02/double_integrator_10m
```

The red-robot renderer uses the constant-acceleration equations between
waypoints for these runs. Older waypoint videos retain linear interpolation.
The remaining sections also describe the legacy waypoint model and past runs;
use the scenario file above to distinguish dynamics-based experiments.

## Legacy waypoint demonstrations

The following examples describe the older waypoint-only experiments.

![SVGD, GATv2, and conformal prediction pipeline](pipeline.svg)

`planning.svgd_cp_planner` is an isolated prototype. A particle contains a short
sequence of 2-D waypoints for every robot. Each future waypoint is converted
to a directed communication graph. The optional `hard` mode preserves the
trained binary radius graph. The default `smooth` mode uses equation (7) of
Capelli and Sabattini, with `sigma = R^4 / ln(2)` by default, weighted degrees,
and a fixed dense off-diagonal edge index.

The experiment compares four SVGD objectives using identical initial particles:

| Run | Cost during SVGD | Purpose |
| --- | --- | --- |
| `simple` | Goal, motion, collision, and speed | No robustness objective |
| `soft_degree` | Simple costs plus a smooth degree-shortfall penalty | Differentiable connectivity guidance followed by the CP filter |
| `gnn_cp_spsa` | Soft-degree costs plus a GATv2/CP robustness-shortfall penalty | Learned robustness guidance using SPSA, followed by the CP filter |
| `gnn_cp_autodiff` | Soft-degree costs plus a continuous expected-class robustness penalty | Automatic position gradients through equation (7) and the frozen GNN, followed by the hard CP filter |

`soft_degree` is the name used in new terminal output, `--methods`, and JSON
result keys. Some earlier results used the temporary name `cp_penalty` for
this same algorithm. Existing saved files retain their original keys; the
comparison visualizer accepts either name. Earlier `gnn_cp` results correspond
to the current `gnn_cp_spsa` method.

For `soft_degree`, the optimization penalty uses equation-(7) connection weights
and weighted-degree shortfall in the default smooth mode. `degree_weight`
controls this penalty and `cp_weight` is zero. CP predictions are used for
acceptance, not to guide its updates. `gnn_cp_spsa` adds a discrete CP-bound
shortfall penalty controlled by `cp_weight`, with an SPSA position gradient.
`gnn_cp_autodiff` instead adds a continuous GNN surrogate controlled by
`cp_weight`, with automatic position gradients. All methods use hard graphs
for final CP acceptance.

All runs use hard-graph CP acceptance independently of `cp_weight`.
Robot-to-robot collision avoidance is a soft cost by default:
`collision_filter=false`. `collision_weight` controls the separation penalty;
collisions can remain in an accepted trajectory. The planner selects the
lowest-cost candidate passing the configured final checks, or returns
`(None, report)` with `status="no_feasible_trajectory"`. Explicitly setting
`collision_filter=true` enables the optional continuous robot-pair filter.
CP/graph checks and hard obstacle clearance remain active in the circle study.

The `gnn_cp_spsa` run penalizes a trajectory if the **minimum conformal lower bound over its future
waypoints** is below `required_robustness`. For scenario files, this target is
derived from the user-supplied adversary bound as
`required_robustness = 2 * adversary_bound + 1`. `cp_kind="one_sided"` uses the
integer residual score; `cp_kind="lac"` uses the lower endpoint of the LAC set.
The discrete CP cost has no ordinary path derivative. The prototype estimates
the gradient of a Gaussian-smoothed CP cost with two-sided random probes and
applies an RBF SVGD update to the particles. All positive and negative SPSA
probes are submitted together for graph scoring, using bounded GNN minibatches.
This reduces repeated setup without reducing the number of probe graphs. The soft degree term provides a
differentiable connectivity signal. In smooth mode it uses the equation-(7)
adjacency; hard mode retains the original sigmoid degree heuristic.

In both planning modes, GNN/CP certification uses the binary hard-radius
support graph. The checkpoint and calibration records are binary graphs, and
exact r-robustness is defined on that same support. Smooth weighted adjacency
is used only as a differentiable planning surrogate; feeding it directly to
the binary-trained CP scorer would violate calibration exchangeability.

The GATv2 layer uses a scalar edge value both in its learned attention logit
and as a multiplicative attention prior. Thus zero-weight dense edges cannot
send messages. For binary compact graphs this layer is algebraically identical
to the original `jraphx` layer, so existing checkpoints load unchanged.

## Differentiable GNN planner

`gnn_cp_autodiff` uses equation (7) edge weights and weighted node degrees
throughout its optimization graph. It uses a fixed dense off-diagonal edge
index, frozen GNN parameters, and JAX arrays so gradients reach positions.
For each waypoint, its continuous guidance value is:

```text
continuous_lower = sum(class_index * GNN_probability[class_index]) - quantile
penalty = cp_weight * max(required_robustness - min_waypoint(continuous_lower), 0)^2
```

This is a surrogate, not a calibrated CP lower bound. It omits integer argmax,
ceil, and clipping from the optimization path. The waypoint minimum and squared
hinge are continuous and piecewise differentiable; JAX differentiates them.
The one-sided correction comes from the existing hard-graph calibration, and
is only an offset in this surrogate. LAC and infinite calibration quantiles
are unsupported by this new objective and produce an explicit error.

Every population still receives a separate hard-graph CP evaluation. Final
acceptance uses those hard bounds, while cost ranking uses the planner's own
optimization objective. The JSON `planner_report.cost` is that optimization
cost; `total_shared_objective` remains the existing common evaluation cost.
`planner_config` records settings separately for each method.

The binary-trained checkpoint is reused experimentally on fractional edge
weights for guidance; validate or retrain it for weighted inputs before
relying on the learned guidance. The final CP filter remains on binary graphs.
This change does not establish coverage for adaptively selected trajectories.

The implementation maps graphs/trajectories with activation recomputation to
bound reverse-mode memory, rather than keeping all dense graph activations on
the GPU together. Automatic differentiation eliminates SPSA probes but adds
GNN backpropagation; a speed improvement is not assumed.

Run only the new planner from `jax_GNN/`:

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning \
  --scenario planning/examples/legacy_waypoint_scenario.json \
  --robots 50 --particles 16 --steps 50 --iterations 5 \
  --methods gnn_cp_autodiff \
  --output reports/filtered_results/11-01/cuda_autodiff_50robots_50steps.json
```

Omit `--methods` to run the default `gnn_cp_autodiff` planner. Pass multiple
method names to compare a subset, or
`--methods simple soft_degree gnn_cp_spsa gnn_cp_autodiff` for all four. The new planner always uses smooth connectivity,
even if `--connectivity-mode hard` selects hard-mode surrogates for other runs.

## Run the included demonstration

The included scenario reproducibly samples a pool of 50 robots with
**arbitrary coordinate units**. A compact 10-robot seed is generated first;
each additional robot is accepted only when it has at least
`required_robustness` neighbors within 80% of the communication radius. That
20% distance margin protects the required edges from small waypoint noise.
Goals apply one common translation to the starting formation, preserving all
pairwise distances and hard communication edges. `--robots N` selects the
same first N robots in every run. It is only for checking the pipeline, not a
real communication or flight setup.
From the repository root:

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning \
  --scenario planning/examples/legacy_waypoint_scenario.json \
  --connectivity-mode hard \
  --output /tmp/svgd_results.json
```

Run the weighted mode with the default sigma:

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning \
  --scenario planning/examples/legacy_waypoint_scenario.json \
  --connectivity-mode smooth \
  --output /tmp/svgd_smooth_results.json
```

Use `--connectivity-sigma VALUE` to override `R^4 / ln(2)`. Sigma must be
positive. These options can instead be stored as `connectivity_mode` and
`connectivity_sigma` in the scenario's `config` object.

The sampling interval is `sampling_time` (also accepted as `--dt`). The motion
limit is computed rather than entered independently:

```text
maximum_step = maximum_speed * sampling_time
```

For example, this runs 20 robots, a 30-step horizon, and `dt=0.1`:

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning \
  --scenario planning/examples/legacy_waypoint_scenario.json \
  --robots 20 --steps 30 --dt 0.1 \
  --output reports/robots_20_steps_30_dt_0p1.json
```

Run the supplied sweep (5–50 robots in increments of 5;
10–50 steps in increments of 10; and `dt` 0.05, 0.1, and 0.2) in the default smooth mode with:

```bash
JAX_PLATFORMS=cuda bash planning/run_sweep.sh
```

Run the same grid in hard mode with:

```bash
CONNECTIVITY_MODE=hard JAX_PLATFORMS=cuda bash planning/run_sweep.sh
```

Results are stored in `reports/sweep/hard/` or `reports/sweep/smooth/`
according to `CONNECTIVITY_MODE`, so the two sweeps cannot overwrite each
other.

This launches 75 experiments, each containing the three legacy comparison methods, so
it can take a long time. Edit the three arrays at the top of `run_sweep.sh` to
reduce or densify the grid. With `F=2`, `r_required=5`; runs with 5–8 robots
are retained as infeasible controls and always report `Success=NO`.

The runner creates 16 initial trajectories around a straight-line route using
one fixed random seed. It gives the **same particles** to all four runs and
uses the same SVGD iteration count. The `simple` and `soft_degree` objectives use the GNN only to score candidates for the final filter, without a learned
gradient penalty. After filtering, every selected
trajectory is evaluated with the same graph scorer and, for at most 10 robots,
an exhaustive robustness checker. The table reports CP lower bound, exact
robustness, goal error, maximum waypoint step, minimum robot separation, and
cost under the same full objective. Runtime includes SVGD optimization and final filtering;
loading/calibrating the scorer and post-run evaluation are excluded. The JSON
output records all four selected trajectories and metrics. Use `--help` to
change particles, horizon, iterations, noise, seed, checkpoint, or calibration
file. Use `JAX_PLATFORMS=cpu` if CUDA is unavailable.

Unless `--noise` is supplied explicitly, initial waypoint noise is set to 10%
of `maximum_speed * sampling_time`. Use `--noise-fraction` to change that
fraction. This keeps random perturbations proportional to how far a robot is
allowed to move in one sampling interval.

```mermaid
flowchart LR
    A[Same starts, goals, seed and initial particles] --> B[Simple SVGD]
    A --> C[Soft degree: smooth connectivity guidance]
    A --> D[GNN + CP with SPSA]
    A --> I[GNN + CP with autodiff]
    B --> G[Final filter: CP target and continuous separation]
    C --> G
    D --> G
    I --> G
    G --> H[Lowest-cost passing candidate or no feasible trajectory]
    H --> E[Evaluate selected trajectory]
    E --> F[Compare exact robustness, constraints, goal error and runtime]
```

This is an ablation of the added objectives, not a claim that lower training
cost alone produces a better plan. For a useful result, repeat the comparison
across realistic scenarios and seeds. The current one-sided CP quantile is
zero for the saved checkpoint, and the calibration data omit robustness-zero
graphs, so the reported lower bound is not a safety certificate.

To try your own setting, copy `planning/examples/legacy_waypoint_scenario.json`, replace `start`
and `goal` with your robots' 2-D positions (same number and order of robots),
and replace `config.communication_radius`, `minimum_separation`,
`maximum_speed`, `sampling_time`, and `adversary_bound` with your
measured/planned values. For
example, `adversary_bound: 2` produces `required_robustness: 5`.
The radius, separation, maximum step, start, and goal must use the same length
unit. The script will create the initial particles for you. For more than 10
robots, the exact robustness field is `null` because exhaustive verification
becomes expensive.

## Use the planner as a Python module

Example (from the repository root, with the project virtual environment):

```python
from pathlib import Path
import numpy as np
from planning.svgd_cp_planner import ConformalGraphScorer, PlannerConfig, plan

start = np.asarray(...)  # (robots, 2), in meters
goal = np.asarray(...)   # (robots, 2), in meters
particles = np.asarray(...)  # (particles, future_steps, robots, 2)

config = PlannerConfig(
    communication_radius=2.0,   # replace with measured radio/connectivity rule
    minimum_separation=0.5,
    maximum_speed=1.0,
    sampling_time=0.1,          # dt; maximum_step is 1.0 * 0.1 = 0.1
    required_robustness=5,      # 2F+1 for F=2
)
scorer = ConformalGraphScorer(
    Path("checkpoints/full_run_xK0R3I/new_gatv2.msgpack"),
    Path("calib_data.json"),
    config.cp_coverage,
    config.cp_kind,
)
waypoints, report = plan(start, goal, particles, scorer, config, iterations=20)
print(report)
```

This is a planning experiment, not a flight controller. The example distances
are placeholders. The repository has no authoritative dynamics, communication
radius, obstacle map, or planning scenario. The current calibration data have
no robustness-0 graphs, and the selected plan is chosen adaptively from many
GNN queries. Consequently the nominal CP coverage cannot be interpreted as a
guarantee for the selected trajectory. Validate the communication graph rule,
calibration distribution, collision/dynamics constraints, and selected plans
before integrating with a robot system.

## Differentiability and checkpoint limits

The differentiable path in smooth mode is `positions -> equation-(7)
adjacency -> weighted degree -> degree shortfall -> SVGD gradient`.

The hard CP path used by `gnn_cp_spsa` is not end-to-end differentiable. It contains
the hard support condition at `d = R`, class `argmax`, integer conformal
quantile/lower-bound lookup, a minimum over future steps, and particle `argmin`.
It also crosses host NumPy batching. `gnn_cp_spsa` therefore uses
two-sided SPSA probes for its hard-bound penalty. `gnn_cp_autodiff` bypasses
these discrete operations in its continuous optimization surrogate, while
retaining hard CP acceptance. Exact r-robustness evaluation is
combinatorial and is never differentiated.

The gradient audit found these concrete barriers:

| Pipeline operation | Gradient consequence |
| --- | --- |
| Hard `distance_squared <= R^2` and `np.nonzero` | Binary values and a dynamic sparse edge list; no position derivative |
| Host `np.asarray` plus Python graph-record/batch construction | Breaks JAX tracing before GNN inference |
| GNN class `argmax` | Converts continuous probabilities to an integer class |
| LAC comparison and first-true `argmax` | Boolean threshold and discrete set endpoint |
| One-sided CP `ceil`, `clip`, and integer cast | Discrete calibrated lookup/output |
| Minimum lower bound across waypoints | Selects a worst step after the already-discrete lookup |
| Exhaustive r-robustness subset/bit-count logic | Purely combinatorial evaluation |
| Final particle `argmin` | Discrete plan selection, not an optimization gradient |

The hard support test remains in equation (7), but clipping makes the two
pieces meet with zero first derivative at the boundary. It is therefore finite
and differentiable there in JAX while still providing no recovery gradient
from outside the radius.

Equation (7) has zero position gradient at `d = 0`, at `d = R`, and throughout
`d > R`; it cannot attract robots that are already outside communication
range. The branch is evaluated safely by clipping `R^2 - d^2` before `expm1`,
so the inactive exponential cannot overflow under JIT.

The bundled GATv2 checkpoint was trained only on binary edge attributes and
integer degrees. Loading it in smooth mode is structurally compatible, but its
predictions on fractional weights/degrees are out of distribution. Retraining
on weighted graphs, followed by fresh conformal calibration from the same
weighted-graph distribution, is recommended before interpreting those scores.

## Visualize trajectory updates and motion

Matplotlib is included in `requirements.txt`. The project virtual environment
already has Matplotlib and the local FFmpeg encoder is available.

From `jax_GNN/`, generate a four-method comparison with 10 robots, 10 future
waypoints, and 10 optimization updates:

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning.visualize_trajectory_updates \
  --robots 10 --steps 10 --iterations 10
```

The default output directory is
`reports/visualizations/11-02/10robots_10steps/`. It contains:

- `optimization_updates.html`, `.mp4`, `.png`: actual particle populations
  across SVGD updates, following one fixed particle identity per method.
- `selected_motion.html`, `.mp4`, `.png`: selected trajectories played through
  the future waypoints, with hard communication links and per-step CP bounds.
- `planner_snapshots.npz`: all recorded populations, costs, and minimum CP
  bounds per candidate, plus selected trajectories.
- `metrics.json`: settings, per-step selected CP bounds, solving times, and
  selection reports.

Open the HTML files in a browser for play/pause and frame-slider controls.
The MP4 files are suitable for presentations. Each color consistently identifies
one robot. Dashed paths show the initial tracked trajectories in the update
view and the selected full plans in the playback view. Optimization updates
are distinct from sampling steps: robots are not executed during optimization.

Re-render the saved results and optionally open desktop Matplotlib windows:

```bash
.venv/bin/python -m planning.visualize_trajectory_updates --load --show
```

Use `--methods gnn_cp_autodiff` to record only one method, `--fps 1` to slow
playback, or `--output PATH` to keep experiments in separate folders. `--load`
reads settings from the saved files. There is no need for CUDA when re-rendering.

The presentation borrows the separate refinement/playback views of the
[distributed-MBD project](https://distributed-mbd.github.io/dmbd.github.io/)
and the method comparisons and playback diagnostics of the
[DPCBF project](https://www.taekyung.me/dpcbf). These references inform the
visualization only; no additional controller, obstacle model, or safety
certificate is introduced. The plots show sampled graphs, not certified motion
between waypoints.

### Single red-robot video with fixed goals

Use `--fixed-goal --record-only` with `planning.visualize_trajectory_updates`
to record candidates with final waypoints pinned to the goals, then render with
`python -m planning.visualize_red_robots`. The latter defaults to the saved
10-robot, 50-step run in
`reports/visualizations/11-02/10robots_50steps_fixed_goal/`. It displays red
numbered robots, green numbered goals, 50%-opacity dashed gray hard links,
exact graph robustness, and minimum degree. The CP label refers specifically
to stored waypoints. `fixed_goal` defaults to false for existing experiments;
it is explicitly enabled for this video. An infeasible fixed goal graph causes
the final filter to return no feasible trajectory.

### Show the dynamics, distance scale and communication radius

Add `--show-inputs` when rendering a recorded double-integrator run with
`planning.visualize_red_robots`. This uses the scenario's reference workspace,
shows a 3 m radius circle around robot 1, and draws the acceleration inputs as
orange arrows. Robot/goal dots remain red/green and communication links remain
50%-opacity dashed gray. See
[the 10 m example](../reports/visualizations/11-09/double_integrator_10m/README.md).

### Independently sampled robot goals

`planning/examples/double_integrator_random_goals.json` uses an independent
`random_goals` box and seed rather than `goal_translation`. Robot i is assigned
goal i from the new pool, so its displacement differs from other robots.
Starts are sampled from [2,10] × [2,10] m and goals from [70,78] × [2,10] m.
With the fixed seeds, individual travel distances are about 67–70 m. The
reference workspace is 80 × 12 m, R remains 3 m, and the 800-step horizon at
dt=0.05 s covers 40 seconds. Both endpoint formations use the same degree and
separation sampling conditions as other scenarios; the actual formations are
compact within their sampling boxes. Final CP filtering and soft collision
costs remain in use. This adds random robot-specific destinations, not
independent destinations scattered arbitrarily beyond communication range.

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning.visualize_trajectory_updates \
  --scenario planning/examples/double_integrator_random_goals.json \
  --robots 10 --particles 8 --iterations 5 --methods gnn_cp_autodiff \
  --record-only --output reports/visualizations/11-09/double_integrator_random_goals
.venv/bin/python -m planning.visualize_red_robots \
  --input reports/visualizations/11-09/double_integrator_random_goals --show-inputs --fps 12
```

### Readable network close-up

For independently sampled goals around 20 m away, use
`double_integrator_random_goals_20m.json`, record with
`planning.visualize_trajectory_updates --record-only`, then render with
`planning.visualize_network_closeup --input OUTPUT_DIRECTORY`. This keeps the
robot network large in a 4 × 4 m following camera, with a small full-route map
and readable robustness/degree histories. See
[the example](../reports/visualizations/11-09/random_goals_20m_clear/README.md).

## Run 100 robots

The planning graph builder, scenario sampler and CLI now accept up to 100
robots. Use `planning/examples/double_integrator_100robots.json`, which sets
`random_positions.robot_count` to 100 and independently samples goals about
20 m away. Dynamics, dt=0.05 s, R=3 m, soft goals and hard acceleration norm
bound 1 m/s² match the smaller-team scenarios. The horizon is 320 steps/16 s.

From `jax_GNN/`, start with a small CUDA run:

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning \
  --scenario planning/examples/double_integrator_100robots.json \
  --robots 100 --particles 2 --iterations 1 \
  --output reports/filtered_results/11-09/100robots_smoke.json
```

Use `--particles 8 --iterations 5` for a larger search after checking runtime.
The default method is `gnn_cp_autodiff`. GNN gradient work uses dense
100 × 100 weighted graphs at each waypoint, so cost grows faster than the
robot count. The saved results contain position waypoints, velocities,
accelerations and CP predictions. Exact robustness verification and the
numbered close-up visualizers remain limited to small teams (at most 10);
the 100-robot command above is a planning/state simulation, not a new video.

The checkpoint and calibration data were developed with at most 50 nodes.
Increasing the software limit does not validate CP coverage at 100 nodes.
The output marks `cp_scale_status` as experimental above that range; new
100-node evaluation/calibration data are needed before interpreting the
bounds as validated. The 26-class output and required-robustness range 0–25
are unchanged. The 100-robot scenario now requests r=21 via
`adversary_bound=10` and uses `robust_seed_size=22`. The seed setting is a
minimum-degree sampling condition; it does not prove 21-robustness. With
dt=0.05 s, retain its 320-step horizon: a 100-step horizon covers only 5 s
and is too short for these full transfers from rest.

### Fifty-robot close-up

Recording supports teams up to 100 with `--record-only`. The close-up viewer
can display the saved 50-robot result. For teams above ten, its chart shows CP
bounds and minimum degree instead of exact robustness. See
[the r=21 video](../reports/visualizations/11-09/50robots_r21/README.md) for
commands, settings and limitations.

## Collision-weight trials

### Single-integrator dynamics

Set `dynamics` to `single_integrator`, or pass `--dynamics single_integrator`.
The state is position and the control is velocity:

```text
p[k+1] = p[k] + dt * u[k]
||u[k]|| <= maximum_speed
```

The speed bound is a hard Euclidean norm bound, enforced after every update
and SPSA probe. The experiment uses 3 m/s. Acceleration is not a state or
constraint for this model. Double-integrator runs retain their hard 1 m/s²
acceleration bound and soft 3 m/s speed cost.

Both models use the shared control optimizer in `control_integrator_planner.py`.
The single-integrator physics and velocity initializer are in `dynamics.py`;
`single_integrator_planner.py` is its public planner entry point. The goal,
path, collision, degree, CP surrogate, control-effort and terminal-velocity
costs remain. For SI, terminal velocity is the final held velocity command.
The speed-excess cost is zero under its hard speed projection. Goal arrival
and stopping remain soft costs. Initial seeds target arrival and stopping;
optimization can change those terminal values.

For SI, `controls` and `velocities` both record held interval velocities in
m/s; there is no `accelerations` array. Its final collision check minimizes
pair distance continuously along every straight segment, including the start.
DI uses quadratic constant-acceleration segments. Both keep the same hard-graph
CP check at all sampled future waypoints and the same 0.45 m clearance target.

Run the saved 50-robot geometry with SI:

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning \
  --scenario planning/examples/single_integrator_50robots.json \
  --robots 50 --particles 50 --steps 320 --iterations 5 --noise 0.1 \
  --methods gnn_cp_autodiff --output reports/single_integrator_demo.json
```

Repeat the two preceding DI weight studies with exactly matched weights,
robot counts, robustness targets, particle counts and geometry:

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_single_integrator_trials
```

This covers 50 robots at r=21 and r=20, and 25 robots at r=10, each with 50
and 100 particles: 27 weight/population configurations. It uses GNN–CP–autodiff,
as did the preceding weight sweeps, and evaluates both CP-only and joint-filter
selection on the same populations. All four planner cost methods remain
available through `python -m planning --methods ...`.

The numeric seed noise stays at 0.1; its units change from m/s² to m/s.
Use `--noise 0.1` to reproduce this through the general CLI; the CLI's default
fractional SI noise is 0.1 times maximum_speed. The model-specific minimum-energy
seeds and hard control limits differ, so the comparison includes these physical
model differences. See the [SI study](../reports/trials/11-12/single_integrator_trials/REPORT.md)
and its matched DI/SI CSV for results and computational times. The runner resumes
matching files and keeps SI results separate from historical DI results.
After a completed matrix, independently check all saved controls, dynamics,
CP targets and continuous collision metrics with:

```bash
.venv/bin/python -m planning.validate_single_integrator_trials
```

The SI matrix enables `--cache-hard-batches` after the initial sweep. This
optional tuning flag reuses frozen CP predictions only for identical ordered
hard-graph minibatches, retaining batch context and CP settings. It never
caches smooth gradients. CUDA checks verify unchanged bounds for both robot
counts. Timing comparisons include this inference optimization and compile
cache effects; they do not isolate the cost of the dynamics equation.

Use `--collision-weight VALUE` with `python -m planning` to override the soft
collision cost without changing the scenario file. Goal arrival remains soft.
`python -m planning.tune_collision_weight` reuses the saved 50-robot r=21
comparison's exact geometry, initial particles, seed and optimization budget
while varying only that weight. It saves individual trials and CSV summaries.
The continuous separation checker minimizes pair distance within each
constant-acceleration interval, including interior stationary points.

The [trial report](../reports/trials/11-09/collision_weights_r21/REPORT.md)
records eighteen tested weights. None produced zero violations of the 0.45 m
separation threshold or zero body overlaps with radius 0.2 m. Weight 6,900 is
the lowest tested weight tied for the fewest violating pairs; the trajectories
remain unsafe. The default
collision weight stays at 10.

Use `--particles 50` or `--particles 100` with the tuning script to change
the population while retaining the saved geometry, seed, noise, horizon and
iteration count. Use separate output folders for each population. The default
trial policy includes the hard collision filter; `--legacy-cp-only` explicitly
enables CP-only acceptance for cost experiments.

`--compare-cp-only-output PATH` additionally saves the CP-only selection from
the same optimized populations while running the hard filter. It checks every
CP-passing candidate and records both selections, including null trajectories
when none pass the hard filter. This avoids duplicate GNN optimization:
neither final acceptance rule feeds back into particle updates. Both outputs
share the measured solve time, including collision screening. See the
[large-population comparison](../reports/trials/11-11/large_particle_collision_trials/REPORT.md)
for weights, collision counts, solver times and reproduction commands.

Large double-integrator populations use batches of eight for base-cost
gradients. The CP scorer builds at most about 256 graphs at a time, aligned
to its checkpoint's inference batch size. These bounds limit temporary
memory; every particle and waypoint is still evaluated. Add `--progress`
to the tuning command to print stages and CP/joint acceptance counts for
each population.
SVGD computes pairwise distances one row at a time, retaining the original
direct squared-distance calculation while avoiding a population-squared
trajectory tensor (about 4.8 GiB of temporaries for 100 particles and the
320-step, 50-robot control horizon).

For explicit robustness experiments, the tuning tool supports
`--required-robustness 20` and `--robots 25 --required-robustness 10`.
These exact targets apply to degree costs, the GNN surrogate and final CP
acceptance. They bypass the scenario loader's `2F+1` derivation for this
experiment; do not use a fractional `adversary_bound` to request an even r.
`--robots 25` selects the first 25 saved robot/goal pairs. Geometry, horizon,
noise and update budget otherwise remain fixed.

Run both requested setups with 50 and 100 particles:

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_robustness_collision_trials
```

The runner processes the four setups sequentially and resumes matching
saved trials. See the [11/12 comparison report](../reports/trials/11-12/robustness_collision_trials/REPORT.md)
for exact commands, collision counts, selected trajectories and solving times.

## Robot body radius

Double-integrator example scenarios now explicitly set `robot_radius=0.2` m
and a center-distance target of at least 0.45 m. For equal disks, contact
occurs at 0.4 m center distance, and the 0.45 m target leaves 0.05 m between
surfaces. The planner rejects a configured separation target smaller than
twice the body radius. Separation remains a soft cost during optimization. Candidates that violate
the hard final separation check are rejected. No contact-response dynamics
are simulated.

The close-up renderer now uses world-coordinate circles of radius 0.2 m, not
fixed-pixel markers. Historical data can be displayed using an explicit
`--robot-radius 0.2` override. Green goal points and small route-map dots remain
symbolic. The close-up reports negative surface gaps as BODY OVERLAP.

```bash
.venv/bin/python -m planning.visualize_network_closeup \
  --input reports/visualizations/11-09/50robots_r21 --robot-radius 0.2
```

`continuous_separation(..., robot_radius=0.2)` reports physical overlap counts
(<0.4 m) separately from safety-distance violations (<0.45 m). The extended
weight-sweep report includes both, using the user's radius assumption on the
recorded trajectories.

## Optional hard robot-pair filter

Robot-to-robot collision avoidance is a soft cost by default
(`collision_filter=false`). The collision penalty remains in the objective;
it does not guarantee zero collisions. Goal arrival is also soft.

Set `collision_filter=true` explicitly to restore the historical joint
CP/separation acceptance. That optional filter checks the initial state and
every motion interval: quadratic double-integrator intervals or linear
single-integrator/waypoint intervals. The current body radius is 0.2 m and
the separation target is 0.45 m. The historical collision-weight tuning tools
retain their explicit joint-filter policy for reproducing those experiments.

The earlier 11/15 obstacle results used the hard robot-pair filter. They are
preserved as historical results; disabling the filter requires a new run.

### Single-integrator circle-obstacle study (11/15)

Run the matched 50-robot cases at required r = 10, 20, and 25:

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_obstacle_trials
JAX_PLATFORMS=cpu .venv/bin/python -m planning.report_obstacle_trials
.venv/bin/python -m planning.visualize_obstacle_trials
```

This study keeps 100 particles, 320 steps at dt=0.05 s (16 s), 5 updates,
collision weight 1000, communication radius 3 m and body radius 0.2 m.
Goals remain soft. A circular obstacle of radius 3 m sits halfway between
the start and goal centroids. Hard motion acceptance checks the full interval
against a center exclusion radius of 3.25 m. Links through the physical
obstacle are removed from the hard graph used for CP inference. Smooth
connection weights are multiplied by a differentiable visibility factor during
optimization. The final filter also checks the fixed initial CP bound. For blocked communication,
it rejects disconnected graphs and degree below r even when the GNN prediction
is positive; these necessary conditions do not establish exact r-robustness.

[Obstacle geometry and route seeds](obstacles.py),
[trial runner](run_obstacle_trials.py), and
[historical hard-filter report](../reports/trials/11-15/single_integrator_obstacle/REPORT.md).
[Current soft-collision results and videos](../reports/trials/11-15/single_integrator_obstacle_soft_collision/REPORT.md).
New runs save to `reports/trials/11-15/single_integrator_obstacle_soft_collision/`
so they cannot reuse the earlier hard-filter results.
Obstacle route seeds propose both sides without requiring a team split.
Robot-pair separation is a soft cost with weight 1000, not a final filter.
If no candidate passes CP, the necessary graph checks, and obstacle clearance,
the planner returns no feasible trajectory. Movies then show an explicitly
labeled rejected diagnostic candidate. These graphs introduce a distribution
shift: the original conformal coverage has not been validated under occlusion.

**Correction:** Earlier single-integrator optimization results in the 11/12
report are superseded: their base objective used the double-integrator rollout.
The shared `control_objective()` now uses the selected dynamics for both cost
and gradients; the 11/15 baselines use this correction. Double-integrator
results are unaffected.

For just the three obstacle videos, run `planning.run_obstacle_trials --conditions obstacle`.
Add `--combine` to `planning.visualize_obstacle_trials` to join r=10,20,25
sequentially at full resolution in `three_targets.mp4`.

### Larger circle and natural top/bottom routes

The [5 m radius experiment](../reports/trials/11-15/single_integrator_obstacle_radius5_soft_collision/REPORT.md)
keeps communication range at 3 m and robot collision avoidance as a soft cost
(weight 1000). It uses 80 individual shortest-detour proposals plus 10 whole-team
proposals on each side; no top/bottom robot count is imposed. Bounded seed timing
preserves geometric obstacle clearance at the 3 m/s speed limit.

`--record-split` archives a two-sided candidate separately from the selected
plan. `--split-candidates` renders that candidate with explicit eligibility
labels. A disconnected candidate remains rejected by the final graph checks.
See the linked report for the exact CUDA and rendering commands.

### Current r=10 waiting experiment and publication exports

The active obstacle-trial defaults now use **r=10 only**, 50 single-integrator
robots, body radius **0.10 m**, soft collision threshold **0.25 m**, and collision
weight 1000. Robot-pair collision filtering remains off. Communication radius
is 3 m and the obstacle radius is 5 m. Goals remain soft.

The proposal set includes launch delays and intermediate pauses for five
cohorts, with varying radial lanes; waiting is offered to the optimizer rather
than imposed on the final trajectory. A connected chain alone does not imply
r=10. Final CP, necessary graph, and obstacle-clearance checks remain active.

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_obstacle_trials
JAX_PLATFORMS=cpu .venv/bin/python -m planning.publish_staggered --include-split-video
```

[Results, captions, vector figures and videos](../reports/trials/11-15/r10_staggered_small_robots/paper/README.md)
are saved separately from earlier studies. Exports include 7.2-inch PDF/SVG
figures, 600 dpi PNGs, and 1920×1080 videos. A waiting candidate that differs
from the selected plan is labeled independently; rejected diagnostics are
never shown as accepted plans. Historical studies require their original
explicit settings when rerun because the active runner defaults have changed.

### V7: equal-agent outward coverage

The independent `outward_coverage.py` task and `run_outward_coverage.py` runner
give every robot the same shared-target coverage objective. Existing spread
tasks remain available. Edit `examples/outward_coverage_v7.json` to change
coverage weights, target regions or the planning budget.

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_outward_coverage \
  --scenario planning/examples/outward_coverage_v7.json \
  --output reports/trials/12-07/outward_coverage_v7
```

[Measured results, objective and animation commands](../reports/trials/12-07/outward_coverage_v7/REPORT.md).
