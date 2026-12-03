# Single-integrator obstacle study — November 15

50 robots; 100 particles; 320 future steps; dt = 0.05 s; horizon = 16 s; 5 SVGD updates. Planner: GNN–CP–autodiff. Held velocity controls obey ||u|| ≤ 3 m/s. Communication radius R = 3 m. Robot radius = 0.2 m; final inter-robot separation threshold = 0.45 m. Goal arrival remains a soft cost.

Collision weight is 1000 in all cases. Other inherited weights: CP 5, degree 2, goal 10, path 0.05, speed 10, terminal velocity 2, control effort 0.01. Obstacle weight is 1000 with 0.05 m surface clearance: robot centers must stay at least 3.25 m from the 3 m obstacle center. The circle center is the midpoint of the saved start and goal centroids. Start/goal assignments are exactly the previous saved 50-robot geometry (20.7–27.1 m apart), despite its legacy `100robots` filename.

A hard communication edge exists only when distance ≤ 3 m and its entire segment clears the physical obstacle. Tangency blocks communication. The smooth optimization surrogate multiplies equation-(7) connection weights by a sigmoid of segment clearance (temperature 0.15 m). GNN features and edge attributes use these modified weights. Hard CP inference and plotted degrees/components use the blocked binary graph. Robot motion is checked continuously along each held-velocity interval against the inflated circle; robot-pair separation is also checked continuously. An additional final graph sanity check rejects disconnected graphs or degree below r, regardless of a positive CP prediction. These are necessary conditions, not an exact r certificate. All cases in this study reject every CP-passing candidate at the preceding motion checks, so adding this graph sanity check does not change their accepted set.

## Results

Trajectory metrics below describe the accepted trajectory if one exists, or the explicitly rejected diagnostic otherwise. They must not be interpreted as a feasible planner output when status is `no_feasible_trajectory`.

| Case | Status | Initial CP | Minimum CP | CP with no occlusion¹ | Min degree | Max components | Robot overlap pairs² | Goal error (m) | Solve (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| r10_baseline | no_feasible_trajectory | 22 | 22 | 22 | 31 | 1 | 256 | 0.124 | 379.0 |
| r10_obstacle | no_feasible_trajectory | 22 | 11 | 11 | 15 | 2 | 293 | 0.055 | 286.7 |
| r20_baseline | no_feasible_trajectory | 22 | 22 | 22 | 31 | 1 | 258 | 0.140 | 290.7 |
| r20_obstacle | no_feasible_trajectory | 22 | 22 | 22 | 30 | 1 | 423 | 0.040 | 284.3 |
| r25_baseline | no_feasible_trajectory | 22 | 22 | 22 | 31 | 1 | 259 | 0.140 | 283.1 |
| r25_obstacle | no_feasible_trajectory | 22 | 22 | 22 | 30 | 1 | 421 | 0.042 | 281.3 |

- r10_obstacle: maximum 0 links removed by occlusion; without occlusion the same motion has minimum degree 15 and at most 2 components.
- r20_obstacle: maximum 0 links removed by occlusion; without occlusion the same motion has minimum degree 30 and at most 1 components.
- r25_obstacle: maximum 0 links removed by occlusion; without occlusion the same motion has minimum degree 30 and at most 1 components.

¹ Same trajectory positions with the obstacle removed from communication calculations. This isolates occlusion's graph effect. Baseline rows are separate optimized runs without the obstacle. Obstacle seeds use visibility-graph detours: 40 whole-team upper-side, 40 whole-team lower-side, 20 individually shortest-side candidates. Side assignments are initial proposals; optimization does not enforce a split. Baselines use the original straight-line seeds. Consequently the baseline comparison changes both the environment and initialization.

² Distinct robot pairs that come closer than 0.4 m at any continuous interval. The acceptance filter is stricter at 0.45 m. Zero obstacle penetration does not imply zero robot-pair collisions.

`no_feasible_trajectory` means no candidate passed all final checks. Video and reported diagnostic metrics then describe the lowest-cost obstacle-clear rejected candidate, explicitly labeled **REJECTED DIAGNOSTIC**. They are not an accepted plan. Costs select across initial proposals and all 5 updates (600 evaluated candidates per case). Solver time includes optimization, hard CP scoring and final filters; excludes calibration/model setup, detour initialization, post-run graph diagnostics and rendering.

All three shown obstacle trajectories have zero range-eligible links removed by the circle: their same-position radius-only and LOS graphs coincide. Communication blocking is implemented and unit-tested, but these chosen diagnostic paths do not exercise extra LOS link loss. Their observed connectivity differences come from robot separation around the obstacle.

In the r=10 obstacle diagnostic, the graph splits into two components while the minimum predicted CP bound remains positive. Disconnection proves actual r=0 at those times; the positive prediction is not a valid lower bound there. This also occurs in the radius-only graph, so it cannot be attributed specifically to occlusion. Calibration coverage for individual graphs does not guarantee coverage after optimization and candidate selection.

CP bounds are model predictions calibrated on unobstructed radius graphs. Nominal 90% coverage has not been validated for the occluded graph distribution or selection over many candidates. No exact r-robustness is computed for 50 robots. Multiple components establish disconnection (r = 0); degree below target proves the requested r cannot hold. A connected graph with sufficient degree does not establish r-robustness. If an initial CP bound is below the target, failure is present before the robots encounter the obstacle.

These outcomes apply to one saved geometry, random seed 42 and only five updates. They do not establish that a collision-free or robust solution is impossible with other initial proposals or a larger optimization budget.

## Correction to earlier single-integrator experiments

Earlier SI runs simulated candidates correctly but evaluated the base objective using double-integrator dynamics. These older SI optimization comparisons are superseded and marked in `reports/trials/11-12/single_integrator_trials/SUPERSEDED.json`. This study uses the corrected SI objective and corrected no-obstacle baselines. A regression verifies the SI goal cost and its analytic control gradient. Earlier DI results are unaffected.

## Candidate filtering

| Case | Evaluated | CP passes | Obstacle rejects after CP | Robot separation rejects after CP | Accepted |
|---|---:|---:|---:|---:|---:|
| r10_baseline | 600 | 600 | 0 | 600 | 0 |
| r10_obstacle | 600 | 539 | 360 | 179 | 0 |
| r20_baseline | 600 | 600 | 0 | 600 | 0 |
| r20_obstacle | 600 | 434 | 305 | 129 | 0 |
| r25_baseline | 600 | 0 | 0 | 0 | 0 |
| r25_obstacle | 600 | 0 | 0 | 0 | 0 |

The fixed start CP bound is included. For r=25, its value 22 already prevents every candidate from passing CP, before any obstacle encounter.

## Videos

- [r=10 obstacle motion](r10_obstacle.mp4) · [preview](r10_obstacle.png)
- [r=20 obstacle motion](r20_obstacle.mp4) · [preview](r20_obstacle.png)
- [r=25 obstacle motion](r25_obstacle.mp4) · [preview](r25_obstacle.png)

Movies follow one trajectory over physical time; they do not depict optimization iterations.

## Run from your terminal

```bash
cd /home/robin/Seans_Project/DASC/GNN-Based_r-robustness_multi_robot/jax_GNN
JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_obstacle_trials
JAX_PLATFORMS=cpu .venv/bin/python -m planning.report_obstacle_trials
.venv/bin/python -m planning.visualize_obstacle_trials
```

Completed cases are reused; choose a different `--output` for a fresh study. Videos and preview PNGs are next to the case JSON files. `--all` renders baseline videos too. `validation.json` independently checks saved controls, SI rollout, speed limits, obstacle clearance and collision counts.
