# Single-integrator obstacle study — November 15

50 robots; 100 particles; 320 future steps; dt = 0.05 s; horizon = 16 s; 5 SVGD updates. Planner: GNN–CP–autodiff. Held velocity controls obey ||u|| ≤ 3 m/s. Communication radius R = 3 m. Robot radius = 0.2 m; soft inter-robot separation target = 0.45 m. Goal arrival remains a soft cost.

Collision weight is 1000 in all cases. Other inherited weights: CP 5, degree 2, goal 10, path 0.05, speed 10, terminal velocity 2, control effort 0.01. Obstacle weight is 1000 with 0.05 m surface clearance: robot centers must stay at least 3.25 m from the 3 m obstacle center. The circle center is the midpoint of the saved start and goal centroids. Start/goal assignments are exactly the previous saved 50-robot geometry (20.7–27.1 m apart), despite its legacy `100robots` filename.

A hard communication edge exists only when distance ≤ 3 m and its entire segment clears the physical obstacle. Tangency blocks communication. The smooth optimization surrogate multiplies equation-(7) connection weights by a sigmoid of segment clearance (temperature 0.15 m). GNN features and edge attributes use these modified weights. Hard CP inference and plotted degrees/components use the blocked binary graph. Robot motion is checked continuously along each held-velocity interval against the inflated circle; robot-pair separation is measured continuously for reporting but is a soft cost, not an acceptance condition. An additional final graph sanity check rejects disconnected graphs or degree below r, regardless of a positive CP prediction. These are necessary conditions, not an exact r certificate. Robot-pair overlap does not reject a trajectory. Acceptance retains CP, obstacle clearance, and the necessary graph checks.

## Results

Trajectory metrics below describe the accepted trajectory if one exists, or the explicitly rejected diagnostic otherwise. They must not be interpreted as a feasible planner output when status is `no_feasible_trajectory`.

| Case | Status | Initial CP | Minimum CP | CP with no occlusion¹ | Min degree | Max components | Robot overlap pairs² | Goal error (m) | Solve (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| r10_obstacle | feasible | 22 | 22 | 22 | 30 | 1 | 427 | 0.002 | 301.5 |
| r20_obstacle | feasible | 22 | 22 | 22 | 30 | 1 | 423 | 0.040 | 295.6 |
| r25_obstacle | no_feasible_trajectory | 22 | 22 | 22 | 30 | 1 | 421 | 0.042 | 278.7 |

- r10_obstacle: maximum 0 links removed by occlusion; without occlusion the same motion has minimum degree 30 and at most 1 components.
- r20_obstacle: maximum 0 links removed by occlusion; without occlusion the same motion has minimum degree 30 and at most 1 components.
- r25_obstacle: maximum 0 links removed by occlusion; without occlusion the same motion has minimum degree 30 and at most 1 components.

¹ Same trajectory positions with the obstacle removed from communication calculations. This isolates occlusion's graph effect. Any baseline rows, when present, are separate optimized runs without the obstacle. This visualization update reruns the three obstacle cases only. Obstacle seeds use visibility-graph detours: 40 whole-team upper-side, 40 whole-team lower-side, 20 individually shortest-side candidates. Side assignments are initial proposals; optimization does not enforce a split. Baselines use the original straight-line seeds. Consequently the baseline comparison changes both the environment and initialization.

² Distinct robot pairs that come closer than 0.4 m at any continuous interval. The soft separation penalty targets 0.45 m; this is not a hard robot-pair filter. Zero obstacle penetration does not imply zero robot-pair collisions.

`no_feasible_trajectory` means no candidate passed all final checks. Video and reported diagnostic metrics then describe the lowest-cost obstacle-clear rejected candidate, explicitly labeled **REJECTED DIAGNOSTIC**. They are not an accepted plan. A feasible status means acceptance by the configured CP/obstacle/graph filters; it does not certify robot-pair collision avoidance. Costs select across initial proposals and all 5 updates (600 evaluated candidates per case). Solver time includes optimization, hard CP scoring and final filters; excludes calibration/model setup, detour initialization, post-run graph diagnostics and rendering.

CP bounds are model predictions calibrated on unobstructed radius graphs. Nominal 90% coverage has not been validated for the occluded graph distribution or selection over many candidates. No exact r-robustness is computed for 50 robots. Multiple components establish disconnection (r = 0); degree below target proves the requested r cannot hold. A connected graph with sufficient degree does not establish r-robustness. If an initial CP bound is below the target, failure is present before the robots encounter the obstacle.

These outcomes apply to one saved geometry, random seed 42 and only five updates. They do not establish that a collision-free or robust solution is impossible with other initial proposals or a larger optimization budget.

## Correction to earlier single-integrator experiments

Earlier SI runs simulated candidates correctly but evaluated the base objective using double-integrator dynamics. These older SI optimization comparisons are superseded and marked in `reports/trials/11-12/single_integrator_trials/SUPERSEDED.json`. This study uses the corrected SI objective and corrected no-obstacle baselines. A regression verifies the SI goal cost and its analytic control gradient. Earlier DI results are unaffected.

## Candidate filtering

| Case | Evaluated | CP passes | Obstacle rejects after CP | Robot separation rejects after CP | Graph rejects after CP | Accepted |
|---|---:|---:|---:|---:|---:|---:|
| r10_obstacle | 600 | 539 | 360 | 0 | 58 | 121 |
| r20_obstacle | 600 | 434 | 305 | 0 | 1 | 128 |
| r25_obstacle | 600 | 0 | 0 | 0 | 0 | 0 |

The fixed start CP bound is included. For r=25, its value 22 already prevents every candidate from passing CP, before any obstacle encounter.

## Videos

[Watch all three targets sequentially at full resolution](three_targets.mp4).

- [r=10 obstacle motion](r10_obstacle.mp4) · [preview](r10_obstacle.png)
- [r=20 obstacle motion](r20_obstacle.mp4) · [preview](r20_obstacle.png)
- [r=25 obstacle motion](r25_obstacle.mp4) · [preview](r25_obstacle.png)

Movies follow one trajectory over physical time; they do not depict optimization iterations. `selected_population=0` in the JSON means the initial detour proposal remained the best eligible candidate after all five updates.

## Run from your terminal

```bash
cd /home/robin/Seans_Project/DASC/GNN-Based_r-robustness_multi_robot/jax_GNN
JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_obstacle_trials --conditions obstacle
JAX_PLATFORMS=cpu .venv/bin/python -m planning.report_obstacle_trials
.venv/bin/python -m planning.visualize_obstacle_trials --combine
```

Completed cases are reused; choose a different `--output` for a fresh study. Videos and preview PNGs are next to the case JSON files. `--all` renders baseline videos too. `validation.json` independently checks saved controls, SI rollout, speed limits, obstacle clearance and collision counts.
