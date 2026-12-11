# Robot-planning experiment wrap-up — 16 November 2026

**Scope: robot-to-robot collision avoidance is a soft cost. Every result whose saved selection policy enables hard robot-pair collision rejection is excluded. Hard communication graphs and hard obstacle-clearance checks are not excluded.**

The audit retained **111 saved method results**, listed in [ALL_RESULTS.md](ALL_RESULTS.md) and [results.csv](results.csv). It separated 27 superseded soft-collision SI results, 0 exact duplicate artifacts, and 60 hard robot-pair-filter results. These counts describe artifacts, not independent randomized trials. The underlying experiments were not rerun.

[Short overview](SUMMARY.md) · [Complete per-result inventory](ALL_RESULTS.md) · [CSV data](results.csv) · [Audit](audit.json)

The work progressed from waypoint-based planner comparisons, through physical double-integrator tests and collision-weight sweeps, to corrected single-integrator obstacle trials and the r=10 waiting experiment. Collision penalties influenced selection but did not eliminate robot collisions in the retained collision-measured sweeps. The latest selected trajectory includes waiting and passes the configured r=10 checks, but is not collision-free. No matched waiting-on/off experiment has yet established that waiting alone improves performance.

## How to interpret the results

- **CP pass** means a learned hard-graph prediction meets the target at sampled waypoints. It does not establish exact r-robustness or collision-free motion. Exact r was checked only in small-team examples; larger-team values are predictions.
- **Physical overlaps** count distinct robot pairs that overlap at least once under the continuous dynamics model, when those metrics are available. For radius 0.20 m the diameter is 0.40 m; for radius 0.10 m it is 0.20 m. Clearance-violation counts use the separate soft separation threshold.
- A returned or accepted plan can still collide because robot-pair avoidance is soft. For no-feasible outcomes, selected-path metrics are undefined; any shown rejected diagnostic is explicitly labeled.
- Goals are soft in the later standard configurations. The earlier fixed-endpoint visualization is a separate control condition, not the current default.
- Seconds are observed solve times, generally including optimization, final filtering and compilation encountered inside the planner call. Setup/calibration, reporting and rendering are excluded. Shared-population CP-only timings also include screening for the alternate hard policy; those timings are not pure soft-policy benchmarks.
- Changes in body radius, separation threshold, particle count, dynamics, horizon, initialization, cache behavior or iteration count prevent simple causal comparisons. No pooled success rate or universal best weight is inferred.

## Planner formulations

| Method | Guidance during optimization |
|---|---|
| simple | Goal, path/motion, collision and speed costs; control-based variants also include input effort and terminal velocity. |
| soft_degree | Adds a smooth weighted-degree shortfall penalty. It does not use the learned CP bound as its movement penalty. |
| GNN–CP–SPSA | Adds a hard-graph CP shortfall penalty and estimates its gradient from perturbed trajectories. Historical key `gnn_cp` refers to this method. |
| GNN–CP–autodiff | Differentiates a continuous GNN expected-class surrogate through smooth connectivity and robot positions. Hard CP predictions are used separately for acceptance. |

Hard connectivity means binary links within the communication radius; it does not mean hard collision avoidance. Smooth equation-(7) weights provide position gradients. The temporary historical name `cp_penalty` maps to `soft_degree`, not to the learned GNN CP penalty. Later obstacle studies also remove obstructed links and reject disconnected/insufficient-degree candidates. Early legacy artifacts without an explicit final-CP status are labeled separately in the inventory.

## 1. Early waypoint, connectivity and gradient experiments

The early grid varied hard/smooth communication, 10/15/50 robots, waypoint counts and dt. These direct-waypoint trials predate the control dynamics, so their nominal T·dt and coordinate distances should not be interpreted as a validated physical drone simulation. The full saved grid, including unsuccessful CP checks and best-seen/final-selection variants, is retained in the inventory.

| Source | Method | N | Connectivity | Target | CP | Exact r | Seconds |
|---|---|---|---|---|---|---|---|
| [cuda_robots_10_steps_10_iterations_5_seed_42.json](../../filtered_results/10-31/cuda_robots_10_steps_10_iterations_5_seed_42.json) | simple | 10 | hard | 5 | 5 | 5 | 4.828 |
| [cuda_robots_10_steps_10_iterations_5_seed_42.json](../../filtered_results/10-31/cuda_robots_10_steps_10_iterations_5_seed_42.json) | soft_degree | 10 | hard | 5 | 5 | 5 | 2.070 |
| [cuda_robots_10_steps_10_iterations_5_seed_42.json](../../filtered_results/10-31/cuda_robots_10_steps_10_iterations_5_seed_42.json) | gnn_cp_spsa | 10 | hard | 5 | 5 | 5 | 8.530 |
| [cuda_smooth_robots_50_steps_10_iterations_5_seed_42.json](../../filtered_results/10-31/cuda_smooth_robots_50_steps_10_iterations_5_seed_42.json) | simple | 50 | smooth | 5 | 9 | — | 6.034 |
| [cuda_smooth_robots_50_steps_10_iterations_5_seed_42.json](../../filtered_results/10-31/cuda_smooth_robots_50_steps_10_iterations_5_seed_42.json) | soft_degree | 50 | smooth | 5 | 11 | — | 2.150 |
| [cuda_smooth_robots_50_steps_10_iterations_5_seed_42.json](../../filtered_results/10-31/cuda_smooth_robots_50_steps_10_iterations_5_seed_42.json) | gnn_cp_spsa | 50 | smooth | 5 | 11 | — | 6.143 |
| [cuda_autodiff_50robots_10steps_seed42.json](../../filtered_results/11-01/cuda_autodiff_50robots_10steps_seed42.json) | gnn_cp_autodiff | 50 | smooth | 5 | 11 | — | 7.872 |
| [cuda_20261031_123306.json](../../filtered_results/10-31/cuda_20261031_123306.json) | simple | 50 | smooth | 5 | 7 | — | 5.542 |
| [cuda_20261031_123306.json](../../filtered_results/10-31/cuda_20261031_123306.json) | soft_degree | 50 | smooth | 5 | 9 | — | 3.522 |
| [cuda_20261031_123306.json](../../filtered_results/10-31/cuda_20261031_123306.json) | gnn_cp_spsa | 50 | smooth | 5 | 9 | — | 14.177 |
| [cuda_20261031_123306.json](../../filtered_results/10-31/cuda_20261031_123306.json) | gnn_cp_autodiff | 50 | smooth | 5 | 9 | — | 10.044 |

These runs showed that the methods could return CP-passing trajectories and that direct GNN gradients were executable. They were not statistical speed or success-rate comparisons. The SPSA batching microbenchmark matched gradients but did **not** demonstrate a speedup: median separate probes 0.892 s versus batched probes 1.006 s in the saved test. [Batching evidence](../../filtered_results/10-31/cp_probe_batching_benchmark.json).

## 2. Goal conditions, horizon and physical dynamics

We compared fixed versus soft endpoints, short waypoint horizons and 10/25/50 m configured transfers; implemented the double integrator; then visualized 10 m and 50 m transfers and independent random goals. Scenario configuration alone is not counted as a completed CUDA trial. The fixed-goal case is retained as a historical experiment; subsequent standard runs keep goal arrival soft.

| Source | Method | Dynamics | N | Steps | Nominal horizon (s) | Fixed endpoint | CP | Exact r | Goal error | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| [metrics.json](../../visualizations/11-02/10robots_10steps/metrics.json) | simple | waypoints | 10 | 10 | 2 | — | 5 | 5 | 0.017 | 3.402 |
| [metrics.json](../../visualizations/11-02/10robots_10steps/metrics.json) | soft_degree | waypoints | 10 | 10 | 2 | — | 5 | 5 | 0.027 | 1.500 |
| [metrics.json](../../visualizations/11-02/10robots_10steps/metrics.json) | gnn_cp_spsa | waypoints | 10 | 10 | 2 | — | 5 | 5 | 0.022 | 6.565 |
| [metrics.json](../../visualizations/11-02/10robots_10steps/metrics.json) | gnn_cp_autodiff | waypoints | 10 | 10 | 2 | — | 5 | 5 | 0.049 | 4.320 |
| [metrics.json](../../visualizations/11-02/10robots_50steps_fixed_goal/metrics.json) | gnn_cp_autodiff | waypoints | 10 | 50 | 10 | YES | 5 | 5 | 0 | 10.848 |
| [metrics.json](../../visualizations/11-02/10robots_50steps_soft_goal/metrics.json) | gnn_cp_autodiff | waypoints | 10 | 50 | 10 | NO | 5 | 5 | 0.022 | 11.410 |
| [metrics.json](../../visualizations/11-02/10robots_5steps_soft_goal/metrics.json) | gnn_cp_autodiff | waypoints | 10 | 5 | 1 | NO | 5 | 5 | 0.091 | 6.728 |
| [metrics.json](../../visualizations/11-09/50robots_r21/metrics.json) | gnn_cp_autodiff | double_integrator | 50 | 320 | 16 | NO | 22 | — | 8.72e-06 | 28.071 |
| [metrics.json](../../visualizations/11-09/double_integrator_10m/metrics.json) | gnn_cp_autodiff | double_integrator | 10 | 200 | 10 | NO | 5 | 5 | 0.062 | 12.825 |
| [metrics.json](../../visualizations/11-09/double_integrator_50m/metrics.json) | gnn_cp_autodiff | double_integrator | 10 | 640 | 32 | NO | 5 | 5 | 2.90e-05 | 29.778 |
| [metrics.json](../../visualizations/11-09/double_integrator_random_goals/metrics.json) | gnn_cp_autodiff | double_integrator | 10 | 800 | 40 | NO | 5 | 5 | 5.70e-05 | 39.739 |
| [metrics.json](../../visualizations/11-09/random_goals_20m_clear/metrics.json) | gnn_cp_autodiff | double_integrator | 10 | 320 | 16 | NO | 5 | 5 | 1.18e-05 | 20.798 |

**10-robot double-integrator validation: 200 steps, dt=0.05 s, 3 updates.**

| Method | CP | Exact r | Min degree | Goal error (m) | Sampled min separation (m) | Seconds |
|---|---|---|---|---|---|---|
| simple | 5 | 5 | 9 | 5.15e-06 | 0.350 | 4.683 |
| soft_degree | 5 | 5 | 9 | 0.045 | 0.350 | 2.602 |
| gnn_cp_spsa | 5 | 5 | 9 | 0.045 | 0.350 | 8.134 |
| gnn_cp_autodiff | 5 | 5 | 9 | 0.073 | 0.350 | 5.327 |

**50-robot four-method comparison: target r=21, 15 particles, 320 steps, dt=0.05 s, 5 updates.**

| Method | CP | Exact r | Min degree | Goal error (m) | Sampled min separation (m) | Seconds |
|---|---|---|---|---|---|---|
| simple | 22 | — | 30 | 0.048 | 0.005 | 32.576 |
| soft_degree | 22 | — | 32 | 0.246 | 0.004 | 30.441 |
| gnn_cp_spsa | 22 | — | 31 | 8.72e-06 | 0.003 | 99.552 |
| gnn_cp_autodiff | 22 | — | 31 | 8.72e-06 | 0.003 | 43.343 |

The legacy filename `100robots_r21_four_methods.json` actually contains **50 robots**. The separate 100-robot smoke run used **r=5**, not r=21. Its CP result is experimental because training/calibration did not extend to 100 robots.

| N | Target | P | CP | Goal error (m) | Seconds |
|---|---|---|---|---|---|
| 100 | 5 | 8 | 12 | 0.185 | 44.646 |

A separate 100-robot r=21 diagnostic recorded CP predictions of zero at the start, several sampled states and the goal despite substantial degrees. The recorded conversation includes 100-robot r=21 terminal output reported no feasible trajectory, but a full saved run for that attempt is not present. No missing full-run timing or success rate is invented. The label r=21 is within the classifier class range; the 100-node graph distribution is outside the calibrated scale, so the failure cannot be explained simply by saying 21 exceeds the training labels. [Diagnostic samples](../../filtered_results/11-09/r21_bound_diagnostics.json).

## 3. Double-integrator collision-weight, particle-count and robustness sweeps

All rows below use soft robot-pair collision avoidance and CP-only selection. The fixed transfer uses 320 steps at dt=0.05 s, 16 s horizon, R=3 m, five updates and seed 42. Acceleration norm is hard bounded by 1 m/s²; speed and goal arrival are soft. Radius 0.20 m and separation target 0.45 m apply to the collision summaries. Body-overlap metrics in the first sweep were recomputed after the body radius was specified.

The 15-particle sweep tested 18 weights from 0 to 1,000,000. Its best tested overlap count was 270 pairs, versus 287 at weight 10. Weights 6900, 7500, 10000, 15000 and 30000 tied; 6900 is the smallest tested member of that tie. No tested weight was collision-free.

| Study | N | r | P | Best tested weight | CP | Overlap pairs | Fraction of all pairs | Goal error (m) | Seconds |
|---|---|---|---|---|---|---|---|---|---|
| DI 15-particle weight sweep | 50 | 21 | 15 | 6900 | 22 | 270 | 0.220 | 1.19e-05 | 42.145 |
| DI particle/weight sweep | 50 | 21 | 50 | 100000 | 22 | 282 | 0.230 | 1.02e-05 | 117.523 |
| DI particle/weight sweep | 50 | 21 | 100 | 1000 | 22 | 262 | 0.214 | 0.518 | 284.699 |
| DI target/team-size sweep | 25 | 10 | 50 | 100 | 13 | 58 | 0.193 | 0.224 | 91.273 |
| DI target/team-size sweep | 25 | 10 | 100 | 1000 | 10 | 46 | 0.153 | 0.837 | 178.459 |
| DI target/team-size sweep | 50 | 20 | 50 | 100000 | 22 | 282 | 0.230 | 1.02e-05 | 115.635 |
| DI target/team-size sweep | 50 | 20 | 100 | 1000 | 22 | 262 | 0.214 | 0.580 | 278.617 |

“Best” here means the minimum saved distinct-overlap-pair count, then clearance-violation count, then smaller weight. It is not a global optimum and does not make these colliding paths safe. Raw counts for 25 and 50 robots have denominators 300 and 1,225 pairs respectively. The full per-weight data are in [results.csv](results.csv) and [ALL_RESULTS.md](ALL_RESULTS.md); no hard-policy comparison rows are included.

The 15-particle sweep selected only initial candidates. Its weight frontier explains why increasing a weight can merely choose another initial trajectory. At 100 particles, some updated candidates passed CP and improved the best tested overlap count, but a larger population did not uniformly reduce collisions. The squared-depth collision penalty does not directly minimize the number of distinct colliding pairs.

## 4. Single-integrator results and correction

The earlier single-integrator weight/particle sweep has **27 retained soft-policy artifacts**, but all are superseded: candidate simulation used SI while the base objective used the DI rollout. They are preserved in [superseded_soft_results.csv](superseded_soft_results.csv) for audit and are excluded from all valid-result conclusions. The corresponding hard-policy files are excluded entirely. [Recorded correction](../../trials/11-12/single_integrator_trials/SUPERSEDED.json). Double-integrator results are unaffected.

The later SI runs use the corrected p[k+1]=p[k]+dt·u[k] objective and rollout, with velocity norm hard bounded by 3 m/s. Hard robot-pair collision rejection is disabled. Goals remain soft.

## 5. Circular obstacle and natural top/bottom experiments

Corrected SI runs use 50 robots, 100 particles, 320 steps, dt=0.05 s, five updates, R=3 m, collision weight 1000, body radius 0.20 m and separation target 0.45 m. The circle blocks motion and line-of-sight communication. Robot-pair avoidance stays soft; obstacle clearance and CP/necessary graph checks remain hard final checks. The original hard-robot-filter obstacle study is omitted.

| Study | View | Obstacle radius (m) | r | Selection status | Metrics refer to | CP | Degree | Components | Overlap pairs | Goal error (m) | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SI obstacle radius 5 | planner result | 5 | 10 | feasible | planner selection | 22 | 31 | 1 | 463 | 0.011 | 262.118 |
| SI obstacle radius 5 | planner result | 5 | 20 | feasible | planner selection | 22 | 31 | 1 | 464 | 0.012 | 235.630 |
| SI obstacle radius 5 | planner result | 5 | 25 | no_feasible_trajectory | rejected diagnostic | 22 | 31 | 1 | 464 | 0.012 | 229.102 |
| SI obstacle radius 3 | planner result | 3 | 10 | feasible | planner selection | 22 | 30 | 1 | 427 | 0.002 | 301.523 |
| SI obstacle radius 3 | planner result | 3 | 20 | feasible | planner selection | 22 | 30 | 1 | 423 | 0.040 | 295.601 |
| SI obstacle radius 3 | planner result | 3 | 25 | no_feasible_trajectory | rejected diagnostic | 22 | 30 | 1 | 421 | 0.042 | 278.692 |

For r=25, the initial graph prediction was already 22, so the target fails before the obstacle encounter. A no-feasible result in these rows is shown with an explicitly rejected diagnostic; it is not an accepted plan.

The enlarged 5 m study also changed initialization: 10 whole-team proposals per side and 80 individually shortest-route proposals. No fixed top/bottom robot ratio was imposed. The archived two-sided candidates naturally used 29 robots above and 21 below, but formed two components and failed the graph checks. Their positive CP predictions do not establish actual robustness: disconnection proves r=0 at those samples. These candidate views are supplementary diagnostics, not additional independent planner runs.

| Parent run | Above | Below | CP | Degree | Components | Eligible |
|---|---|---|---|---|---|---|
| [r10_obstacle.json](../../trials/11-15/r10_staggered_small_robots/r10_obstacle.json) | 29 | 21 | 11 | 15 | 2 | NO |
| [r10_obstacle.json](../../trials/11-15/single_integrator_obstacle_radius5_soft_collision/r10_obstacle.json) | 29 | 21 | 10 | 12 | 2 | NO |
| [r20_obstacle.json](../../trials/11-15/single_integrator_obstacle_radius5_soft_collision/r20_obstacle.json) | 29 | 21 | 11 | 14 | 2 | NO |
| [r25_obstacle.json](../../trials/11-15/single_integrator_obstacle_radius5_soft_collision/r25_obstacle.json) | 29 | 21 | 11 | 16 | 2 | NO |

## 6. r=10 waiting proposals and smaller robots

The final study keeps r=10 only and introduces five spatially ordered cohorts, launch delays, intermediate pauses, and 1.2 m radial lane variation. Eighty percent of initial proposals include waiting; 40% use independent shortest-side choices. These are preplanned candidate timings, not a reactive “pause when CP falls” controller. The optimizer can alter the pauses. A thin communication chain does not imply r=10 redundancy.

Body radius is reduced to 0.10 m, the soft separation target to 0.25 m, and the budget increases to ten updates. All other major scene settings remain R=3 m, obstacle radius 5 m, 100 particles, 320 steps and dt=0.05 s.

| r | Body radius (m) | Soft separation (m) | Updates | CP | Degree | Components | Robots pausing | Wait near obstacle (robot·s) | Overlap pairs | Goal error (m) | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 0.100 | 0.250 | 10 | 18 | 20 | 1 | 40 | 53 | 258 | 0.048 | 486.288 |

The selected plan is also the best eligible waiting example: particle 13 after update 10. Forty robots pause; near-obstacle waiting totals 53 robot-seconds, while the sampled graph stays connected, minimum degree is 20 and the minimum predicted CP bound is 18. The selected plan goes around one side. Its 258 overlapping robot pairs mean it is still not collision-free.

The two-sided candidate from this study is rejected and, in fact, is not a qualifying waiting example near the obstacle. It must not be described as evidence that a staggered full-surrounding strategy was tested exhaustively or proved impossible. No matched experiment with identical geometry, body size, collision threshold, lane proposals and update count but waiting disabled has been completed. The results establish that the selected plan can contain waiting, not a causal improvement in success rate from waiting alone.

## Visualizations and publication assets

- [Early optimization updates](../../visualizations/11-02/10robots_10steps/optimization_updates.mp4)
- [10 robots, random goals about 20 m apart](../../visualizations/11-09/random_goals_20m_clear/network_closeup_20m.mp4)
- [Double-integrator 50 m transfer](../../visualizations/11-09/double_integrator_50m/double_integrator_explained.mp4)
- [3 m obstacle: selections/diagnostics under soft robot avoidance](../../trials/11-15/single_integrator_obstacle_soft_collision/three_targets.mp4)
- [5 m obstacle: rejected natural top/bottom candidates](../../trials/11-15/single_integrator_obstacle_radius5_soft_collision/split_candidates/three_targets.mp4)
- [5 m obstacle: selected plans and r=25 diagnostic](../../trials/11-15/single_integrator_obstacle_radius5_soft_collision/three_targets.mp4)
- [Latest selected waiting motion, 1080p](../../trials/11-15/r10_staggered_small_robots/paper/selected_motion.mp4)
- [Latest publication figure, embedded-font vector PDF](../../trials/11-15/r10_staggered_small_robots/paper/selected_figure.pdf)
- [Latest editable SVG](../../trials/11-15/r10_staggered_small_robots/paper/selected_figure.svg)
- [Latest motion snapshots](../../trials/11-15/r10_staggered_small_robots/paper/selected_snapshots.pdf)
- [Latest captions, validation, PNG exports and reproduction commands](../../trials/11-15/r10_staggered_small_robots/paper/README.md)

## Engineering checks and evidence limits

- SI cost/rollout regression and the full waiting-study test run passed 92 tests. Static assets were exported as PDF/SVG and 600 dpi PNG; movies were checked as 1920×1080 H.264 at 20 fps.
- Batched base gradients, chunked CP graphs and row-wise SVGD distances enabled larger populations. The saved memory check reduced the estimated pair-distance temporary from 4.77 GiB to 48.3 MiB; its 0.287 s standalone CPU update is not a full planner time. [Memory check](../../trials/11-12/robustness_collision_trials/svgd_memory_validation.json).
- The hard-graph cache validation preserved predicted bounds for 390 graphs. This inference check remains useful independently of the superseded SI objective sweep; its timings include warm-cache/compilation effects and are not end-to-end planner speedups. [Cache check](../../trials/11-12/single_integrator_trials/hard_batch_cache_validation.json).
- Console-only/screenshot-only attempts without a saved result are not reconstructed as numerical trials. Configured scenarios without saved execution are not called completed experiments. Killed/interrupted attempts are not counted as no-feasible outcomes; the waiting run preserves its interrupted log separately.
- The archived 100-robot smoke result is r=5 and outside the checkpoint calibration scale. Neither it nor the sampled r=21 diagnostics validates CP at 100 robots.
- No adversarial attack/fault-injection study, CBF controller benchmark, or real-drone execution is reported here; the visualizations simulate planned motion and graph metrics.
- No summary mean runtime, universal optimum, statistical success rate, exact large-team robustness certificate or collision-free guarantee follows from these heterogeneous single-seed trials.

## Audit and reproduction of this wrap-up

The summary is generated directly from saved JSON; original experiments and result files are unchanged. Exclusion metadata in [excluded_hard_filter.json](excluded_hard_filter.json) records paths and policy evidence, not hard-policy outcome tables. [duplicate_artifacts.csv](duplicate_artifacts.csv) lists exact result aliases. [diagnostic_candidates.csv](diagnostic_candidates.csv) prevents candidate views from being mistaken for new trials.

```bash
cd /home/robin/Seans_Project/DASC/GNN-Based_r-robustness_multi_robot/jax_GNN
.venv/bin/python -m planning.summarize_soft_collision_experiments
```
