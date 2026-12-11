# V1 narrow corridor: no path cost, soft pair avoidance

Completed 15 / 15 trials. Weights: [100, 300, 1000, 3000, 10000]; seeds: [42, 43, 44].

50 single-integrator robots; one 0.80 m passage; R = 3 m; required r = 10; 100 joint candidates; 10 SVGD updates; 320 × 0.05 s = 16 s; GNN–CP autodiff; hard SI speed bound 3 m/s.

`path_weight=0`, `collision_filter=false`, `fixed_goal=false`. Robot-pair avoidance and terminal goals are soft. Hard CP, necessary graph, wall-clearance and workspace checks remain active. Historical configurations and demos are preserved.

Body radius is 0.10 m. Body overlaps mean center distance below 0.20 m; the soft penalty threshold is 0.25 m. Both counts are distinct pairs that violate at any time, including motion between waypoints. Passing does not imply collision-free motion or goal arrival. Arrived means terminal error < 0.5 m.

## Per-run results

| Weight | Seed | Status | Min CP | Overlap pairs | Pairs <0.25 m | Min separation [m] | Arrived /50 | Goal error [m] | Solve [s] | Selected update |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 42 | feasible | 22 | 271 | 335 | 0.0003 | 50 | 0.0009 | 12590.7 | 10 |
| 100 | 43 | feasible | 22 | 271 | 327 | 0.0007 | 50 | 0.0009 | 339.2 | 10 |
| 100 | 44 | feasible | 22 | 286 | 355 | 0.0001 | 50 | 0.0008 | 346.3 | 10 |
| 300 | 42 | feasible | 22 | 271 | 332 | 0.0008 | 50 | 0.0025 | 327.5 | 10 |
| 300 | 43 | feasible | 22 | 272 | 328 | 0.0008 | 50 | 0.0026 | 329.5 | 10 |
| 300 | 44 | feasible | 22 | 285 | 354 | 0.0002 | 50 | 0.0025 | 334.4 | 10 |
| 1000 | 42 | feasible | 22 | 269 | 331 | 0.0010 | 50 | 0.0084 | 364.9 | 10 |
| 1000 | 43 | feasible | 22 | 271 | 329 | 0.0000 | 50 | 0.0084 | 367.8 | 10 |
| 1000 | 44 | feasible | 22 | 284 | 350 | 0.0006 | 50 | 0.0082 | 365.4 | 10 |
| 3000 | 42 | feasible | 22 | 259 | 322 | 0.0003 | 50 | 0.0241 | 400.2 | 10 |
| 3000 | 43 | feasible | 22 | 260 | 327 | 0.0001 | 50 | 0.0236 | 404.0 | 10 |
| 3000 | 44 | feasible | 22 | 286 | 346 | 0.0005 | 50 | 0.0271 | 395.7 | 10 |
| 10000 | 42 | feasible | 22 | 262 | 323 | 0.0022 | 50 | 0.0427 | 443.9 | 6 |
| 10000 | 43 | feasible | 22 | 253 | 320 | 0.0005 | 50 | 0.0372 | 452.8 | 5 |
| 10000 | 44 | feasible | 22 | 267 | 329 | 0.0012 | 50 | 0.0497 | 429.5 | 6 |

## Across seeds

| Weight | Completed | Feasible | Zero-overlap runs | Mean overlap pairs | Range | Mean arrived /50 | Mean goal error [m] |
|---:|---:|---:|---:|---:|---|---:|---:|
| 100 | 3/3 | 3 | 0 | 276.0 | 271–286 | 50.0 | 0.0008 |
| 300 | 3/3 | 3 | 0 | 276.0 | 271–285 | 50.0 | 0.0025 |
| 1000 | 3/3 | 3 | 0 | 274.7 | 269–284 | 50.0 | 0.0083 |
| 3000 | 3/3 | 3 | 0 | 268.3 | 259–286 | 50.0 | 0.0249 |
| 10000 | 3/3 | 3 | 0 | 260.7 | 253–267 | 50.0 | 0.0432 |

Among weights feasible for all seeds, weight 10000 has the best tested ranking by zero-overlap runs, then mean body-overlap pairs, then mean goal error. This is a three-seed observation, not a safety guarantee.

## Matching and interpretation

For a given seed, every weight uses identical starts, goal assignments and initial controls (SHA256 recorded in each case). Seeds vary the scene jitter, assignments and proposal timing noise. Only the collision weight changes within a seed. Seed inputs are saved once in `inputs_seed_*.npz`.

Costs with different weights are different objectives, so their total values are not directly comparable. Collision counts, continuous minimum separation, arrival, CP and acceptance are reported separately. Initial proposals are included in selection; selected update 0 means the best passing proposal was retained.

Solver seconds include compilation, optimization and candidate acceptance; scorer setup, post-run metrics and rendering are excluded. Shared GPU/CPU load can affect timing. No exact global-r certificate is applied in this obstacle corridor; CP is a prediction and graph checks are necessary only. CP coverage on occluded graphs has not been validated.

The older collision-weight studies used different geometry, robustness levels, dynamics, robot radii or budgets. This reruns the requested V1 setup with no path cost, rather than treating older numbers as matched baselines.

## Where the costs are defined

- `planning/svgd_cp_planner.py::PlannerConfig`: weight and flag fields.
- `planning/svgd_cp_planner.py::_smooth_cost_single`: goal, path, robot-pair collision and soft-degree terms. Pair cost is collision_weight × sum over states and ordered nonself pairs of max(0.25 − distance, 0)² / [N(N−1)]. Path cost is path_weight × mean squared waypoint displacement; its weight is zero here.
- `planning/control_integrator_planner.py::control_objective`: SI/DI rollout, physical-speed soft penalty, terminal velocity, control effort, optional control-rate and task terms. Control effort (0.01) and terminal velocity (2) remain active; path_weight=0 does not disable them.
- `planning/svgd_cp_planner.py::make_smooth_cp_value_and_grad`: differentiable expected-class GNN–CP shortfall penalty used by autodiff.
- `planning/svgd_cp_planner.py::cp_cost`: discrete hard-graph CP bounds; these feed final acceptance in this study.
- `planning/obstacles.py::obstacle_cost` and `planning/rectangles.py::wall_cost`: obstacle/workspace soft costs.
- `planning/control_integrator_planner.py::plan_control_integrator`: hard acceptance and cheapest passing archive selection.
- `planning/examples/v1_no_path_collision_sweep.json`: new study defaults. Earlier configs keep their historical weights.

## Reproduce

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_corridor_collision_sweep
```

A case is saved in `weight_WEIGHT/seed_SEED/svgd.json`, with its own restart checkpoint. Re-running reuses exact matching completed cases and resumes unfinished checkpoints. Use a new output directory if source, model or settings change.

## Verification and timing note

All 15 saved runs were independently checked for matched seed-input hashes, identical settings apart from collision weight, SI rollout consistency, speed bounds, final goal counts and recomputed continuous pair separations. Source hashes match the executed study. The 24 relevant tests passed. Details are in `validation.json`.

The weight-100, seed-42 run records 12590.7 s and contains a long wall-clock gap during the interrupted session. Other recorded solves take 327.5–452.8 s. Do not interpret the inflated weight-100 average as an optimizer speed comparison.
