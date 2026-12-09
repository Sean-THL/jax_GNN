# Run an experiment and open its Matplotlib animation

From `jax_GNN`, this command runs a **fresh** planner, saves its result, and opens Matplotlib after optimization:

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning.interactive_experiment \
  --scenario planning/examples/interactive_corridor.json
```

Use **Play / pause** and the **Time step** slider. The window initially shows the starts; the saved `experiment.png` shows the accepted trajectory at the final time. This is one-shot trajectory planning, not receding-horizon control. Leave the terminal open while interacting.

Default budget: 50 robots, 100 particles, 10 SVGD updates, 320 future steps × 0.05 s = 16 s; SI velocity dynamics; speed bound 3 m/s; communication radius 3 m; required r = 10; collision weight 1000; path weight 0. Goals and robot-pair avoidance remain soft. Hard obstacle and workspace checks remain enabled. Full planning can take several minutes.

A smaller software-check budget (not a comparable performance benchmark):

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning.interactive_experiment \
  --particles 4 --iterations 1
```

## Change the environment

Copy `planning/examples/interactive_corridor.json` to your own JSON file. The `environment` section is used by **initialization, costs, communication visibility, final geometry checks, and the plot**:

```json
"environment": {
  "workspace_bounds": [-14, -4, 14, 4],
  "rectangular_obstacles": [[-0.4, -4, 0.4, -0.4], [-0.4, 0.4, 0.4, 4]],
  "circular_obstacles": [],
  "initializer": "visibility_graph"
}
```

Rectangles are `[xmin, ymin, xmax, ymax]`; circles are `[center_x, center_y, radius]`, in metres. For example, set `"circular_obstacles": [[-4, 1.5, 0.7]]` to add a pillar. Keep `initializer: "visibility_graph"` when editing geometry. Workspace boundaries are hard; the robots cannot detour outside them.

Optional `environment.start` and `environment.goal` are arrays with one `[x,y]` per robot. Without them, the seed generates independent paired starts/goals around x = −10 and +10 m. Change `experiment.robots` to change that generated population.

| Setting | JSON field |
|---|---|
| Communication radius | `planner.communication_radius` |
| Required CP threshold | `planner.required_robustness` |
| Robot-pair soft penalty weight | `planner.collision_weight` |
| Pair penalty distance | `planner.minimum_separation` |
| Robot body radius | `planner.robot_radius` |
| Number of robots | `experiment.robots` |
| Future steps / sampling time | `experiment.steps`, `experiment.sampling_time` |
| Particles / optimization updates | `experiment.particles`, `experiment.iterations` |
| Random seed | `experiment.seed` |
| Arrival reporting tolerance | `experiment.goal_tolerance` |

`block_communication: true` makes obstacles occlude communication links. `collision_filter: false` keeps robot-pair avoidance soft. `fixed_goal: false` keeps goal arrival soft. Required robustness has one source in this runner: `planner.required_robustness`.

Run your edited file with `--scenario planning/examples/YOUR_FILE.json`. Each run creates a fresh timestamped directory under `reports/interactive/`. It saves `scenario_used.json`, `result.json`, and `experiment.png`. Use `--output <new-directory>` for an explicit destination; existing directories are rejected to prevent accidental reuse. Editing a scenario never updates an old result automatically.

## What actually executes

1. Read and save the scenario. Generate starts/goals, or use your explicit arrays.
2. Check fixed-start validity and whether an individual inflated obstacle provably spans the workspace and separates a start from its entire goal-tolerance region. Proven blockage stops early, with explicit stage flags saying optimization and CP filtering were skipped.
3. Build route/control proposals with a visibility graph. This is a heuristic initializer, not an additional controller. If it cannot find a route, straight proposals are still offered to the actual optimizer. Controls are speed-bounded; endpoints remain free during optimization. This initializer differs from older V1 proposal generation, so fresh runs are not bit-for-bit reproductions of earlier V1 trials.
4. Call the existing `plan_control_integrator`: SI rollout → base cost and gradients → smooth GNN–CP penalty and autodiff → SVGD updates. Score the initial and updated populations.
5. Apply the existing hard-graph CP threshold and continuous obstacle/workspace checks. The hard graph also gets necessary connectivity/degree checks when enabled. Pair rejection occurs only when `collision_filter` is true. Archive the cheapest passing candidate across evaluated populations.
6. Save selected controls, positions, every waypoint's CP/degree/links, checks, goal errors, runtime, and source/model hashes. Matplotlib draws those values. A rejected diagnostic candidate is never substituted for an accepted animation.

Costs: `planning/svgd_cp_planner.py` (`_smooth_cost_single`, `make_smooth_cp_value_and_grad`, `cp_cost`), plus `control_objective` in `planning/control_integrator_planner.py`. Optimization and final acceptance: `plan_control_integrator` in the latter file. Dynamics: `planning/dynamics.py`.

Solver seconds include optimization and candidate filtering; they exclude GNN loading, initialization, postprocessing, and plotting.

## Test a fully blocked environment

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning.interactive_experiment \
  --scenario planning/examples/interactive_blocked.json
```

The wall spans the bounded workspace. The plot displays **NO FEASIBLE START-TO-GOAL ROUTE**, with starts, goals, and the obstacle. It does not animate an accepted trajectory. Its saved stage flags explicitly show that this geometry proof stopped execution before optimization.

Different outcomes are reported separately:

- **Proven blockage:** no continuous route to an opposite-side goal-tolerance region. This is a geometric statement, not a failed optimization attempt.
- **No feasible trajectory found (search):** none of the searched candidates passed the final checks. This does not prove global infeasibility.
- **Filter-passing plan:** a candidate passed the implemented checks. Goal arrival is reported separately. Because goals are soft, staying on the starting side can satisfy motion constraints without completing the task.

The precheck recognizes individual workspace-spanning circular/rectangular obstacles; it does not prove every possible obstruction made from multiple obstacles. Other environments proceed to the actual search and filters.

## Reopen the same saved experiment

```bash
.venv/bin/python -m planning.interactive_experiment \
  --replay reports/interactive/YOUR_RUN/result.json
```

This prints **REPLAY ONLY** and does not run optimization. Run fresh to evaluate edits.

`--no-show` saves a PNG without opening a window. Without a graphical display, the runner also saves the PNG instead of opening a window. For an interactive window, use your normal Ubuntu desktop terminal with DISPLAY/WAYLAND configured and Tk available. Matplotlib and Tk are present in the current environment.

## Meaning of the CP label

The plot labels **CP lower bound**, not exact r. CP is a calibrated graph prediction, not independent verification of true robustness. Graph-level nominal coverage does not establish a simultaneous guarantee for an adaptively selected trajectory, and obstacle-occluded graph calibration has not been validated. Pair avoidance and final arrival remain soft and are reported separately.
