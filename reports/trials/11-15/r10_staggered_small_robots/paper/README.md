# r=10: staggered passage with smaller robots

The single-integrator dynamics allow a robot to wait by commanding zero velocity. Earlier proposals sent robots through the obstacle region at similar times. This experiment introduces launch delays, intermediate pauses, and separate radial lanes as initial control proposals; the optimizer may change those controls. Waiting is proposed, not enforced as a motion constraint.

A thin chain can maintain connectivity without meeting r=10. The planner still applies the CP target, hard obstacle clearance, and necessary degree/connectivity checks. A positive learned CP prediction and sufficient degree do not prove exact r-robustness for this 50-robot system.

## Configuration

- Required robustness: **10 only**; 50 robots and 100 particles.
- Single integrator; dt=0.05 s, 320 future steps, 16 s horizon; hard velocity norm ≤3 m/s.
- Robot body radius **0.10 m**, diameter 0.20 m. Collision-penalty threshold **0.25 m** gives a nominal 0.05 m surface margin.
- Robot collision weight **1000**; robot-pair collision rejection **off**. Overlaps are measured, not removed by the final filter.
- Circular obstacle radius 5 m; communication range 3 m; obstacle blocks motion and line-of-sight communication. Goal arrival remains soft.
- 10 optimization updates, seed 42. Initial proposals use 5 spatially ordered cohorts, launch/intermediate delays, 1.2 m lane variation, 80% waiting proposals and 40% independent shortest-side proposals. No 25/25 side ratio is imposed.
- Same saved start/goal assignments as the previous study, about 20.7–27.1 m apart.

## Results

| View | Passes configured filters | Min CP | Min degree | Max components | Wait near obstacle (robot·s) | Body overlap pairs | Goal error (m) |
|---|---|---:|---:|---:|---:|---:|---:|
| selected | True | 18 | 20 | 1 | 53.00 | 258 | 0.048 |
| waiting | True | 18 | 20 | 1 | 53.00 | 258 | 0.048 |
| split | False | 11 | 15 | 2 | 0.00 | 189 | 0.046 |

Optimization plus final filtering took **486.3 s**, excluding model calibration/setup, seed construction, diagnostics and rendering.

Waiting uses speed <0.05 m/s while more than 0.5 m from the assigned goal. Final stopping at the goal is excluded. Near-obstacle waiting also excludes the initial start neighborhood and uses a band within 3 m of the obstacle surface. Waiting totals are **robot-seconds**, not elapsed scene time. For example, ten robots pausing for one second contribute ten robot-seconds.

`selected` is the planner's lowest-cost accepted trajectory when available. `waiting` is the lowest-cost eligible waiting example if one exists, otherwise an explicitly rejected diagnostic. If they are identical, the waiting links refer to the selected files. The JSON provenance records the selected population and particle: population 0 means an initial proposal remained best after optimization. Movies show physical motion time, not optimization iterations. `split` is an archived two-sided candidate and is not substituted for the selected plan. Its eligibility is reported independently. These examples do not establish that another feasible or lower-cost schedule does not exist.

CP traces are learned predictions on hard graphs. Calibration coverage has not been validated for adaptive trajectory selection in this environment. Exact r is not computed for 50 robots. Multiple connected components establish r=0 at those samples; a connected graph with degree ≥10 is only a necessary check. Neither acceptance nor the smaller collision threshold certifies collision-free motion.

## Publication assets

- **Selected**: [video](selected_motion.mp4), [vector PDF](selected_figure.pdf), [editable SVG](selected_figure.svg), [600 dpi PNG](selected_figure.png), [snapshot PDF](selected_snapshots.pdf).
- **Waiting**: [video](selected_motion.mp4), [vector PDF](selected_figure.pdf), [editable SVG](selected_figure.svg), [600 dpi PNG](selected_figure.png), [snapshot PDF](selected_snapshots.pdf).
- **Split**: [video](split_motion.mp4), [vector PDF](split_figure.pdf), [editable SVG](split_figure.svg), [600 dpi PNG](split_figure.png), [snapshot PDF](split_snapshots.pdf).

Vector figures are 7.2 inches wide, with embedded TrueType fonts in PDF and editable text in SVG. PNG exports are 600 dpi. Static figures avoid repeating 50 ID labels in every panel; the video detail view retains robot/goal IDs. Movies use H.264, 1920×1080, 20 fps synchronized with the simulation timestep. No artificial coordinate smoothing is applied.

**Suggested caption:** Staggered passage of 50 single-integrator robots around a circular obstacle with required robustness r=10. Red disks show robot bodies to scale; green markers indicate assigned goals; orange outlines identify waiting robots (<0.05 m/s before goal arrival). Gray dashed edges are communication links within 3 m with unobstructed line of sight. The lower panels show the predicted CP lower bound, hard-graph degree and component count, waiting-robot counts, and sampled pairwise separation. The 0.25 m separation target is a soft penalty; the robot diameter is 0.20 m. CP predictions and necessary graph checks do not establish exact r-robustness after trajectory selection.

## Reproduce

```bash
cd /home/robin/Seans_Project/DASC/GNN-Based_r-robustness_multi_robot/jax_GNN
JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_obstacle_trials --targets 10 --conditions obstacle --obstacle-radius 5 --robot-radius .1 --minimum-separation .25 --individual-route-fraction .4 --bounded-seed-timing --waiting-fraction .8 --lane-width 1.2 --iterations 10 --record-split --output reports/trials/11-15/r10_staggered_small_robots
JAX_PLATFORMS=cpu .venv/bin/python -m planning.publish_staggered --include-split-video
```

Use `--figures-only` to export static assets without encoding movies. The CSV and JSON manifest contain continuous collision metrics, waiting statistics, and independent rollout/speed/obstacle checks. Historical result folders are preserved.
