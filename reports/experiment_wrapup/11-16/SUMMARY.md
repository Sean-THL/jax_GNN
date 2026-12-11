# Experiment overview — soft robot-to-robot collision avoidance only

We tested ways to guide multi-robot trajectories toward assigned goals while meeting a predicted graph-robustness target. This overview excludes every result selected using a hard robot-to-robot collision filter. Robot avoidance remains a weighted cost; the later obstacle studies retain hard obstacle clearance and CP/necessary graph checks.

## What we tested

| Phase | Settings varied | What the saved results show |
|---|---|---|
| Waypoint planners | Simple, soft degree, GNN–CP–SPSA and GNN–CP–autodiff; hard/smooth communication; robot count, waypoint count and dt | Small-team examples meet CP and exact r=5. Larger-team examples use predictions. Timing differences are single-run observations. |
| Goal and dynamics studies | Fixed versus soft endpoints; double-integrator transfers and independent random goals | Goals can be approached using soft costs. Saved 10 m/50 m and random-goal videos demonstrate the physical rollout; they do not certify collision safety. |
| Collision-weight sweeps | 15/50/100 particles; weights up to 1,000,000; 50 robots at r=21/20 and 25 robots at r=10 | No tested weight eliminates physical overlaps. More weight or more particles does not consistently reduce the number of colliding pairs. |
| Corrected SI obstacle studies | 50 robots, 100 particles, r=10/20/25; circle radius 3 or 5 m; communication range 3 m | r=10/20 selections stay connected and pass configured checks, but still collide. r=25 already fails its initial predicted bound of 22. |
| Natural side choices | Independent shortest detours with no fixed group sizes | Two-sided candidates naturally use 29 above and 21 below. They split into two components and are rejected; actual r=0 during disconnection. |
| Waiting and smaller robots | r=10 only; radius 0.10 m; soft separation 0.25 m; 100 particles; 10 updates; staggered cohort/lane proposals | The selected trajectory includes waiting and stays connected along one side, but still has robot overlaps. |

## Best tested collision-weight selections

All these rows use double-integrator dynamics and soft robot-pair avoidance. Body radius is 0.20 m, so overlap means center separation below 0.40 m. Counts are distinct robot pairs that overlap at any time, including between waypoints.

| Robots | Required r | Particles | Best tested collision weight | Overlap pairs |
|---|---|---|---|---|
| 50 | 21 | 15 | 6900 (smallest tied weight) | 270 |
| 50 | 21 | 50 | 100000 | 282 |
| 50 | 21 | 100 | 1000 | 262 |
| 50 | 20 | 50 | 100000 | 282 |
| 50 | 20 | 100 | 1000 | 262 |
| 25 | 10 | 50 | 100 | 58 |
| 25 | 10 | 100 | 1000 | 46 |

These are finite-search results, not universal optimal weights or safe trajectories. Pair-count denominators are 1,225 for 50 robots and 300 for 25 robots.

## Latest r=10 result

The current setup uses 50 single-integrator robots, a 5 m circle, 3 m communication range, dt=0.05 s and a 16 s horizon. Robot radius is 0.10 m and the soft collision threshold is 0.25 m, with collision weight 1000. Goals remain soft.

Waiting is introduced in initial proposals through five cohorts, delayed departures and pauses along the route. The optimizer adjusts the controls; this is not a reactive rule that pauses when CP drops. The selected trajectory is particle 13 after update 10:

- 40 robots pause; waiting near the obstacle totals 53 robot-seconds.
- Minimum predicted CP bound: **18**, against required **10**.
- Minimum hard degree: **20**; maximum connected components: **1** at sampled waypoints.
- Mean goal error: **0.048 m**; solving time: **486.3 s** for the completed run.
- **258 overlapping robot pairs remain.** This accepted trajectory is not collision-free.

[Watch the selected waiting motion](../../trials/11-15/r10_staggered_small_robots/paper/selected_motion.mp4) · [Publication figure](../../trials/11-15/r10_staggered_small_robots/paper/selected_figure.pdf) · [Captions and all assets](../../trials/11-15/r10_staggered_small_robots/paper/README.md).

## What we can conclude

The experiments demonstrate executable GNN/CP-guided planning, different proposal and dynamics choices, and a selected plan with waiting. They do **not** establish that waiting alone improves success: robot size, collision threshold, lanes and iteration count changed simultaneously. A matched waiting-on/off experiment has not been run.

CP predictions are not exact robustness certificates after adaptive search. A connected graph with sufficient degree is only a necessary check for r=10. A thin relay chain can preserve connectivity without meeting r=10 redundancy. The sampled two-sided candidates still fail; this does not prove that every possible staggered or relay schedule is impossible.

The earlier SI weight sweep is **superseded** because its base objective used DI dynamics while its candidate simulation used SI. Its soft-policy artifacts are archived separately and are not used for conclusions. Historical files named “100robots” may actually contain 50 robots; the report uses saved geometry/parameters. The actual saved 100-robot smoke test used r=5 and lies outside the checkpoint's calibrated node-count range.

[Full wrap-up, solving times and source links](REPORT.md) · [Every retained saved result](ALL_RESULTS.md) · [CSV](results.csv) · [Superseded SI appendix](superseded_soft_results.csv).
