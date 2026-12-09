# V7: robustness versus outward spread

[Simplified three-panel image](three_panels/poster.png) · [Simplified video](three_panels/robustness_10_15_20.mp4) · [Simplified player](three_panels/playback.html)

Three fresh CUDA SVGD + GNN–CP autodiff runs; 50 robots; R = 3 m; 320 × 0.05 s = 16 s; 40 particles; 8 updates; seed 42. Starts, initial control populations, weights, targets and environment match. Only required robustness changes. Original V7 is preserved.

| Required r | Final footprint (m²) | Final diameter (m) | Minimum CP | Continuous certificate | Overlapping body pairs | Solver (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 13.21 | 4.31 | 16 | ≥ 10 | 1 | 163.3 |
| 15 | 10.50 | 3.89 | 22 | ≥ 15 | 0 | 165.6 |
| 20 | 4.35 | 2.51 | 22 | ≥ 20 | 1 | 165.6 |

The initial footprint is 4.81 m² and diameter is 2.60 m in all three cases. The r = 10 plan spreads most, followed by r = 15. The r = 20 plan remains compact and its footprint contracts slightly. This is the observed finite-budget, single-seed result; it is not proof of the maximum feasible spread or a universal monotonic trend.

All three plans pass the configured final checks and the independent sufficient continuous r certificate. CP is a learned, calibrated prediction; its value is not an exact r measurement. Robot-pair avoidance remains a soft cost: the r = 10 and r = 20 plans each contain one pair with physical body overlap at some point during the motion. Required robustness is a lower threshold, not a claim that actual r equals exactly 10, 15 or 20.

The four green stars at ±6 m are the same shared soft outward targets in every panel. No robot is forced to arrive there; the views deliberately keep them visible. The camera and scale are fixed and identical. The 3D view depicts planar SI motion. Filled regions are convex hulls of robot centers, not communication-range circles. The dashed outline is the initial hull. Traces show actual trajectories; SI positions between samples are linearly interpolated using the held-velocity model.

[Video](robustness_10_15_20.mp4) · [Player](playback.html) · [Final frame](poster.png) · [Validation](validation.json)

From `jax_GNN`, run `python3 -m http.server 8080 --bind 127.0.0.1`, then open http://localhost:8080/reports/demos/V7_robustness_comparison/playback.html .

Full reproduction commands and source trial paths: [experiment guide](../../trials/12-08/v7_robustness_comparison/README.md).
