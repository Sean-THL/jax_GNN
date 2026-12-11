# Recorded V7 optimizer updates

The Matplotlib animation follows SVGD candidate ID 4 through initialization and all eight updates. It uses a new run of the same V7 configuration: 50 single-integrator robots, 40 particles, 320 control intervals, dt = 0.05 s, R = 3 m, required r = 10, collision weight 1000 and no pair-collision rejection. Original V7 results and slide files are preserved.

This recording captures the optimizer refining full future paths. It does not animate robots executing the final plan. Red circles are hypothetical endpoints at 16 s, with physical radius 0.10 m; hollow markers show fixed starts. Dashed gray lines are the tracked candidate at initialization. Blue lines are that same candidate after the displayed update. Orange highlights robot 38 and arrows from its initial waypoints to updated positions at the same future times. Geometry is not magnified; the detail panel has its own equal-aspect scale.

The focused robot was selected by the largest RMS trajectory change across the recorded horizon. No candidate switching or interpolation is used. Each actual population is held for two seconds, producing an 18 s video. Different candidate identities can supply the green best-passing-cost curve; the blue tracked-candidate identity remains fixed.

| Measurement | Result |
|---|---:|
| Tracked cost, update 0 → 8 | 2173.92 → 1934.53 |
| Best passing cost, update 0 → 8 | 2156.70 → 1934.53 |
| Mean endpoint shift from initialization | 0.303 m |
| Largest waypoint shift | 0.429 m |
| Tracked CP minimum, update 0 → 8 | 21 → 16 |
| Tracked updates passing enabled filters | 9 / 9 |
| Final body-overlap pairs | 1 |

Update 0 is checked explicitly from its recorded candidate paths; it is not the first entry of `planner_report.history`, which starts after update 1. Lower robustness predictions can accompany wider coverage while the required r remains satisfied. The separate continuous certificate proves r ≥ 10 on all SI intervals for the selected result. Pair avoidance remains soft, and the final selected run has one body-overlap pair.

This is an instrumented rerun, not a reconstruction from only the old final trajectory. Small GPU numerical differences occur relative to the earlier run. Recorded solver elapsed time is 496.5 s and includes a long runtime stall; it is not a controlled optimizer timing comparison.

## Reproduce

From `jax_GNN`:

```bash
.venv/bin/python -m pip install -r requirements-visualization.txt
JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_outward_coverage \
  --record-particles \
  --output reports/trials/12-07/outward_coverage_v7_optimizer_recording
JAX_PLATFORMS=cpu .venv/bin/python -m planning.visualize_optimizer_updates \
  --input reports/trials/12-07/outward_coverage_v7_optimizer_recording
```

The second command only renders saved data; it does not run the GNN or optimizer. `--particle` chooses another candidate ID, `--seconds-per-update` changes playback holds, and `--fps` changes video frame rate. A new record output directory is required after changing setup parameters.

`svgd_populations.npz` stores arrays with shape `(9, 40, 320, 50, 2)`, plus population costs and CP minima. `svgd.json` stores selected controls/metrics. The selected path matches population 8, candidate 4 exactly. Recorded start positions are prepended by the visualizer.

Outputs in `optimizer_visualization/`: MP4; snapshots at updates 0, 4 and 8; editable SVG; outlined SVG; PDF derived from that SVG; HTML video player; numeric measurements. These use the supplied academic-figures skill and its bundled Open Sans fonts under the included OFL license. Quantities come directly from recorded runs. Existing planner objectives and defaults are unchanged; `--record-particles` is optional and disables restart checkpoints because snapshots are kept in memory.

Validation: 13 relevant existing tests passed; all nine populations contain finite positions; selected-path agreement was exact; final SVG structural checks passed; the MP4 is 1920×1080, 20 fps, 360 frames and 18 s, and fully decodes without errors. The PDF has a matching 1152×648 pt page box.

The outlined SVG was independently rendered in Chrome and the PDF in Poppler at 1600×900. Their page sizes and visible geometry match; mean absolute RGB difference is 0.710 / 255, attributable to renderer antialiasing. Decoded video start/final frames differ, confirming the exported video shows changes.
