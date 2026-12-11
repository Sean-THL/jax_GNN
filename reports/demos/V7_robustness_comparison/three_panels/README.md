# Three-panel spreading comparison

Simplified presentation of the same accepted r = 10, 15 and 20 trajectories. Each panel shows its final spread area directly in its heading. The time-series chart is omitted. The final-area labels refer to t = 16 s throughout video playback.

- [Final three-panel image](poster.png)
- [Three-panel video](robustness_10_15_20.mp4)
- [Video player](playback.html)
- [Original experiment details and limitations](../README.md)

Regenerate from `jax_GNN` with:

```bash
.venv/bin/python -m planning.visualize_robustness_comparison \
  --panels-only --fps 24 --output reports/demos/V7_robustness_comparison/three_panels
```

Use a new output directory if an MP4 already exists. Add `--preview-only` to render the images only. This command renders saved planner results; it does not run a new optimization.
