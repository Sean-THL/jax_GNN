# V7 outward coverage: required robustness 10, 15 and 20

Three new matched SVGD + GNN–CP autodiff runs. All use 50 planar single-integrator robots, the same seed-42 initial positions and control proposals, a 16 s horizon (320 × 0.05 s), 40 particles and 8 optimizer updates. Communication radius is 3 m. The original V7 task, weights, proposal range and workspace are retained. Only the required robustness changes.

The four shared outward targets are at (6, 0), (0, 6), (−6, 0), (0, −6) m. Every robot uses the same soft coverage objective; targets are not fixed per-robot destinations. Goal arrival and pair avoidance are soft. Robot radius is 0.10 m; the pair penalty threshold is 0.25 m; collision weight is 1000. This comparison preserves V7's path weight 0.05; the separate corridor no-path study is unchanged.

Each accepted plan passes the hard-graph CP threshold plus the existing necessary graph checks and separate sufficient continuous r-robustness certificate. The certificate uses clique growth on consecutive-endpoint intersection graphs for linear SI motion. Its failure is inconclusive; it is not an exact maximum-r calculation. CP estimates are distinct from this proof.

## Reproduce the actual runs

From the `jax_GNN` directory:

```bash
for r in 10 15 20; do
  JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_outward_coverage \
    --scenario reports/trials/12-08/v7_robustness_comparison/scenario_r${r}.json \
    --output reports/trials/12-08/v7_robustness_comparison/r${r}
done
```

The runner reuses matching completed results and resumes matching restart files. Choose new output directories for a completely fresh run; edit the three scenario files consistently when changing the shared environment or task.

## Render the saved results

```bash
.venv/bin/python -m planning.visualize_robustness_comparison \
  --root reports/trials/12-08/v7_robustness_comparison \
  --output reports/demos/V7_robustness_comparison
```

The renderer refuses rejected plans, verifies matched starts/configurations/budgets and identical initial proposals, checks saved controls against SI rollout and speed bounds, and reruns the continuous certificate. It saves validation data, start/midpoint/final stills, a synchronized 1080p/30 fps MP4 and an HTML video player. The last state is held for 3 s. Use `--preview-only` to inspect stills before encoding the video. An existing MP4 is not overwritten.

The common fixed 3D camera shows the entire planar target layout in every panel; it never auto-zooms to individual swarms. It is a 3D view of 2D SI motion. Interpolated motion follows the actual held-velocity dynamics. CP/degree labels refer to sampled waypoints. The footprint is the convex hull of robot centers; its area and swarm diameter quantify spread. These are single-seed, finite-budget outcomes, not global coverage optima or proof of a universal monotonic relationship between r and spread.

## Open the video player

```bash
python3 -m http.server 8080 --bind 127.0.0.1
```

Open <http://localhost:8080/reports/demos/V7_robustness_comparison/playback.html>.

Actual results will also be recorded in the demo's `validation.json` and `README.md`.
