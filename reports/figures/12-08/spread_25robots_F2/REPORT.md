# Spreading network: 25 robots, F=2

25 single-integrator robots spread from a compact initial network while the required robustness r ≥ 5 (F = 2) is enforced. All panels use the same spatial scale. Blue markers show robot positions; dashed gray/orange lines are present communication edges within R=3 m, with orange marking distances at least 85% of R. The four states are the start, the first states reaching one-third and two-thirds of net convex-hull-area growth, and the terminal state. Snapshot r values are exact only when the independent graph analysis proves matching lower/upper bounds; otherwise the proven interval is shown. CP is the separate hard-graph GNN–CP prediction. No attacks or designated malicious robots are simulated. Pair avoidance is soft; 0 distinct body-overlap pairs occur over the accepted trajectory. Node marker size is graphical, not a scaled collision footprint.

## Snapshot values

| Panel | Time [s] | r / proven interval | CP prediction | Min degree | Diameter [m] | Area [m²] |
|---|---:|---|---:|---:|---:|---:|
| (a) | 0.00 | 13 | 13 | 24 | 2.53 | 4.29 |
| (b) | 7.50 | 12 | 10 | 12 | 4.22 | 12.00 |
| (c) | 10.40 | 8 | 7 | 8 | 5.47 | 19.63 |
| (d) | 16.00 | 5 | 5 | 5 | 6.50 | 27.24 |

## Interpretation

F=2 sets the design requirement r≥5; it does not force the initial graph to have exactly r=5. The complete initial 25-node graph is 13-robust. The required r is certified continuously over all 320 SI intervals using the existing clique-growth construction; exact snapshot values are separate offline checks.

The MILP uses disjoint, nonempty membership vectors x,y and minimizes rho subject to degree_i*x_i − Σ_j A_ij*x_j ≤ rho and the analogous y constraints. This equals the minimum over subset pairs of their maximum external-neighbor reachability. Exactness requires optimal solver bounds or a matching independent certificate/upper bound. The new postprocessor is checked against independent exhaustive enumeration on small graphs. It does not change planner gradients or acceptance.

Original start-to-goal dynamics and soft costs come from `reports/trials/12-08/spread_25robots_F2_paper/svgd.json`. The new setup uses SI, 100 particles, 10 updates, 320 × 0.05 s, R=3 m, collision weight 1000, path weight zero, robot radius 0.10 m and soft separation threshold 0.25 m. Shared coverage targets are outside the network close-up. The shown plan is best among tested passing candidates, not a globally maximum-spread proof.

## Reproduce

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_outward_coverage \
  --scenario planning/examples/spread_25robots_F2_paper.json \
  --output reports/trials/12-08/spread_25robots_F2_paper
JAX_PLATFORMS=cpu .venv/bin/python -m planning.publish_spread_robustness
```

PNG, editable SVG, outlined SVG and PDF exports are included for both the network panels and the companion metric plot. `snapshot_analysis.json` stores independent bounds, subset witnesses and provenance. Original V7/V8 scenes are preserved.

## Verification

Recorded SI controls reproduce the positions with maximum error 1.19e-07 m. All 320 held-velocity intervals retain the r≥5 certificate. Snapshot values are exact: 13, 12, 8 and 5; available MILP subset witnesses were independently checked. The node symbols remain schematic in size. Optimization took 284.0 s; population 6, candidate 39 was selected from the archive.

Both outlined SVG exports pass structural checks. The main SVG was independently rendered in Chrome and its PDF in Poppler at 1440×570; their physical dimensions agree and mean RGB difference is 1.163/255. The editable SVG retains text; the portable SVG/PDF use outlined lettering.

Twelve relevant tests passed, including the new solver checks against independent exhaustive enumeration on small graphs and existing outward-coverage/certificate regressions.
