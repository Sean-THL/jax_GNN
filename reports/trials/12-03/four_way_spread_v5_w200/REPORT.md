# V5: four-direction swarm expansion

One compact group of 50 SI robots is pulled toward east/north/west/south goals
about 6 m from the center. R=3 m, required r=10, dt=0.05 s, 320 intervals,
32 particles, 8 SVGD updates, seed 42. Initial diameter is 2.82 m and hull area
is 3.73 m². There are no obstacles. Robot radius is 0.10 m and the soft pair
separation target is 0.25 m. SI speed is bounded by 3 m/s.

## Measured performance

| Case | Final diameter (m) | Final hull area (m²) | Min CP prediction | Max components | Continuous certificate | Overlap pairs | Goal error (m) | Solve (s) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Spread weight 5 | 4.24 | 11.14 | 22 | 1 | r >= 10 | 1 | 4.64 | 112.8 |
| Spread weight 200 | 6.53 | 26.25 | 10 | 1 | r >= 10 | 0 | 3.87 | 115.4 |
| Unconstrained reference | 12.02 | 79.48 | 6 | 4 | No certificate | 140 | 0.00 | 0.0 |

The reference is direct smooth goal interpolation, not an optimized or accepted
plan; its zero solve time is not a speed comparison. It ends in four disconnected
components. Both optimized runs use the same budget; this is a single-seed
comparison, not a success-rate study. Timings include optimization and filtering,
not scorer setup or rendering.

The selected strong-reward result covers about seven times its starting hull
area. Minimum continuous pair separation is 0.258 m, above the 0.25 m soft
target in this particular run. Collision avoidance remains a cost, not a hard
filter. No distant goal is reached within 0.5 m; reaching those targets is
incompatible with the constrained formations found here. This is the best
accepted cost found in the tested search, not a proof of globally maximum spread.

## Cost and acceptance

The task adds `-spread_weight * mean(norm(p_final - centroid_final)^2)` to the
shared control objective. Goal weight 10 pulls each robot toward its own
assigned directional goal; the variance term rewards expansion rather than
moving the whole swarm together. Collision weight stays 1000, control-rate
weight 1, soft-degree weight 2 and learned CP guidance weight 5. Goal positions
and terminal velocity remain soft. The two tested spread weights are 5 and 200.

Every selected trajectory passes hard-graph CP at the start and every waypoint,
hard graph connectivity/degree checks, and the additional graph-growth certificate.
The certificate is independent of the GNN and proves r >= 10 throughout the SI
intervals. CP values are predictions; the displayed value is not exact graph r.

## Why the extra certificate is sufficient

A complete graph on 2r-1 nodes is r-robust: in any two disjoint nonempty subsets,
one has at most r-1 nodes and every one of those nodes has at least r neighbors
outside its subset. Appending a node with at least r neighbors in an existing
r-robust graph preserves the property. The latter growth rule is Theorem 1 with
s=1 in [LeBlanc et al., HiCoNS 2012](https://cps-vo.org/sites/cps-vo.org/files/cpsvo_file_nodes/Consensus_of_Multi-Agent_Networks_in_the_Presence_of_Adversaries_Using_Only_Local_Information.pdf).

For each interval, we take only hard edges present at both ends. In obstacle-free
SI motion each relative position is linear in time, and its Euclidean norm is
convex; an edge within R at both ends remains within R for the full interval.
If this common graph contains the clique core and reaches every other robot
through r-neighbor additions, its r-robust spanning graph exists throughout.
Extra edges cannot remove robustness. Nineteen initially central robot IDs form
the candidate core for r=10; they are free to move while keeping their clique.

This test is conservative. Failure does not prove that the true graph is not
r-robust. The implementation rejects DI and obstacle/occlusion configurations
for this certificate. Earlier scenarios retain their default filters.

Implementation: [growth certificate](../../../../planning/robust_growth.py),
[task generation and metrics](../../../../planning/four_way_spread.py),
[strong configuration](../../../../planning/examples/four_way_spread_v5.json),
[weight-5 configuration](../../../../planning/examples/four_way_spread_v5_w5.json).

## Playback

- [Interactive V5](../../../demos/V5/playback.html): switch between SVGD and REFERENCE.
- [Constrained video](../../../demos/V5/svgd_v5.mp4).
- [Unconstrained reference video](../../../demos/V5/reference_v5.mp4).
- The original V1–V4 demonstrations are preserved.

Run from the repository root:

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_corridor \
  --scenario planning/examples/four_way_spread_v5.json \
  --output reports/trials/local/four_way_spread_v5
.venv/bin/python -m planning.publish_corridor \
  --input reports/trials/local/four_way_spread_v5 \
  --results svgd reference --html-only
python3 -m http.server 8080 --bind 127.0.0.1
```

Open http://127.0.0.1:8080/reports/trials/local/four_way_spread_v5/playback.html.
