# V6: leader–follower spreading

## What changed

Four blue leaders pull east, north, west and south. The 46 coral followers have
no terminal position targets. This adapts the motion pattern in the
[reference Spread out demonstration](https://joonlee16.github.io/playground/strong-r-cbf),
using our own SI model, one-shot SVGD search and GNN–CP objective. The reference's
leader-relative strong-r metric differs from the global graph r required here.
All 50 agents in V6 are nominal; colors identify leader and follower roles.

V5 gave every robot an outward target and rewarded global variance. V6 masks the
goal objective to the four leaders and sets spread_weight to zero. Followers
can reposition through the coupled graph, collision and motion objectives.
Their stored goal coordinates are placeholders excluded from goal cost and
rendering. Goal-arrival counts apply only to leaders.

The original fixed certifying robot IDs are removed. On each SI interval an
adaptive greedy search may choose a different certifying clique, then verifies
r-neighbor growth to the full network. No robot is pinned to a position. A
19-node clique is still a sufficient seed for r=10; the test is conservative
and can reject valid graphs it does not certify. The chosen IDs are recorded
for every interval. See the [V5 proof](../../12-03/four_way_spread_v5_w200/REPORT.md#why-the-extra-certificate-is-sufficient)
for the graph growth and continuous SI argument, which also applies when the
certifying clique changes between intervals.

## Configuration

50 SI robots; global r=10; R=3 m; dt=0.05 s; 320 intervals (16 s); 40 particles;
8 SVGD updates; seed 42. Four soft leader goals lie 6 m from the origin.
Input speed is hard bounded by 3 m/s. Robot radius is 0.10 m; preferred
pair separation is 0.25 m with collision weight 1000. Goal weight is 100,
control-rate weight 1, soft-degree weight 2 and learned CP guidance weight 5.
Followers remain subject to those coupled costs, but have zero terminal goal
weights. No independent all-robot dispersion reward is applied.

The proposal population samples leader displacement and follower response gains.
A spatial influence field deforms each initial follower position smoothly to
provide candidate relay layouts. That field initializes free controls; it is
not enforced during optimization. Smooth small perturbations supply diversity.
The planner can change every robot's controls.

## Recorded result

| Metric | Value |
| --- | ---: |
| Status | feasible |
| Minimum CP prediction | 18 |
| Continuous global robustness certificate | r >= 10 |
| Maximum connected components | 1 |
| Minimum hard degree | 17 |
| Initial / final swarm diameter | 2.82 / 6.12 m |
| Initial / final hull area | 3.73 / 17.74 m² |
| Mean leader outward displacement | 1.94 m |
| Follower RMS displacement | 0.73 m |
| Initial / final mean leader goal distance | 5.02 / 3.09 m |
| Leaders within 0.5 m of goal | 0 / 4 |
| Different certifying relay sets | 46 |
| Physical body-overlap pairs | 0 |
| Minimum continuous pair separation | 0.220 m |
| Accepted candidates across populations | 145 |
| Optimization and filtering | 160.9 s |

Pair avoidance and goals are soft. The measured minimum exceeds the 0.20 m
body diameter but falls below the 0.25 m preferred separation; zero body
overlaps in this trial is not a hard collision guarantee. The four distant
goals remain unreached while the network stays robust. CP is a prediction;
the separate certificate proves the global r bound for all 320 obstacle-free
held-velocity SI intervals. It is not an exact maximum-r calculation or a
leader-relative strong-r measurement.

The baseline REFERENCE moves the leaders directly toward their goals and leaves
followers at their starting positions. It is direct interpolation, not an
optimized or accepted plan. It ends with 5 disconnected components, minimum CP
prediction 0, and no robustness certificate.

This is one seed and one planning budget, not a success-rate study or a fair
runtime comparison against V5 or the external controller. The reported solve
time excludes scorer setup and rendering.

## View and reproduce

- [Interactive V6](../../../demos/V6/playback.html): switch between SVGD and REFERENCE.
- [Close tracking video](../../../demos/V6/svgd_v6.mp4).
- [Wide overview video](../../../demos/V6/svgd_v6_overview.mp4).
- [Unconstrained leader reference](../../../demos/V6/reference_v6.mp4).

The close tracking camera adjusts its distance to keep the swarm readable.
Only four leader goals are drawn. Camera changes do not alter recorded motion.

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_corridor \
  --scenario planning/examples/leader_follower_spread_v6.json \
  --output reports/trials/local/leader_follower_v6
.venv/bin/python -m planning.publish_corridor \
  --input reports/trials/local/leader_follower_v6 \
  --results svgd reference --html-only
python3 -m http.server 8080 --bind 127.0.0.1
```

Open http://127.0.0.1:8080/reports/trials/local/leader_follower_v6/playback.html.
[Scenario](../../../../planning/examples/leader_follower_spread_v6.json) ·
[Task and proposals](../../../../planning/leader_follower_spread.py) ·
[Adaptive certificate](../../../../planning/robust_growth.py).
