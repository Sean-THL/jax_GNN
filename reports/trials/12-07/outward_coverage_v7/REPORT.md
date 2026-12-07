# V7: every drone seeks outward coverage

This standalone task gives all 50 robots the same outward objective. V5's assigned directions and V6's leader/follower task are preserved. V7 has no leader masks, follower masks, assigned per-robot destinations, fixed relay IDs or prescribed waiting times.

## Objective

Four shared soft target regions lie at (6, 0), (0, 6), (−6, 0), (0, −6) m. For every robot i, its terminal attraction is

`a_i = −τ log Σ_k exp(−||p_i − g_k||² / τ)`.

All robots receive equal weight. A robot can change which direction is most attractive as its position changes; there is no fixed target assignment. The soft minimum approximates distance to the nearest shared region. It encourages outward motion but is not a hard requirement for every robot to move a prescribed distance.

The coverage cost adds the mean attraction, a nearby-pair crowding cost, a swarm-centroid cost, and a balance cost for the soft target occupancies:

`J_coverage = 100 × [mean(a_i) + 5 × 0.7² × crowding + 4 × ||mean(p) − center||² + balance]`.

Here `crowding` is the off-diagonal mean of `exp(−||p_i−p_j||² / (2×0.7²))`. `balance` is the mean squared target radius multiplied by `Σ_k (mean_i softmax(−distance²/τ)_ik − 1/4)²`. Centering and balance discourage translating the entire swarm toward just one shared region. This is a weighted coverage proxy, not a proof of maximal covered area.

The full objective retains motion, soft robot-pair avoidance (weight 1000; preferred separation 0.25 m), speed, control, control-change, soft degree and smooth GNN–CP costs. The old assigned-goal term and V5 variance reward both have weight zero. Gradients flow through the new terminal cost, SI rollout and velocity controls. Smooth GNN–CP gradients are added as before.

## Planning and acceptance

- One-shot SVGD, 40 joint-trajectory particles, 8 updates; 320 SI control intervals × 0.05 s = 16 s.
- 50 robots; hard velocity norm bound 3 m/s; communication radius 3 m; body radius 0.10 m.
- Seed 42; independently sampled compact initial swarm, minimum initial separation 0.26 m.
- Initial guesses explore outward extension and radial speed profiles with smooth ramps. These are only initial guesses: no role, launch delay or profile is enforced during optimization. The seed includes stationary and expanding joint plans. The selected population is **8** (population 0 is initialization), particle **4**.
- Every candidate is checked using hard-graph CP predictions, necessary graph conditions, workspace bounds and the separate conservative continuous global-r certificate. Robot-pair collisions remain a soft cost, with no final collision rejection.
- For each SI interval the certificate uses common endpoint edges and may choose different certifying clique identities. These edges persist between endpoints for linear SI motion. The resulting certificate proves global r ≥ 10 along the full path; the CP prediction alone does not provide that continuous-time proof.
- The cheapest passing candidate across tested populations is selected. No passing candidate means no feasible trajectory.

## Recorded CUDA result

| Measurement | Result |
|---|---:|
| Planner status | feasible |
| Optimization and filtering | 181.3 s |
| Minimum CP prediction | 16 |
| Continuous certified r | 10 |
| Minimum degree | 24 |
| Maximum components | 1 |
| Hull area, initial → final | 4.81 → 13.21 m² |
| Diameter, initial → final | 2.60 → 4.31 m |
| Robots with positive radial gain | 50 / 50 |
| Robots with radial gain > 0.1 m | 50 / 50 |
| Minimum / median radial gain | 0.650 / 0.936 m |
| Physical body-overlap pairs | 1 |
| Minimum continuous separation | 0.164 m |
| Robots within 0.5 m of a shared target | 0 / 50 |

Body overlap is measured continuously along linear SI intervals using a 0.20 m body diameter. Zero overlap in a run is an observation; avoidance is still soft. Target arrival is also soft. Slow/supporting motion can emerge from the tradeoff between outward coverage and network acceptance, but this is not a designed leader-follower controller, a receding-horizon controller or a globally optimal solution. This single seed does not establish a success-rate improvement.

The accepted incumbent cost improves from 2090.00 at initialization to 1934.55 after update 8. Final radial gains range from 0.65 to 1.07 m. The final nearest-target diagnostic counts are 13 east, 12 north, 13 west and 12 south; these are measured outcomes, not assigned group sizes.

## Files and reproduction

- New task: `planning/outward_coverage.py`.
- New runner: `planning/run_outward_coverage.py`.
- New configuration: `planning/examples/outward_coverage_v7.json`.
- Existing planner's optional `task_cost` hook defaults to None; old task costs remain unchanged.
- Raw trajectory, controls, per-waypoint CP/degree, radial gains and certificate witnesses: `svgd.json`.
- Interactive light-theme 3D view: `reports/demos/V7/playback.html`.
- Actual recorded browser animation: `reports/demos/V7/svgd_v7.mp4`.

From the `jax_GNN` directory:

```bash
JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_outward_coverage \
  --scenario planning/examples/outward_coverage_v7.json \
  --output reports/trials/12-07/outward_coverage_v7
.venv/bin/python -m planning.publish_corridor \
  --input reports/trials/12-07/outward_coverage_v7 --results svgd \
  --html-only --destination reports/demos/V7/playback.html
.venv/bin/python -m planning.render_corridor_3d \
  --input reports/demos/V7/playback.html --camera group --fps 30 \
  --output reports/demos/V7/svgd_v7.mp4
python3 -m http.server 8080 --bind 127.0.0.1
```

Open http://127.0.0.1:8080/reports/demos/V7/playback.html . The 3D scene visualizes planar SI trajectories; it does not add vertical dynamics. Use a new output directory after changing settings; cached results/restarts validate configuration, inputs, task source and model signatures. Rendering refuses to overwrite an existing MP4.

Validation: all 123 tests passed. Independent replay verified all 320 stored certificate witnesses, with maximum SI position residual 1.20×10⁻⁷ m and maximum control norm 0.1035 m/s. `validation.json` records the exact source and model hashes.
