# Speaker notes: GNN–CP Multi-Robot Planning

Suggested speaking budget: 18:38 across 28 slides. Talk mode pauses at each slide end; advance at your own pace. Timings are guidance, not a requirement to read notes verbatim.

## 1. GNN–CP Multi-Robot Planning

Suggested time 0:00–0:08

Introduce the project and point to the corridor and spreading clips. These are saved planar simulation replays.

Evidence: README.md; V3 and V7 footage

## 2. From a graph prediction to a robot trajectory

Suggested time 0:08–0:38

Give the audience the structure before introducing equations. First define the network objective, because connectivity, degree and robustness mean different things. Then explain how the frozen GNN and conformal calibration provide a useful estimate. The middle of the talk shows how that estimate participates in optimization without confusing smooth guidance with discrete acceptance. The final part uses actual recordings and the new fifteen-run corridor study. Invite people to keep two outcomes separate throughout: a plan passing network checks and a plan avoiding physical overlaps.

Evidence: README.md; project overview report

## 3. Two objectives pull on the same robot positions

Suggested time 0:38–1:23

Use the moving team as the concrete motivation. Robot positions determine task progress, pair distances, obstacle clearance and the communication graph simultaneously. In a narrow passage, many robots can occupy similar positions unless the optimization and proposals find a better schedule. In the spreading task, separation improves coverage but removes communication edges. Do not describe this clip as collision-free: pair avoidance is a soft cost. After the clip, explain that a desirable network estimate alone does not solve all these physical tradeoffs.

Evidence: planning/corridor.py; historical V1 clip; V3 poster

## 4. A connected graph can still have a weak bridge

Suggested time 1:23–2:13

Walk through the example carefully. Every robot belongs to one of two triangles. The single edge between the triangles makes the graph connected, and even the least connected vertex has degree two. But choose the two triangles as the disjoint sets in the robustness definition. No vertex has two neighbors outside its triangle, so the graph is not two-robust. This explains why a minimum-degree penalty can encourage a useful necessary condition without proving the global property we want.

Evidence: planning/robust_growth.py; planning/run_experiment.py::exact_robustness; explanatory graph

## 5. Train once; optimize with the model frozen

Suggested time 2:13–3:03

Explain the pipeline in three passes. The top row is offline work: supplied labeled graphs, model training and separate conformal calibration. During planning, sample complete joint controls, roll them through the chosen dynamics and score their future positions. The optimizer changes those controls, then repeats. In parallel with scoring, evaluate hard graphs and the enabled geometry rules, keeping the best eligible candidate across populations. Finally select from this archive. Planning never retrains the GNN, and the cheapest unfiltered candidate is not automatically returned.

Evidence: README.md; planning/control_integrator_planner.py

## 6. Training, testing and calibration have distinct roles

Suggested time 3:03–3:38

Introduce the graph record rather than assuming that robot trajectories directly train the model. The node features are degree and a constant one, with directed graph edges and an integer robustness class. Training and validation select model parameters; the independent test file checks the classifier; calibration supplies the correction used later in CP. These roles must remain separate when interpreting results. The original graph generator and exact labeling process are external to this repository, so avoid implying that the current training command produces labels from scratch.

Evidence: gnn/dataset.py; gnn/cli.py; conformal/scores.py

## 7. The GNN predicts a graph-level robustness class

Suggested time 3:38–4:23

Read the diagram from the robot graph to the graph-level output. Three attention layers combine information across neighbors, with normalization between layers. Mean pooling produces one representation for the whole graph, and the MLP predicts probabilities for robustness classes zero through twenty-five. The degree feature helps expose local structure, but the prediction uses message passing and pooling rather than just selecting the minimum degree. The training objective is ordinary classification cross-entropy with Adam. No classifier accuracy number is shown here because the talk is focused on the verified implementation and planning studies.

Evidence: gnn/models/gatv2.py; gnn/models/weighted_gatv2.py; gnn/cli.py

## 8. Smooth weights must actually gate the messages

Suggested time 4:23–4:58

Explain why passing a smooth number as an edge feature is not by itself enough. The weighted GATv2 implementation uses the connection weight to gate normalized attention, so an off-diagonal edge with zero weight does not send a message. For binary training edges, real weights are one and the implementation retains the existing behavior. Planning uses a fixed edge layout for differentiation. Graph construction and inference are chunked to bound memory. This makes gradients possible while reusing the checkpoint, but it does not make every part of the optimizer GPU-only.

Evidence: gnn/models/weighted_gatv2.py; planning/svgd_cp_planner.py::ConformalGraphScorer

## 9. CP subtracts a calibrated prediction correction

Suggested time 4:58–5:48

Use the small numerical example to make calibration concrete, while explicitly identifying it as an example rather than the deployed checkpoint quantile. Compute the prediction-minus-label score on calibration graphs and choose the finite-sample quantile. For nine scores and ninety percent coverage, the required order statistic is the ninth value; this example gives q equal to three. On a new graph, the classifier predicts twelve and the corrected integer lower bound becomes nine. The computation uses the fixed quantile; it does not use the unknown true robustness of the new graph.

Evidence: conformal/scores.py; numerical example is explanatory

## 10. A CP prediction is not a trajectory certificate

Suggested time 5:48–6:18

Pause before optimization to establish the scope of the evidence. Standard split conformal coverage is marginal over exchangeable graphs; it is not a deterministic statement that every accepted optimized trajectory is robust at every physical time. Necessary graph checks reject obvious failures, but passing them is not a proof. The spreading experiments have a separate sufficient certificate that can prove the requested global r over SI intervals. The corridor does not use that certificate, and CP coverage for occluded obstacle graphs is currently unvalidated. Keep these distinctions in mind when reading the word feasible.

Evidence: conformal/scores.py; planning/robust_growth.py; planning/run_corridor_collision_sweep.py

## 11. A particle is a candidate team plan

Suggested time 6:18–7:03

This is an important correction to a common intuition. A physical robot is not a particle in SVGD. One particle contains the full future control sequence for the whole team. The colored curves inside each panel identify individual robots, while moving between panels changes the candidate joint plan. In the current corridor study, there are one hundred candidate team plans, each with fifty robots and three hundred twenty intervals. SVGD repulsion acts between these full control vectors, not directly as a physical separation force between robots.

Evidence: planning/control_integrator_planner.py; explanatory three-robot diagram

## 12. Choose the dynamics before evaluating the cost

Suggested time 7:03–7:48

Explain how the controls become positions. For the single integrator, control is velocity and the position update is linear in that velocity. For the double integrator, control is acceleration, so both position and velocity are propagated. The hard bound has a different physical meaning in each model. The corridor uses a single integrator with a three-meter-per-second velocity norm bound. Distinguish the physical horizon of sixteen seconds from ten optimizer updates: each update modifies the whole future plan. The repo currently returns one complete plan; it does not repeatedly execute and replan as MPC.

Evidence: planning/dynamics.py; planning/control_integrator_planner.py

## 13. A soft cost is different from a hard rejection

Suggested time 7:48–8:23

Use the disk examples to define collision measurements precisely. Each body radius is ten centimeters, so overlap begins below twenty centimeters of center distance. The soft penalty begins earlier, at twenty-five centimeters. A separated pair can therefore still receive a penalty. Then explain the switches: collision_filter false disables final pair-separation rejection, not the soft cost; fixed_goal false leaves terminal positions free, not free of a goal penalty. Setting the path weight to zero removes that cost term. Wall checks and bounded SI velocity remain hard in the current study.

Evidence: planning/collision_metrics.py; planning/examples/v1_no_path_collision_sweep.json; geometric illustration

## 14. The new corridor cost omits the path term

Suggested time 8:23–9:08

Build the objective as a ledger rather than presenting one unexplained sum. The new corridor removes the path-energy term by setting its weight to zero. The goal term remains at ten, the soft-degree term at two, the learned guidance at five, and the collision weight is the experimental variable. Other existing terms still include obstacle penalties, bounded-speed-related costs, terminal velocity and control effort. Removing J_path does not remove the dynamics or every preference for efficient controls. Do not generalize this new default to historical V7 recordings, whose saved configurations remain preserved.

Evidence: planning/svgd_cp_planner.py::_smooth_cost_single; planning/control_integrator_planner.py::control_objective

## 15. Smooth connectivity makes position changes visible

Suggested time 9:08–9:53

Use the actual implemented equation to explain the difference between the graphs. The hard adjacency remains one until the radius threshold and then switches to zero. The smooth weight decreases continuously with distance inside the radius, which lets the optimizer sense changes before the hard edge disappears. The default sigma normalizes the zero-distance weight to one, with self edges excluded from adjacency. The smooth degree is the row sum of these weights. Notice that the function is zero outside the radius: it is a local gradient mechanism, not an unlimited signal reconnecting arbitrary distant components.

Evidence: planning/connectivity.py; figure is direct equation evaluation

## 16. Differentiate the penalty all the way back to controls

Suggested time 9:53–10:43

Follow the forward and backward arrows. Controls generate positions; positions generate smooth graph weights; the frozen GNN produces class probabilities; expected class minus q gives a continuous robustness surrogate; and the worst future shortfall determines the penalty. JAX applies the chain rule back through this computation to the control sequence. The GNN parameters are fixed: optimization changes robot controls, not model weights. This is also not a separate next-action prediction network. The integer argmax and ceiling used by hard CP are deliberately outside the differentiable guidance path.

Evidence: planning/svgd_cp_planner.py::make_smooth_cp_value_and_grad; planning/control_integrator_planner.py

## 17. SVGD combines improvement with candidate diversity

Suggested time 10:43–11:28

Explain SVGD in two pieces. The cost gradient pulls candidate joint plans toward lower objective values. A kernel term couples candidates and discourages their collapse into the same region of the search space. The result is projected back to bounded controls before the next rollout. Repulsion between particles is not the same thing as inter-robot collision avoidance; physical pair separation needs its own cost or constraint. The alternative MPPI-style implementation scores samples, weights better candidates and resamples around a weighted control mean. Both use JAX evaluation but also have CPU update components.

Evidence: planning/svgd_cp_planner.py::svgd_direction; planning/control_integrator_planner.py; planning/mppi.py

## 18. Watch the optimizer move the waypoints

Suggested time 11:28–12:03

Play the eighteen-second recording once. It holds each actual optimizer population without interpolating a fake trajectory between updates. The same joint candidate, ID four, is followed from initialization through update eight, so there are no apparent jumps caused by selecting another particle. Red circles are future endpoints, not executing robots. After the video, use the focused waypoint comparison to explain that the positions at the same future physical times have moved. The GNN penalty is only one contributor to these changes; SVGD combines all objective gradients and its kernel interaction.

Evidence: Recorded V7 populations, candidate 4; robot 38; planning/visualize_optimizer_updates.py

## 19. Four guidance methods, one separate optimizer choice

Suggested time 12:03–12:38

Position the four names the audience has seen in the code. Simple uses the base objective. Soft degree adds a differentiable penalty for insufficient weighted degree. The SPSA variant evaluates perturbed trajectories through the hard graph and discrete CP rule to estimate a useful movement direction. Autodiff instead uses the continuous GNN surrogate and backpropagates through it. These are guidance formulations; they should not be confused with choosing SVGD or MPPI as the particle optimizer. The corridor sweep fixes both choices: SVGD and GNN–CP autodiff.

Evidence: planning/README.md; planning/svgd_cp_planner.py

## 20. A cheap rejected candidate must not hide a passing plan

Suggested time 12:38–13:23

Use the toy ranking to demonstrate the selection rule. The cheapest candidate has cost five, but its CP bound is below ten, so it cannot be returned. The next candidate passes and is selected in this simplified example. The actual planner applies CP and enabled geometry rules to every evaluated population, including initialization, and retains the cheapest passing candidate across the search. Robot-pair collision rejection is off in these studies, so a low-cost colliding candidate may still pass. In the corridor, wall clearance and necessary graph checks remain enabled.

Evidence: planning/control_integrator_planner.py; numerical selection example

## 21. Evaluate the planner across different environments

Suggested time 13:23–14:03

Orient the audience in the experiment library before showing a quantitative comparison. A single corridor concentrates the team, scattered pillars require routes through an obstacle field, and two layers add sequential constrictions. These are different studies, not a matched three-way benchmark. Saved CP values in these obstacle environments remain predictions with unvalidated occlusion-distribution coverage. The next experiment returns to V1 and controls the setup carefully, changing only collision weight within each seed. The screenshots preserve the original recordings rather than replacing trajectories with prettier motion.

Evidence: reports/demos/V1; reports/demos/V2; reports/demos/V3

## 22. Revisit V1 without the path cost

Suggested time 14:03–14:43

Introduce the new study as a matched factorial comparison. Each seed fixes the starts, assigned goals and all initial control candidates; their hashes were checked across weights. The five collision weights are one hundred, three hundred, one thousand, three thousand and ten thousand. The three seeds vary geometry jitter, assignments and initialization timing. All trials use fifty single-integrator robots, one hundred particles, ten updates and a sixteen-second horizon. Path weight is zero, while pair avoidance and goals remain soft. State that the diagram summarizes the geometry; the actual saved positions include seeded jitter.

Evidence: planning/examples/v1_no_path_collision_sweep.json; planning/corridor.py; study validation.json

## 23. A larger collision weight helps, but does not solve overlap

Suggested time 14:43–15:33

Read both charts together. On the left, every point is a measured seed result and the heavier line is the three-seed mean; the count axis is deliberately zoomed, so quote the actual numbers. Mean body-overlap pairs fall from about two hundred seventy-five at weight one thousand to about two hundred sixty-one at weight ten thousand, a modest improvement rather than elimination. On the right, terminal error grows with stronger collision weighting, although every robot remains inside the goal tolerance. Do not compare total objective values across weights, and do not use the stalled first-run timing as a runtime benchmark.

Evidence: reports/trials/12-07/v1_no_path_collision_sweep/summary.json; aggregate.json; validation.json

## 24. Soft penalties still allow a crowded passage

Suggested time 15:33–16:13

Show the matched physical-time snapshots to explain why a feasible network plan can still be physically crowded. Red bodies overlap at this instant; blue bodies do not. The recent trajectory traces are the same measured time window for both weights. Robot-pair separation is not a final rejection condition, so the search can accept a crowded plan that is otherwise useful and network-eligible. The normal-flow initialization contains no imposed waiting schedule. These observations motivate improving timing or proposal diversity, but they do not prove that a collision-free solution is impossible at this budget or at an untested weight.

Evidence: Matched seed 42, weights 1000 and 10000, saved SI paths at t=8 s

## 25. Outward coverage evolves into an equal-agent task

Suggested time 16:13–16:53

Explain the task-design evolution without ranking these runs as controlled benchmarks. V5 assigns outward directions and uses a dispersion reward. V6 gives four leaders outward goals while allowing followers to reposition. V7 gives every robot the same shared-target attraction, crowding, centering and balance objective. The four target regions are accessible to all agents rather than permanently assigned. This matches the intended question of whether spreading and support roles emerge from the tradeoff with network requirements. Initial radial proposal profiles still influence the search, so avoid claiming fully unconstrained spontaneous role discovery.

Evidence: planning/four_way_spread.py; planning/leader_follower_spread.py; planning/outward_coverage.py

## 26. V7 expands while retaining the requested robustness

Suggested time 16:53–17:33

Play the full sixteen-second spreading clip, then reveal the measured outcomes. All fifty drones increase radial distance by more than ten centimeters. Convex-hull area grows from 4.81 to 13.21 square meters. Minimum CP prediction is sixteen, while a separate adaptive clique-growth construction certifies global r at least ten on every SI interval. Explain the continuous-time argument: a communication edge inside the radius at both interval endpoints remains inside under linear relative SI motion. The final plan still has one overlapping pair. This is a single weighted-cost result, not a global spread optimum.

Evidence: reports/trials/12-07/outward_coverage_v7/svgd.json; planning/robust_growth.py; original V7 video

## 27. The next questions are now measurable

Suggested time 17:33–18:08

Make the limitations constructive and tied to evidence. The corridor study shows that stronger soft pair penalties reduce average overlap counts only modestly. Better temporal proposals or a future hard pair filter are distinct changes that should be compared explicitly. The spreading result demonstrates one desired behavior, but repeated seeds and calibration-distribution checks are needed before broader success claims. Finally, both optimizers currently search one full horizon; receding-horizon control requires its own execution and replanning implementation. These are proposed directions, not capabilities already delivered by the current demos.

Evidence: Corridor sweep REPORT.md; V7 REPORT.md; planning/control_integrator_planner.py

## 28. Connect the learned graph model to a useful robot plan

Suggested time 18:08–18:38

Close by restoring the whole mechanism in three steps. Learn a graph-level estimator and calibrate it; use smooth graph computations to guide motion optimization; then select from candidates that meet enabled acceptance checks. Refer back to the two demonstrations: corridor motion exposes the limits of soft pair avoidance, while outward coverage shows all-agent expansion with a separate continuous network certificate. End with the design question that follows from the experiments: which requirements should be enforced as hard acceptance conditions, and which should remain weighted tradeoffs? Open the floor for discussion rather than claiming the work is finished.

Evidence: README.md; full project code and saved experiment records
