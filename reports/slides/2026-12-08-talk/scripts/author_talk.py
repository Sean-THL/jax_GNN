"""Author an 18-minute research talk from verified repo code and experiments."""
from pathlib import Path
import json,math,html,re,hashlib,subprocess
import numpy as np
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parents[2];OUT=ROOT/'content/slides'
B='#246e92';T='#22877c';A='#c08331';R='#c74953';G='#8ba1ae';INK='#173c50'
entries=[];svg_id=0

def text(x,y,s,size=26,color=INK,anchor='start',weight='normal'):
 return f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{html.escape(str(s))}</text>'
def rect(x,y,w,h,fill='#edf4f7',stroke='none',rx=8):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}"/>'
def arrow(path,color=B,dash=False):return f'<path d="{path}" fill="none" stroke="{color}" stroke-width="3" {"stroke-dasharray=\"7 6\"" if dash else ""} marker-end="url(#ah)"/>'
def node(x,y,w,title,sub,fill='#edf4f7',color=B):return rect(x,y,w,100,fill)+text(x+w/2,y+39,title,27,color,'middle','bold')+text(x+w/2,y+75,sub,20,'#59717f','middle')
def svg(body,h=480):
 global svg_id
 svg_id+=1
 result=f'<svg viewBox="0 0 1450 {h}" class="visual" role="img"><defs><marker id="ah" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto"><path d="M0 0L7 3L0 6Z" fill="context-stroke"/></marker></defs>{body}</svg>'
 return result.replace('id="ah"',f'id="ah{svg_id}"').replace('url(#ah)',f'url(#ah{svg_id})')
def figure(name):
 s=(ROOT/'assets/figures'/f'{name}.editable.svg').read_text();s=s[s.index('<svg'):]
 ids=re.findall(r'\bid="([^"]+)"',s)
 for old in ids:s=s.replace(f'id="{old}"',f'id="{name}-{old}"').replace(f'url(#{old})',f'url(#{name}-{old})').replace(f'href="#{old}"',f'href="#{name}-{old}"')
 s=re.sub(r'width="[^"]+"','width="100%"',s,count=1);s=re.sub(r'height="[^"]+"','height="100%"',s,count=1)
 return '<div class="plot">'+s+'</div>'
def take(s):return f'<p class="takeaway">{s}</p>'
def eq(s):return f'<div class="equation">{s}</div>'
def add(id,title,chapter,duration,body,notes,sources):
 name=f'{len(entries)+1:02}-{id}.html';(OUT/name).write_text(body+'\n')
 entries.append(dict(id=id,title=title,chapter=chapter,duration=duration,source=name,notes=notes,evidence=sources))
def graph(points,edges,colors=None):
 s=''
 for i,j in edges:s+=f'<line x1="{points[i][0]}" y1="{points[i][1]}" x2="{points[j][0]}" y2="{points[j][1]}" stroke="#a4b9c4" stroke-width="3"/>'
 for i,(x,y) in enumerate(points):s+=f'<circle cx="{x}" cy="{y}" r="15" fill="{colors[i] if colors else B}"/>'
 return s
# 1. Cover: simultaneous real footage, no invented author identity.
add('title','GNN–CP Multi-Robot Planning','',8,
'<div class="talk-cover"><div><h1>GNN–CP<br>Multi-Robot<br>Trajectory Planning</h1><div class="identity named-only">{{authors}}<div>{{logos}}</div></div></div><div class="cover-films"><video data-clip="two-layer" data-start="0" data-end="8"></video><video data-clip="coverage" data-start="0" data-end="8"></video></div></div>',
'Introduce the project as a connection between graph learning and multi-robot motion planning. Point to the corridor and spreading clips as the two questions the talk will answer: can the team travel through constrained space, and can it spread while retaining the requested network robustness? These are saved planar simulations rendered in a 3D viewer. The method is currently one-shot planning, rather than a deployed receding-horizon robot controller.','README.md; V3 and V7 footage')
road=''
for i,(label,detail) in enumerate([('The network','What robustness means'),('The model','GNN training and CP'),('The planner','Dynamics, gradients and filtering'),('The evidence','Corridor and spreading results')]):
 x=i*365;road+=text(x,55,f'0{i+1}',25,G)+rect(x,90,325,7,[B,T,A,R][i])+text(x,155,label,31,INK,weight='bold')+text(x,205,detail,21,'#59717f')
add('roadmap','From a graph prediction to a robot trajectory','Talk overview',30,svg(road,330)+take('The central distinction: a cost guides the search; an acceptance rule decides which plans can be returned.'),
'Give the audience the structure before introducing equations. First define the network objective, because connectivity, degree and robustness mean different things. Then explain how the frozen GNN and conformal calibration provide a useful estimate. The middle of the talk shows how that estimate participates in optimization without confusing smooth guidance with discrete acceptance. The final part uses actual recordings and the new fifteen-run corridor study. Invite people to keep two outcomes separate throughout: a plan passing network checks and a plan avoiding physical overlaps.','README.md; project overview report')
# 3. Concrete motivation, historical recording accompanied by schematic task.
body='<div class="split media-split"><div><p class="lead">A team must make task progress while preserving its communication network.</p><p class="copy">Corridor motion concentrates robots. Outward coverage pulls them apart.</p><div class="mini-key"><span class="dot red"></span> Robots <span class="dash"></span> Communication links</div></div><div><video class="scene-film" data-clip="corridor" data-start="0" data-end="16" data-until="16"></video><div class="video-end" data-at="16"><img src="assets/figures/layers-poster.png"><p>Geometry, communication and pair separation interact.</p></div></div></div>'+take('The planner has to trade task progress against network structure and collision costs.')
add('motivation','Two objectives pull on the same robot positions','Problem',45,body,
'Use the moving team as the concrete motivation. Robot positions determine task progress, pair distances, obstacle clearance and the communication graph simultaneously. In a narrow passage, many robots can occupy similar positions unless the optimization and proposals find a better schedule. In the spreading task, separation improves coverage but removes communication edges. Do not describe this clip as collision-free: pair avoidance is a soft cost. After the clip, explain that a desirable network estimate alone does not solve all these physical tradeoffs.','planning/corridor.py; historical V1 clip; V3 poster')
# 4. A graph counterexample and definition.
p=[(95,130),(35,270),(180,270),(440,130),(365,270),(525,270)];edges=[(0,1),(1,2),(2,0),(3,4),(4,5),(5,3),(2,4)]
s=graph(p,edges,[B]*3+[A]*3)+text(280,335,'Connected, minimum degree 2',27,INK,'middle')+text(280,380,'Still not 2-robust',30,R,'middle','bold')
s+=rect(680,65,735,315,'#edf4f7')+text(715,120,'r-robustness asks about disjoint groups',29,B,weight='bold')+text(715,180,'For every two nonempty disjoint node sets,',26)+text(715,225,'at least one set contains a node with',26)+text(715,270,'r or more neighbors outside that set.',26)+text(715,325,'In the example, each triangle has only one exit.',22,'#59717f')
add('robustness','A connected graph can still have a weak bridge','Network objective',50,svg(s,440)+take('Soft degree is a local heuristic. Global r-robustness is a different graph property.'),
'Walk through the example carefully. Every robot belongs to one of two triangles. The single edge between the triangles makes the graph connected, and even the least connected vertex has degree two. But choose the two triangles as the disjoint sets in the robustness definition. No vertex has two neighbors outside its triangle, so the graph is not two-robust. This explains why a minimum-degree penalty can encourage a useful necessary condition without proving the global property we want.','planning/robust_growth.py; planning/run_experiment.py::exact_robustness; explanatory graph')
# 5. Whole pipeline, timed emphasis restored for the last part.
s='<g data-focus-all-at="30">'
for x,title,sub in [(0,'Labeled graphs','Precomputed integer r'),(500,'Train GATv2','Select validation checkpoint'),(1000,'Calibrate CP','Separate data gives q')]:s+=f'<g class="method-part" data-focus-at="0" data-focus-until="9">{node(x,20,450,title,sub)}</g>'
s+=arrow('M450 70H490')+arrow('M950 70H990')+arrow('M1220 130V170H900V210',G,True)+text(980,158,'frozen model + q',20,G)
for x,title,sub in [(0,'Sample controls','One particle = one team plan'),(375,'Roll out dynamics','Bound inputs, obtain positions'),(750,'Evaluate cost','Smooth graph + GNN penalty'),(1125,'Update particles','SVGD or MPPI')]:s+=f'<g class="method-part" data-focus-at="9" data-focus-until="20">{node(x,220,325,title,sub)}</g>'
s+=arrow('M325 270H365')+arrow('M700 270H740')+arrow('M1075 270H1115')+arrow('M1280 325V360H530V330')
s+=f'<g class="method-part" data-focus-at="20" data-focus-until="30">{node(375,410,500,"Accept and archive","Hard graphs + enabled geometry", "#edf6f1",T)}{node(1000,410,450,"Select after the search","Cheapest passing candidate", "#edf6f1",T)}</g>'+arrow('M530 325V400',T)+arrow('M875 460H990',T)+'</g>'
add('pipeline','Train once; optimize with the model frozen','Pipeline',50,svg(s,535)+take('Every evaluated population contributes candidates. The final choice comes from the passing archive.'),
'Explain the pipeline in three passes. The top row is offline work: supplied labeled graphs, model training and separate conformal calibration. During planning, sample complete joint controls, roll them through the chosen dynamics and score their future positions. The optimizer changes those controls, then repeats. In parallel with scoring, evaluate hard graphs and the enabled geometry rules, keeping the best eligible candidate across populations. Finally select from this archive. Planning never retrains the GNN, and the cheapest unfiltered candidate is not automatically returned.','README.md; planning/control_integrator_planner.py')
# 6. Data roles and the input record.
s=node(0,145,330,'Graph record','degree, edges, robustness')+arrow('M340 195H420')
for y,title,sub,color in [(0,'Training + validation','Default 90 / 10 split of training file',B),(175,'Independent test data','Evaluate the trained classifier',A),(350,'Calibration data','Fit the one-sided correction q',T)]:s+=node(450,y,980,title,sub,'#edf4f7',color)
add('data','Training, testing and calibration have distinct roles','Offline learning',35,svg(s,470)+take('The repo reads existing robustness labels. It does not generate the original exact-r training dataset.'),
'Introduce the graph record rather than assuming that robot trajectories directly train the model. The node features are degree and a constant one, with directed graph edges and an integer robustness class. Training and validation select model parameters; the independent test file checks the classifier; calibration supplies the correction used later in CP. These roles must remain separate when interpreting results. The original graph generator and exact labeling process are external to this repository, so avoid implying that the current training command produces labels from scratch.','gnn/dataset.py; gnn/cli.py; conformal/scores.py')
# 7. Architecture as a visual route, no invented accuracy plot.
s=graph([(80,120),(40,260),(175,310),(270,195),(185,70)],[(0,1),(0,4),(4,3),(3,2),(1,2),(0,3)])
s+=text(145,390,'Node features: [degree, 1]',24,INK,'middle')
for x,title,sub in [(360,'3 GATv2 layers','attention + normalization'),(745,'Graph mean pool','one vector per graph'),(1130,'MLP head','26 class probabilities')]:s+=node(x,160,320,title,sub)
s+=arrow('M295 210H350')+arrow('M690 210H735')+arrow('M1075 210H1120')
add('gnn','The GNN predicts a graph-level robustness class','Model',45,svg(s,440)+eq('P<sub>θ</sub>(r = c | G), c ∈ {0, 1, …, 25}')+take('Adam and cross-entropy train the classifier; the best validation checkpoint is retained.'),
'Read the diagram from the robot graph to the graph-level output. Three attention layers combine information across neighbors, with normalization between layers. Mean pooling produces one representation for the whole graph, and the MLP predicts probabilities for robustness classes zero through twenty-five. The degree feature helps expose local structure, but the prediction uses message passing and pooling rather than just selecting the minimum degree. The training objective is ordinary classification cross-entropy with Adam. No classifier accuracy number is shown here because the talk is focused on the verified implementation and planning studies.','gnn/models/gatv2.py; gnn/models/weighted_gatv2.py; gnn/cli.py')
# 8. JAX adaptation and weighted gate semantics.
s=node(0,40,650,'Training / hard inference','Compact binary edges with unit weights')+node(800,40,650,'Smooth planning inference','Fixed candidate edges, continuous gates')
s+=arrow('M325 150V225')+arrow('M1125 150V225')+node(0,245,650,'Same learned model','Checkpoint-compatible binary behavior')+node(800,245,650,'Differentiate to positions','Zero-weight off-diagonal edges stay silent')
add('jax','Smooth weights must actually gate the messages','JAX implementation',35,svg(s,395)+take('JAX/Flax evaluates batched graph computations. CPU/NumPy still participates in particle updates and geometry checks.'),
'Explain why passing a smooth number as an edge feature is not by itself enough. The weighted GATv2 implementation uses the connection weight to gate normalized attention, so an off-diagonal edge with zero weight does not send a message. For binary training edges, real weights are one and the implementation retains the existing behavior. Planning uses a fixed edge layout for differentiation. Graph construction and inference are chunked to bound memory. This makes gradients possible while reusing the checkpoint, but it does not make every part of the optimizer GPU-only.','gnn/models/weighted_gatv2.py; planning/svgd_cp_planner.py::ConformalGraphScorer')
# 9. Calibration example with honest toy labeling.
s=text(30,35,'Illustrative calibration scores (n = 9)',25,'#59717f')
scores=[-2,-1,0,0,1,1,2,2,3]
for i,v in enumerate(scores):
 x=55+i*70;y=260-v*47;s+=f'<line x1="{x}" y1="260" x2="{x}" y2="{y}" stroke="{G}" stroke-width="3"/><circle cx="{x}" cy="{y}" r="11" fill="{T}"/>'+text(x,395,v,23,INK,'middle')
s+='<line x1="20" y1="119" x2="650" y2="119" stroke="#c08331" stroke-width="3" stroke-dasharray="7 5"/>'+text(30,100,'q = 3 at the finite-sample 90% rank',22,A)
s+=node(770,80,650,'Calibration: score = predicted − true r','q is fit only from calibration labels')+node(770,270,650,'New graph: predicted class 12','Lower bound = ceil(12 − 3) = 9')+arrow('M1095 190V260',T)
add('calibration','CP subtracts a calibrated prediction correction','Conformal prediction',50,svg(s,440)+eq('L<sub>CP</sub>(G) = clip(⌈argmax<sub>c</sub> P<sub>θ</sub>(c | G) − q⌉, 0, 25)')+take('With a required r = 10, the illustrative bound 9 would reject this candidate graph.'),
'Use the small numerical example to make calibration concrete, while explicitly identifying it as an example rather than the deployed checkpoint quantile. Compute the prediction-minus-label score on calibration graphs and choose the finite-sample quantile. For nine scores and ninety percent coverage, the required order statistic is the ninth value; this example gives q equal to three. On a new graph, the classifier predicts twelve and the corrected integer lower bound becomes nine. The computation uses the fixed quantile; it does not use the unknown true robustness of the new graph.','conformal/scores.py; numerical example is explanatory')
# 10. Distinguish levels of evidence.
s=''
for y,title,sub,color in [(0,'Graph-level CP coverage','Marginal calibration statement under exchangeability',B),(165,'Hard graph sanity checks','Connectivity and minimum degree are necessary conditions',A),(330,'Additional V7 certificate','Separate sufficient proof over obstacle-free SI intervals',T)]:s+=rect(0,y,18,105,color)+text(50,y+34,title,30,color,weight='bold')+text(50,y+83,sub,25)
s+=text(1040,70,'Calibration graphs',23,G)+arrow('M1140 100V165',G)+text(1040,210,'Optimized trajectories',23,INK)+text(1040,260,'Selection changes',21,R)+text(1040,295,'the inference setting',21,R)
add('cp-scope','A CP prediction is not a trajectory certificate','Interpretation',30,svg(s,470)+take('Obstacle-occluded graphs and optimization-selected trajectories need their own coverage analysis.'),
'Pause before optimization to establish the scope of the evidence. Standard split conformal coverage is marginal over exchangeable graphs; it is not a deterministic statement that every accepted optimized trajectory is robust at every physical time. Necessary graph checks reject obvious failures, but passing them is not a proof. The spreading experiments have a separate sufficient certificate that can prove the requested global r over SI intervals. The corridor does not use that certificate, and CP coverage for occluded obstacle graphs is currently unvalidated. Keep these distinctions in mind when reading the word feasible.','conformal/scores.py; planning/robust_growth.py; planning/run_corridor_collision_sweep.py')
# 11. Joint candidates: robot color versus particle panel.
s=''
for k in range(3):
 x0=k*490;s+=rect(x0,25,455,365,'#f2f6f8')+text(x0+24,68,f'Candidate {k+1}',30,B,weight='bold')
 for j,color in enumerate([B,A,T]):
  y=140+j*85;end=y+(-35 if k==0 else 35 if k==1 else 5)*(j-1)
  s+=f'<path d="M{x0+45} {y} C{x0+160} {y-35+k*30} {x0+255} {end+25} {x0+395} {end}" fill="none" stroke="{color}" stroke-width="4"/><circle cx="{x0+45}" cy="{y}" r="10" fill="{color}"/>'
 s+=text(x0+225,430,'All robots share this joint plan',22,INK,'middle')
add('particles','A particle is a candidate team plan','Sampling',45,svg(s,475)+eq('U ∈ ℝ<sup>P × T × N × 2</sup> (P particles, T intervals, N planar robots)')+take('The three-robot illustration shows candidate identity. The corridor study searches 100 plans for 50 robots.'),
'This is an important correction to a common intuition. A physical robot is not a particle in SVGD. One particle contains the full future control sequence for the whole team. The colored curves inside each panel identify individual robots, while moving between panels changes the candidate joint plan. In the current corridor study, each candidate contains one hundred? Correct that verbally: there are one hundred candidate team plans, each with fifty robots and three hundred twenty intervals. SVGD repulsion acts between these full control vectors, not directly as a physical separation force between robots.','planning/control_integrator_planner.py; explanatory three-robot diagram')
# 12. Dynamics and two distinct clocks.
s=node(0,10,680,'Single integrator','u is a bounded velocity')+node(770,10,680,'Double integrator','u is a bounded acceleration')
s+=text(30,185,'pₖ₊₁ = pₖ + Δt uₖ',38,B)+text(800,175,'pₖ₊₁ = pₖ + Δt vₖ + ½Δt²uₖ',31,B)+text(800,235,'vₖ₊₁ = vₖ + Δt uₖ',31,B)
s+=text(0,335,'Physical horizon',25,INK,weight='bold')+rect(285,308,1150,25,'#d8e8ee')
for i in range(33):s+=f'<line x1="{285+i*35}" y1="305" x2="{285+i*35}" y2="337" stroke="white" stroke-width="2"/>'
s+=text(285,380,'0 s',23,G)+text(1430,380,'16 s = 320 × 0.05 s',23,G,'end')+text(0,450,'Optimizer updates refine this entire horizon; they are not additional simulated time steps.',26)
add('dynamics','Choose the dynamics before evaluating the cost','Motion model',45,svg(s,485)+take('The new corridor trials use SI with ‖u‖ ≤ 3 m/s. This is one-shot planning, not receding-horizon MPC.'),
'Explain how the controls become positions. For the single integrator, control is velocity and the position update is linear in that velocity. For the double integrator, control is acceleration, so both position and velocity are propagated. The hard bound has a different physical meaning in each model. The corridor uses a single integrator with a three-meter-per-second velocity norm bound. Distinguish the physical horizon of sixteen seconds from ten optimizer updates: each update modifies the whole future plan. The repo currently returns one complete plan; it does not repeatedly execute and replan as MPC.','planning/dynamics.py; planning/control_integrator_planner.py')
# 13. Physical geometry and switches.
s=''
for k,(dist,label,sub) in enumerate([(.15,'Body overlap','Penalty active'),(.225,'Bodies separated','Penalty still active'),(.35,'Beyond soft threshold','No pair penalty')]):
 x=k*490;cx=x+180;cy=200;scale=480
 s+=text(x+220,50,label,27,INK,'middle',weight='bold')
 s+=f'<circle cx="{cx}" cy="{cy}" r="48" fill="#c7495355" stroke="{R}" stroke-width="3"/><circle cx="{cx+dist*scale}" cy="{cy}" r="48" fill="#246e9255" stroke="{B}" stroke-width="3"/><circle cx="{cx}" cy="{cy}" r="120" fill="none" stroke="{G}" stroke-dasharray="7 5"/>'
 s+=text(x+220,365,f'd = {dist:g} m',26,INK,'middle')+text(x+220,410,sub,24,R if dist<.25 else T,'middle')
add('constraints','A soft cost is different from a hard rejection','Constraint settings',35,svg(s,450)+take('New V1: path_weight = 0; collision_filter = false; fixed_goal = false. Positive collision and goal weights still contribute costs.'),
'Use the disk examples to define collision measurements precisely. Each body radius is ten centimeters, so overlap begins below twenty centimeters of center distance. The soft penalty begins earlier, at twenty-five centimeters. A separated pair can therefore still receive a penalty. Then explain the switches: collision_filter false disables final pair-separation rejection, not the soft cost; fixed_goal false leaves terminal positions free, not free of a goal penalty. Setting the path weight to zero removes that cost term. Wall checks and bounded SI velocity remain hard in the current study.','planning/collision_metrics.py; planning/examples/v1_no_path_collision_sweep.json; geometric illustration')
# 14. Cost ledger with new/historical differences.
s=''
items=[('Goal','Terminal position error','10',B),('Pair avoidance','Shortfall below 0.25 m','100–10000',R),('Soft degree','Weighted degree below r','2',T),('GNN–CP','Worst robustness shortfall','5',A)]
for i,(name,meaning,w,color) in enumerate(items):
 y=i*105;s+=rect(0,y+15,12,72,color)+text(38,y+48,name,29,color,weight='bold')+text(425,y+48,meaning,25)+text(1410,y+48,f'w = {w}',27,color,'end')
add('cost','The new corridor cost omits the path term','Objective',45,eq('J = J<sub>goal</sub> + J<sub>pair</sub> + J<sub>degree</sub> + J<sub>GNN–CP</sub> + J<sub>other</sub>')+svg(s,435)+take('Other active terms include obstacle cost, control effort and terminal velocity. Historical V7 keeps its original path and control-rate settings.'),
'Build the objective as a ledger rather than presenting one unexplained sum. The new corridor removes the path-energy term by setting its weight to zero. The goal term remains at ten, the soft-degree term at two, the learned guidance at five, and the collision weight is the experimental variable. Other existing terms still include obstacle penalties, bounded-speed-related costs, terminal velocity and control effort. Removing J_path does not remove the dynamics or every preference for efficient controls. Do not generalize this new default to historical V7 recordings, whose saved configurations remain preserved.','planning/svgd_cp_planner.py::_smooth_cost_single; planning/control_integrator_planner.py::control_objective')
# 15. Hard/smooth graph weight curves.
add('smooth-graph','Smooth connectivity makes position changes visible','Differentiable graph',45,figure('connectivity')+eq('w<sub>ij</sub> = exp(max(R² − ‖p<sub>i</sub> − p<sub>j</sub>‖², 0)² / σ) − 1, σ = R⁴ / ln 2')+take('Hard support changes discretely. Smooth weights provide local gradients; they are zero outside R.'),
'Use the actual implemented equation to explain the difference between the graphs. The hard adjacency remains one until the radius threshold and then switches to zero. The smooth weight decreases continuously with distance inside the radius, which lets the optimizer sense changes before the hard edge disappears. The default sigma normalizes the zero-distance weight to one, with self edges excluded from adjacency. The smooth degree is the row sum of these weights. Notice that the function is zero outside the radius: it is a local gradient mechanism, not an unlimited signal reconnecting arbitrary distant components.','planning/connectivity.py; figure is direct equation evaluation')
# 16. Gradient chain as an annotated causal path.
s=''
for x,title,sub in [(0,'Controls U','decision variables'),(300,'Positions p','SI / DI rollout'),(600,'Weights W','distance + visibility'),(900,'Frozen GNN','expected class'),(1200,'Penalty J','worst-waypoint shortfall')]:s+=node(x,70,250,title,sub)
for x in [250,550,850,1150]:s+=arrow(f'M{x} 120H{x+40}')
s+=arrow('M1325 190V260H100',A)+text(710,245,'Backpropagate ∂J / ∂U',28,A,'middle')
add('gradient','Differentiate the penalty all the way back to controls','Autodiff',50,svg(s,305)+eq('L̃<sub>t</sub> = Σ<sub>c</sub> c P<sub>θ</sub>(c | G<sup>smooth</sup><sub>t</sub>) − q<br>J<sub>GNN–CP</sub> = w<sub>CP</sub> [max(r<sub>req</sub> − min<sub>t</sub> L̃<sub>t</sub>, 0)]²')+take('The gradient tells the optimizer how to change the plan. It does not mean the GNN predicts the next robot action.'),
'Follow the forward and backward arrows. Controls generate positions; positions generate smooth graph weights; the frozen GNN produces class probabilities; expected class minus q gives a continuous robustness surrogate; and the worst future shortfall determines the penalty. JAX applies the chain rule back through this computation to the control sequence. The GNN parameters are fixed: optimization changes robot controls, not model weights. This is also not a separate next-action prediction network. The integer argmax and ceiling used by hard CP are deliberately outside the differentiable guidance path.','planning/svgd_cp_planner.py::make_smooth_cp_value_and_grad; planning/control_integrator_planner.py')
# 17. SVGD without equating particles to robots.
s=node(0,130,430,'Downhill cost direction','Improve each complete team plan')+node(510,130,430,'Kernel interaction','Maintain candidate diversity')+node(1020,130,430,'Bounded updated controls','Roll out and evaluate again')+arrow('M430 180H500')+arrow('M940 180H1010')
s+=text(0,350,'U ← project(U + step size × SVGD direction)',34,B)+text(0,410,'Repulsion acts between control-sequence candidates, not between physical drones.',27,R)
add('svgd','SVGD combines improvement with candidate diversity','Optimizer',45,svg(s,465)+take('MPPI-style search uses weighted samples instead of movement gradients. Both share dynamics and acceptance in this repo.'),
'Explain SVGD in two pieces. The cost gradient pulls candidate joint plans toward lower objective values. A kernel term couples candidates and discourages their collapse into the same region of the search space. The result is projected back to bounded controls before the next rollout. Repulsion between particles is not the same thing as inter-robot collision avoidance; physical pair separation needs its own cost or constraint. The alternative MPPI-style implementation scores samples, weights better candidates and resamples around a weighted control mean. Both use JAX evaluation but also have CPU update components.','planning/svgd_cp_planner.py::svgd_direction; planning/control_integrator_planner.py; planning/mppi.py')
# 18. Actual optimizer recording, then a data-grounded final/initial focus view.
record=REPO/'reports/trials/12-07/outward_coverage_v7_optimizer_recording'
with np.load(record/'svgd_populations.npz') as z:
 pp=z['particle_snapshots'][:,4,:,37];start=z['start'][37]
pp=np.concatenate((np.broadcast_to(start,(len(pp),1,2)),pp),axis=1);lo=pp.min((0,1));hi=pp.max((0,1));span=max(hi-lo);scale=350/span
sx=lambda v:760+(v[0]-lo[0])*scale;sy=lambda v:470-(v[1]-lo[1])*scale
s=text(30,80,'The same joint candidate, before and after',32,B,weight='bold')+text(30,150,'Tracked cost: 2173.92 → 1934.53',28)+text(30,205,'Mean endpoint change: 0.303 m',28)+text(30,260,'Robot 38 is shown at right.',26,G)
for k,col,style in [(0,G,'stroke-dasharray="8 6"'),(8,B,'')]:
 pts=' '.join(f'{sx(v):.2f},{sy(v):.2f}' for v in pp[k]);s+=f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="4" {style}/>'
for t in [80,160,240,320]:
 a,b=pp[0,t],pp[8,t];s+=arrow(f'M{sx(a):.2f} {sy(a):.2f}L{sx(b):.2f} {sy(b):.2f}',A)+text(sx(b)+15,sy(b),f'{t*.05:g} s',21,B)
costs=json.loads((record/'optimizer_visualization/metrics.json').read_text())['tracked_cost']
side=text(35,35,'Candidate 4: actual recorded cost',25,B,weight='bold')
side+='<path d="M65 90V335H650" stroke="#b5c5ce" fill="none"/>'
px=lambda k:65+k*72
py=lambda cost:335-(cost-1900)/300*220
for value in [1900,2000,2100,2200]:side+=text(52,py(value)+6,value,16,G,'end')
allpoints=' '.join(f'{px(k):.2f},{py(c):.2f}' for k,c in enumerate(costs))
side+=f'<polyline points="{allpoints}" fill="none" stroke="{B}" stroke-width="3" opacity=".15"/>'
for k in range(9):
 until=2*(k+1) if k<8 else 18
 points=' '.join(f'{px(j):.2f},{py(c):.2f}' for j,c in enumerate(costs[:k+1]))
 side+=f'<g data-instant data-at="{2*k}" data-until="{until}"><polyline points="{points}" fill="none" stroke="{B}" stroke-width="4"/><circle cx="{px(k)}" cy="{py(costs[k])}" r="6" fill="{B}"/>'+text(35,82,f'Update {k}/8   |   cost {costs[k]:.2f}',24,B)+'</g>'
 side+=text(px(k),370,k,18,G,'middle')
side+=text(350,405,'Optimizer update',22,INK,'middle')+text(35,455,'Red: planned endpoints at 16 s',22,R)+text(35,495,'Blue: current plan. Gray: initial plan.',22,B)+text(35,535,'Hollow markers: fixed robot starts.',22,G)
body='<div class="film-stage optimizer-layout" data-at="0" data-until="18"><video class="team-video" data-clip="optimizer-team" data-start="0" data-end="18" data-until="18"></video><svg viewBox="0 0 690 558" class="side-visual">'+side+'</svg></div><div class="after-film" data-at="18">'+svg(s,530)+'</div>'+take('V7 recording: 40 candidates, 8 updates. Frames show optimizer iteration, not execution; each path spans the full 16 s horizon.')
add('optimizer-recording','Watch the optimizer move the waypoints','Recorded optimization',35,body,
'Play the eighteen-second recording once. It holds each actual optimizer population without interpolating a fake trajectory between updates. The same joint candidate, ID four, is followed from initialization through update eight, so there are no apparent jumps caused by selecting another particle. Red circles are future endpoints, not executing robots. After the video, use the focused waypoint comparison to explain that the positions at the same future physical times have moved. The GNN penalty is only one contributor to these changes; SVGD combines all objective gradients and its kernel interaction.','Recorded V7 populations, candidate 4; robot 38; planning/visualize_optimizer_updates.py')
# 19. Cost choices separated from optimizer names.
s=''
for i,(label,parts,meaning,color) in enumerate([('Simple','Task + geometry + motion','No extra network guidance',G),('Soft degree','Simple + degree shortfall','Smooth local connection heuristic',T),('GNN–CP–SPSA','Simple + hard CP penalty','Perturb plans to estimate a movement direction',A),('GNN–CP–autodiff','Simple + smooth GNN–CP','Differentiate weights, model and penalty',B)]):
 y=i*110;s+=rect(0,y+8,320,75,'#edf4f7')+text(25,y+56,label,26,color,weight='bold')+arrow(f'M335 {y+46}H400',color)+text(430,y+36,parts,27)+text(430,y+78,meaning,23,G)
add('methods','Four guidance methods, one separate optimizer choice','Method comparison',35,svg(s,470)+take('The four-method CLI uses SVGD. SVGD versus MPPI is a separate comparison, not a fifth cost term.'),
'Position the four names the audience has seen in the code. Simple uses the base objective. Soft degree adds a differentiable penalty for insufficient weighted degree. The SPSA variant evaluates perturbed trajectories through the hard graph and discrete CP rule to estimate a useful movement direction. Autodiff instead uses the continuous GNN surrogate and backpropagates through it. These are guidance formulations; they should not be confused with choosing SVGD or MPPI as the particle optimizer. The corridor sweep fixes both choices: SVGD and GNN–CP autodiff.','planning/README.md; planning/svgd_cp_planner.py')
# 20. Explicit selection example, rather than a text-only acceptance statement.
s=text(25,35,'Illustrative candidate ranking: required r = 10',25,G)
for i,(costv,cp,passed) in enumerate([(5,8,False),(8,12,True),(9,11,True),(12,9,False),(14,15,True)]):
 x=i*290;col=T if i==1 else G if passed else R
 s+=rect(x,85,260,260,'#edf6f1' if i==1 else '#f2f6f8')+text(x+130,135,f'Cost {costv}',34,col,'middle','bold')+text(x+130,200,f'CP bound {cp}',25,INK,'middle')+text(x+130,280,'SELECT' if i==1 else 'PASS' if passed else 'REJECT',28,col,'middle','bold')
s+=text(0,415,'Then apply the same idea to every population and retain a passing archive.',28,INK)
add('acceptance','A cheap rejected candidate must not hide a passing plan','Final selection',45,svg(s,470)+eq('min<sub>t=0,…,T</sub> L<sub>CP</sub>(G<sup>hard</sup><sub>t</sub>) ≥ r<sub>req</sub>')+take('Include the fixed start. If no candidate passes all enabled checks, return no feasible trajectory.'),
'Use the toy ranking to demonstrate the selection rule. The cheapest candidate has cost five, but its CP bound is below ten, so it cannot be returned. The next candidate passes and is selected in this simplified example. The actual planner applies CP and enabled geometry rules to every evaluated population, including initialization, and retains the cheapest passing candidate across the search. Robot-pair collision rejection is off in these studies, so a low-cost colliding candidate may still pass. In the corridor, wall clearance and necessary graph checks remain enabled.','planning/control_integrator_planner.py; numerical selection example')
# 21. Broad contexts, without pretending experiments have equal budgets.
body='<div class="scenario-grid"><figure><img src="assets/figures/corridor-poster.png"><figcaption>V1: one narrow passage</figcaption></figure><figure><img src="assets/figures/pillars-poster.png"><figcaption>V2: scattered pillars</figcaption></figure><figure><img src="assets/figures/layers-poster.png"><figcaption>V3: two passage layers</figcaption></figure></div>'+take('These scenes probe different geometric demands. Their historical runs use different proposal sets and budgets.')
add('scenarios','Evaluate the planner across different environments','Experiments',40,body,
'Orient the audience in the experiment library before showing a quantitative comparison. A single corridor concentrates the team, scattered pillars require routes through an obstacle field, and two layers add sequential constrictions. These are different studies, not a matched three-way benchmark. Saved CP values in these obstacle environments remain predictions with unvalidated occlusion-distribution coverage. The next experiment returns to V1 and controls the setup carefully, changing only collision weight within each seed. The screenshots preserve the original recordings rather than replacing trajectories with prettier motion.','reports/demos/V1; reports/demos/V2; reports/demos/V3')
# 22. Matched corridor setup as geometry and a compact factorial design.
s=rect(0,20,1450,260,'#f4f7f9')
# x in [-14,14], y in [-4,4], vertical magnification absent: equal world scales.
scale=45;ox=725;oy=150
for y0,y1 in [(-4,-.4),(.4,4)]:
 top=max(20,oy-y1*scale);bottom=min(280,oy-y0*scale)
 s+=rect(ox-.4*scale,top,.8*scale,bottom-top,'#b9c8d1',rx=0)
for center,col in [(-10,R),(10,T)]:
 for j in range(50):
  xx=center-1.3+(j//7)*(2.6/7);yy=-1.3+(j%7)*(2.6/6)
  s+=f'<circle cx="{ox+xx*scale}" cy="{oy-yy*scale}" r="4.5" fill="{col}"/>'
s+=arrow('M370 150H655',B)+arrow('M795 150H1080',B)+text(ox,315,'0.80 m opening',24,INK,'middle')+text(275,315,'Start near x = −10 m',24,R,'middle')+text(1175,315,'Goals near x = +10 m',24,T,'middle')
s+=text(0,390,'5 collision weights × 3 matched seeds = 15 trials',32,B,weight='bold')+text(0,440,'100, 300, 1000, 3000, 10000   |   seeds 42, 43, 44',26,INK)
add('corridor-setup','Revisit V1 without the path cost','Matched experiment',40,svg(s,480)+take('50 SI robots; 100 particles; 10 updates; 16 s horizon; R = 3 m; required r = 10. Only collision weight changes within each seed.'),
'Introduce the new study as a matched factorial comparison. Each seed fixes the starts, assigned goals and all initial control candidates; their hashes were checked across weights. The five collision weights are one hundred, three hundred, one thousand, three thousand and ten thousand. The three seeds vary geometry jitter, assignments and initialization timing. All trials use fifty single-integrator robots, one hundred particles, ten updates and a sixteen-second horizon. Path weight is zero, while pair avoidance and goals remain soft. State that the diagram summarizes the geometry; the actual saved positions include seeded jitter.','planning/examples/v1_no_path_collision_sweep.json; planning/corridor.py; study validation.json')
# 23. All observed points shown, no invented error bars or matched-speed claim.
add('corridor-results','A larger collision weight helps, but does not solve overlap','15-run result',50,figure('collision-weight-results')+take('All 15 plans pass enabled filters and all 50 robots reach the 0.5 m goal tolerance. Zero runs are collision-free.'),
'Read both charts together. On the left, every point is a measured seed result and the heavier line is the three-seed mean; the count axis is deliberately zoomed, so quote the actual numbers. Mean body-overlap pairs fall from about two hundred seventy-five at weight one thousand to about two hundred sixty-one at weight ten thousand, a modest improvement rather than elimination. On the right, terminal error grows with stronger collision weighting, although every robot remains inside the goal tolerance. Do not compare total objective values across weights, and do not use the stalled first-run timing as a runtime benchmark.','reports/trials/12-07/v1_no_path_collision_sweep/summary.json; aggregate.json; validation.json')
# 24. Actual matched geometry supports an explanation, not impossibility claim.
add('corridor-packing','Soft penalties still allow a crowded passage','Interpret the behavior',40,figure('corridor-packing')+take('The initial proposals use normal flow, not a prescribed queue. More penalty does not impose a collision-free passage schedule.'),
'Show the matched physical-time snapshots to explain why a feasible network plan can still be physically crowded. Red bodies overlap at this instant; blue bodies do not. The recent trajectory traces are the same measured time window for both weights. Robot-pair separation is not a final rejection condition, so the search can accept a crowded plan that is otherwise useful and network-eligible. The normal-flow initialization contains no imposed waiting schedule. These observations motivate improving timing or proposal diversity, but they do not prove that a collision-free solution is impossible at this budget or at an untested weight.','Matched seed 42, weights 1000 and 10000, saved SI paths at t=8 s')
# 25. Progression of task formulations, without an unfair performance ranking.
s=''
for k,(title,sub) in enumerate([('V5','Assigned outward directions'),('V6','Four leaders, free followers'),('V7','Every robot seeks coverage')]):
 x=k*490;s+=text(x+225,40,title,33,B,'middle','bold')+text(x+225,90,sub,23,INK,'middle')
 for j in range(24):
  a=2*math.pi*j/24;rad=70+(j%3)*15;px=x+225+rad*math.cos(a);py=255+rad*math.sin(a);col=B if k==1 and j%6==0 else R
  s+=f'<circle cx="{px}" cy="{py}" r="8" fill="{col}"/>'
 for dx,dy in [(0,-1),(1,0),(0,1),(-1,0)]:s+=arrow(f'M{x+225+dx*115} {255+dy*115}L{x+225+dx*160} {255+dy*160}',B)
add('spread-design','Outward coverage evolves into an equal-agent task','Spreading experiment',40,svg(s,460)+take('V7 prescribes no leaders, followers, per-robot targets or fixed relay identities. Any supporting behavior is an outcome of the constrained search.'),
'Explain the task-design evolution without ranking these runs as controlled benchmarks. V5 assigns outward directions and uses a dispersion reward. V6 gives four leaders outward goals while allowing followers to reposition. V7 gives every robot the same shared-target attraction, crowding, centering and balance objective. The four target regions are accessible to all agents rather than permanently assigned. This matches the intended question of whether spreading and support roles emerge from the tradeoff with network requirements. Initial radial proposal profiles still influence the search, so avoid claiming fully unconstrained spontaneous role discovery.','planning/four_way_spread.py; planning/leader_follower_spread.py; planning/outward_coverage.py')
# 26. Full clip followed by observed quantities, no artificial replay.
s=node(0,100,440,'50 / 50 drones','Radial gain exceeds 0.1 m',' #edf6f1',T)+node(505,100,440,'4.81 → 13.21 m²','Convex-hull area', '#edf4f7',B)+node(1010,100,440,'Continuous r ≥ 10','Separate SI certificate', '#edf6f1',T)
s+=text(0,340,'Minimum CP prediction: 16. One body-overlap pair remains.',31,R)+text(0,410,'Original V7: 40 candidates, 8 updates, 16 s horizon; one seed.',26,G)+text(0,460,'Repeated trials are needed for success-rate claims.',24,G)
body='<div class="film-stage" data-at="0" data-until="16"><video data-clip="coverage" data-start="0" data-end="16" data-until="16"></video></div><div class="after-film" data-at="16">'+svg(s,500)+'</div>'+take('Coverage and pair avoidance remain soft. The additional certificate proves global r on every linear SI interval for this obstacle-free task.')
add('spread-result','V7 expands while retaining the requested robustness','Recorded result',40,body,
'Play the full sixteen-second spreading clip, then reveal the measured outcomes. All fifty drones increase radial distance by more than ten centimeters. Convex-hull area grows from 4.81 to 13.21 square meters. Minimum CP prediction is sixteen, while a separate adaptive clique-growth construction certifies global r at least ten on every SI interval. Explain the continuous-time argument: a communication edge inside the radius at both interval endpoints remains inside under linear relative SI motion. The final plan still has one overlapping pair. This is a single weighted-cost result, not a global spread optimum.','reports/trials/12-07/outward_coverage_v7/svgd.json; planning/robust_growth.py; original V7 video')
# 27. State the next experimental questions clearly.
s=''
for i,(title,sub,color) in enumerate([('Physical separation','Improve timing / proposal diversity; revisit pair filtering',R),('Coverage evidence','Test repeated seeds and distributions, not one attractive clip',T),('Closed-loop behavior','Evaluate receding-horizon execution as a separate implementation',B)]):
 y=i*150;s+=rect(0,y+10,15,110,color)+text(50,y+45,title,31,color,weight='bold')+text(50,y+100,sub,26)
add('next-questions','The next questions are now measurable','Limits and next steps',35,svg(s,470)+take('Keep task arrival, network acceptance, continuous robustness evidence and physical collisions as separate metrics.'),
'Make the limitations constructive and tied to evidence. The corridor study shows that stronger soft pair penalties reduce average overlap counts only modestly. Better temporal proposals or a future hard pair filter are distinct changes that should be compared explicitly. The spreading result demonstrates one desired behavior, but repeated seeds and calibration-distribution checks are needed before broader success claims. Finally, both optimizers currently search one full horizon; receding-horizon control requires its own execution and replanning implementation. These are proposed directions, not capabilities already delivered by the current demos.','Corridor sweep REPORT.md; V7 REPORT.md; planning/control_integrator_planner.py')
# 28. Close with the mechanism and one testable discussion question.
s=node(0,120,430,'Learn graph robustness','GNN + separate CP calibration')+node(510,120,430,'Guide trajectory search','Smooth graph gradients + dynamics')+node(1020,120,430,'Select eligible plans','Hard checks + passing archive')+arrow('M430 170H500')+arrow('M940 170H1010')
s+=text(0,365,'Discussion: what should be hard, and what should remain a tradeoff?',32,B,weight='bold')
add('discussion','Connect the learned graph model to a useful robot plan','Discussion',30,svg(s,455)+take('The implementation and experiment records make each choice visible: dynamics, cost weights, initialization and acceptance.'),
'Close by restoring the whole mechanism in three steps. Learn a graph-level estimator and calibrate it; use smooth graph computations to guide motion optimization; then select from candidates that meet enabled acceptance checks. Refer back to the two demonstrations: corridor motion exposes the limits of soft pair avoidance, while outward coverage shows all-agent expansion with a separate continuous network certificate. End with the design question that follows from the experiments: which requirements should be enforced as hard acceptance conditions, and which should remain weighted tradeoffs? Open the floor for discussion rather than claiming the work is finished.','README.md; full project code and saved experiment records')
# Write authoritative source and timing/evidence maps.
assert len(entries)==28
entries[0]['notes']='Introduce the project and point to the corridor and spreading clips. These are saved planar simulation replays.'
entries[10]['notes']=entries[10]['notes'].replace('In the current corridor study, each candidate contains one hundred? Correct that verbally: there are one hundred candidate team plans, each with fifty robots and three hundred twenty intervals.','In the current corridor study, there are one hundred candidate team plans, each with fifty robots and three hundred twenty intervals.')
# Repair the motivation still to remain in the same V1 scene.
p=OUT/'03-motivation.html';p.write_text(p.read_text().replace('layers-poster.png','corridor-poster.png'))
meta=dict(title='GNN–CP Multi-Robot Planning',shortTitle='GNN–CP Multi-Robot Planning',footer='GNN–CP Multi-Robot Planning',authors=[],logos=[],duration=sum(s['duration'] for s in entries),presentationMode='talk',slides=[{k:v for k,v in s.items() if k!='evidence'} for s in entries])
(ROOT/'content/deck.json').write_text(json.dumps(meta,indent=2)+'\n')
source_files=['README.md','gnn/models/gatv2.py','gnn/models/weighted_gatv2.py','conformal/scores.py','planning/connectivity.py','planning/dynamics.py','planning/control_integrator_planner.py','planning/svgd_cp_planner.py','planning/outward_coverage.py','planning/robust_growth.py','planning/examples/v1_no_path_collision_sweep.json','reports/trials/12-07/v1_no_path_collision_sweep/summary.json','reports/trials/12-07/v1_no_path_collision_sweep/validation.json','reports/trials/12-07/outward_coverage_v7/svgd.json','reports/trials/12-07/v1_no_path_collision_sweep/weight_1000/seed_42/svgd.json','reports/trials/12-07/v1_no_path_collision_sweep/weight_10000/seed_42/svgd.json','reports/trials/12-07/outward_coverage_v7_optimizer_recording/svgd_populations.npz','reports/trials/12-07/outward_coverage_v7_optimizer_recording/optimizer_visualization/metrics.json']
(ROOT/'EVIDENCE_MAP.json').write_text(json.dumps(dict(scope='Repository research talk, code and saved experiments; no manuscript or new experiment is implied.',revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),slides=entries,source_sha256={p:hashlib.sha256((REPO/p).read_bytes()).hexdigest() for p in source_files}),indent=2)+'\n')
notes=['# Speaker notes: GNN–CP Multi-Robot Planning','',f"Suggested speaking budget: {meta['duration']//60}:{meta['duration']%60:02d} across 28 slides. Talk mode pauses at each slide end; advance at your own pace. Timings are guidance, not a requirement to read notes verbatim.",'']
clock=0
for i,s in enumerate(entries):
 notes += [f"## {i+1}. {s['title']}",'',f"Suggested time {clock//60}:{clock%60:02d}–{(clock+s['duration'])//60}:{(clock+s['duration'])%60:02d}",'',s['notes'],'',f"Evidence: {s['evidence']}",''];clock+=s['duration']
(ROOT/'SPEAKER_NOTES.md').write_text('\n'.join(notes))
print(f"Authored {len(entries)} slides, {meta['duration']} s ({meta['duration']//60}:{meta['duration']%60:02d})")
