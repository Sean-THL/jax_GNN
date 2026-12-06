"""Build the agenda-based repository report from code and saved experiment JSON.

Run from jax_GNN:
    .venv/bin/python scripts/build_project_overview_report.py
    .venv/bin/python scripts/build_project_overview_report.py --pdf

The HTML is self-contained. PDF export needs Chrome/Chromium, not a GPU.
No model training, planning, network download or data modification is performed.
"""
from __future__ import annotations

import argparse
import base64
from html import escape
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
DATE = "2026-12-05"
STEM = "GNN_CP_MULTI_ROBOT_PROJECT_OVERVIEW"
TRIALS = {
    "queued_svgd": "reports/trials/11-23/corridor/svgd.json",
    "queued_mppi": "reports/trials/11-23/corridor/mppi.json",
    "flow_svgd": "reports/trials/11-24/corridor_flow/svgd.json",
    "flow_mppi": "reports/trials/11-24/corridor_flow/mppi.json",
    "spread_5": "reports/trials/12-03/four_way_spread_v5/svgd.json",
    "spread_200": "reports/trials/12-03/four_way_spread_v5_w200/svgd.json",
    "spread_reference": "reports/trials/12-03/four_way_spread_v5_w200/reference.json",
    "leader_follower": "reports/trials/12-04/leader_follower_spread_v6/svgd.json",
}


def table(headers, rows, classes=""):
    head = "".join(f"<th>{escape(str(v))}</th>" for v in headers)
    body = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows)
    return f'<table class="{classes}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def page(number, title, content, kicker="Implementation overview"):
    return (
        f'<section class="page" id="section-{number}">'
        f'<div class="eyebrow">{escape(kicker)}<span>{number:02d} / 10</span></div>'
        f"<h2>{title}</h2>{content}</section>"
    )


def box(x, y, w, title, detail, fill="#edf4f7"):
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="65" rx="9" fill="{fill}" stroke="#a5bbc5"/>'
        f'<text x="{x+w/2}" y="{y+25}" text-anchor="middle" font-weight="650">{escape(title)}</text>'
        f'<text x="{x+w/2}" y="{y+46}" text-anchor="middle" class="detail">{escape(detail)}</text>'
    )


def pipeline_svg():
    boxes = "".join([
        box(15, 40, 285, "Labeled communication graphs", "Precomputed robustness classes"),
        box(375, 40, 285, "Train and validate GATv2", "Save the best-validation checkpoint"),
        box(735, 40, 285, "Calibrate CP", "Separate graphs → correction q"),
        box(15, 190, 210, "Sample joint controls", "P candidate team trajectories"),
        box(280, 190, 210, "SI / DI rollout", "Project input bounds"),
        box(545, 190, 210, "Evaluate cost", "Smooth graph + frozen GNN"),
        box(810, 190, 210, "Update particles", "SVGD gradients / MPPI weights"),
        box(420, 315, 300, "Acceptance and archive", "Hard CP + enabled geometry / graph checks", "#eaf4ef"),
        box(790, 315, 230, "Select and visualize", "Cheapest passing result", "#eaf4ef"),
    ])
    paths = [
        "M300 72H370", "M660 72H730", "M225 222H275", "M490 222H540", "M755 222H805",
        "M915 255V285H385V260", "M650 255V310", "M720 347H785",
    ]
    arrows = "".join(f'<path d="{d}" class="arrow" marker-end="url(#arr)"/>' for d in paths)
    return f'''<svg viewBox="0 0 1040 405" role="img" aria-label="Offline learning and online trajectory planning">
    <defs><marker id="arr" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto"><path d="M0,0L7,3L0,6Z" fill="#527487"/></marker></defs>
    <style>text{{font:15px Arial,sans-serif;fill:#183c51}}.detail{{font-size:12px;fill:#486271}}.arrow{{fill:none;stroke:#527487;stroke-width:2}}</style>
    <text x="15" y="22" font-weight="700">OFFLINE · train and calibrate once</text>
    <text x="15" y="170" font-weight="700">PLANNING · repeat with the model frozen</text>
    {boxes}{arrows}
    <path d="M870 105V140H650V185" stroke="#7d9caa" stroke-width="1.5" stroke-dasharray="5 4" fill="none" marker-end="url(#arr)"/>
    <text x="710" y="132" class="detail">frozen model + q</text>
    <text x="20" y="343" class="detail">Evaluate every population.</text>
    <text x="20" y="364" class="detail">Keep passing candidates across updates.</text>
    </svg>'''


def gradient_svg():
    nodes = [
        ("Controls U", "Velocity / acceleration"),
        ("Positions p", "Roll out dynamics"),
        ("Smooth weights", "Distance / visibility"),
        ("GNN probabilities", "Frozen parameters"),
        ("Penalty J", "Worst-waypoint shortfall"),
    ]
    body = "".join(box(i*210+5, 10, 190, a, b) for i, (a,b) in enumerate(nodes))
    arrows = "".join(f'<path d="M{i*210+195} 42H{i*210+210}" stroke="#527487" marker-end="url(#gradarr)"/>' for i in range(4))
    return f'''<svg viewBox="0 0 1040 135" role="img" aria-label="Forward evaluation and backward control gradient">
    <defs><marker id="gradarr" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto"><path d="M0,0L7,3L0,6Z" fill="#527487"/></marker></defs>
    <style>text{{font:15px Arial,sans-serif;fill:#183c51}}.detail{{font-size:11px;fill:#486271}}</style>
    {body}{arrows}<path d="M965 83V111H75" fill="none" stroke="#b77b30" stroke-width="2" marker-end="url(#gradarr)"/>
    <text x="520" y="102" text-anchor="middle" class="detail">JAX autodiff propagates the cost gradient back to U; GNN parameters are not retrained</text>
    </svg>'''


def bridge_svg():
    pts = [(55,30),(25,90),(90,90),(245,30),(210,90),(280,90)]
    edges = [(0,1),(1,2),(2,0),(3,4),(4,5),(5,3),(2,4)]
    lines = "".join(f'<line x1="{pts[a][0]}" y1="{pts[a][1]}" x2="{pts[b][0]}" y2="{pts[b][1]}" stroke="#6f8896" stroke-width="3"/>' for a,b in edges)
    dots = "".join(f'<circle cx="{x}" cy="{y}" r="8" fill="{("#28758a" if i<3 else "#b77b30")}"/>' for i,(x,y) in enumerate(pts))
    return f'<svg viewBox="0 0 310 122" role="img" aria-label="Two triangles joined by one bridge">{lines}{dots}<text x="154" y="117" text-anchor="middle" style="font:12px Arial;fill:#526878">Connected, degree ≥ 2, but not 2-robust</text></svg>'


def make_chart(records, out):
    os.environ.setdefault("MPLCONFIGDIR",str(Path(tempfile.gettempdir())/"project_overview_mpl"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "svg.fonttype":"none",
                         "axes.spines.top":False, "axes.spines.right":False})
    weak = records["spread_5"]["summary"]
    strong = records["spread_200"]["summary"]
    reference = records["spread_reference"]["dispersion"]
    labels = ["Initial", "Weight 5", "Weight 200", "Unconstrained\nreference"]
    colors = ["#a7b6c0","#5d9b9a","#245e85","#d4ad78"]
    fig, axes = plt.subplots(1,2,figsize=(9.1,2.65),layout="constrained")
    for ax, vals, title, unit in [
        (axes[0], [weak["initial_diameter_m"],weak["final_diameter_m"],strong["final_diameter_m"],reference["final_diameter_m"]], "Swarm diameter", "m"),
        (axes[1], [weak["initial_area_m2"],weak["final_area_m2"],strong["final_area_m2"],reference["final_area_m2"]], "Convex-hull area", "m²"),
    ]:
        bars = ax.bar(labels, vals, color=colors, width=.64)
        bars[-1].set_hatch("//")
        ax.set(title=title, ylabel=unit, ylim=(0,max(vals)*1.23))
        ax.grid(axis="y",alpha=.18);ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.bar_label(bars,labels=[f"{v:.2f}" for v in vals],padding=3,fontsize=8)
        ax.tick_params(axis="x",labelsize=8)
    fig.savefig(out/"v5_dispersion_comparison.png",dpi=180)
    stream=io.StringIO();fig.savefig(stream,format="svg");plt.close(fig)
    svg="\n".join(line.rstrip() for line in stream.getvalue().splitlines())+"\n"
    (out/"v5_dispersion_comparison.svg").write_text(svg)
    return svg[svg.index("<svg"):]


CSS = """
@page {size:Letter;margin:0.52in 0.62in 0.53in;
  @bottom-left {content:"GNN–CP Multi-Robot Planning · Repository Overview";font:8pt Arial;color:#70838e}
  @bottom-right {content:counter(page);font:8pt Arial;color:#70838e}
}
*{box-sizing:border-box}html{background:#edf1f3}body{margin:0;color:#203745;font-family:"Liberation Sans",Arial,sans-serif;font-size:10.2pt;line-height:1.36}
main{max-width:8.5in;margin:24px auto;background:white;box-shadow:0 8px 40px #183c5112}
.page{padding:0.52in 0.62in;break-before:page}.page:first-child{break-before:auto}
.eyebrow{font-size:8pt;font-weight:700;letter-spacing:.11em;text-transform:uppercase;color:#63818e;border-bottom:1px solid #d6e1e5;padding-bottom:7pt;margin-bottom:14pt}
.eyebrow span{float:right}h1{font-size:29pt;line-height:1.12;letter-spacing:-.7pt;color:#153e56;margin:18pt 0 13pt}
h2{font-size:20pt;line-height:1.18;letter-spacing:-.35pt;color:#153e56;margin:0 0 13pt}
h3{font-size:11.6pt;color:#225a70;margin:12pt 0 5pt}
p{margin:6pt 0 9pt}ul,ol{margin:5pt 0 10pt;padding-left:18pt}li{margin:3pt 0}
a{color:#225f88;text-decoration:none}td a{overflow-wrap:anywhere}strong{color:#173c50}.subtitle{font-size:13.3pt;line-height:1.35;color:#55717e;margin:0 0 15pt}
.meta{font-size:8.7pt;color:#6f818a}.callout{padding:9pt 12pt;background:#edf5f7;border-left:3pt solid #3f8b98;margin:10pt 0}
.note{padding:8pt 11pt;background:#fbf5e9;border-left:3pt solid #c29849;margin:9pt 0;font-size:9.3pt}
.small{font-size:8.6pt;line-height:1.35;color:#5d7581}.caption{font-size:8.3pt;line-height:1.3;color:#617785;margin:5pt 0 10pt}
table{border-collapse:collapse;width:100%;margin:7pt 0 11pt;font-size:8.8pt;line-height:1.25;break-inside:avoid}
th{text-align:left;background:#e7f0f4;color:#1d4c63;font-weight:700}th,td{border-bottom:1px solid #d7e1e6;padding:5.5pt 6pt;vertical-align:top}
tr:nth-child(even) td{background:#f8fafb}thead{display:table-header-group}.compact{font-size:8.1pt}.compact th,.compact td{padding:4pt 5pt}
.eq{font-family:"Liberation Serif","DejaVu Serif",serif;font-size:12.1pt;line-height:1.6;text-align:center;padding:7pt 9pt;background:#f7f9fa;border:1px solid #e1e7eb;margin:9pt 0;break-inside:avoid}
.eq sub,.eq sup{font-size:72%}code,pre{font-family:"Liberation Mono",monospace;font-size:8.3pt}code{color:#305165;background:#f1f5f7;padding:0 2pt}
pre{white-space:pre-wrap;overflow-wrap:anywhere;padding:9pt;background:#f2f6f8;line-height:1.3;margin:7pt 0 10pt;break-inside:avoid}
figure{margin:10pt 0 12pt;break-inside:avoid}svg{width:100%;height:auto;display:block}img{display:block;max-width:100%;height:auto;border:1px solid #dbe3e8;border-radius:6pt}
.split{display:grid;grid-template-columns:1.1fr 1fr;gap:18pt;align-items:start}.cover-note{border-top:1px solid #d6e1e5;margin-top:18pt;padding-top:10pt}
.screen-nav{padding:12px 22px;background:#153e56;color:#fff;font-size:13px}.screen-nav a{color:white;text-decoration:underline}
@media print{html{background:white}body{font-size:10.2pt}main{max-width:none;margin:0;box-shadow:none}.page{padding:0}.screen-nav{display:none}a{color:#225f88}h2,h3{break-after:avoid}}
"""


def build(output):
    output.mkdir(parents=True,exist_ok=True)
    records={key:json.loads((ROOT/path).read_text()) for key,path in TRIALS.items()}
    revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    github=f"https://github.com/Sean-THL/jax_GNN/blob/{revision}/"

    def link(path,label=None):
        url=github+path
        if path.endswith("/"):url=url.replace("/blob/","/tree/",1)
        return f'<a href="{url}">{escape(label or path)}</a>'

    def figure(path,alt):
        data=base64.b64encode((ROOT/path).read_bytes()).decode()
        return f'<img alt="{escape(alt)}" src="data:image/png;base64,{data}">'

    chart=make_chart(records,output)
    v5a=records["spread_5"]["summary"];v5b=records["spread_200"]["summary"]
    v6=records["leader_follower"]["summary"]
    pages=[]
    pages.append(page(1,"GNN–CP Multi-Robot Planning",f"""
    <p class="subtitle">Repository overview: graph learning, uncertainty calibration,<br>trajectory search and final acceptance.</p>
    <p class="meta">5 December 2026 · Code snapshot {revision[:7]} · Agenda-based technical report</p>
    <div class="callout"><strong>The main idea.</strong> Train a graph model once, calibrate its predictions,
    then use it to guide the search for robot motion. Check every candidate against the enabled acceptance
    rules and return the lowest-cost passing trajectory.</div>
    <figure>{pipeline_svg()}<figcaption class="caption">The model is frozen during planning. The cost guides the search;
    acceptance checks decide which candidates are eligible. Every evaluated population can contribute to the final archive.</figcaption></figure>
    <h3>What this report covers</h3>
    <p>Graph data and GNN training; changes to the JAX pipeline; conformal prediction (CP);
    task setup and SI/DI dynamics; cost design and differentiability; SVGD and MPPI;
    the last acceptance stage; collision handling; and the recorded demonstration scenarios.</p>
    <p><strong>Current interpretation:</strong> planning is one-shot over a finite horizon. Goals and robot-pair
    avoidance are soft in the active demos. CP is not a deterministic trajectory guarantee.
    V5 and V6 add a separate, conservative graph certificate for obstacle-free SI motion.</p>
    <p class="small cover-note">Scope: maintained GATv2 and control-integrator workflows, with historical
    variants identified where needed. Numerical examples come from saved JSON trials. This report performs
    no new model training or robot-planning runs. Source files and data hashes accompany the report.</p>
    """,kicker="Project report"))

    pages.append(page(2,"Graph data, GNN training and JAX changes",f"""
    <p>The model learns <strong>graph robustness</strong>, not robot motion. Robot positions are converted into
    communication graphs; absolute coordinates are not direct node features in the maintained classifier.</p>
    {table(["Input","Representation"],[
        ["Node","One robot; features are degree and a constant 1."],
        ["Edges","Actual directed edge indices; physical undirected links are represented in both directions."],
        ["Edge attributes","Unit values on binary training edges; smooth weights are used by planning guidance."],
        ["Label","A precomputed integer r-robustness class in 0–25."],
    ])}
    <p>The repository loads the supplied labels. It does not generate the original training graphs or compute
    their labels from first principles. This graph dataset is separate from the candidate-control sampling used by the planner.</p>
    <h3>Model and training procedure</h3>
    <p>Three four-head GATv2 layers, each followed by layer normalization, produce node representations.
    Global mean pooling gives a graph representation. A three-layer MLP outputs logits for 26 classes.
    Training minimizes integer-label cross-entropy with Adam.</p>
    {table(["Setting","Maintained default"],[
        ["Training / validation","90% / 10% from training_data.json; seeded split and shuffled training batches."],
        ["Independent evaluation","testing_data.json. Calibration uses the separate calib_data.json."],
        ["Batch / learning rate","10 graphs / 0.005."],
        ["Epochs / early stopping","At most 100 epochs; patience 15. Save the best validation-loss checkpoint."],
    ])}
    <h3>What changed in the implementation</h3>
    <ul><li><strong>Compact graph batches:</strong> use actual nodes and edges instead of padding every graph
    to the historical 50-node / 2,500-edge layout.</li>
    <li><strong>JIT reuse:</strong> disconnected padding and power-of-two edge buckets limit compilation variants.
    Dummy entries do not contribute to graph pooling.</li>
    <li><strong>Evaluation separation:</strong> best-validation checkpointing and an independent test file
    replace the historical comparison's reused validation/evaluation subset.</li>
    <li><strong>Planning support:</strong> weighted GATv2 gates let continuous edge weights influence messages.
    Unit-weight training edges preserve the binary-graph behavior.</li>
    <li><strong>Memory control:</strong> bounded graph minibatches and mapped trajectory evaluations limit GPU memory use.</li></ul>
    <p class="small">These are repository changes built with JAX/Flax; the JAX library itself was not rewritten.
    They do not, by themselves, establish an accuracy improvement. Training evidence requires the corresponding evaluation results.
    Sources: {link("gnn/variants.py","training and batching")}; {link("gnn/models/gatv2.py","model")};
    {link("gnn/models/weighted_gatv2.py","weighted attention")}.</p>
    """))

    pages.append(page(3,"Robustness and conformal calibration",f"""
    <p>A graph is <strong>r-robust</strong> if, for every pair of disjoint nonempty node sets,
    at least one set contains a node with at least r neighbors outside that set.
    Our physical radius graphs are undirected; the implementation stores directed edge pairs.</p>
    <div class="split"><div><h3>Degree is not robustness</h3>
    <p>Degree counts a robot's direct neighbors. Connectivity asks whether paths link the network.
    Global r-robustness concerns every pair of node subsets.</p>
    <p>Two triangles joined by one bridge are connected and have minimum degree 2.
    Taking the two triangles as the subsets shows that neither is 2-reachable.</p></div><div>{bridge_svg()}</div></div>
    <h3>One-sided CP calibration</h3>
    <p>CP is post-training calibration, not another trainable GNN layer.
    Run the frozen classifier on independent labeled calibration graphs. Let r̂ be its argmax class.
    Compute the overestimation score s = r̂ − r<sub>true</sub>. For desired coverage 1 − α and n scores,
    choose the finite-sample order statistic with rank k = ⌈(n + 1)(1 − α)⌉.</p>
    <div class="eq">q = s<sub>(k)</sub>, &nbsp;
    L<sub>CP</sub>(G) = clip(⌈argmax<sub>c</sub> P<sub>θ</sub>(c | G) − q⌉, 0, 25)</div>
    <p>If the requested rank exceeds n, the implementation uses an infinite correction and returns the
    conservative lower bound zero. LAC prediction sets are also supported; the differentiable learned
    planning guidance uses the one-sided method with a finite q.</p>
    <div class="callout"><strong>Example, not a measured model result:</strong> predicted class 14 and correction
    q = 3 give lower bound 11. That passes a required r = 10; a lower bound of 9 does not.</div>
    <h3>What the coverage statement means</h3>
    <p>Under exchangeability of calibration and future graphs, split CP targets
    <strong>marginal coverage for a future graph</strong>. The common setting is 90%.
    It does not automatically give 90% simultaneous coverage over every trajectory waypoint.</p>
    <ul><li>Search actively selects graphs using model outputs and bounds; that selection changes the interpretation.</li>
    <li>Occluded obstacle graphs and larger teams can differ from the calibration distribution.</li>
    <li>The smooth guidance graph and expected-class value are not the calibrated discrete CP rule.</li></ul>
    <p class="note">Calling the last CP filter a “robustness guarantee” is too strong on its own.
    V5/V6 certificates are separate deterministic sufficient checks, with their own model restrictions.</p>
    <p class="small">Sources: {link("conformal/scores.py","scores, quantiles and lower bounds")};
    {link("planning/svgd_cp_planner.py","ConformalGraphScorer")}. The original checkpoint scope is up to
    50-node graphs and classes 0–25; accepting 100 robots in the planner does not extend that calibration scope.</p>
    """))

    pages.append(page(4,"Task setup, candidate sampling and dynamics",f"""
    <p>A scenario specifies starts, goals, dynamics, obstacles, communication range, required robustness,
    sampling time, planning horizon, particle count, optimizer budget and cost weights.</p>
    <div class="callout"><strong>A particle is one candidate joint control sequence for the whole team.</strong>
    With P particles, T intervals and N robots, the control population has shape P × T × N × 2.
    Each rollout contains T future states plus the fixed initial state.</div>
    <h3>Single integrator: u is velocity</h3>
    <div class="eq">p<sub>k+1</sub> = p<sub>k</sub> + Δt u<sub>k</sub>,
    &nbsp; ‖u<sub>k</sub>‖ ≤ v<sub>max</sub></div>
    <p>The state is position. Commands are held constant within each interval. A control-rate cost can
    discourage sudden velocity changes, but it is a soft penalty, not a hard acceleration bound.</p>
    <h3>Double integrator: u is acceleration</h3>
    <div class="eq">p<sub>k+1</sub> = p<sub>k</sub> + Δt v<sub>k</sub> + ½Δt² u<sub>k</sub><br>
    v<sub>k+1</sub> = v<sub>k</sub> + Δt u<sub>k</sub>,
    &nbsp; ‖u<sub>k</sub>‖ ≤ a<sub>max</sub></div>
    <p>The state includes position and velocity. Acceleration is hard bounded; speed is a soft objective
    in the DI control planner. This differs from the legacy direct-waypoint experiments.</p>
    {table(["Quantity","Meaning","V6 example"],[
        ["N","Number of physical robots","50: 4 leaders and 46 followers"],
        ["P","Candidate joint control sequences","40"],
        ["T and Δt","Future intervals and control sampling time","320 and 0.05 s"],
        ["TΔt","Physical planning horizon","16 s"],
        ["Optimizer updates","Refinements of the same complete horizon","8, after initial evaluation"],
        ["R / required r","Communication range / global robustness target","3 m / 10"],
        ["Input bound","SI Euclidean velocity bound","3 m/s"],
    ],"compact")}
    <h3>How candidates are initialized</h3>
    <p>Generic SI/DI sampling starts with goal-directed controls and seeded perturbations, then projects
    the input limits. Obstacle runs use geometry-aware paths. Queued corridor proposals seed staggered
    launches; continuous-flow proposals do not impose waiting. V6 samples leader extension and follower
    deformation, then optimizes every robot's free controls.</p>
    <p><strong>Initial goal arrival is not a terminal constraint.</strong> Some seeds target goal positions,
    but projection and later optimization may change their endpoints.</p>
    <p class="small">Sources: {link("planning/dynamics.py","rollouts and generic initialization")};
    {link("planning/examples/leader_follower_spread_v6.json","V6 configuration")};
    {link("planning/leader_follower_spread.py","leader–follower proposals")}.</p>
    """))

    pages.append(page(5,"Cost design and collision handling",f"""
    <p>The cost expresses preferences. The acceptance stage enforces the enabled requirements.
    Each J term below already includes its configured weight.</p>
    <div class="eq">J = J<sub>goal</sub> + J<sub>path</sub> + J<sub>pair</sub> + J<sub>speed</sub>
    + J<sub>degree</sub> + J<sub>obstacle</sub><br>
    + J<sub>terminal velocity</sub> + J<sub>effort</sub> + J<sub>control rate</sub> + J<sub>GNN–CP</sub></div>
    {table(["Term","What is penalized or rewarded"],[
        ["Goal","Squared terminal position error; optional goal_mask selects active robots."],
        ["Path","Squared position increments between waypoints."],
        ["Robot pairs","Squared shortfall below the preferred center separation."],
        ["Speed","Squared excess above the preferred speed bound; SI input projection already caps speed."],
        ["Soft degree","Squared shortfall of smooth weighted degree below the required r."],
        ["Obstacles","Insufficient body clearance from circles, walls and workspace boundaries."],
        ["Terminal velocity","Squared difference from the desired final velocity."],
        ["Effort","Mean squared control inputs."],
        ["Control rate","Mean squared diff(u)/Δt; velocity rate for SI, acceleration rate for DI."],
        ["GNN–CP","Squared worst-waypoint shortfall of the continuous learned surrogate."],
        ["Optional spread","Negative terminal variance about the centroid; V5 enables it, V6 sets it to zero."],
    ])}
    <h3>Overlapping robots: physical size versus preferred clearance</h3>
    <div class="eq">J<sub>pair</sub> = w<sub>collision</sub> ∑<sub>t=0</sub><sup>T</sup>
    mean<sub>i≠j</sub>[max(d<sub>preferred</sub> − ‖p<sub>i,t</sub> − p<sub>j,t</sub>‖, 0)²]</div>
    <p>The current small-robot demos use body radius 0.10 m, so physical overlap occurs below a
    0.20 m center distance. The preferred target is 0.25 m, leaving 0.05 m surface clearance.
    Collision weight is 1000 in V5/V6.</p>
    <p>A trajectory can violate the 0.25 m preference without overlapping bodies. In V6 the measured
    continuous minimum is {v6["minimum_separation_m"]:.3f} m: above 0.20 m, below the preferred target.</p>
    <div class="note"><strong>Current default:</strong> robot-pair collision filtering is off
    (collision_filter=false), and goals remain soft (fixed_goal=false).
    Increasing a penalty weight does not turn it into a hard constraint.
    SI obstacle studies additionally reject obstacle intersections and workspace violations.</div>
    <p class="small">Pair cost averages over robot pairs but accumulates over states; other terms use their
    own means. Normalization and horizon therefore affect weight comparisons.
    Sources: {link("planning/control_integrator_planner.py","control_objective")};
    {link("planning/svgd_cp_planner.py","base trajectory costs")};
    {link("planning/collision_metrics.py","continuous pair measurements")}.</p>
    """))

    pages.append(page(6,"Differentiability and the four cost methods",f"""
    <p>Hard links switch between 0 and 1. The argmax class, rounding and threshold decisions in hard CP
    are discrete. The default learned guidance therefore uses a continuous surrogate.</p>
    <figure>{gradient_svg()}</figure>
    <h3>Smooth connectivity and learned guidance</h3>
    <p>Equation-(7) weights change with distance and vanish outside R. For distance d<sub>ij</sub>:</p>
    <div class="eq">w<sub>ij</sub> = exp([max(R² − d<sub>ij</sub>², 0)]² / σ) − 1,
    &nbsp; w<sub>ii</sub> = 0, &nbsp; σ = R⁴ / ln 2</div>
    <p>Their row sums give soft degree.
    Smooth obstacle visibility can gate the weights in obstacle experiments. Weighted GATv2 produces
    probabilities; guidance replaces the integer argmax with expected class minus the calibrated correction.</p>
    <div class="eq">L̃<sub>t</sub> = ∑<sub>c=0</sub><sup>25</sup> c P<sub>θ</sub>(c | G<sub>t</sub><sup>smooth</sup>) − q<br>
    J<sub>GNN–CP</sub> = w<sub>CP</sub>[max(r<sub>required</sub> − min<sub>t=1…T</sub> L̃<sub>t</sub>, 0)]²</div>
    <p>The current worst waypoint supplies the shortfall. As controls change, the worst waypoint can change.
    The computation is piecewise differentiable; JAX handles the applicable derivatives/subgradients.
    The GNN parameters stay fixed, while derivatives pass through its computation back to positions and controls.</p>
    {table(["Cost method","Guidance during optimization","Acceptance"],[
        ["simple","Base motion, goal, pair and speed costs; robustness guidance disabled.","Hard CP filter."],
        ["soft_degree","Add smooth degree-shortfall guidance. This is a local connection-strength heuristic.","Hard CP filter."],
        ["gnn_cp_spsa","Soft degree plus discrete hard-graph CP shortfall; estimate a direction with two-sided random perturbations.","Hard CP filter."],
        ["gnn_cp_autodiff","Soft degree plus the expected-class surrogate; differentiate through weights, GNN and rollout.","Hard CP filter."],
    ],"compact")}
    <p>The four names are <strong>cost/guidance choices</strong>, distinct from choosing SVGD versus MPPI.
    The generic comparison CLI compares them using SVGD. The corridor/task runner compares SVGD/MPPI
    using the shared objective and filters.</p>
    <div class="callout"><strong>The GNN does not predict the next position.</strong> It estimates the graph's
    robustness. The optimizer uses that estimate, together with the other costs, to choose the next control update.</div>
    <p class="small">The smooth surrogate is not a calibrated CP lower bound. Both guidance and acceptance
    reevaluate the changed trajectories; CP batches and exact-support caching reduce repeated work.
    Sources: {link("planning/connectivity.py","connectivity weights")};
    {link("planning/svgd_cp_planner.py","smooth guidance, hard CP cost and SPSA-style probes")}.</p>
    """))

    pages.append(page(7,"Optimization, acceptance and final selection",f"""
    <h3>How candidates improve</h3>
    {table(["Optimizer","Update mechanism"],[
        ["SVGD baseline","Compute the negative cost gradient, then combine kernel-weighted downhill motion with particle repulsion."],
        ["MPPI-style search","Normalize sample costs, compute softmax weights, form a weighted control mean and add temporally correlated noise. Retain an elite."],
    ])}
    <p>Rollouts, cost evaluation and GNN computation use JAX/CUDA when enabled. SVGD also uses JAX derivatives.
    Both optimizers retain NumPy/CPU update components. This MPPI implementation is a one-shot search,
    not a deployed receding-horizon controller.</p>
    <pre>model and calibration correction are frozen
sample P joint control sequences
for initial population and each optimizer update:
    project controls; roll out SI or DI
    compute base cost and smooth GNN–CP guidance
    compute hard-graph CP bounds at start + waypoints
    reject failures of enabled acceptance checks
    archive the cheapest passing candidate
    if budget remains: update controls with SVGD / MPPI
return archived best, or no feasible trajectory</pre>
    <h3>The final acceptance rule</h3>
    <div class="eq">min<sub>t=0…T</sub> L<sub>CP</sub>(G<sub>t</sub><sup>hard</sup>) ≥ r<sub>required</sub></div>
    <p>The hard graph uses the radius and hard line-of-sight blocking when enabled. The active SI obstacle
    studies also check continuous segment clearance, workspace containment and necessary graph conditions
    (connectivity and degree ≥ r). These necessary graph checks alone do not prove r-robustness.</p>
    <h3>Additional V5/V6 certificate</h3>
    <p>A clique of at least 2r−1 nodes is r-robust. Adding nodes with at least r neighbors in the certified
    portion preserves the property. V5 fixes candidate core IDs; V6 can choose a new clique on each interval.</p>
    <p>For obstacle-free held-velocity SI motion, an edge present at both endpoints remains within R
    throughout the interval, by convexity of relative distance. Certifying the endpoint graphs' intersection
    therefore proves r ≥ target over the full interval. This sufficient certificate is restricted to
    obstacle-free SI and may reject valid graphs it cannot certify.</p>
    <p class="note">Filtering precedes choosing the winner. The archive includes earlier populations,
    because updates need not improve feasibility or cost monotonically. A rejected diagnostic shown for
    a failed run is not an accepted trajectory. Changing cp_weight does not disable the CP filter.</p>
    <p class="small">Sources: {link("planning/control_integrator_planner.py","optimization and archive")};
    {link("planning/mppi.py","MPPI-style update")}; {link("planning/robust_growth.py","graph certificates")}.</p>
    """))

    time_rows=[]
    for title,a,b in [("Original queued corridor","queued_svgd","queued_mppi"),("Continuous-flow corridor","flow_svgd","flow_mppi")]:
        time_rows.append([title,f'{records[a]["summary"]["solving_seconds"]:.0f} s',f'{records[b]["summary"]["solving_seconds"]:.0f} s'])
    pages.append(page(8,"Experiments and measured performance",f"""
    <p>Tasks cover free-space SI/DI, corridors (V1/V3/V4), occluding pillars (V2),
    all-robot spreading (V5) and leader–follower spreading (V6).
    Measure <strong>filter feasibility</strong>, goal arrival, collisions, spread and solve time separately.</p>
    <figure>{chart}<figcaption class="caption">V5, seed 42. Both optimized cases use 32 particles and 8 updates.
    The hatched reference is direct goal interpolation, not an accepted planner result.</figcaption></figure>
    {table(["V5 case","CP min","Components max","Overlap pairs","Certified r","Solve"],[
        ["Spread weight 5",str(v5a["minimum_cp_bound"]),str(v5a["maximum_components"]),str(v5a["physical_overlap_pairs"]),"≥ 10",f'{v5a["solving_seconds"]:.1f} s'],
        ["Spread weight 200",str(v5b["minimum_cp_bound"]),str(v5b["maximum_components"]),str(v5b["physical_overlap_pairs"]),"≥ 10",f'{v5b["solving_seconds"]:.1f} s'],
        ["Unconstrained reference",str(records["spread_reference"]["summary"]["minimum_cp_bound"]),
         str(records["spread_reference"]["summary"]["maximum_components"]),
         str(records["spread_reference"]["collision_metrics"]["physical_overlap_pairs"]),"No certificate","Not optimized"],
    ],"compact")}
    <p>Increasing the spreading reward in this trial expands the accepted formation while the CP and graph
    constraints remain active. The reference spreads farther but disconnects. These are single-seed results;
    they do not establish a success-rate improvement across tasks.</p>
    <h3>Recorded optimizer timing</h3>
    {table(["Trial","SVGD","MPPI"],time_rows)}
    <p>Continuous flow means initial proposals have no prescribed launch delays or holds.
    The original queued proposals include staggered entry. These runs do not show an intrinsic speed
    advantage for either optimizer. Compilation, hard-graph construction, GNN calls, CPU updates, transfers
    and restart bookkeeping can affect the recorded totals.</p>
    <p class="small">Reported solve time includes optimization and candidate filtering, excluding scorer setup
    and rendering. Separate per-phase profiling and repeated seeds are needed for speed claims.
    Sources: {link(TRIALS["spread_5"],"V5 weight 5")}, {link(TRIALS["spread_200"],"V5 weight 200")},
    {link(TRIALS["queued_svgd"],"queued trial")}, {link(TRIALS["flow_svgd"],"flow trial")};
    all source hashes are recorded in data_manifest.json.</p>
    """))

    pages.append(page(9,"V6 case study: leaders pull, followers adapt",f"""
    <p>Four blue leaders have distant directional goals. The 46 coral followers have
    <strong>zero terminal goal weights</strong> and no independent spread reward. Coupled graph,
    collision and motion costs can reposition them. Adaptive certifying cliques replace V5's fixed core IDs.</p>
    <figure>{figure("reports/demos/V6/poster.png","V6 leader–follower formation with CP and certificate metrics")}
    <figcaption class="caption">Recorded V6 endpoint. The camera follows the swarm extent; only leader goals
    are drawn. Positions are the recorded planar SI rollout, not a smoothed display substitute.</figcaption></figure>
    {table(["Recorded measure","Value"],[
        ["Setup","50 robots; 40 particles; 8 updates; 320 × 0.05 s; R = 3 m; required r = 10."],
        ["Graph checks",f'CP min {v6["minimum_cp_bound"]}; maximum components {v6["maximum_components"]}; continuous certificate r ≥ {v6["certified_r"]}.'],
        ["Motion",f'Leader mean outward displacement {v6["leader_mean_outward_m"]:.2f} m; follower RMS displacement {v6["follower_rms_displacement_m"]:.2f} m.'],
        ["Spread",f'Diameter {v6["initial_diameter_m"]:.2f} → {v6["final_diameter_m"]:.2f} m; hull area {v6["initial_area_m2"]:.2f} → {v6["final_area_m2"]:.2f} m².'],
        ["Certificate / collisions",f'{v6["distinct_certificate_cores"]} distinct relay-core sets; {v6["physical_overlap_pairs"]} body-overlap pairs observed.'],
        ["Goals / time",f'0/4 leaders within goal tolerance; mean remaining leader distance {v6["goal_mean_error_m"]:.2f} m; solve {v6["solving_seconds"]:.1f} s.'],
    ],"compact")}
    <p class="small">This adapts the behavior of the reference's “Spread out” scene while keeping our SI model,
    GNN–CP objective and global r target. It does not replace global r with leader-relative strong-r or
    implement the reference's DI CBF controller. Source: {link(TRIALS["leader_follower"],"V6 result")}
    and {link("reports/trials/12-04/leader_follower_spread_v6/REPORT.md","detailed V6 report")}.</p>
    """))

    pages.append(page(10,"Repository map, reproduction and presentation",f"""
    {table(["Location","Role"],[
        [link("gnn/variants.py"),"Load/split data; train, evaluate and checkpoint."],
        [link("planning/publish_corridor.py"),"Playback HTML and 2D exports; render_corridor_3d.py exports browser video."],
        [link("conformal/scores.py"),"Calibration scores, quantiles and bound rules."],
        [link("planning/dynamics.py"),"SI/DI rollout, projection and generic control initialization."],
        [link("planning/svgd_cp_planner.py"),"Scorer, smooth guidance, base costs and SVGD kernel update."],
        [link("planning/control_integrator_planner.py"),"Shared SI/DI objective, update loop, acceptance and archive."],
        [link("planning/run_corridor.py"),"Task runner, saved metrics and reference generation."],
        [link("planning/robust_growth.py"),"Fixed/adaptive continuous SI graph certificates."],
        [link("planning/examples/"),"Generic CLI: adversary_bound F → r = 2F + 1. Task runner: explicit required r."],
    ],"compact")}
    <h3>Training and evaluation</h3>
    <pre>JAX_PLATFORMS=cuda .venv/bin/python -m gnn train --model gatv2
JAX_PLATFORMS=cuda .venv/bin/python -m gnn test --model gatv2 \\
  --conformal-coverage 0.9</pre>
    <p class="small">Supply training_data.json separately and install compatible CUDA JAX before using CUDA.
    Scenario checkpoint paths and companion metadata must match your trained model.
    Models are not required for saved playback.</p>
    <h3>Run a new V6 trial and publish its playback</h3>
    <pre>JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_corridor \\
  --scenario planning/examples/leader_follower_spread_v6.json \\
  --output reports/trials/local/v6_new
.venv/bin/python -m planning.publish_corridor \\
  --input reports/trials/local/v6_new --results svgd reference --html-only
python3 -m http.server 8080 --bind 127.0.0.1</pre>
    <p class="small">Open http://127.0.0.1:8080/reports/trials/local/v6_new/playback.html.
    Use a new output directory after changing settings. Saved demos:
    http://127.0.0.1:8080/reports/demos/ . The browser loads Three.js from a CDN.</p>
    <h3>Suggested presentation sequence</h3>
    <p>General pipeline → GNN training and JAX changes → CP calibration → task and dynamics →
    cost design → differentiability and optimizers → acceptance filters → collision measurements →
    experiments and visualization.</p>
    <div class="note"><strong>Claims to keep separate:</strong> CP graph-level coverage versus trajectory
    guarantees; soft penalties versus hard checks; global r versus leader-relative strong-r;
    filter feasibility versus goal arrival; single-trial outcomes versus success rates.
    The current planner is one-shot, and the animations show planar motion in a 3D view.</div>
    <p class="small">The original scope is ≤50-node calibration and labels 0–25. Larger teams and changed
    graph distributions require separate evaluation. Legacy direct-waypoint and historical classifier
    workflows remain in the repository. The active demonstrations and this report exclude historical
    hard robot-pair-filter studies from their performance comparisons.</p>
    """))

    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>GNN–CP Multi-Robot Planning — Project Overview</title><style>{CSS}</style></head>
    <body><main><nav class="screen-nav">Project overview · <a href="#section-1">Pipeline</a> ·
    <a href="#section-5">Costs</a> · <a href="#section-8">Results</a> ·
    <a href="#section-10">Run commands</a></nav>{''.join(pages)}</main></body></html>"""
    html="\n".join(line.rstrip() for line in html.splitlines())+"\n"
    target=output/(STEM+".html");target.write_text(html)
    manifest={
        "generated_for_date":DATE, "code_snapshot":revision,
        "scope":"Report only; no new training/planning runs. Saved single-seed results, not success-rate estimates.",
        "sources":{key:{"path":path,"sha256":hashlib.sha256((ROOT/path).read_bytes()).hexdigest(),
                        "summary":records[key]["summary"]} for key,path in TRIALS.items()},
        "figures": {
            "V5 comparison":"Generated from spread_5, spread_200 and spread_reference JSON.",
            "V6 endpoint":{"path":"reports/demos/V6/poster.png",
                           "sha256":hashlib.sha256((ROOT/"reports/demos/V6/poster.png").read_bytes()).hexdigest()},
        },
    }
    (output/"data_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(f"Created {target}")
    return target


def print_pdf(html):
    chrome=shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:raise RuntimeError("Chrome or Chromium is required for --pdf")
    target=html.with_suffix(".pdf")
    with tempfile.TemporaryDirectory(prefix="project_overview_print_") as tmp:
        result=subprocess.run([
            chrome,"--headless","--no-sandbox","--disable-dev-shm-usage","--disable-gpu",
            "--no-first-run",f"--user-data-dir={tmp}","--no-pdf-header-footer",
            f"--print-to-pdf={target}",html.as_uri(),
        ],capture_output=True,text=True,timeout=90)
        if result.returncode or not target.is_file():
            raise RuntimeError(result.stderr[-3000:])
    print(f"Created {target}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"reports/project_overview"/DATE)
    parser.add_argument("--pdf",action="store_true")
    args=parser.parse_args()
    html=build(args.output.resolve())
    if args.pdf:print_pdf(html)


if __name__=="__main__":main()
