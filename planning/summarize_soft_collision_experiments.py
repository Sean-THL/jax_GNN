"""Audit saved planning experiments and summarize soft robot-collision runs only.

No simulations are rerun. Historical files are read without modification.
"""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter,defaultdict
from pathlib import Path

PROJECT=Path(__file__).resolve().parent.parent
BAD_SI='reports/trials/11-12/single_integrator_trials/'
ALIASES={'gnn_cp':'gnn_cp_spsa','cp_penalty':'soft_degree'}


def get(mapping,*names,default=None):
    for name in names:
        if mapping.get(name) is not None:return mapping[name]
    return default


def family(path):
    text=str(path)
    for token,label in [('r10_staggered_small_robots','SI waiting, smaller robots'),('single_integrator_obstacle_radius5_soft_collision','SI obstacle radius 5'),('single_integrator_obstacle_soft_collision','SI obstacle radius 3'),('single_integrator_obstacle/','excluded hard-filter obstacle study'),('single_integrator_trials/','superseded SI sweep'),('large_particle_collision_trials/','DI particle/weight sweep'),('robustness_collision_trials/','DI target/team-size sweep'),('collision_weights_r21/','DI 15-particle weight sweep')]:
        if token in text:return label
    if '/visualizations/' in text:return 'motion/horizon visualizations'
    if '/filtered_results/' in text:return 'saved planner comparisons'
    return 'legacy waypoint trials'


def records():
    candidates=set(Path('reports/filtered_results').glob('*/*.json'))|set(Path('reports/trials').glob('*.json'))
    candidates|=set(Path('reports/trials').glob('*/*/weight_*.json'))
    candidates|=set(Path('reports/trials').glob('**/cp_only/weight_*.json'))
    candidates|=set(Path('reports/trials').glob('**/joint_filter/weight_*.json'))
    candidates|=set(Path('reports/trials/11-15').glob('*/r*_obstacle.json'))
    candidates|=set(Path('reports/trials/11-15').glob('*/r*_baseline.json'))
    candidates|=set(Path('reports/visualizations').glob('*/*/metrics.json'))
    for path in sorted(candidates):
        x=json.loads(path.read_text())
        if 'results' in x and isinstance(x['results'],dict):
            for method,result in x['results'].items():
                yield path,x,method,result,result.get('planner_config',x.get('config',{})),result.get('planner_report',{}),result,{}
        elif 'methods' in x and isinstance(x['methods'],dict):
            for method,result in x['methods'].items():
                yield path,x,method,result,result.get('config',{}),result.get('planner_report',{}),result.get('metrics',{}),{}
        elif 'waypoints' in x and 'config' in x and 'planner_report' in x:
            yield path,x,'gnn_cp_autodiff',x,x['config'],x['planner_report'],x.get('metrics',{}),x.get('summary',{})


def normalize(path,x,method,result,cfg,rep,metrics,summary):
    params=x.get('parameters',x);n=get(params,'robots',default=len(x.get('start',[])) or None)
    if n is None and metrics.get('waypoints'):n=len(metrics['waypoints'][0])
    steps=get(params,'steps');dt=cfg.get('sampling_time');dynamics=cfg.get('dynamics','waypoints')
    status=get(summary,'status',default=rep.get('status'))
    shown=summary.get('shown_trajectory')
    cp_min=get(summary,'minimum_cp_bound',default=get(metrics,'minimum_lower_bound',default=rep.get('minimum_lower_bound')))
    flags=[cfg.get('collision_filter'),rep.get('collision_filter_enabled'),summary.get('collision_filter_enabled')]
    origin=summary.get('origin')
    units='m' if dynamics in ('double_integrator','single_integrator') else 'historical coordinate units'
    collision=x.get('collision_metrics',summary)
    row=dict(source=str(path),method=ALIASES.get(method,method),original_method=method,family=family(path),variant='planner result',
        record_type='rejected diagnostic' if shown=='rejected diagnostic' else 'planner selection',
        validity='superseded: SI base objective used DI rollout' if str(path).startswith(BAD_SI) else 'valid saved result',
        robots=n,dynamics=dynamics,particles=get(params,'particles'),steps=steps,dt=dt,horizon_s=steps*dt if steps is not None and dt is not None else None,
        iterations=get(params,'iterations'),required_r=cfg.get('required_robustness'),communication_radius=cfg.get('communication_radius'),
        connectivity_mode=cfg.get('connectivity_mode'),robot_radius=get(cfg,'robot_radius',default=collision.get('robot_radius_m')),
        separation_target=cfg.get('minimum_separation'),collision_weight=cfg.get('collision_weight'),cp_weight=cfg.get('cp_weight'),
        degree_weight=cfg.get('degree_weight'),fixed_goal=cfg.get('fixed_goal'),robot_collision_filter=False,
        policy_evidence='explicit soft selection' if False in flags else 'historical metadata omits flag; pre-hard-filter artifact',
        cp_filter_evidence='status/CP gate recorded' if rep.get('status') is not None else 'early artifact; final CP gate not recorded',
        status=status or 'legacy returned trajectory; no status field',cp_target_met=get(summary,'cp_success',default=metrics.get('meets_predicted_target')),
        minimum_cp_bound=cp_min,minimum_exact_r=metrics.get('minimum_exact_robustness'),
        minimum_degree=get(summary,'minimum_degree',default=metrics.get('minimum_hard_degree')),
        maximum_components=summary.get('maximum_components'),physical_overlap_pairs=collision.get('physical_overlap_pairs'),
        overlap_fraction=(collision['physical_overlap_pairs']/(n*(n-1)/2)) if collision.get('physical_overlap_pairs') is not None and n and n>1 else None,
        clearance_violating_pairs=collision.get('violating_pairs'),
        minimum_continuous_separation=get(summary,'minimum_robot_separation_m',default=collision.get('minimum_continuous_separation_m')),
        minimum_sampled_separation=get(collision,'minimum_waypoint_separation_m',default=metrics.get('smallest_separation')),
        goal_error=get(summary,'goal_mean_error_m','goal_mean_distance_m',default=metrics.get('goal_mean_distance')),
        coordinate_units=units,solve_seconds=get(summary,'solving_seconds',default=metrics.get('wall_seconds')),
        selected_population=get(summary,'selected_population',default=rep.get('selected_population')),
        accepted_candidates=get(summary,'accepted_candidates',default=rep.get('passing_candidates')),
        cp_passing_candidates=get(summary,'cp_passing_candidates',default=rep.get('cp_passing_candidates')),
        evaluated_candidates=rep.get('evaluated_candidates'),origin=origin,
        timing_note='shared optimizer timing includes alternate hard screening' if origin=='shared_population_trial' else 'reused saved baseline timing' if origin in ('existing_saved_baseline','saved_baseline') else 'observed solve time; not isolated benchmark',
        obstacle_radius=cfg.get('circular_obstacles',[[None,None,None]])[0][2] if cfg.get('circular_obstacles') else None,
        prediction_above_target_for_shown_path=(cp_min>=cfg['required_robustness']) if cp_min is not None and cfg.get('required_robustness') is not None else None,
        waiting_fraction=x.get('waiting_fraction',0),lane_width=x.get('lane_width',0),
        waiting_robot_seconds=x.get('selected_waiting',{}).get('robot_wait_seconds'),
        obstacle_wait_robot_seconds=x.get('selected_waiting',{}).get('obstacle_wait_seconds'),
        robots_with_wait=x.get('selected_waiting',{}).get('robots_with_wait'))
    return row,flags


def write_csv(path,rows):
    if not rows:path.write_text('');return
    columns=list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(rows)


def main():
    os.chdir(PROJECT)
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=Path('reports/experiment_wrapup/11-16'));args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    valid=[];invalid=[];excluded=[];duplicates=[];seen={};raw=0;diagnostics=[]
    for path,x,method,result,cfg,rep,metrics,summary in records():
        raw+=1;row,flags=normalize(path,x,method,result,cfg,rep,metrics,summary)
        if any(flag is True for flag in flags):
            excluded.append(dict(source=str(path),method=row['method'],reason='hard robot-to-robot collision acceptance',metadata_flags=flags));continue
        identity=hashlib.sha256(json.dumps(dict(config=cfg,parameters=x.get('parameters',{k:x.get(k) for k in ('robots','steps','iterations','particles','seed')}),result=result),sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if identity in seen:
            duplicates.append(dict(source=str(path),method=row['method'],duplicate_of=seen[identity]));continue
        seen[identity]=str(path)+'#'+row['method'];row['id']='E'+str(len(valid)+len(invalid)+1).zfill(3)
        (invalid if row['validity'].startswith('superseded') else valid).append(row)
        if row['validity'].startswith('superseded'):continue
        for field in ('two_sided_candidate','waiting_candidate'):
            candidate=x.get(field)
            if candidate is None:continue
            graph=candidate['graphs'];same=candidate.get('positions')==x.get('waypoints') and candidate.get('controls')==x.get('controls')
            d=dict(source=str(path),parent_id=row['id'],variant=field,record_type='candidate, not independent trial',alias_of_selection=same,
                passes_final_filters=candidate['passes_final_filters'],minimum_cp_bound=min(graph['cp_bound']),minimum_degree=min(graph['min_degree']),maximum_components=max(graph['components']),
                route_top=candidate.get('split',{}).get('robots_routed_top'),route_bottom=candidate.get('split',{}).get('robots_routed_bottom'),
                robot_wait_seconds=candidate.get('waiting',{}).get('robot_wait_seconds'),obstacle_wait_seconds=candidate.get('waiting',{}).get('obstacle_wait_seconds'))
            diagnostics.append(d)
    for name,rows in [('results',valid),('superseded_soft_results',invalid),('excluded_hard_filter',excluded),('duplicate_artifacts',duplicates),('diagnostic_candidates',diagnostics)]:
        (out/f'{name}.json').write_text(json.dumps(rows,indent=2)+'\n');write_csv(out/f'{name}.csv',rows)
    def link(source,label=None):
        return f"[{label or source}]({os.path.relpath(PROJECT/source,out)})"
    def number(value,precision=3):
        if value is None:return '—'
        if isinstance(value,bool):return 'YES' if value else 'NO'
        if isinstance(value,(int,)):return str(value)
        if isinstance(value,float):
            if value.is_integer():return str(int(value))
            if 0<abs(value)<10**(-precision):return f'{value:.2e}'
            return f'{value:.{precision}f}'
        return str(value)
    def table(rows,columns):
        return '\n'.join(['| '+' | '.join(label for key,label in columns)+' |','|'+'|'.join('---' for _ in columns)+'|']+['| '+' | '.join(link(row[key],Path(row[key]).name) if key=='source' else number(row.get(key)) for key,label in columns)+' |' for row in rows])
    families=Counter(r['family'] for r in valid)
    audit=dict(raw_method_records=raw,included_saved_results=len(valid),superseded_soft_results=len(invalid),excluded_hard_filter_results=len(excluded),exact_duplicate_artifacts=len(duplicates),diagnostic_candidates=len(diagnostics),families=dict(families),policy_evidence_counts=dict(Counter(r['policy_evidence'] for r in valid)),scope='Saved robot-planning artifacts only; no new experiments; counts are not independent statistical trials.')
    (out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    # Complete per-artifact inventory makes the scope reviewable.
    appendix=['# Complete retained experiment inventory','', 'Rows are saved method results, not independent trials. Physical overlap metrics are undefined when no body radius or no trajectory was recorded. Legacy coordinate units must not be compared with metres. No hard robot-pair-filter result is included.','']
    for fam in families:
        appendix+=['## '+fam,'',table([r for r in valid if r['family']==fam],[('id','ID'),('source','Source'),('method','Method'),('robots','N'),('required_r','r'),('particles','P'),('steps','T'),('dt','dt'),('iterations','Updates'),('collision_weight','Collision weight'),('status','Status'),('minimum_cp_bound','CP'),('physical_overlap_pairs','Overlap pairs'),('goal_error','Goal error'),('solve_seconds','Seconds')]),'']
    (out/'ALL_RESULTS.md').write_text('\n'.join(appendix)+'\n')
    report=['# Robot-planning experiment wrap-up — 16 November 2026','',
        '**Scope: robot-to-robot collision avoidance is a soft cost. Every result whose saved selection policy enables hard robot-pair collision rejection is excluded. Hard communication graphs and hard obstacle-clearance checks are not excluded.**','',
        f'The audit retained **{len(valid)} saved method results**, listed in [ALL_RESULTS.md](ALL_RESULTS.md) and [results.csv](results.csv). It separated {len(invalid)} superseded soft-collision SI results, {len(duplicates)} exact duplicate artifacts, and {len(excluded)} hard robot-pair-filter results. These counts describe artifacts, not independent randomized trials. The underlying experiments were not rerun.','',
        '[Short overview](SUMMARY.md) · [Complete per-result inventory](ALL_RESULTS.md) · [CSV data](results.csv) · [Audit](audit.json)','',
        'The work progressed from waypoint-based planner comparisons, through physical double-integrator tests and collision-weight sweeps, to corrected single-integrator obstacle trials and the r=10 waiting experiment. Collision penalties influenced selection but did not eliminate robot collisions in the retained collision-measured sweeps. The latest selected trajectory includes waiting and passes the configured r=10 checks, but is not collision-free. No matched waiting-on/off experiment has yet established that waiting alone improves performance.','',
        '## How to interpret the results','',
        '- **CP pass** means a learned hard-graph prediction meets the target at sampled waypoints. It does not establish exact r-robustness or collision-free motion. Exact r was checked only in small-team examples; larger-team values are predictions.',
        '- **Physical overlaps** count distinct robot pairs that overlap at least once under the continuous dynamics model, when those metrics are available. For radius 0.20 m the diameter is 0.40 m; for radius 0.10 m it is 0.20 m. Clearance-violation counts use the separate soft separation threshold.',
        '- A returned or accepted plan can still collide because robot-pair avoidance is soft. For no-feasible outcomes, selected-path metrics are undefined; any shown rejected diagnostic is explicitly labeled.',
        '- Goals are soft in the later standard configurations. The earlier fixed-endpoint visualization is a separate control condition, not the current default.',
        '- Seconds are observed solve times, generally including optimization, final filtering and compilation encountered inside the planner call. Setup/calibration, reporting and rendering are excluded. Shared-population CP-only timings also include screening for the alternate hard policy; those timings are not pure soft-policy benchmarks.',
        '- Changes in body radius, separation threshold, particle count, dynamics, horizon, initialization, cache behavior or iteration count prevent simple causal comparisons. No pooled success rate or universal best weight is inferred.','',
        '## Planner formulations','',
        '| Method | Guidance during optimization |','|---|---|',
        '| simple | Goal, path/motion, collision and speed costs; control-based variants also include input effort and terminal velocity. |',
        '| soft_degree | Adds a smooth weighted-degree shortfall penalty. It does not use the learned CP bound as its movement penalty. |',
        '| GNN–CP–SPSA | Adds a hard-graph CP shortfall penalty and estimates its gradient from perturbed trajectories. Historical key `gnn_cp` refers to this method. |',
        '| GNN–CP–autodiff | Differentiates a continuous GNN expected-class surrogate through smooth connectivity and robot positions. Hard CP predictions are used separately for acceptance. |','',
        'Hard connectivity means binary links within the communication radius; it does not mean hard collision avoidance. Smooth equation-(7) weights provide position gradients. The temporary historical name `cp_penalty` maps to `soft_degree`, not to the learned GNN CP penalty. Later obstacle studies also remove obstructed links and reject disconnected/insufficient-degree candidates. Early legacy artifacts without an explicit final-CP status are labeled separately in the inventory.','',
        '## 1. Early waypoint, connectivity and gradient experiments','',
        'The early grid varied hard/smooth communication, 10/15/50 robots, waypoint counts and dt. These direct-waypoint trials predate the control dynamics, so their nominal T·dt and coordinate distances should not be interpreted as a validated physical drone simulation. The full saved grid, including unsuccessful CP checks and best-seen/final-selection variants, is retained in the inventory.','']
    chosen=[]
    for source in ['reports/filtered_results/10-31/cuda_robots_10_steps_10_iterations_5_seed_42.json','reports/filtered_results/10-31/cuda_smooth_robots_50_steps_10_iterations_5_seed_42.json','reports/filtered_results/11-01/cuda_autodiff_50robots_10steps_seed42.json','reports/filtered_results/10-31/cuda_20261031_123306.json']:
        chosen.extend(r for r in valid if r['source']==source)
    report += [table(chosen,[('source','Source'),('method','Method'),('robots','N'),('connectivity_mode','Connectivity'),('required_r','Target'),('minimum_cp_bound','CP'),('minimum_exact_r','Exact r'),('solve_seconds','Seconds')]),'',
        'These runs showed that the methods could return CP-passing trajectories and that direct GNN gradients were executable. They were not statistical speed or success-rate comparisons. The SPSA batching microbenchmark matched gradients but did **not** demonstrate a speedup: median separate probes 0.892 s versus batched probes 1.006 s in the saved test. '+link('reports/filtered_results/10-31/cp_probe_batching_benchmark.json','Batching evidence')+'.','',
        '## 2. Goal conditions, horizon and physical dynamics','',
        'We compared fixed versus soft endpoints, short waypoint horizons and 10/25/50 m configured transfers; implemented the double integrator; then visualized 10 m and 50 m transfers and independent random goals. Scenario configuration alone is not counted as a completed CUDA trial. The fixed-goal case is retained as a historical experiment; subsequent standard runs keep goal arrival soft.','']
    motion=[r for r in valid if r['family']=='motion/horizon visualizations']
    report += [table(motion,[('source','Source'),('method','Method'),('dynamics','Dynamics'),('robots','N'),('steps','Steps'),('horizon_s','Nominal horizon (s)'),('fixed_goal','Fixed endpoint'),('minimum_cp_bound','CP'),('minimum_exact_r','Exact r'),('goal_error','Goal error'),('solve_seconds','Seconds')]),'']
    for source,title in [('reports/filtered_results/11-02/double_integrator_10robots_10m.json','10-robot double-integrator validation: 200 steps, dt=0.05 s, 3 updates'),('reports/filtered_results/11-09/100robots_r21_four_methods.json','50-robot four-method comparison: target r=21, 15 particles, 320 steps, dt=0.05 s, 5 updates')]:
        report += ['**'+title+'.**','',table([r for r in valid if r['source']==source],[('method','Method'),('minimum_cp_bound','CP'),('minimum_exact_r','Exact r'),('minimum_degree','Min degree'),('goal_error','Goal error (m)'),('minimum_sampled_separation','Sampled min separation (m)'),('solve_seconds','Seconds')]),'']
    smoke=[r for r in valid if r['source']=='reports/filtered_results/11-09/100robots_smoke.json']
    report += ['The legacy filename `100robots_r21_four_methods.json` actually contains **50 robots**. The separate 100-robot smoke run used **r=5**, not r=21. Its CP result is experimental because training/calibration did not extend to 100 robots.','',table(smoke,[('robots','N'),('required_r','Target'),('particles','P'),('minimum_cp_bound','CP'),('goal_error','Goal error (m)'),('solve_seconds','Seconds')]),'',
        'A separate 100-robot r=21 diagnostic recorded CP predictions of zero at the start, several sampled states and the goal despite substantial degrees. The recorded conversation includes 100-robot r=21 terminal output reported no feasible trajectory, but a full saved run for that attempt is not present. No missing full-run timing or success rate is invented. The label r=21 is within the classifier class range; the 100-node graph distribution is outside the calibrated scale, so the failure cannot be explained simply by saying 21 exceeds the training labels. '+link('reports/filtered_results/11-09/r21_bound_diagnostics.json','Diagnostic samples')+'.','',
        '## 3. Double-integrator collision-weight, particle-count and robustness sweeps','',
        'All rows below use soft robot-pair collision avoidance and CP-only selection. The fixed transfer uses 320 steps at dt=0.05 s, 16 s horizon, R=3 m, five updates and seed 42. Acceleration norm is hard bounded by 1 m/s²; speed and goal arrival are soft. Radius 0.20 m and separation target 0.45 m apply to the collision summaries. Body-overlap metrics in the first sweep were recomputed after the body radius was specified.','',
        'The 15-particle sweep tested 18 weights from 0 to 1,000,000. Its best tested overlap count was 270 pairs, versus 287 at weight 10. Weights 6900, 7500, 10000, 15000 and 30000 tied; 6900 is the smallest tested member of that tie. No tested weight was collision-free.','']
    sweeps=[r for r in valid if r['family'] in ('DI 15-particle weight sweep','DI particle/weight sweep','DI target/team-size sweep')]
    best=[]
    for key in sorted(set((r['family'],r['robots'],r['required_r'],r['particles']) for r in sweeps)):
        group=[r for r in sweeps if (r['family'],r['robots'],r['required_r'],r['particles'])==key and r['physical_overlap_pairs'] is not None]
        if group:best.append(min(group,key=lambda r:(r['physical_overlap_pairs'],r['clearance_violating_pairs'] if r['clearance_violating_pairs'] is not None else float('inf'),r['collision_weight'])))
    report += [table(best,[('family','Study'),('robots','N'),('required_r','r'),('particles','P'),('collision_weight','Best tested weight'),('minimum_cp_bound','CP'),('physical_overlap_pairs','Overlap pairs'),('overlap_fraction','Fraction of all pairs'),('goal_error','Goal error (m)'),('solve_seconds','Seconds')]),'',
        '“Best” here means the minimum saved distinct-overlap-pair count, then clearance-violation count, then smaller weight. It is not a global optimum and does not make these colliding paths safe. Raw counts for 25 and 50 robots have denominators 300 and 1,225 pairs respectively. The full per-weight data are in [results.csv](results.csv) and [ALL_RESULTS.md](ALL_RESULTS.md); no hard-policy comparison rows are included.','',
        'The 15-particle sweep selected only initial candidates. Its weight frontier explains why increasing a weight can merely choose another initial trajectory. At 100 particles, some updated candidates passed CP and improved the best tested overlap count, but a larger population did not uniformly reduce collisions. The squared-depth collision penalty does not directly minimize the number of distinct colliding pairs.','',
        '## 4. Single-integrator results and correction','',
        f'The earlier single-integrator weight/particle sweep has **{len(invalid)} retained soft-policy artifacts**, but all are superseded: candidate simulation used SI while the base objective used the DI rollout. They are preserved in [superseded_soft_results.csv](superseded_soft_results.csv) for audit and are excluded from all valid-result conclusions. The corresponding hard-policy files are excluded entirely. '+link('reports/trials/11-12/single_integrator_trials/SUPERSEDED.json','Recorded correction')+'. Double-integrator results are unaffected.','',
        'The later SI runs use the corrected p[k+1]=p[k]+dt·u[k] objective and rollout, with velocity norm hard bounded by 3 m/s. Hard robot-pair collision rejection is disabled. Goals remain soft.','',
        '## 5. Circular obstacle and natural top/bottom experiments','',
        'Corrected SI runs use 50 robots, 100 particles, 320 steps, dt=0.05 s, five updates, R=3 m, collision weight 1000, body radius 0.20 m and separation target 0.45 m. The circle blocks motion and line-of-sight communication. Robot-pair avoidance stays soft; obstacle clearance and CP/necessary graph checks remain hard final checks. The original hard-robot-filter obstacle study is omitted.','']
    obstacles=[r for r in valid if r['family'] in ('SI obstacle radius 3','SI obstacle radius 5')]
    report += [table(obstacles,[('family','Study'),('variant','View'),('obstacle_radius','Obstacle radius (m)'),('required_r','r'),('status','Selection status'),('record_type','Metrics refer to'),('minimum_cp_bound','CP'),('minimum_degree','Degree'),('maximum_components','Components'),('physical_overlap_pairs','Overlap pairs'),('goal_error','Goal error (m)'),('solve_seconds','Seconds')]),'',
        'For r=25, the initial graph prediction was already 22, so the target fails before the obstacle encounter. A no-feasible result in these rows is shown with an explicitly rejected diagnostic; it is not an accepted plan.','',
        'The enlarged 5 m study also changed initialization: 10 whole-team proposals per side and 80 individually shortest-route proposals. No fixed top/bottom robot ratio was imposed. The archived two-sided candidates naturally used 29 robots above and 21 below, but formed two components and failed the graph checks. Their positive CP predictions do not establish actual robustness: disconnection proves r=0 at those samples. These candidate views are supplementary diagnostics, not additional independent planner runs.','']
    report += [table([d for d in diagnostics if d['variant']=='two_sided_candidate'],[('source','Parent run'),('route_top','Above'),('route_bottom','Below'),('minimum_cp_bound','CP'),('minimum_degree','Degree'),('maximum_components','Components'),('passes_final_filters','Eligible')]),'',
        '## 6. r=10 waiting proposals and smaller robots','',
        'The final study keeps r=10 only and introduces five spatially ordered cohorts, launch delays, intermediate pauses, and 1.2 m radial lane variation. Eighty percent of initial proposals include waiting; 40% use independent shortest-side choices. These are preplanned candidate timings, not a reactive “pause when CP falls” controller. The optimizer can alter the pauses. A thin communication chain does not imply r=10 redundancy.','',
        'Body radius is reduced to 0.10 m, the soft separation target to 0.25 m, and the budget increases to ten updates. All other major scene settings remain R=3 m, obstacle radius 5 m, 100 particles, 320 steps and dt=0.05 s.','']
    waiting=[r for r in valid if r['family']=='SI waiting, smaller robots']
    report += [table(waiting,[('required_r','r'),('robot_radius','Body radius (m)'),('separation_target','Soft separation (m)'),('iterations','Updates'),('minimum_cp_bound','CP'),('minimum_degree','Degree'),('maximum_components','Components'),('robots_with_wait','Robots pausing'),('obstacle_wait_robot_seconds','Wait near obstacle (robot·s)'),('physical_overlap_pairs','Overlap pairs'),('goal_error','Goal error (m)'),('solve_seconds','Seconds')]),'',
        'The selected plan is also the best eligible waiting example: particle 13 after update 10. Forty robots pause; near-obstacle waiting totals 53 robot-seconds, while the sampled graph stays connected, minimum degree is 20 and the minimum predicted CP bound is 18. The selected plan goes around one side. Its 258 overlapping robot pairs mean it is still not collision-free.','',
        'The two-sided candidate from this study is rejected and, in fact, is not a qualifying waiting example near the obstacle. It must not be described as evidence that a staggered full-surrounding strategy was tested exhaustively or proved impossible. No matched experiment with identical geometry, body size, collision threshold, lane proposals and update count but waiting disabled has been completed. The results establish that the selected plan can contain waiting, not a causal improvement in success rate from waiting alone.','',
        '## Visualizations and publication assets','']
    assets=[('reports/visualizations/11-02/10robots_10steps/optimization_updates.mp4','Early optimization updates'),('reports/visualizations/11-09/random_goals_20m_clear/network_closeup_20m.mp4','10 robots, random goals about 20 m apart'),('reports/visualizations/11-09/double_integrator_50m/double_integrator_explained.mp4','Double-integrator 50 m transfer'),('reports/trials/11-15/single_integrator_obstacle_soft_collision/three_targets.mp4','3 m obstacle: selections/diagnostics under soft robot avoidance'),('reports/trials/11-15/single_integrator_obstacle_radius5_soft_collision/split_candidates/three_targets.mp4','5 m obstacle: rejected natural top/bottom candidates'),('reports/trials/11-15/single_integrator_obstacle_radius5_soft_collision/three_targets.mp4','5 m obstacle: selected plans and r=25 diagnostic'),('reports/trials/11-15/r10_staggered_small_robots/paper/selected_motion.mp4','Latest selected waiting motion, 1080p'),('reports/trials/11-15/r10_staggered_small_robots/paper/selected_figure.pdf','Latest publication figure, embedded-font vector PDF'),('reports/trials/11-15/r10_staggered_small_robots/paper/selected_figure.svg','Latest editable SVG'),('reports/trials/11-15/r10_staggered_small_robots/paper/selected_snapshots.pdf','Latest motion snapshots'),('reports/trials/11-15/r10_staggered_small_robots/paper/README.md','Latest captions, validation, PNG exports and reproduction commands')]
    for source,label in assets:
        if (PROJECT/source).exists():report.append('- '+link(source,label))
    report+=['','## Engineering checks and evidence limits','',
        '- SI cost/rollout regression and the full waiting-study test run passed 92 tests. Static assets were exported as PDF/SVG and 600 dpi PNG; movies were checked as 1920×1080 H.264 at 20 fps.',
        '- Batched base gradients, chunked CP graphs and row-wise SVGD distances enabled larger populations. The saved memory check reduced the estimated pair-distance temporary from 4.77 GiB to 48.3 MiB; its 0.287 s standalone CPU update is not a full planner time. '+link('reports/trials/11-12/robustness_collision_trials/svgd_memory_validation.json','Memory check')+'.',
        '- The hard-graph cache validation preserved predicted bounds for 390 graphs. This inference check remains useful independently of the superseded SI objective sweep; its timings include warm-cache/compilation effects and are not end-to-end planner speedups. '+link('reports/trials/11-12/single_integrator_trials/hard_batch_cache_validation.json','Cache check')+'.',
        '- Console-only/screenshot-only attempts without a saved result are not reconstructed as numerical trials. Configured scenarios without saved execution are not called completed experiments. Killed/interrupted attempts are not counted as no-feasible outcomes; the waiting run preserves its interrupted log separately.',
        '- The archived 100-robot smoke result is r=5 and outside the checkpoint calibration scale. Neither it nor the sampled r=21 diagnostics validates CP at 100 robots.',
        '- No adversarial attack/fault-injection study, CBF controller benchmark, or real-drone execution is reported here; the visualizations simulate planned motion and graph metrics.',
        '- No summary mean runtime, universal optimum, statistical success rate, exact large-team robustness certificate or collision-free guarantee follows from these heterogeneous single-seed trials.','',
        '## Audit and reproduction of this wrap-up','',
        'The summary is generated directly from saved JSON; original experiments and result files are unchanged. Exclusion metadata in [excluded_hard_filter.json](excluded_hard_filter.json) records paths and policy evidence, not hard-policy outcome tables. [duplicate_artifacts.csv](duplicate_artifacts.csv) lists exact result aliases. [diagnostic_candidates.csv](diagnostic_candidates.csv) prevents candidate views from being mistaken for new trials.','',
        '```bash','cd /home/robin/Seans_Project/DASC/GNN-Based_r-robustness_multi_robot/jax_GNN','.venv/bin/python -m planning.summarize_soft_collision_experiments','```','']
    (out/'REPORT.md').write_text('\n'.join(report))
    short="""# Experiment overview — soft robot-to-robot collision avoidance only

We tested ways to guide multi-robot trajectories toward assigned goals while meeting a predicted graph-robustness target. This overview excludes every result selected using a hard robot-to-robot collision filter. Robot avoidance remains a weighted cost; the later obstacle studies retain hard obstacle clearance and CP/necessary graph checks.

## What we tested

| Phase | Settings varied | What the saved results show |
|---|---|---|
| Waypoint planners | Simple, soft degree, GNN–CP–SPSA and GNN–CP–autodiff; hard/smooth communication; robot count, waypoint count and dt | Small-team examples meet CP and exact r=5. Larger-team examples use predictions. Timing differences are single-run observations. |
| Goal and dynamics studies | Fixed versus soft endpoints; double-integrator transfers and independent random goals | Goals can be approached using soft costs. Saved 10 m/50 m and random-goal videos demonstrate the physical rollout; they do not certify collision safety. |
| Collision-weight sweeps | 15/50/100 particles; weights up to 1,000,000; 50 robots at r=21/20 and 25 robots at r=10 | No tested weight eliminates physical overlaps. More weight or more particles does not consistently reduce the number of colliding pairs. |
| Corrected SI obstacle studies | 50 robots, 100 particles, r=10/20/25; circle radius 3 or 5 m; communication range 3 m | r=10/20 selections stay connected and pass configured checks, but still collide. r=25 already fails its initial predicted bound of 22. |
| Natural side choices | Independent shortest detours with no fixed group sizes | Two-sided candidates naturally use 29 above and 21 below. They split into two components and are rejected; actual r=0 during disconnection. |
| Waiting and smaller robots | r=10 only; radius 0.10 m; soft separation 0.25 m; 100 particles; 10 updates; staggered cohort/lane proposals | The selected trajectory includes waiting and stays connected along one side, but still has robot overlaps. |

## Best tested collision-weight selections

All these rows use double-integrator dynamics and soft robot-pair avoidance. Body radius is 0.20 m, so overlap means center separation below 0.40 m. Counts are distinct robot pairs that overlap at any time, including between waypoints.

| Robots | Required r | Particles | Best tested collision weight | Overlap pairs |
|---|---|---|---|---|
| 50 | 21 | 15 | 6900 (smallest tied weight) | 270 |
| 50 | 21 | 50 | 100000 | 282 |
| 50 | 21 | 100 | 1000 | 262 |
| 50 | 20 | 50 | 100000 | 282 |
| 50 | 20 | 100 | 1000 | 262 |
| 25 | 10 | 50 | 100 | 58 |
| 25 | 10 | 100 | 1000 | 46 |

These are finite-search results, not universal optimal weights or safe trajectories. Pair-count denominators are 1,225 for 50 robots and 300 for 25 robots.

## Latest r=10 result

The current setup uses 50 single-integrator robots, a 5 m circle, 3 m communication range, dt=0.05 s and a 16 s horizon. Robot radius is 0.10 m and the soft collision threshold is 0.25 m, with collision weight 1000. Goals remain soft.

Waiting is introduced in initial proposals through five cohorts, delayed departures and pauses along the route. The optimizer adjusts the controls; this is not a reactive rule that pauses when CP drops. The selected trajectory is particle 13 after update 10:

- 40 robots pause; waiting near the obstacle totals 53 robot-seconds.
- Minimum predicted CP bound: **18**, against required **10**.
- Minimum hard degree: **20**; maximum connected components: **1** at sampled waypoints.
- Mean goal error: **0.048 m**; solving time: **486.3 s** for the completed run.
- **258 overlapping robot pairs remain.** This accepted trajectory is not collision-free.

[Watch the selected waiting motion](../../trials/11-15/r10_staggered_small_robots/paper/selected_motion.mp4) · [Publication figure](../../trials/11-15/r10_staggered_small_robots/paper/selected_figure.pdf) · [Captions and all assets](../../trials/11-15/r10_staggered_small_robots/paper/README.md).

## What we can conclude

The experiments demonstrate executable GNN/CP-guided planning, different proposal and dynamics choices, and a selected plan with waiting. They do **not** establish that waiting alone improves success: robot size, collision threshold, lanes and iteration count changed simultaneously. A matched waiting-on/off experiment has not been run.

CP predictions are not exact robustness certificates after adaptive search. A connected graph with sufficient degree is only a necessary check for r=10. A thin relay chain can preserve connectivity without meeting r=10 redundancy. The sampled two-sided candidates still fail; this does not prove that every possible staggered or relay schedule is impossible.

The earlier SI weight sweep is **superseded** because its base objective used DI dynamics while its candidate simulation used SI. Its soft-policy artifacts are archived separately and are not used for conclusions. Historical files named “100robots” may actually contain 50 robots; the report uses saved geometry/parameters. The actual saved 100-robot smoke test used r=5 and lies outside the checkpoint's calibrated node-count range.

[Full wrap-up, solving times and source links](REPORT.md) · [Every retained saved result](ALL_RESULTS.md) · [CSV](results.csv) · [Superseded SI appendix](superseded_soft_results.csv).
"""
    (out/'SUMMARY.md').write_text(short)
    print(json.dumps(audit,indent=2))


if __name__=='__main__':main()
