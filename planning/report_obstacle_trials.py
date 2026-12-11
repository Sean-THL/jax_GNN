"""Produce the obstacle-study report and validate saved SI trajectories."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from planning.obstacles import obstacle_check,visibility,two_sided_summary
from planning.connectivity import hard_adjacency
from planning.svgd_cp_planner import PlannerConfig
from planning.collision_metrics import linear_separation


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=Path('reports/trials/11-15/single_integrator_obstacle_soft_collision'));args=parser.parse_args()
    rows=[];validations=[];filter_rows=[];split_rows=[];split_validations=[]
    for path in sorted(args.root.glob('r*_*.json')):
        data=json.loads(path.read_text());row=data['summary']
        if max(data['graphs']['components'])>1 and 'disconnected graph: actual r is zero' not in row['failure_reasons']:row['failure_reasons'].append('disconnected graph: actual r is zero')
        row['radius_only_minimum_degree']=min(data['radius_only_graphs']['min_degree'])
        row['radius_only_maximum_components']=max(data['radius_only_graphs']['components'])
        cfg=PlannerConfig(**data['config']);start=np.array(data['start']);p=np.array(data['waypoints']);u=np.array(data['controls'])
        full=np.concatenate((start[None],p))
        if cfg.circular_obstacles:
            radius_support=np.asarray(hard_adjacency(full,cfg.communication_radius))
            visible=np.asarray(visibility(full,cfg.circular_obstacles))
            blocked=np.sum(radius_support*(1-visible),axis=(-2,-1)).astype(int)//2
        else:blocked=np.zeros(len(full),int)
        data['occlusion_diagnostics']=dict(blocked_undirected_links_by_waypoint=blocked.tolist(),maximum_blocked_links=int(blocked.max()),waypoints_with_blocked_links=int((blocked>0).sum()))
        row['maximum_blocked_links']=int(blocked.max())
        row['selected_population']=data['planner_report'].get('selected_population')
        row['route_sides']=two_sided_summary(p,start,np.asarray(data['goal']),cfg)
        path.write_text(json.dumps(data)+'\n')
        rollout=start+cfg.sampling_time*np.cumsum(u,axis=0);error=float(np.max(np.abs(rollout-p)))
        maxspeed=float(np.max(np.linalg.norm(u,axis=-1)))
        assert error<2e-4,(path,error)
        assert maxspeed<=cfg.maximum_speed+1e-5,(path,maxspeed)
        oc=obstacle_check(start,p,cfg);assert oc['clear'],(path,oc)
        collision=linear_separation(start,p,cfg.minimum_separation,robot_radius=cfg.robot_radius)
        assert collision['physical_overlap_pairs']==row['physical_overlap_pairs']
        if row['status']=='no_feasible_trajectory':
            rejected=sum(data['planner_report']['collision_rejection_reasons'].values())
            assert rejected==data['planner_report']['cp_passing_candidates'],(path,rejected)
        if row['status']=='feasible':
            assert row['minimum_cp_bound']>=row['target']
            if cfg.collision_filter:assert collision['minimum_continuous_separation_m']>=cfg.minimum_separation-1e-6
        validations.append(dict(case=row['case'],rollout_max_error_m=error,maximum_control_norm_m_s=maxspeed,obstacle_clear=oc['clear'],accepted=row['status']=='feasible'))
        split=data.get('two_sided_candidate')
        if split is not None:
            sp=np.asarray(split['positions']);su=np.asarray(split['controls'])
            err=float(np.max(np.abs(start+cfg.sampling_time*np.cumsum(su,axis=0)-sp)))
            assert err<2e-4 and np.linalg.norm(su,axis=-1).max()<cfg.maximum_speed+1e-5
            assert obstacle_check(start,sp,cfg)['clear']
            sg=split['graphs'];passes=min(sg['cp_bound'])>=cfg.required_robustness and min(sg['min_degree'])>=cfg.required_robustness and max(sg['components'])==1
            assert split['passes_final_filters']==passes
            counts=two_sided_summary(sp,start,np.asarray(data['goal']),cfg);assert counts['two_sided']
            split_validations.append(dict(case=row['case'],route_sides=counts,rollout_max_error_m=err,passes_final_filters=passes,
                minimum_cp_bound=min(sg['cp_bound']),minimum_degree=min(sg['min_degree']),maximum_components=max(sg['components'])))
            split_rows.append(f"| {row['target']} | {counts['robots_routed_top']} | {counts['robots_routed_bottom']} | {min(sg['cp_bound'])} | {min(sg['min_degree'])} | {max(sg['components'])} | {'YES' if passes else 'NO'} |")
        rows.append(row)
        rep=data['planner_report'];filter_rows.append(f"| {row['case']} | {rep['evaluated_candidates']} | {rep['cp_passing_candidates']} | {rep['collision_rejection_reasons'].get('obstacle_collision',0)} | {rep['collision_rejected_candidates']} | {rep['collision_rejection_reasons'].get('insufficient_hard_graph',0)} | {rep['passing_candidates']} |")
    (args.root/'split_validation.json').write_text(json.dumps(split_validations,indent=2)+'\n')
    (args.root/'validation.json').write_text(json.dumps(validations,indent=2)+'\n')
    (args.root/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
    if rows:
        with (args.root/'summary.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    table=['| Case | Status | Initial CP | Minimum CP | CP with no occlusion¹ | Min degree | Max components | Robot overlap pairs² | Goal error (m) | Solve (s) |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:table.append(f"| {r['case']} | {r['status']} | {r['initial_cp_bound']} | {r['minimum_cp_bound']} | {r['radius_only_minimum_cp']} | {r['minimum_degree']} | {r['maximum_components']} | {r['physical_overlap_pairs']} | {r['goal_mean_error_m']:.3f} | {r['solving_seconds']:.1f} |")
    filter_table='\n'.join(['| Case | Evaluated | CP passes | Obstacle rejects after CP | Robot separation rejects after CP | Graph rejects after CP | Accepted |','|---|---:|---:|---:|---:|---:|---:|']+filter_rows)
    observations='\n'.join(f"- {r['case']}: maximum {r['maximum_blocked_links']} links removed by occlusion; without occlusion the same motion has minimum degree {r['radius_only_minimum_degree']} and at most {r['radius_only_maximum_components']} components." for r in rows if 'obstacle' in r['case'])
    text='''# Single-integrator obstacle study — November 15

50 robots; 100 particles; 320 future steps; dt = 0.05 s; horizon = 16 s; 5 SVGD updates. Planner: GNN–CP–autodiff. Held velocity controls obey ||u|| ≤ 3 m/s. Communication radius R = 3 m. Robot radius = 0.2 m; soft inter-robot separation target = 0.45 m. Goal arrival remains a soft cost.

Collision weight is 1000 in all cases. Other inherited weights: CP 5, degree 2, goal 10, path 0.05, speed 10, terminal velocity 2, control effort 0.01. Obstacle weight is 1000 with 0.05 m surface clearance: robot centers must stay at least 3.25 m from the 3 m obstacle center. The circle center is the midpoint of the saved start and goal centroids. Start/goal assignments are exactly the previous saved 50-robot geometry (20.7–27.1 m apart), despite its legacy `100robots` filename.

A hard communication edge exists only when distance ≤ 3 m and its entire segment clears the physical obstacle. Tangency blocks communication. The smooth optimization surrogate multiplies equation-(7) connection weights by a sigmoid of segment clearance (temperature 0.15 m). GNN features and edge attributes use these modified weights. Hard CP inference and plotted degrees/components use the blocked binary graph. Robot motion is checked continuously along each held-velocity interval against the inflated circle; robot-pair separation is measured continuously for reporting but is a soft cost, not an acceptance condition. An additional final graph sanity check rejects disconnected graphs or degree below r, regardless of a positive CP prediction. These are necessary conditions, not an exact r certificate. Robot-pair overlap does not reject a trajectory. Acceptance retains CP, obstacle clearance, and the necessary graph checks.

## Results

Trajectory metrics below describe the accepted trajectory if one exists, or the explicitly rejected diagnostic otherwise. They must not be interpreted as a feasible planner output when status is `no_feasible_trajectory`.

'''+ '\n'.join(table)+'\n\n'+observations+'''

¹ Same trajectory positions with the obstacle removed from communication calculations. This isolates occlusion's graph effect. Any baseline rows, when present, are separate optimized runs without the obstacle. This visualization update reruns the three obstacle cases only. Obstacle seeds use visibility-graph detours: 40 whole-team upper-side, 40 whole-team lower-side, 20 individually shortest-side candidates. Side assignments are initial proposals; optimization does not enforce a split. Baselines use the original straight-line seeds. Consequently the baseline comparison changes both the environment and initialization.

² Distinct robot pairs that come closer than 0.4 m at any continuous interval. The soft separation penalty targets 0.45 m; this is not a hard robot-pair filter. Zero obstacle penetration does not imply zero robot-pair collisions.

`no_feasible_trajectory` means no candidate passed all final checks. Video and reported diagnostic metrics then describe the lowest-cost obstacle-clear rejected candidate, explicitly labeled **REJECTED DIAGNOSTIC**. They are not an accepted plan. A feasible status means acceptance by the configured CP/obstacle/graph filters; it does not certify robot-pair collision avoidance. Costs select across initial proposals and all 5 updates (600 evaluated candidates per case). Solver time includes optimization, hard CP scoring and final filters; excludes calibration/model setup, detour initialization, post-run graph diagnostics and rendering.

CP bounds are model predictions calibrated on unobstructed radius graphs. Nominal 90% coverage has not been validated for the occluded graph distribution or selection over many candidates. No exact r-robustness is computed for 50 robots. Multiple components establish disconnection (r = 0); degree below target proves the requested r cannot hold. A connected graph with sufficient degree does not establish r-robustness. If an initial CP bound is below the target, failure is present before the robots encounter the obstacle.

These outcomes apply to one saved geometry, random seed 42 and only five updates. They do not establish that a collision-free or robust solution is impossible with other initial proposals or a larger optimization budget.

## Correction to earlier single-integrator experiments

Earlier SI runs simulated candidates correctly but evaluated the base objective using double-integrator dynamics. These older SI optimization comparisons are superseded and marked in `reports/trials/11-12/single_integrator_trials/SUPERSEDED.json`. This study uses the corrected SI objective and corrected no-obstacle baselines. A regression verifies the SI goal cost and its analytic control gradient. Earlier DI results are unaffected.

## Candidate filtering

'''+filter_table+'''

The fixed start CP bound is included. For r=25, its value 22 already prevents every candidate from passing CP, before any obstacle encounter.

## Videos

[Watch all three targets sequentially at full resolution](three_targets.mp4).

- [r=10 obstacle motion](r10_obstacle.mp4) · [preview](r10_obstacle.png)
- [r=20 obstacle motion](r20_obstacle.mp4) · [preview](r20_obstacle.png)
- [r=25 obstacle motion](r25_obstacle.mp4) · [preview](r25_obstacle.png)

Movies follow one trajectory over physical time; they do not depict optimization iterations. `selected_population=0` in the JSON means the initial detour proposal remained the best eligible candidate after all five updates.

## Run from your terminal

```bash
cd /home/robin/Seans_Project/DASC/GNN-Based_r-robustness_multi_robot/jax_GNN
JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_obstacle_trials --conditions obstacle
JAX_PLATFORMS=cpu .venv/bin/python -m planning.report_obstacle_trials
.venv/bin/python -m visualization.visualize_obstacle_trials --combine
```

Completed cases are reused; choose a different `--output` for a fresh study. Videos and preview PNGs are next to the case JSON files. `--all` renders baseline videos too. `validation.json` independently checks saved controls, SI rollout, speed limits, obstacle clearance and collision counts.
'''
    if rows:
        radius=cfg.circular_obstacles[0][2] if cfg.circular_obstacles else 0
        text=text.replace('Robot radius = 0.2 m',f'Robot radius = {cfg.robot_radius:g} m').replace('target = 0.45 m',f'target = {cfg.minimum_separation:g} m').replace('targets 0.45 m',f'targets {cfg.minimum_separation:g} m').replace('closer than 0.4 m',f'closer than {2*cfg.robot_radius:g} m')
        text=text.replace('5 SVGD updates',f"{data['parameters']['iterations']} SVGD updates").replace('600 evaluated candidates per case',f"{data['parameters']['particles']*(data['parameters']['iterations']+1)} evaluated candidates per case")
        if radius:
            text=text.replace('3.25 m',f'{radius+(cfg.robot_radius or 0)+cfg.obstacle_margin:g} m').replace('3 m obstacle center',f'{radius:g} m obstacle center')
            text=text.replace('# Single-integrator obstacle study — November 15',f'# Single-integrator obstacle study — radius {radius:g} m')
        fraction=data.get('seed_individual_fraction',.2);coherent=int(round((1-fraction)*100/2))
        text=text.replace('40 whole-team upper-side, 40 whole-team lower-side, 20 individually shortest-side candidates',f'{coherent} whole-team upper-side, {coherent} whole-team lower-side, {100-2*coherent} individually shortest-side candidates')
        clearance=radius+(cfg.robot_radius or 0)+cfg.obstacle_margin
        shortest_blocked_link=2*np.sqrt(max(0.,clearance**2-radius**2))
        if radius and shortest_blocked_link>cfg.communication_radius:
            text+=f'\nFor this geometry, an obstacle-intersecting link between valid robot centers would need to be at least {shortest_blocked_link:.2f} m long, exceeding the {cfg.communication_radius:g} m communication range. The hard LOS mask remains enabled, but accepted/obstacle-clear paths lose connectivity through separation rather than additional occlusion of in-range links.\n'
        if split_rows:
            section="\n## Natural top/bottom candidates\n\nNo fixed group sizes are imposed. Each robot's shortest detour is computed from its assigned start and goal; group counts are measured at its crossing of the obstacle center plane. These are sampled candidates, not substitutes for the selected plan.\n\n"
            section+='\n'.join(['| Required r | Above | Below | Minimum CP | Minimum degree | Max components | Passes final filters |','|---|---:|---:|---:|---:|---:|---|']+split_rows)
            section+="\n\n[Watch the natural two-sided candidates](split_candidates/three_targets.mp4). Rejected candidates are labeled explicitly; multiple components prove actual robustness is zero at those samples.\n\n"
            text=text.replace('## Videos',section+'## Videos')
            text=text.replace('planning.run_obstacle_trials --conditions obstacle',f'planning.run_obstacle_trials --conditions obstacle --obstacle-radius {radius:g} --individual-route-fraction {fraction:g} --bounded-seed-timing --record-split --output {args.root}')
            text=text.replace('planning.report_obstacle_trials\n',f'planning.report_obstacle_trials --root {args.root}\n')
            text=text.replace('visualization.visualize_obstacle_trials --combine',f'visualization.visualize_obstacle_trials --root {args.root} --split-candidates --combine')
            text+='\nSeed timing is bounded before velocity projection, preserving the proposed geometric route instead of moving it through the circle when clipping controls.\n'
    (args.root/'REPORT.md').write_text(text)
    print('\n'.join(table),flush=True)

if __name__=='__main__':main()
