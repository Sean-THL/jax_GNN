"""Matched corrected single-integrator baseline and occluding-circle trials."""
import argparse
from dataclasses import asdict,fields,replace
import json
import logging
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.sparse.csgraph import connected_components
from planning.svgd_cp_planner import PlannerConfig,ConformalGraphScorer,communication_records
from planning.control_integrator_planner import plan_control_integrator
from planning.dynamics import initial_controls
from planning.obstacles import detour_controls,obstacle_check,waiting_summary
from planning.collision_metrics import linear_separation


def graph_metrics(path,scorer,config):
    scorer.circular_obstacles=config.circular_obstacles;scorer.block_communication=config.block_communication
    cp=scorer.lower_bounds(path,config.communication_radius,'hard',None).tolist()
    degrees=[];components=[]
    records=communication_records(path,config.communication_radius,'hard',None,config.circular_obstacles,config.block_communication)
    for record in records:
        n=len(record['features']);adj=np.zeros((n,n));adj[tuple(record['edge_index'])]=1
        degrees.append(int(adj.sum(1).min()));components.append(int(connected_components(adj,directed=False,return_labels=False)))
    return dict(cp_bound=cp,min_degree=degrees,components=components)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('reports/trials/11-15/r10_staggered_small_robots'))
    parser.add_argument('--particles',type=int,default=100)
    parser.add_argument('--iterations',type=int,default=10)
    parser.add_argument('--targets',type=int,nargs='+',default=[10])
    parser.add_argument('--conditions',nargs='+',choices=('baseline','obstacle'),default=['obstacle'])
    parser.add_argument('--obstacle-radius',type=float,default=5.)
    parser.add_argument('--individual-route-fraction',type=float,default=.4)
    parser.add_argument('--bounded-seed-timing',action=argparse.BooleanOptionalAction,default=True,help='Limit speed through route timing instead of distorting routes by clipping')
    parser.add_argument('--record-split',action=argparse.BooleanOptionalAction,default=True,help='Also archive the best obstacle-clear two-sided candidate without forcing acceptance')
    parser.add_argument('--robot-radius',type=float,default=.1)
    parser.add_argument('--minimum-separation',type=float,default=.25)
    parser.add_argument('--waiting-fraction',type=float,default=.8)
    parser.add_argument('--lane-width',type=float,default=1.2)
    args=parser.parse_args()
    if not np.isfinite(args.obstacle_radius) or args.obstacle_radius<=0:parser.error('obstacle radius must be finite and positive')
    if not 0<=args.individual_route_fraction<=1:parser.error('individual route fraction must be between zero and one')
    args.output.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    source_path=Path('reports/filtered_results/11-09/100robots_r21_four_methods.json')
    source=json.loads(source_path.read_text());start=np.asarray(source['start'],np.float32);goal=np.asarray(source['goal'],np.float32)
    old=source['results']['gnn_cp_autodiff']['planner_config'];valid={f.name for f in fields(PlannerConfig)}
    base=PlannerConfig(**{k:v for k,v in old.items() if k in valid})
    base=replace(base,dynamics='single_integrator',collision_weight=1000.,robot_radius=args.robot_radius,minimum_separation=args.minimum_separation,collision_filter=False,fixed_goal=False)
    center=((start.mean(0)+goal.mean(0))/2).tolist();circle=(*center,args.obstacle_radius)
    scorer=ConformalGraphScorer(Path(source['checkpoint']),Path(source['calibration']),base.cp_coverage,base.cp_kind)
    scorer.cache_hard_batches=True
    rows=[]
    for target in args.targets:
        for condition in args.conditions:
            obstacle=condition=='obstacle'
            name=f'r{target}_'+('obstacle' if obstacle else 'baseline');output=args.output/f'{name}.json'
            if output.exists():
                prior=json.loads(output.read_text())
                if prior['parameters']!={'particles':args.particles,'iterations':args.iterations,'steps':320,'noise':.1,'seed':42}:raise ValueError('different cached settings')
                if prior['config'].get('collision_filter',False):raise ValueError('cached results used hard robot-collision filtering; choose a new --output')
                if prior['config']['circular_obstacles']!=([list(circle)] if obstacle else []):raise ValueError('cached geometry differs; choose a new output')
                if prior.get('seed_individual_fraction',.2)!=args.individual_route_fraction:raise ValueError('cached route sampling differs; choose a new output')
                if prior.get('bounded_seed_timing',False)!=args.bounded_seed_timing:raise ValueError('cached seed timing differs; choose a new output')
                if prior['config']['robot_radius']!=args.robot_radius or prior['config']['minimum_separation']!=args.minimum_separation:raise ValueError('cached robot geometry differs')
                if prior.get('waiting_fraction',0)!=args.waiting_fraction or prior.get('lane_width',0)!=args.lane_width:raise ValueError('cached timing/lane proposals differ')
                if args.record_split and 'two_sided_candidate' not in prior:raise ValueError('cached trial did not record split candidates')
                rows.append(prior['summary']);continue
            cfg=replace(base,required_robustness=target,circular_obstacles=(circle,) if obstacle else (),block_communication=obstacle)
            print(f'Starting {name}',flush=True)
            seed_start=perf_counter()
            controls=(detour_controls(start,goal,args.particles,320,cfg,individual_fraction=args.individual_route_fraction,bounded_timing=args.bounded_seed_timing,waiting_fraction=args.waiting_fraction,lane_width=args.lane_width) if obstacle else initial_controls(start,goal,args.particles,320,cfg,.1,42))
            seed_seconds=perf_counter()-seed_start
            began=perf_counter();selected,report=plan_control_integrator(start,goal,controls,scorer,cfg,args.iterations,42,record_split=args.record_split,record_waiting=args.waiting_fraction>0)
            seconds=perf_counter()-began
            diagnostic=report.pop('diagnostic_candidate')
            split_diagnostic=report.pop('two_sided_diagnostic',None)
            waiting_candidate=report.pop('waiting_candidate',None)
            # Diagnose a valid selection when available; otherwise retain an explicitly rejected candidate.
            path=np.asarray(selected if selected is not None else diagnostic['positions'])
            full=np.concatenate((start[None],path));metrics=graph_metrics(full,scorer,cfg)
            radius_metrics=graph_metrics(full,scorer,replace(cfg,block_communication=False)) if obstacle else metrics
            collisions=linear_separation(start,path,cfg.minimum_separation,robot_radius=cfg.robot_radius)
            clearance=obstacle_check(start,path,cfg)
            reasons=[]
            if min(metrics['cp_bound'])<target:reasons.append('CP bound below target')
            if min(metrics['min_degree'])<target:reasons.append('degree below necessary robustness condition')
            if max(metrics['components'])>1:reasons.append('disconnected graph: actual r is zero')
            if collisions['minimum_continuous_separation_m']<cfg.minimum_separation-1e-6:reasons.append('robot collision/separation violation (soft cost only)')
            if not clearance['clear']:reasons.append('obstacle collision')
            row=dict(case=name,target=target,status=report['status'],accepted_candidates=report['passing_candidates'],cp_passing_candidates=report['cp_passing_candidates'],
                initial_cp_bound=metrics['cp_bound'][0],minimum_cp_bound=min(metrics['cp_bound']),radius_only_minimum_cp=min(radius_metrics['cp_bound']),
                minimum_degree=min(metrics['min_degree']),maximum_components=max(metrics['components']),
                minimum_obstacle_clearance_m=clearance['minimum_body_clearance_m'],
                physical_overlap_pairs=collisions['physical_overlap_pairs'],minimum_robot_separation_m=collisions['minimum_continuous_separation_m'],
                goal_mean_error_m=float(np.linalg.norm(path[-1]-goal,axis=-1).mean()),solving_seconds=seconds,seed_seconds=seed_seconds,
                shown_trajectory='accepted' if selected is not None else 'rejected diagnostic',failure_reasons=reasons)
            payload=dict(version='corrected_single_integrator_objective_v1',source=str(source_path),start=start.tolist(),goal=goal.tolist(),config=asdict(cfg),
                parameters=dict(particles=args.particles,iterations=args.iterations,steps=320,noise=.1,seed=42),summary=row,
                waypoints=path.tolist(),controls=report['controls'] if selected is not None else diagnostic['controls'],
                diagnostic_metadata=None if diagnostic is None else {k:v for k,v in diagnostic.items() if k not in ('positions','controls')},
                planner_report=report,graphs=metrics,radius_only_graphs=radius_metrics,collision_metrics=collisions,obstacle_check=clearance,
                calibration_warning='90% coverage on unoccluded radius graphs is not validated for obstacle-occluded graphs; no exact r computation for 50 robots.')
            payload['seed_individual_fraction']=args.individual_route_fraction
            payload['bounded_seed_timing']=args.bounded_seed_timing
            payload['waiting_fraction']=args.waiting_fraction;payload['lane_width']=args.lane_width
            payload['selected_waiting']=waiting_summary(np.asarray(payload['controls']),path,start,goal,cfg)
            if args.waiting_fraction>0:
                payload['waiting_candidate']=None
                if waiting_candidate is not None:
                    wp=np.concatenate((start[None],np.asarray(waiting_candidate['positions'])))
                    payload['waiting_candidate']=dict(**waiting_candidate,graphs=graph_metrics(wp,scorer,cfg),radius_only_graphs=graph_metrics(wp,scorer,replace(cfg,block_communication=False)))
            if args.record_split:
                payload['two_sided_candidate']=None
                if split_diagnostic is not None:
                    split_path=np.asarray(split_diagnostic['positions']);split_full=np.concatenate((start[None],split_path))
                    split_graphs=graph_metrics(split_full,scorer,cfg)
                    split_radius=graph_metrics(split_full,scorer,replace(cfg,block_communication=False))
                    passed=(min(split_graphs['cp_bound'])>=target and min(split_graphs['min_degree'])>=target and max(split_graphs['components'])==1)
                    payload['two_sided_candidate']=dict(**split_diagnostic,graphs=split_graphs,radius_only_graphs=split_radius,
                        passes_final_filters=bool(passed),note='Sampled two-sided candidate; not substituted for the planner selection.')
            output.write_text(json.dumps(payload)+'\n');rows.append(row)
            (args.output/'summary.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(row),flush=True)
    (args.output/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':main()
