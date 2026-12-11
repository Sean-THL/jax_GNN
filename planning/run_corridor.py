"""Matched one-shot SVGD/MPPI trials for corridor and scattered-pillar scenes."""
import argparse
from dataclasses import asdict,replace
import json
import logging
from pathlib import Path
from time import perf_counter
import numpy as np
from planning.corridor import scene,queued_controls,flow_controls,motion_metrics
from planning.svgd_cp_planner import PlannerConfig,ConformalGraphScorer,communication_records
from planning.control_integrator_planner import plan_control_integrator
from planning.collision_metrics import linear_separation
from planning.obstacles import obstacle_check


def graphs(path,scorer,cfg):
    from scipy.sparse.csgraph import connected_components
    cp=scorer.lower_bounds(path,cfg.communication_radius,'hard',None).tolist()
    degree=[];components=[];edges=[]
    for record in communication_records(path,cfg.communication_radius,obstacles=cfg.circular_obstacles,
            block_communication=cfg.block_communication,rectangles=cfg.rectangular_obstacles):
        n=len(record['features']);a=np.zeros((n,n),bool);a[tuple(record['edge_index'])]=True
        degree.append(int(a.sum(1).min()));components.append(int(connected_components(a,directed=False,return_labels=False)))
        i,j=np.nonzero(np.triu(a,1));edges.append(np.stack((i,j),axis=1).tolist())
    return dict(cp_bound=cp,min_degree=degree,components=components,edges=edges)


def main():
    pre=argparse.ArgumentParser(add_help=False)
    pre.add_argument('--scenario',type=Path,default=Path('planning/examples/narrow_corridor_flow.json'))
    known,_=pre.parse_known_args();setup=json.loads(known.scenario.read_text());defaults=setup['experiment']
    parser=argparse.ArgumentParser(description=__doc__,parents=[pre])
    parser.add_argument('--output',type=Path,default=Path('reports/trials/11-24/corridor_flow'))
    parser.add_argument('--optimizers',nargs='+',choices=['svgd','mppi'],default=setup.get('optimizers',['svgd','mppi']))
    parser.add_argument('--particles',type=int,default=defaults['particles']);parser.add_argument('--iterations',type=int,default=defaults['iterations'])
    parser.add_argument('--steps',type=int,default=defaults['steps']);parser.add_argument('--sampling-time',type=float,default=defaults['sampling_time'])
    parser.add_argument('--robots',type=int,default=defaults['robots']);parser.add_argument('--required-robustness',type=int,default=defaults['required_robustness'])
    parser.add_argument('--corridor-width',type=float,default=defaults.get('corridor_width',.8));parser.add_argument('--seed',type=int,default=defaults['seed'])
    parser.add_argument('--mppi-noise',type=float,default=defaults['mppi_noise']);parser.add_argument('--mppi-temperature',type=float,default=defaults['mppi_temperature'])
    parser.add_argument('--motion-mode',choices=['flow','queued'],default=defaults.get('motion_mode','queued'))
    args=parser.parse_args();logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    if args.particles<2 or args.iterations<1 or args.steps<2 or args.sampling_time<=0:parser.error('invalid planning budget')
    args.output.mkdir(parents=True,exist_ok=True)
    cfg=PlannerConfig(**setup['planner'])
    bordered=setup.get('scene_kind')=='bordered_scattered_pillars'
    scattered=setup.get('scene_kind') in ('scattered_pillars','bordered_scattered_pillars')
    route_bounds=None
    two_layer=setup.get('scene_kind')=='two_layer_corridor'
    leader_following=setup.get('scene_kind')=='leader_follower_spread'
    spreading=setup.get('scene_kind') in ('four_way_spread','leader_follower_spread');task=None
    if leader_following:
        from planning.leader_follower_spread import scene as spread_scene
        start,goal,bounds,task=spread_scene(args.robots,args.required_robustness,args.seed,setup.get('goal_distance',6.))
        circles=();walls=()
        cfg=replace(cfg,robust_core=(),adaptive_robust_core=True,goal_mask=tuple(task['goal_mask']))
    elif spreading:
        from planning.four_way_spread import scene as spread_scene
        start,goal,bounds,task=spread_scene(args.robots,args.required_robustness,args.seed,setup.get('goal_distance',6.))
        circles=();walls=()
        cfg=replace(cfg,robust_core=tuple(task['core_indices']))
    elif scattered:
        from planning.scattered_obstacles import scene as pillar_scene,flow_controls as pillar_flow,configured_scene
        if setup.get('geometry') is not None:
            start,goal,circles,walls,bounds,route_bounds=configured_scene(setup['geometry'],args.robots,args.seed)
        elif bordered:
            from planning.scattered_obstacles import bordered_scene
            start,goal,circles,walls,bounds,route_bounds=bordered_scene(args.robots,setup.get('obstacle_count',7),args.seed)
        else:start,goal,circles,bounds=pillar_scene(args.robots,setup.get('obstacle_count',7),args.seed);walls=()
    else:
        start,goal,walls,bounds=scene(args.robots,args.corridor_width,args.seed);circles=()
        if two_layer:
            centers=setup.get('passage_centers',[-2.,2.])
            if len(centers)!=2 or not np.isfinite(centers).all() or centers[1]-centers[0]<=1.3:
                parser.error('two-layer passage_centers must be two ordered x coordinates separated by more than 1.3 m')
            walls=tuple((x-.4,y0,x+.4,y1) for x in centers for y0,y1 in ((bounds[1],-args.corridor_width/2),(args.corridor_width/2,bounds[3])))
    cfg=replace(cfg,dynamics='single_integrator',required_robustness=args.required_robustness,sampling_time=args.sampling_time,
        collision_filter=False,fixed_goal=False,
        circular_obstacles=circles,rectangular_obstacles=walls,workspace_bounds=bounds,block_communication=True)
    if spreading:
        if leader_following:from planning.leader_follower_spread import proposals
        else:from planning.four_way_spread import proposals
        controls,timing=proposals(start,goal,args.particles,args.steps,cfg,task,setup.get('maximum_extension',6.),args.seed)
    elif scattered:controls,timing=pillar_flow(start,goal,args.particles,args.steps,cfg,args.seed,route_bounds)
    elif two_layer:
        if args.motion_mode!='flow':parser.error('two-layer corridor uses continuous-flow proposals')
        controls,timing=flow_controls(start,goal,args.particles,args.steps,cfg,args.corridor_width,args.seed,passage_centers=centers)
    elif args.motion_mode=='queued':
        controls,timing=queued_controls(start,goal,args.particles,args.steps,cfg,args.corridor_width,args.seed,
            smoothing_seconds=defaults.get('smoothing_seconds',0.))
    else:controls,timing=flow_controls(start,goal,args.particles,args.steps,cfg,args.corridor_width,args.seed)
    scorer=ConformalGraphScorer(Path(setup['checkpoint']),Path(setup['calibration']),cfg.cp_coverage,cfg.cp_kind)
    import hashlib
    scorer.checkpoint_signature=hashlib.sha256(Path(setup['checkpoint']).read_bytes()+Path(setup['calibration']).read_bytes()).hexdigest()
    scorer.cache_hard_batches=True;scorer.circular_obstacles=circles;scorer.rectangular_obstacles=walls;scorer.block_communication=True
    seed_path=start+cfg.sampling_time*np.cumsum(controls[0],axis=0)
    seed_payload=dict(start=start.tolist(),goal=goal.tolist(),config=asdict(cfg),waypoints=seed_path.tolist(),controls=controls[0].tolist(),
        graphs=graphs(np.concatenate((start[None],seed_path)),scorer,cfg),motion=motion_metrics(start,goal,seed_path,controls[0],cfg.sampling_time),
        visualization=setup.get('visualization',{}),summary=dict(optimizer='initial proposal',status='unselected_initial_proposal',solving_seconds=0.),parameters=vars(args)|{'output':str(args.output),'scenario':str(args.scenario)})
    if spreading:
        if leader_following:
            from planning.leader_follower_spread import metrics,leader_motion_metrics
            seed_payload['motion']=leader_motion_metrics(start,goal,seed_path,seed_payload['motion'],task)
        else:from planning.four_way_spread import metrics
        seed_payload.update(task=task,dispersion=metrics(start,seed_path,task))
        seed_payload['motion']['crossed_robots']=seed_payload['dispersion']['outward_robots']
        seed_payload['motion']['queue_wait_robot_seconds']=0.
    (args.output/'initial_proposal.json').write_text(json.dumps(seed_payload))
    rows=[]
    for optimizer in args.optimizers:
        output=args.output/f'{optimizer}.json'
        if output.exists():
            prior=json.loads(output.read_text())
            if prior['parameters']!={**vars(args),'output':str(args.output),'scenario':str(args.scenario)} or prior['config']!=json.loads(json.dumps(asdict(cfg))):raise ValueError('cached settings differ; choose a new output')
            rows.append(prior['summary']);continue
        began=perf_counter()
        selected,report=plan_control_integrator(start,goal,controls.copy(),scorer,cfg,args.iterations,args.seed,
            optimizer=optimizer,mppi_noise=args.mppi_noise,mppi_temperature=args.mppi_temperature,checkpoint_path=args.output/f'{optimizer}_restart.npz')
        seconds=report.get('solver_elapsed_seconds',perf_counter()-began)
        diagnostic=report.pop('diagnostic_candidate')
        # An explicitly rejected fallback is still useful to explain failure.
        path=np.asarray(selected if selected is not None else diagnostic['positions'] if diagnostic else seed_path)
        u=np.asarray(report['controls'] if selected is not None else diagnostic['controls'] if diagnostic else controls[0])
        metric=graphs(np.concatenate((start[None],path)),scorer,cfg)
        collisions=linear_separation(start,path,cfg.minimum_separation,robot_radius=cfg.robot_radius);motion=motion_metrics(start,goal,path,u,cfg.sampling_time)
        if leader_following:
            from planning.leader_follower_spread import leader_motion_metrics
            motion=leader_motion_metrics(start,goal,path,motion,task)
        row=dict(optimizer=optimizer,status=report['status'],solving_seconds=seconds,minimum_cp_bound=min(metric['cp_bound']),
            minimum_degree=min(metric['min_degree']),maximum_components=max(metric['components']),
            physical_overlap_pairs=collisions['physical_overlap_pairs'],minimum_separation_m=collisions['minimum_continuous_separation_m'],
            goal_mean_error_m=motion['goal_mean_error_m'],queue_wait_robot_seconds=motion['queue_wait_robot_seconds'],
            final_arrived_robots=motion['arrived_robots'][-1],accepted_candidates=report['passing_candidates'],
            shown_trajectory='accepted selection' if selected is not None else 'rejected diagnostic')
        payload=dict(start=start.tolist(),goal=goal.tolist(),config=asdict(cfg),parameters=vars(args)|{'output':str(args.output),'scenario':str(args.scenario)},
            visualization=setup.get('visualization',{}),checkpoint=setup['checkpoint'],calibration=setup['calibration'],summary=row,waypoints=path.tolist(),controls=u.tolist(),
            graphs=metric,motion=motion,collision_metrics=collisions,obstacle_check=obstacle_check(start,path,cfg),planner_report=report,
            initial_proposal_timing=timing,
            warning='CP predictions on wall-occluded graphs are not calibrated guarantees. Degree/connectivity are necessary only. Robot-pair collisions and terminal goals are soft costs. One-shot planning; motion proposals use '+args.motion_mode+' timing; no reactive scheduling.')
        if scattered:payload['motion']['crossed_robots']=(np.concatenate((start[None],path))[:,:,0]>0.).sum(axis=1).tolist()
        if spreading:
            if leader_following:from planning.leader_follower_spread import metrics
            else:from planning.four_way_spread import metrics
            from planning.robust_growth import trajectory_certificate
            spread=metrics(start,path,task);certificate=trajectory_certificate(start,path,cfg)
            payload.update(task=task,dispersion=spread,robustness_certificate=certificate)
            payload['motion']['crossed_robots']=spread['outward_robots']
            payload['motion']['queue_wait_robot_seconds']=0.
            row['queue_wait_robot_seconds']=0.  # no corridor/queue in this task
            row.update(initial_area_m2=spread['initial_area_m2'],final_area_m2=spread['final_area_m2'],
                initial_diameter_m=spread['initial_diameter_m'],final_diameter_m=spread['final_diameter_m'],
                certified_r=certificate['certified_r'],continuous_robustness_certified=certificate['passes'])
            if leader_following:
                row.update(leader_count=len(task['leader_indices']),follower_count=len(task['follower_indices']),
                    leader_mean_outward_m=spread['leader_mean_outward_m'][-1],
                    follower_rms_displacement_m=spread['follower_rms_displacement_m'][-1],
                    distinct_certificate_cores=certificate['distinct_core_sets'])
            payload['warning']='CP predictions guide planning; a separate conservative clique-growth certificate proves r >= target throughout obstacle-free SI intervals. Goal arrival and robot-pair separation are soft costs. One-shot planning; selected by weighted cost, not a proof of globally maximum spread.'
        if two_layer:
            full_path=np.concatenate((start[None],path))
            payload['motion']['crossed_robots']=(full_path[:,:,0]>centers[-1]+.4).sum(axis=1).tolist()
            payload['passage_crossings']=[dict(center_x=x,robots_exited=int((path[-1,:,0]>x+.4).sum())) for x in centers]
        if bordered:
            from planning.scattered_obstacles import traversal_check
            payload['field_traversal']=traversal_check(start,path,cfg)
            payload['summary']['all_robots_through_field']=payload['field_traversal']['all_robots_through_field']
        output.write_text(json.dumps(payload));rows.append(row)
        (args.output/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(row),flush=True)
    if spreading and not (args.output/'reference.json').exists():
        if leader_following:from planning.leader_follower_spread import metrics,leader_motion_metrics
        else:from planning.four_way_spread import metrics
        from planning.robust_growth import trajectory_certificate
        phase=np.linspace(0,1,args.steps+1);ease=10*phase**3-15*phase**4+6*phase**5
        reference=start[None]+ease[:,None,None]*(goal-start)[None]
        u=np.diff(reference,axis=0)/cfg.sampling_time;spread=metrics(start,reference[1:],task)
        reference_graphs=graphs(reference,scorer,cfg)
        ref_motion=motion_metrics(start,goal,reference[1:],u,cfg.sampling_time)
        if leader_following:ref_motion=leader_motion_metrics(start,goal,reference[1:],ref_motion,task)
        ref_motion['crossed_robots']=spread['outward_robots']
        ref_motion['queue_wait_robot_seconds']=0.
        certificate=trajectory_certificate(start,reference[1:],cfg)
        ref=dict(start=start.tolist(),goal=goal.tolist(),waypoints=reference[1:].tolist(),controls=u.tolist(),
            config=asdict(cfg),parameters=vars(args)|{'output':str(args.output),'scenario':str(args.scenario)},
            visualization=dict(setup.get('visualization',{}),title='Unconstrained leader reference' if leader_following else 'Unconstrained four-way reference'),
            summary=dict(optimizer='reference',status='reference_only',solving_seconds=0.,
                minimum_cp_bound=min(reference_graphs['cp_bound']),minimum_degree=min(reference_graphs['min_degree']),
                maximum_components=max(reference_graphs['components']),shown_trajectory='unconstrained reference; not an accepted plan'),
            graphs=reference_graphs,motion=ref_motion,dispersion=spread,task=task,robustness_certificate=certificate,
            collision_metrics=linear_separation(start,reference[1:],cfg.minimum_separation,robot_radius=cfg.robot_radius),
            warning='Direct goal interpolation reference only: no optimization or constraint acceptance. Do not report as planner success.')
        (args.output/'reference.json').write_text(json.dumps(ref))


if __name__=='__main__':main()
