"""Run a fresh SI experiment and view only its accepted plan in Matplotlib."""
import argparse
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import logging
from pathlib import Path
from time import perf_counter
import numpy as np

from visualization.interactive import visualize


def blockage(start, goal, cfg, tolerance=.5):
    """Sufficient proof only: one inflated obstacle spans the bounded workspace.

    Unknown geometry returns None, never an assertion that a route exists.
    The entire goal-tolerance ball must be on the opposite side of the barrier.
    """
    if not cfg.workspace_bounds:
        return None
    # Match the final check's numerical tolerance; do not claim blockage
    # where that check permits a zero-width tangency or a tolerance-sized gap.
    pad=max(0.,(cfg.robot_radius or 0.)+cfg.obstacle_margin-1e-6)
    lo=np.array(cfg.workspace_bounds[:2])+pad
    hi=np.array(cfg.workspace_bounds[2:])-pad
    barriers=[]
    for box in cfg.rectangular_obstacles:
        a=np.array(box[:2])-pad; b=np.array(box[2:])+pad
        for axis in (0,1):
            other=1-axis
            if a[other]<=lo[other] and b[other]>=hi[other] and max(a[axis],lo[axis])<min(b[axis],hi[axis]):
                barriers.append((axis,float((max(a[axis],lo[axis])+min(b[axis],hi[axis]))/2)))
    for x,y,r in cfg.circular_obstacles:
        center=np.array([x,y]);radius=r+pad
        for axis in (0,1):
            other=1-axis
            if lo[axis]<center[axis]<hi[axis] and radius>max(abs(center[other]-lo[other]),abs(center[other]-hi[other]))+1e-8:
                barriers.append((axis,float(center[axis])))
    for axis,value in barriers:
        separated=((start[:,axis]<value)&(goal[:,axis]-tolerance>value))|((start[:,axis]>value)&(goal[:,axis]+tolerance<value))
        if separated.any():
            return dict(reason='An inflated obstacle spans the bounded workspace and separates a start from its entire goal-tolerance region.',
                        robot_ids=(np.flatnonzero(separated)+1).tolist(),axis=axis,barrier_coordinate_m=value)
    return None


def route_controls(start,goal,cfg,particles,steps,seed):
    """Visibility-graph seed; optimizer remains free to change every control.

    Failure to find a route here is NOT a proof of infeasibility. Straight
    proposals are then offered to the real optimizer and final filter.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    from planning.rectangles import intersects
    from robot.dynamics import project_velocities
    pad=(cfg.robot_radius or 0.)+cfg.obstacle_margin
    nodes=[*start,*goal]
    for a,b,c,d in cfg.rectangular_obstacles:
        p=pad+.02
        nodes.extend([[a-p,b-p],[a-p,d+p],[c+p,b-p],[c+p,d+p]])
    for x,y,r in cfg.circular_obstacles:
        angle=np.arange(32)*2*np.pi/32
        radius=(r+pad+.02)/np.cos(np.pi/32)
        nodes.extend(np.stack([x+radius*np.cos(angle),y+radius*np.sin(angle)],axis=1))
    nodes=np.asarray(nodes);a=nodes[:,None,:];b=nodes[None,:,:]
    valid=np.ones((len(nodes),len(nodes)),bool)
    if cfg.workspace_bounds:
        inside=((nodes>=np.array(cfg.workspace_bounds[:2])+pad)&(nodes<=np.array(cfg.workspace_bounds[2:])-pad)).all(1)
        valid &= inside[:,None]&inside[None,:]
    for box in cfg.rectangular_obstacles:
        valid &= ~np.asarray(intersects(a,b,box,pad))
    delta=b-a;den=np.maximum((delta*delta).sum(-1),1e-12)
    for x,y,r in cfg.circular_obstacles:
        center=np.array([x,y]);t=np.clip(((center-a)*delta).sum(-1)/den,0,1)
        valid &= np.linalg.norm(a+t[...,None]*delta-center,axis=-1)>r+pad
    length=np.linalg.norm(delta,axis=-1)
    graph=csr_matrix(np.where(valid,length,0.))
    distances,previous=dijkstra(graph,directed=False,indices=np.arange(len(start)),return_predecessors=True)
    routes=[];fallback=[]
    for i in range(len(start)):
        target=len(start)+i
        if not np.isfinite(distances[i,target]):
            routes.append(np.array([start[i],goal[i]]));fallback.append(i+1);continue
        indices=[target]
        while indices[-1]!=i:
            indices.append(int(previous[i,indices[-1]]))
        routes.append(nodes[indices[::-1]])
    rng=np.random.default_rng(seed);output=[]
    for p in range(particles):
        points=[]
        for route in routes:
            cumulative=np.r_[0,np.cumsum(np.linalg.norm(np.diff(route,axis=0),axis=1))]
            phase=np.linspace(0,1,steps+1)**(1. if p==0 else rng.uniform(.92,1.08))
            points.append(np.stack([np.interp(phase*cumulative[-1],cumulative,route[:,axis]) for axis in (0,1)],axis=1))
        output.append(np.diff(np.stack(points,axis=1),axis=0)/cfg.sampling_time)
    return np.asarray(project_velocities(np.asarray(output),cfg.maximum_speed)),dict(method='visibility_graph_velocity_seeds',straight_fallback_robot_ids=fallback)


def run(setup,output):
    from planning.corridor import scene,flow_controls
    from planning.svgd_cp_planner import PlannerConfig,ConformalGraphScorer
    from planning.control_integrator_planner import plan_control_integrator
    from planning.run_corridor import graphs
    from planning.obstacles import obstacle_check
    from planning.collision_metrics import linear_separation
    exp=setup['experiment'];env=setup['environment'];seed=exp['seed']
    if env.get('initializer','visibility_graph') not in ('visibility_graph','v1_flow'):
        raise ValueError('Unknown environment.initializer')
    start,goal,_,_=scene(exp['robots'],.8,seed)
    start=np.asarray(env.get('start',start),float);goal=np.asarray(env.get('goal',goal),float)
    if start.shape!=goal.shape or start.shape!=(exp['robots'],2) or not np.isfinite([start,goal]).all():
        raise ValueError('start/goal must be finite arrays of shape (robots, 2)')
    if setup['planner'].get('dynamics','single_integrator')!='single_integrator':
        raise ValueError('This runner supports single_integrator dynamics; use the DI runner for double integrators')
    cfg=PlannerConfig(**(setup['planner']|dict(sampling_time=exp['sampling_time'],dynamics='single_integrator',
        circular_obstacles=tuple(map(tuple,env.get('circular_obstacles',[]))),
        rectangular_obstacles=tuple(map(tuple,env.get('rectangular_obstacles',[]))),workspace_bounds=tuple(env['workspace_bounds']))))
    if cfg.fixed_goal:raise ValueError('This workflow keeps terminal goals soft: fixed_goal must be false')
    if exp['particles']<2 or exp['steps']<2 or exp['iterations']<1:raise ValueError('particles/steps >= 2 and iterations >= 1 required')
    if cfg.sampling_time<=0 or cfg.communication_radius<=0:raise ValueError('dt and communication radius must be positive')
    for box in cfg.rectangular_obstacles:
        if len(box)!=4 or not np.isfinite(box).all() or box[0]>=box[2] or box[1]>=box[3]:raise ValueError('Invalid rectangle')
    for circle in cfg.circular_obstacles:
        if len(circle)!=3 or not np.isfinite(circle).all() or circle[2]<=0:raise ValueError('Invalid circle')
    bounds=np.array(cfg.workspace_bounds)
    if bounds.shape!=(4,) or not np.isfinite(bounds).all() or np.any(bounds[:2]>=bounds[2:]):raise ValueError('Invalid workspace bounds')
    tolerance=float(exp.get('goal_tolerance',.5))
    if tolerance<=0:raise ValueError('goal_tolerance must be positive')
    output.mkdir(parents=True,exist_ok=False)
    (output/'scenario_used.json').write_text(json.dumps(setup,indent=2))
    result=dict(start=start.tolist(),goal=goal.tolist(),config=asdict(cfg),scenario=setup,
                stages=dict(geometry_precheck=True,optimizer=False,final_filter=False),waypoints=None,graphs=None,
                warning='Goals and robot-pair avoidance are soft. CP is a calibrated graph prediction, not a selected-trajectory guarantee.')
    provenance_paths = [
        Path(__file__),
        Path('robot/dynamics.py'),
        *(Path('planning') / name for name in (
            'control_integrator_planner.py', 'svgd_cp_planner.py', 'obstacles.py',
            'rectangles.py', 'collision_metrics.py',
        )),
        Path(setup['checkpoint']),
        Path(setup['calibration']),
    ]
    result['provenance'] = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in provenance_paths
    }
    proof=blockage(start,goal,cfg,tolerance)
    invalid_start=not obstacle_check(start,start[None],cfg)['clear']
    if proof or invalid_start:
        result.update(planner_status='not_run_geometry_precheck',task_status='unreachable_geometry' if proof else 'invalid_start',
                      display_status='NO FEASIBLE START-TO-GOAL ROUTE' if proof else 'NO FEASIBLE TRAJECTORY: INVALID START',
                      blockage_proof=proof,solving_seconds=0.,precheck_reason='Optimizer and CP filter skipped after geometry proof.' if proof else 'Fixed start violates obstacle/workspace clearance.')
    else:
        # Preserve the established V1 proposal when its exact geometry applies.
        if env.get('initializer')=='v1_flow':
            _,_,walls,bounds=scene(exp['robots'],env.get('corridor_width',.8),seed)
            if tuple(map(tuple,walls))!=cfg.rectangular_obstacles or tuple(bounds)!=cfg.workspace_bounds or cfg.circular_obstacles:
                raise ValueError('v1_flow requires the V1 walls/bounds. Use initializer="visibility_graph" after editing obstacles.')
            controls,timing=flow_controls(start,goal,exp['particles'],exp['steps'],cfg,env.get('corridor_width',.8),seed)
        else:controls,timing=route_controls(start,goal,cfg,exp['particles'],exp['steps'],seed)
        print('Loading GNN / CP calibration; running SVGD and final filters.',flush=True)
        scorer=ConformalGraphScorer(Path(setup['checkpoint']),Path(setup['calibration']),cfg.cp_coverage,cfg.cp_kind)
        scorer.circular_obstacles=cfg.circular_obstacles;scorer.rectangular_obstacles=cfg.rectangular_obstacles
        scorer.block_communication=cfg.block_communication;scorer.cache_hard_batches=True
        began=perf_counter()
        selected,report=plan_control_integrator(start,goal,controls,scorer,cfg,exp['iterations'],seed,optimizer='svgd')
        elapsed=perf_counter()-began
        # Never promote a rejected diagnostic candidate to an accepted movie.
        report.pop('diagnostic_candidate',None)
        result.update(planner_status=report['status'],stages=dict(geometry_precheck=True,optimizer=True,final_filter=True),
                      planner_report=report,solving_seconds=elapsed,initialization=timing)
        if selected is None:
            result.update(task_status='not_evaluated_no_accepted_plan',display_status='NO FEASIBLE TRAJECTORY FOUND (SEARCH)')
        else:
            selected=np.asarray(selected);errors=np.linalg.norm(selected[-1]-goal,axis=1)
            result.update(waypoints=selected.tolist(),graphs=graphs(np.concatenate([start[None],selected]),scorer,cfg),
                controls=report['controls'],obstacle_check=obstacle_check(start,selected,cfg),
                collision_metrics=linear_separation(start,selected,cfg.minimum_separation,robot_radius=cfg.robot_radius),
                final_goal_errors_m=errors.tolist(),arrived_robots=int((errors<=tolerance).sum()),
                task_status='goals_reached' if (errors<=tolerance).all() else 'goals_not_reached',
                display_status='FILTER-PASSING PLAN — GOALS REACHED' if (errors<=tolerance).all() else 'FILTER-PASSING PLAN — SOFT GOALS NOT ALL REACHED')
    (output/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:result[k] for k in ['display_status','planner_status','task_status','solving_seconds','stages']},indent=2),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario',type=Path,default=Path('examples/interactive_corridor.json'))
    parser.add_argument('--output',type=Path)
    parser.add_argument('--replay',type=Path,help='Render an existing result.json; does not run the planner')
    parser.add_argument('--show',action=argparse.BooleanOptionalAction,default=True)
    for name in ('particles','iterations','steps'):parser.add_argument('--'+name,type=int)
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    if args.replay:
        result=json.loads(args.replay.read_text());output=args.replay.parent
        print('REPLAY ONLY: optimizer is not running.')
    else:
        setup=json.loads(args.scenario.read_text())
        for name in ('particles','iterations','steps'):
            if getattr(args,name) is not None:setup['experiment'][name]=getattr(args,name)
        output=args.output or Path('reports/interactive')/datetime.now().strftime('%Y-%m-%d_%H%M%S_%f')
        result=run(setup,output)
    print('Saved result / figure directory:',output.resolve(),flush=True)
    visualize(result,output,args.show)


if __name__=='__main__':main()
