"""Run a fresh SI experiment and view only its accepted plan in Matplotlib."""
import argparse
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import logging
import os
from pathlib import Path
from time import perf_counter
import numpy as np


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
    from planning.dynamics import project_velocities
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
    result['provenance']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
        [Path(__file__),*[Path('planning')/name for name in ('control_integrator_planner.py','svgd_cp_planner.py','dynamics.py','obstacles.py','rectangles.py','collision_metrics.py')],Path(setup['checkpoint']),Path(setup['calibration'])]}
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


def visualize(result,output,show=True):
    import matplotlib
    gui=show and bool(os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))
    matplotlib.use('TkAgg' if gui else 'Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle,Rectangle
    from matplotlib.collections import LineCollection
    from matplotlib.widgets import Slider,Button
    from matplotlib.animation import FuncAnimation
    cfg=result['config'];start=np.array(result['start']);goal=np.array(result['goal']);raw=result.get('waypoints')
    path=None if raw is None else np.concatenate([start[None],np.array(raw)])
    fig,ax=plt.subplots(figsize=(13,6),facecolor='#f7f8fa');fig.subplots_adjust(top=.76,bottom=.22)
    ax.set_facecolor('white');ax.grid(alpha=.18);ax.set_aspect('equal');ax.set_xlabel('x (m)');ax.set_ylabel('y (m)')
    bounds=cfg['workspace_bounds'];ax.set_xlim(bounds[0],bounds[2]);ax.set_ylim(bounds[1],bounds[3])
    for x,y,r in cfg['circular_obstacles']:ax.add_patch(Circle((x,y),r,color='#64748b',alpha=.9))
    for x,y,x1,y1 in cfg['rectangular_obstacles']:ax.add_patch(Rectangle((x,y),x1-x,y1-y,color='#64748b',alpha=.9))
    ax.scatter(*start.T,s=30,facecolors='none',edgecolors='#2563eb',label='Starts',zorder=3)
    ax.scatter(*goal.T,s=32,c='#16a34a',marker='x',label='Assigned goals',zorder=3)
    robots=ax.scatter(*start.T,s=25,c=np.arange(len(start)),cmap='turbo',label='Robots',zorder=5)
    lines=LineCollection([],colors='#475569',linestyles='dashed',alpha=.35,linewidths=.6);ax.add_collection(lines)
    trails=LineCollection([],cmap='turbo',linewidths=1.2,alpha=.65);trails.set_array(np.arange(len(start)));ax.add_collection(trails)
    status=result['display_status'];fig.suptitle(status,fontsize=13,fontweight='bold',color='#b91c1c' if path is None else '#164e63',y=.96)
    text=fig.text(.5,.86,'',ha='center',fontsize=10)
    pair_label='hard robot-pair filter' if cfg['collision_filter'] else 'soft robot-pair avoidance'
    fig.text(.5,.035,f"SI dynamics • SVGD + GNN–CP {cfg['cp_gradient']} • R = {cfg['communication_radius']:g} m • soft goals • {pair_label}\nCP passing is not a proof of actual robustness along the selected trajectory.",ha='center',fontsize=9,color='#475569')
    ax.legend(loc='upper left',fontsize=8,ncol=3)
    if path is None:
        text.set_text(result.get('precheck_reason','No candidate passed the final filter within this search budget.\nNo accepted trajectory is available to animate.'))
        ax.text(.5,.5,'NO ACCEPTED MOTION',transform=ax.transAxes,ha='center',fontsize=15,color='#b91c1c',bbox=dict(facecolor='white',alpha=.9,edgecolor='none'))
        animation=None
    else:
        metric=result['graphs'];dt=cfg['sampling_time'];state={'playing':False}
        slider=Slider(fig.add_axes([.28,.12,.56,.035]),'Step',0,len(path)-1,valinit=0,valstep=1)
        button=Button(fig.add_axes([.08,.105,.09,.055]),'Play / pause')
        def draw(value):
            k=int(value);p=path[k];robots.set_offsets(p)
            trails.set_segments([path[:k+1,i] for i in range(len(start))])
            edges=np.array(metric['edges'][k],dtype=int).reshape(-1,2);lines.set_segments(p[edges])
            text.set_text(f't = {k*dt:.2f} / {(len(path)-1)*dt:.2f} s   |   CP lower bound = {metric["cp_bound"][k]}   |   min degree = {metric["min_degree"][k]}   |   required r = {cfg["required_robustness"]}\nSolver: {result["solving_seconds"]:.2f} s   |   goals reached at end: {result["arrived_robots"]}/{len(start)}\nPhysical overlap pairs (whole plan): {result["collision_metrics"]["physical_overlap_pairs"]}')
            fig.canvas.draw_idle()
        slider.on_changed(draw);button.on_clicked(lambda _:state.update(playing=not state['playing']))
        def tick(_):
            if state['playing']:slider.set_val((int(slider.val)+1)%len(path))
        animation=FuncAnimation(fig,tick,interval=50,cache_frame_data=False) if gui else None
        slider.set_val(len(path)-1);fig.savefig(output/'experiment.png',dpi=180);slider.set_val(0)
    if path is None:fig.savefig(output/'experiment.png',dpi=180)
    if gui:plt.show()
    else:
        if show:print('No graphical display detected; saved experiment.png. Use --replay on your desktop to open the Matplotlib window.')
        plt.close(fig)
    return animation


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario',type=Path,default=Path('planning/examples/interactive_corridor.json'))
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
