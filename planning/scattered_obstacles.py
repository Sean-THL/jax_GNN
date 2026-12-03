"""Seeded pillar field and collision-checked continuous-flow joint proposals."""
import numpy as np


def center_route(start,goal,circles,bounds,clearance,vertices=48):
    """Visibility-graph shortest path around inflated circular obstacles."""
    from scipy.sparse.csgraph import dijkstra
    circles=np.asarray(circles,float)
    theta=np.linspace(0,2*np.pi,vertices,endpoint=False)
    nodes=[np.asarray(start),np.asarray(goal)]
    for x,y,r in circles:
        ring=np.array([x,y])+(r+clearance+.06)*np.column_stack((np.cos(theta),np.sin(theta)))
        nodes.extend(ring)
    nodes=np.asarray(nodes);a=nodes[:,None];delta=nodes[None]-a
    good=np.all((nodes>=np.asarray(bounds[:2])+clearance)&(nodes<=np.asarray(bounds[2:])-clearance),axis=-1)
    clear=good[:,None]&good[None,:]
    denom=np.maximum(np.sum(delta*delta,axis=-1),1e-12)
    for x,y,r in circles:
        c=np.array([x,y]);t=np.clip(np.sum((c-a)*delta,axis=-1)/denom,0,1)
        clear &= np.linalg.norm(a+t[...,None]*delta-c,axis=-1)>r+clearance+1e-6
    weights=np.linalg.norm(delta,axis=-1);weights[~clear]=np.inf;np.fill_diagonal(weights,0)
    distance,predecessor=dijkstra(weights,directed=False,indices=0,return_predecessors=True)
    if not np.isfinite(distance[1]):raise ValueError('no route at requested formation clearance')
    route=[1]
    while route[-1]!=0:route.append(int(predecessor[route[-1]]))
    return nodes[route[::-1]]


def scene(robots=50,count=7,seed=42):
    from planning.corridor import scene as corridor_scene
    start,goal,_,_=corridor_scene(robots,seed=seed)
    bounds=(-14.,-6.,14.,6.);rng=np.random.default_rng(seed)
    for attempt in range(100):
        circles=[]
        for _ in range(300):
            candidate=np.array([rng.uniform(-6.4,6.4),rng.uniform(-3.7,3.7),rng.uniform(.55,.95)])
            if all(np.linalg.norm(candidate[:2]-c[:2])>candidate[2]+c[2]+1.45 for c in circles):circles.append(candidate)
            if len(circles)==count:break
        if len(circles)!=count:continue
        try:route=center_route(start.mean(0),goal.mean(0),circles,bounds,1.4)
        except ValueError:continue
        if np.linalg.norm(np.diff(route,axis=0),axis=-1).sum()<28.:
            return start,goal,tuple(tuple(c) for c in circles),bounds
    raise ValueError('could not generate a traversable scattered-pillar layout')


def configured_scene(geometry,robots=50,seed=42):
    """Read explicit [x,y,r] pillars and [xmin,ymin,xmax,ymax] boxes."""
    from planning.corridor import scene as corridor_scene
    start,goal,_,_=corridor_scene(robots,seed=seed)
    circles=np.asarray(geometry['circles'],float)
    walls=np.asarray(geometry.get('rectangles',[]),float).reshape(-1,4)
    bounds=np.asarray(geometry['workspace_bounds'],float)
    route_bounds=np.asarray(geometry.get('route_bounds',bounds),float)
    if circles.ndim!=2 or circles.shape[1]!=3 or not len(circles) or not np.isfinite(circles).all() or (circles[:,2]<=0).any():
        raise ValueError('geometry.circles requires one or more finite [x,y,radius>0] rows')
    for box in [bounds,route_bounds,*walls]:
        if box.shape!=(4,) or not np.isfinite(box).all() or np.any(box[:2]>=box[2:]):
            raise ValueError('geometry boxes require [xmin,ymin,xmax,ymax]')
    if np.any(route_bounds[:2]<bounds[:2]) or np.any(route_bounds[2:]>bounds[2:]):
        raise ValueError('route_bounds must lie inside workspace_bounds')
    return start,goal,tuple(map(tuple,circles)),tuple(map(tuple,walls)),tuple(bounds),tuple(route_bounds)


def bordered_scene(robots=50,count=7,seed=42):
    """Close both exterior lanes; the only left/right passage is inside the field."""
    start,goal,circles,bounds=scene(robots,count,seed)
    circles=np.asarray(circles).copy()
    upper=np.flatnonzero(circles[:,1]>0)
    if len(upper):circles[upper[np.argmin(circles[upper,0])],1]=2.6
    walls=((-8.,3.,8.,6.),(-8.,-6.,8.,-3.))
    return start,goal,tuple(map(tuple,circles)),walls,bounds,(-14.,-3.,14.,3.)


def traversal_check(start,positions,config):
    """Measure every robot's continuous crossings through the bounded field.

    Border walls seal the upper/lower lanes. Pillars whose gap to a border is
    smaller than a body plus its margins cannot be passed on their outer side.
    Check all crossings of their center planes against the inner passage.
    This is reporting/verification; it does not harden the soft goal cost.
    """
    path=np.concatenate((np.asarray(start)[None],np.asarray(positions)))
    pad=(config.robot_radius or 0.)+config.obstacle_margin
    gates=[(-7.8,-3.+pad,3.-pad),(7.8,-3.+pad,3.-pad)]
    for x,y,r in config.circular_obstacles:
        if 3.-(y+r)<2*pad:gates.append((x,-3.+pad,y-r-pad))
        elif (y-r)+3.<2*pad:gates.append((x,y+r+pad,3.-pad))
    checks=[]
    for x,lo,hi in gates:
        crossed=[];violations=0;minimum=float('inf');maximum=-float('inf')
        for robot in range(path.shape[1]):
            a,b=path[:-1,robot],path[1:,robot];dx=b[:,0]-a[:,0]
            mask=(np.minimum(a[:,0],b[:,0])<=x)&(np.maximum(a[:,0],b[:,0])>=x)&(np.abs(dx)>1e-12)
            t=(x-a[mask,0])/dx[mask]
            ys=a[mask,1]+t*(b[mask,1]-a[mask,1])
            crossed.append(bool(np.any(dx[mask]>0)))
            if len(ys):
                minimum=min(minimum,float(ys.min()));maximum=max(maximum,float(ys.max()))
                violations+=int(((ys<lo-1e-5)|(ys>hi+1e-5)).sum())
        checks.append(dict(x_m=float(x),allowed_y_m=[float(lo),float(hi)],robots_crossed=sum(crossed),
            outer_passage_violations=violations,observed_y_m=None if minimum==float('inf') else [minimum,maximum]))
    entered=int((path[0,:,0]<-8.-pad).sum());exited=int((path[-1,:,0]>8.+pad).sum())
    return dict(all_robots_through_field=bool(entered==path.shape[1] and exited==path.shape[1] and all(c['robots_crossed']==path.shape[1] and c['outer_passage_violations']==0 for c in checks)),
        robots=path.shape[1],robots_started_left=entered,robots_exited_right=exited,gates=checks)


def flow_controls(start,goal,particles,steps,config,seed=42,route_bounds=None):
    """Move a deformable formation along sampled routes, without scheduled holds.

    The formation contracts continuously near obstacles/boundaries. Each robot
    still has its own assigned goal and freely optimized velocity sequence.
    Initialization is guidance; obstacle clearance is checked continuously again
    for every candidate by the shared planner.
    """
    from planning.obstacles import obstacle_check
    rng=np.random.default_rng(seed);start=np.asarray(start);goal=np.asarray(goal)
    route_bounds=config.workspace_bounds if route_bounds is None else route_bounds
    a=start.mean(0);b=goal.mean(0);oa=start-a;ob=goal-b
    extent=max(np.linalg.norm(oa,axis=-1).max(),np.linalg.norm(ob,axis=-1).max())
    pad=(config.robot_radius or 0.)+config.obstacle_margin
    phase=np.linspace(0,1,steps+1);circles=np.asarray(config.circular_obstacles)
    routes=[]
    for clearance in (1.2,1.3,1.4,1.5,1.6):
        try:routes.append((clearance,center_route(a,b,circles,route_bounds,clearance)))
        except ValueError:pass
    if not routes:raise ValueError('no continuous-flow proposal route')
    output=[];metadata=[]
    for k in range(particles):
        clearance,route=routes[k%len(routes)]
        lengths=np.r_[0,np.cumsum(np.linalg.norm(np.diff(route,axis=0),axis=-1))]
        q=phase**(1. if k==0 else rng.uniform(.98,1.02))
        for blend in (1.,.8,.6,.4,.2,0.):
            timing=blend*(3*q*q-2*q*q*q)+(1-blend)*q
            center=np.column_stack([np.interp(timing*lengths[-1],lengths,route[:,axis]) for axis in (0,1)])
            free=np.min(np.linalg.norm(center[:,None]-circles[None,:,:2],axis=-1)-circles[None,:,2],axis=1)-pad-.14
            bounds=np.asarray(route_bounds)
            border=np.minimum(center-bounds[:2],bounds[2:]-center).min(axis=1)-pad-.14
            scale=np.clip(np.minimum(free,border)/extent,.05,1.)
            mix=np.clip((phase-.65)/.35,0,1);mix=3*mix*mix-2*mix*mix*mix
            offset=(1-mix[:,None,None])*oa+mix[:,None,None]*ob
            path=center[:,None]+scale[:,None,None]*offset
            path[0]=start;path[-1]=goal
            u=np.diff(path,axis=0)/config.sampling_time
            if np.linalg.norm(u,axis=-1).max()>config.maximum_speed+1e-5:continue
            if not obstacle_check(start,path[1:],config)['clear']:continue
            output.append(u);metadata.append(dict(mode='continuous_flow',prescribed_holds=False,route_clearance_m=clearance,timing_blend=blend))
            break
        else:raise ValueError('route does not fit horizon/speed/clearance; increase --steps')
    return np.asarray(output),metadata
