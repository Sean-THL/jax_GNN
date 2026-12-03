"""Circular obstacle geometry for held-velocity (single integrator) motion."""
import numpy as np
import jax
import jax.numpy as jnp


def segment_distance(a,b,center):
    delta=b-a
    t=jnp.clip(jnp.sum((center-a)*delta,axis=-1)/jnp.maximum(jnp.sum(delta*delta,axis=-1),1e-12),0.,1.)
    return jnp.sqrt(jnp.sum((a+t[...,None]*delta-center)**2,axis=-1)+1e-12)


def visibility(positions,obstacles,smooth=False,temperature=.15,rectangles=()):
    from planning.rectangles import rectangle_visibility
    result=jnp.ones(positions.shape[:-2]+(positions.shape[-2],positions.shape[-2]))
    for cx,cy,r in obstacles:
        clearance=segment_distance(positions[..., :,None,:],positions[...,None,:,:],jnp.array([cx,cy]))-r
        result=result*(jax.nn.sigmoid(clearance/temperature) if smooth else (clearance>1e-6))
    return result*rectangle_visibility(positions,rectangles,smooth,temperature) if rectangles else result


def obstacle_cost(path,config):
    cost=0.
    for cx,cy,r in config.circular_obstacles:
        clearance=segment_distance(path[:-1],path[1:],jnp.array([cx,cy]))
        required=r+(config.robot_radius or 0.)+config.obstacle_margin
        cost+=jnp.mean(jnp.maximum(required-clearance,0.)**2)
    from planning.rectangles import wall_cost
    return config.obstacle_weight*cost+wall_cost(path,config)


def obstacle_check(start,positions,config):
    path=np.concatenate((np.asarray(start)[None],np.asarray(positions)),axis=0)
    minimum=float('inf');violations=0
    for cx,cy,r in config.circular_obstacles:
        a,b=path[:-1],path[1:];delta=b-a;c=np.array([cx,cy])
        t=np.clip(np.sum((c-a)*delta,axis=-1)/np.maximum(np.sum(delta*delta,axis=-1),1e-12),0,1)
        gap=np.linalg.norm(a+t[...,None]*delta-c,axis=-1)-r-(config.robot_radius or 0.)
        minimum=min(minimum,float(gap.min()));violations+=int((gap<config.obstacle_margin-1e-6).sum())
    from planning.rectangles import wall_check
    wall_violations=wall_check(path,config)
    violations+=wall_violations
    return dict(clear=violations==0,wall_violations=wall_violations,minimum_body_clearance_m=None if not config.circular_obstacles else minimum,
                violating_robot_intervals=violations,required_margin_m=config.obstacle_margin)


def detour_controls(start,goal,particles,steps,config,seed=42,individual_fraction=.2,bounded_timing=False,waiting_fraction=0.,lane_width=0.):
    """Visibility-graph route seeds, coherent upper/lower and individual routes.

    Seeds reach goals; the optimizer still treats terminal goals as soft costs.
    Segment clearance is checked again after discretization and speed projection.
    """
    from scipy.sparse.csgraph import dijkstra
    from planning.dynamics import project_velocities
    if not 0<=waiting_fraction<=1 or lane_width<0:raise ValueError('invalid waiting fraction or lane width')
    if not 0<=individual_fraction<=1:raise ValueError('individual_fraction must be between zero and one')
    if len(config.circular_obstacles)!=1:raise ValueError('detour initializer requires exactly one circle')
    cx,cy,r=config.circular_obstacles[0];center=np.array([cx,cy]);rng=np.random.default_rng(seed)
    direction=np.mean(goal-start,axis=0);normal=np.array([-direction[1],direction[0]])/np.linalg.norm(direction)
    theta=np.linspace(0,2*np.pi,128,endpoint=False)
    lane_order=np.argsort((np.asarray(start)+goal)@normal)
    lane_rank=np.empty(len(start),int);lane_rank[lane_order]=np.arange(len(start))
    front_order=np.argsort(np.linalg.norm(np.asarray(start)-center,axis=-1))
    front_rank=np.empty(len(start),int);front_rank[front_order]=np.arange(len(start))
    cohort=front_rank//max(1,int(np.ceil(len(start)/5)))
    cohort_phase=cohort/max(1,cohort.max())
    output=[]
    for particle in range(particles):
        side=1 if particle<particles*(1-individual_fraction)/2 else -1 if particle<particles*(1-individual_fraction) else 0
        radius=r+(config.robot_radius or 0)+config.obstacle_margin+.20+1.2*(particle%10)/9
        ring=center+radius*np.column_stack((np.cos(theta),np.sin(theta)))
        if side:ring=ring[((ring-center)@normal)*side>=-.15]
        controls=[]
        for robot,(a,b) in enumerate(zip(start,goal)):
            robot_ring=ring
            if lane_width:
                lane=lane_width*((lane_rank[robot]+particle%5)%len(start))/max(1,len(start)-1)
                robot_ring=center+(ring-center)*(radius+lane)/radius
            nodes=np.vstack((a,b,robot_ring));aa=nodes[:,None,:];bb=nodes[None,:,:];delta=bb-aa
            t=np.clip(np.sum((center-aa)*delta,axis=-1)/np.maximum(np.sum(delta*delta,axis=-1),1e-12),0,1)
            clear=np.linalg.norm(aa+t[...,None]*delta-center,axis=-1)>r+(config.robot_radius or 0)+config.obstacle_margin+.03
            weights=np.linalg.norm(delta,axis=-1);weights[~clear]=np.inf;np.fill_diagonal(weights,0)
            distances,predecessor=dijkstra(weights,directed=False,indices=0,return_predecessors=True)
            if not np.isfinite(distances[1]):raise ValueError('no initial obstacle route')
            indices=[1]
            while indices[-1]!=0:indices.append(int(predecessor[indices[-1]]))
            route=nodes[indices[::-1]];lengths=np.r_[0,np.cumsum(np.linalg.norm(np.diff(route,axis=0),axis=1))]
            # Individual time profiles broaden the population without forcing sides.
            phase=np.linspace(0,1,steps)**rng.uniform(.85,1.15) if particle else np.linspace(0,1,steps)
            progress=lengths[-1]
            if bounded_timing or waiting_fraction:
                progress=min(progress,config.maximum_speed*config.sampling_time*(steps-1))
                linear=np.linspace(0,1,steps)
                peak=float(np.diff(phase).max()*progress)
                mean=progress/(steps-1);limit=config.maximum_speed*config.sampling_time
                blend=min(1.,max(0.,(limit-mean)/max(peak-mean,1e-12))) if peak>limit else 1.
                phase=linear+blend*(phase-linear)
            if particle%10<int(round(waiting_fraction*10)):
                horizon=(steps-1)*config.sampling_time
                scale=.5+1.5*((particle//10)%5)/4
                q=cohort_phase[robot];mode=particle%4
                launch=scale*([1.8*q,.4*q,2.5*q,0.][mode])
                hold=scale*([1.2*(1-q),2.5*q,.5*(1-q),1.8*q][mode])
                budget=max(0.,horizon-progress/config.maximum_speed-1e-4)
                factor=min(1.,budget/max(launch+hold,1e-12))
                launch*=factor;hold*=factor
                travel=horizon-launch-hold
                velocity=progress/max(travel,1e-12)
                hold_fraction=[.40,.30,.65,.50][mode]
                before_hold=progress*hold_fraction/max(velocity,1e-12)
                elapsed=np.maximum(np.arange(steps)*config.sampling_time-launch,0.)
                moving=np.minimum(elapsed,before_hold)+np.maximum(elapsed-before_hold-hold,0.)
                phase=np.clip(moving*velocity/max(progress,1e-12),0,1)
            samples=np.column_stack([np.interp(phase*progress,lengths,route[:,axis]) for axis in (0,1)])
            path=np.vstack((samples,samples[-1] if bounded_timing or waiting_fraction else b));controls.append(np.diff(path,axis=0)/config.sampling_time)
        u=np.swapaxes(np.asarray(controls),0,1)
        u=np.asarray(project_velocities(u,config.maximum_speed))
        pos=start+config.sampling_time*np.cumsum(u,axis=0)
        if not obstacle_check(start,pos,config)['clear']:raise ValueError('discretized seed intersects obstacle')
        output.append(u)
    return np.asarray(output)


def necessary_graph_check(start,positions,config):
    """Reject provably insufficient hard graphs, independently of predictions.

    Connectivity and degree >= r are necessary, not sufficient, for r-robustness.
    Like CP evaluation, this checks sampled states, not all continuous times.
    """
    from planning.connectivity import hard_adjacency
    from scipy.sparse.csgraph import connected_components
    path=np.concatenate((np.asarray(start)[None],np.asarray(positions)))
    weights=hard_adjacency(path,config.communication_radius)
    if config.block_communication:weights=weights*visibility(path,config.circular_obstacles,rectangles=config.rectangular_obstacles)
    support=np.asarray(weights,dtype=bool)
    degree=int(support.sum(axis=-1).min())
    components=max(int(connected_components(graph,directed=False,return_labels=False)) for graph in support)
    return dict(passes=bool(degree>=config.required_robustness and (config.required_robustness==0 or components==1)),
                minimum_degree=degree,maximum_components=components)


def two_sided_summary(positions,start,goal,config):
    """Count natural simultaneous passages on both sides of the circle.

    Counts use the middle part of the obstacle, outside its inflated radius.
    No robot assignment or top/bottom ratio is imposed by this diagnostic.
    """
    if not config.circular_obstacles:return dict(two_sided=False)
    cx,cy,r=config.circular_obstacles[0]
    direction=np.mean(np.asarray(goal)-start,axis=0);
    norm=np.linalg.norm(direction)
    if norm<1e-9:return dict(two_sided=False)
    direction=direction/norm
    normal=np.array([-direction[1],direction[0]])
    offset=np.asarray(positions)-np.array([cx,cy])
    along=offset@direction;across=offset@normal
    near=np.abs(along)<.65*r
    clearance=r+(config.robot_radius or 0)+config.obstacle_margin
    top=((across>=clearance)&near).sum(axis=-1)
    bottom=((across<=-clearance)&near).sum(axis=-1)
    index=int(np.argmax(np.minimum(top,bottom)))
    crossing=np.argmin(np.abs(along),axis=0)
    routed=across[crossing,np.arange(across.shape[1])]
    return dict(two_sided=bool(top[index]>0 and bottom[index]>0),robots_routed_top=int((routed>0).sum()),robots_routed_bottom=int((routed<0).sum()),waypoint=index+1,
                time_s=(index+1)*config.sampling_time,top_count=int(top[index]),bottom_count=int(bottom[index]))


def waiting_summary(controls,positions,start,goal,config,speed_threshold=.05):
    """Quantify held-velocity pauses before goal arrival; exclude terminal stopping."""
    p=np.concatenate((np.asarray(start)[None],np.asarray(positions)[:-1]))
    speed=np.linalg.norm(controls,axis=-1)
    active=np.linalg.norm(p-np.asarray(goal),axis=-1)>.5
    paused=(speed<speed_threshold)&active
    intermediate=paused&(np.linalg.norm(p-np.asarray(start),axis=-1)>.5)
    near=np.zeros(paused.shape,bool)
    for cx,cy,r in config.circular_obstacles:near|=np.linalg.norm(p-np.array([cx,cy]),axis=-1)<r+3.
    obstacle=intermediate&near
    dt=config.sampling_time
    return dict(robot_wait_seconds=float(paused.sum()*dt),intermediate_wait_seconds=float(intermediate.sum()*dt),
                obstacle_wait_seconds=float(obstacle.sum()*dt),robots_with_wait=int((paused.sum(axis=0)*dt>=.2).sum()),
                maximum_simultaneous_waiting=int(paused.sum(axis=1).max()),speed_threshold_m_s=speed_threshold,
                qualifies=bool(obstacle.sum()*dt>=.5))
