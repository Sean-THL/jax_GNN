"""Four-direction pull from a compact swarm, with dispersion diagnostics."""
import numpy as np

DIRECTIONS=np.array([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]])
NAMES=('east','north','west','south')


def scene(robots=50,required=10,seed=42,goal_distance=6.):
    if not 2<=robots<=100 or required<1 or max(2,2*required-1)>robots:
        raise ValueError('four-way task requires enough robots for its robust clique core')
    if goal_distance<=0:raise ValueError('goal_distance must be positive')
    rng=np.random.default_rng(seed);cols=int(np.ceil(np.sqrt(robots)));rows=int(np.ceil(robots/cols))
    start=np.array([(x,y) for x in np.linspace(-1.,1.,cols) for y in np.linspace(-1.,1.,rows)])[:robots]
    start+=rng.uniform(-.01,.01,start.shape);start-=start.mean(axis=0)
    group=np.argmax(start@DIRECTIONS.T,axis=1)
    direction=DIRECTIONS[group]
    lateral=start-(start*direction).sum(axis=-1,keepdims=True)*direction
    goal=goal_distance*direction+.4*lateral
    core=np.argsort(np.linalg.norm(start,axis=-1))[:max(2,2*required-1)]
    task=dict(kind='four_way_spread',group_ids=group.tolist(),group_names=list(NAMES),
              directions=DIRECTIONS.tolist(),core_indices=core.tolist(),goal_distance_m=goal_distance)
    return start,goal,(-8.,-8.,8.,8.),task


def proposals(start,goal,particles,steps,config,task,maximum_extension=6.,seed=42):
    if particles<2 or steps<2 or maximum_extension<=0:raise ValueError('invalid spread proposal budget')
    phase=np.linspace(0,1,steps+1);ease=10*phase**3-15*phase**4+6*phase**5
    rng=np.random.default_rng(seed);group=np.asarray(task['group_ids']);direction=DIRECTIONS[group]
    core=np.zeros(len(start),bool);core[task['core_indices']]=True
    amplitudes=np.linspace(0.,maximum_extension,particles)
    output=[];metadata=[]
    for k,amplitude in enumerate(amplitudes):
        extension=np.where(core,.12*amplitude,amplitude)
        target=start+extension[:,None]*direction
        # Smooth routes and identical endpoints; no prescribed waiting.
        bow=rng.normal(0,.012,start.shape) if k else np.zeros_like(start)
        path=start[None]+ease[:,None,None]*(target-start)[None]+(np.sin(np.pi*phase)**2)[:,None,None]*bow[None]
        u=np.diff(path,axis=0)/config.sampling_time
        if np.linalg.norm(u,axis=-1).max()>config.maximum_speed+1e-6:raise ValueError('increase horizon for spread proposals')
        output.append(u);metadata.append(dict(mode='four_direction_pull',extension_m=float(amplitude),prescribed_holds=False))
    return np.asarray(output),metadata


def metrics(start,positions,task):
    from scipy.spatial import ConvexHull,QhullError
    path=np.concatenate((start[None],np.asarray(positions)));center=path.mean(axis=1,keepdims=True)
    rms=np.sqrt(np.mean(np.sum((path-center)**2,axis=-1),axis=-1))
    diameter=np.sqrt(np.sum((path[:,:,None]-path[:,None,:])**2,axis=-1)).max(axis=(1,2))
    area=[]
    for p in path:
        try:area.append(float(ConvexHull(p).volume))
        except QhullError:area.append(0.)
    group=np.asarray(task['group_ids']);outward=np.sum((path-start[None])*DIRECTIONS[group][None],axis=-1)
    reach={name:outward[:,group==k].mean(axis=-1).tolist() for k,name in enumerate(NAMES) if np.any(group==k)}
    return dict(rms_radius_m=rms.tolist(),diameter_m=diameter.tolist(),hull_area_m2=area,
                mean_outward_m=outward.mean(axis=-1).tolist(),group_mean_outward_m=reach,
                outward_robots=(outward>.5).sum(axis=-1).tolist(),
                initial_area_m2=area[0],final_area_m2=area[-1],
                initial_diameter_m=float(diameter[0]),final_diameter_m=float(diameter[-1]),
                initial_rms_radius_m=float(rms[0]),final_rms_radius_m=float(rms[-1]))
