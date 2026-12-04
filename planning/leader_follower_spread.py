"""Leader-only directional goals; followers have no terminal position targets."""
import numpy as np
from planning.four_way_spread import DIRECTIONS,NAMES,scene as compact_scene,metrics as spread_metrics


def scene(robots=50,required=10,seed=42,goal_distance=6.):
    start,_,bounds,base=compact_scene(robots,required,seed,goal_distance)
    if robots<4:raise ValueError('four-direction leader task needs at least four robots')
    leaders=[]
    for direction in DIRECTIONS:
        lateral=start-(start*direction).sum(axis=-1,keepdims=True)*direction
        score=start@direction-.2*np.linalg.norm(lateral,axis=-1)
        score[leaders]=-np.inf;leaders.append(int(np.argmax(score)))
    mask=np.zeros(robots);mask[leaders]=1.
    goal=start.copy()
    for k,i in enumerate(leaders):goal[i]=goal_distance*DIRECTIONS[k]
    followers=[i for i in range(robots) if i not in leaders]
    task=dict(kind='leader_follower_spread',leader_indices=leaders,follower_indices=followers,
        goal_mask=mask.tolist(),group_ids=base['group_ids'],group_names=list(NAMES),directions=DIRECTIONS.tolist(),
        goal_distance_m=goal_distance,roles=['leader' if i in leaders else 'follower' for i in range(robots)])
    return start,goal,bounds,task


def proposals(start,goal,particles,steps,config,task,maximum_extension=6.,seed=42):
    if particles<2 or steps<2 or maximum_extension<=0:raise ValueError('invalid leader-follower proposal budget')
    rng=np.random.default_rng(seed);leaders=np.asarray(task['leader_indices']);n=len(start)
    phase=np.linspace(0,1,steps+1);ease=10*phase**3-15*phase**4+6*phase**5
    delta=start[:,None]-start[leaders][None]
    influence=np.exp(-np.sum(delta*delta,axis=-1)/(2*.9**2));influence/=influence.sum(axis=1,keepdims=True)
    field=influence@DIRECTIONS
    # A smooth deformation supplies diverse relay layouts as initial proposals.
    # Followers are free controls in optimization, not tied to this field.
    amplitude_grid=np.linspace(0.,maximum_extension,max(2,int(np.ceil(particles/4))))
    output=[];metadata=[]
    for k in range(particles):
        amplitude=amplitude_grid[min(k//4,len(amplitude_grid)-1)]
        follow_gain=(.15,.35,.55,.75)[k%4]
        shift=follow_gain*amplitude*field
        shift[leaders]=amplitude*DIRECTIONS
        bow=rng.normal(0,.035,(n,2))*min(amplitude,1.)
        bow[leaders]=0.
        follower_phase=ease**(1.0+.08*(k%3))
        path=start[None]+follower_phase[:,None,None]*shift[None]
        path[:,leaders]=start[leaders][None]+ease[:,None,None]*shift[leaders][None]
        path+=(np.sin(np.pi*phase)**2)[:,None,None]*bow[None]
        u=np.diff(path,axis=0)/config.sampling_time
        if np.linalg.norm(u,axis=-1).max()>config.maximum_speed+1e-6:raise ValueError('increase horizon for leader proposals')
        output.append(u);metadata.append(dict(mode='leader_follower_deformation',leader_extension_m=float(amplitude),
            follower_proposal_gain=follow_gain,prescribed_holds=False))
    return np.asarray(output),metadata


def metrics(start,positions,task):
    result=spread_metrics(start,positions,task);path=np.concatenate((start[None],np.asarray(positions)))
    leaders=np.asarray(task['leader_indices']);followers=np.asarray(task['follower_indices'])
    outward=np.sum((path[:,leaders]-start[leaders][None])*DIRECTIONS[None],axis=-1)
    result['outward_robots']=(outward>.5).sum(axis=1).tolist()
    result['leader_mean_outward_m']=outward.mean(axis=1).tolist()
    result['leader_outward_m']=outward.tolist()
    result['follower_rms_displacement_m']=np.sqrt(np.mean(np.sum((path[:,followers]-start[followers])**2,axis=-1),axis=-1)).tolist()
    return result


def leader_motion_metrics(start,goal,positions,motion,task):
    leaders=np.asarray(task['leader_indices']);path=np.concatenate((start[None],positions))
    distances=np.linalg.norm(path[:,leaders]-goal[leaders][None],axis=-1)
    motion['arrived_robots']=(distances<.5).sum(axis=1).tolist()
    motion['goal_mean_error_m']=float(distances[-1].mean())
    return motion
