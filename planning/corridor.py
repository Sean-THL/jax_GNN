"""Reproducible passage geometry with continuous-flow and queued route proposals."""
import numpy as np


def scene(robots=50,width=.8,seed=42):
    if not 2<=robots<=100 or not np.isfinite(width) or not .3<width<8.:raise ValueError('invalid corridor scene: width must be between 0.3 and 8 m')
    rng=np.random.default_rng(seed)
    cols=int(np.ceil(np.sqrt(robots)));rows=int(np.ceil(robots/cols))
    grid=np.array([(x,y) for x in np.linspace(-1.3,1.3,cols) for y in np.linspace(-1.3,1.3,rows)])[:robots]
    jitter=rng.uniform(-.025,.025,grid.shape)
    start=grid+jitter+[-10.,0.]
    goal=(grid+rng.uniform(-.025,.025,grid.shape))[rng.permutation(robots)]+[10.,0.]
    walls=((-0.4,-4.,.4,-width/2),(-.4,width/2,.4,4.))
    return start,goal,walls,(-14.,-4.,14.,4.)


def queued_controls(start,goal,particles,steps,config,width=.8,seed=42,smoothing_seconds=0.):
    """Seed approach → staggered passage → regroup → departure.

    Timing is a proposal, not a rule enforced on optimized controls. No leader
    controller, collision rejection or reactive waiting trigger is introduced.
    The time budget is scaled only if every route still respects the speed cap.
    """
    from planning.obstacles import obstacle_check
    rng=np.random.default_rng(seed);dt=config.sampling_time;horizon=steps*dt
    if not np.isfinite(smoothing_seconds) or smoothing_seconds<0:
        raise ValueError('smoothing_seconds must be finite and nonnegative')
    def ramp_progress(q):
        # Integrated smoothstep velocity: zero velocity at both ends, a
        # constant-speed middle, and no time stretching of the full horizon.
        f=.15;q=np.clip(q,0,1);z=q/f;w=(1-q)/f
        return np.where(q<f,f*(z**3-.5*z**4),np.where(q>1-f,1-f-f*(w**3-.5*w**4),q-.5*f))/(1-f)
    times=np.arange(steps+1)*dt;n=len(start)
    left=start-start.mean(0)+[-2.9,0.]
    right=goal-goal.mean(0)+[2.9,0.]
    approach=.225*horizon;departure=.74*horizon
    available=width/2-(config.robot_radius or 0.)-config.obstacle_margin-.06
    if available<=0:raise ValueError('passage narrower than robot/wall clearance')
    order=np.lexsort((start[:,1],-start[:,0]));rank=np.empty(n,int);rank[order]=np.arange(n)
    output=[];metadata=[]
    for k in range(particles):
        lanes=available*np.sin(np.arange(n)*2.399963+k*.3)
        # Include simultaneous and staggered proposals in the same population.
        headway=(.015+.07*(k%10)/9)*horizon/16.
        speed=2.3+.5*((k//10)%5)/4
        controls=[];launches=[]
        for i in range(n):
            # Begin/finish the straight throat segment farther from the wall
            # before temporal smoothing, so rounded corners retain clearance.
            throat=1.2 if smoothing_seconds else .65
            route=np.array([left[i],[-throat,lanes[i]],[throat,lanes[i]],right[i]])
            lengths=np.r_[0,np.cumsum(np.linalg.norm(np.diff(route,axis=0),axis=1))]
            duration=lengths[-1]/min(speed,config.maximum_speed)
            launch=approach+rank[i]*headway
            if launch+duration>departure:
                launch=approach+(departure-approach-duration)*rank[i]/max(n-1,1)
            if launch<approach-1e-6:raise ValueError('horizon too short for corridor route; increase --steps')
            samples=np.empty((steps+1,2))
            for axis in (0,1):
                progress=np.clip((times-launch)/duration,0,1)*lengths[-1]
                samples[:,axis]=np.interp(progress,lengths,route[:,axis])
            before=times<approach;after=times>departure
            before_progress=times[before]/approach
            after_progress=(times[after]-departure)/(horizon-departure)
            if smoothing_seconds:
                before_progress=ramp_progress(before_progress);after_progress=ramp_progress(after_progress)
            samples[before]=start[i]+(left[i]-start[i])*before_progress[:,None]
            samples[after]=right[i]+(goal[i]-right[i])*after_progress[:,None]
            controls.append(np.diff(samples,axis=0)/dt);launches.append(launch)
        u=np.swapaxes(controls,0,1)
        if smoothing_seconds:
            from scipy.ndimage import gaussian_filter1d
            smoothed=gaussian_filter1d(u,smoothing_seconds/dt,axis=0,mode='constant',cval=0.)
            # Preserve each robot's total seed displacement. Optimizer endpoints
            # remain free and all smoothed segments still undergo wall checks.
            u=smoothed+(u.sum(axis=0)-smoothed.sum(axis=0))[None]/steps
        if np.linalg.norm(u,axis=-1).max()>config.maximum_speed+1e-5:raise ValueError('horizon too short for speed bound')
        path=start+dt*np.cumsum(u,axis=0)
        if not obstacle_check(start,path,config)['clear']:raise ValueError('queued seed intersects walls')
        output.append(u);metadata.append(dict(headway_s=headway,launch_times_s=launches,smoothing_seconds=smoothing_seconds))
    return np.asarray(output),metadata


def flow_controls(start,goal,particles,steps,config,width=.8,seed=42,passage_centers=(0.,)):
    """Continuous progress along passage routes, with no launch/hold schedule."""
    from planning.obstacles import obstacle_check
    rng=np.random.default_rng(seed);duration=steps*config.sampling_time
    available=width/2-(config.robot_radius or 0.)-config.obstacle_margin-.06
    if available<=0:raise ValueError('passage narrower than robot clearance')
    phase=np.linspace(0,1,steps+1);output=[]
    for k in range(particles):
        controls=[]
        for i in range(len(start)):
            lane=available*np.sin(i*2.399963+k*.3)
            gates=[[x+offset,lane] for x in passage_centers for offset in (-.65,.65)]
            route=np.array([start[i],*gates,goal[i]])
            lengths=np.r_[0,np.cumsum(np.linalg.norm(np.diff(route,axis=0),axis=1))]
            q=phase**(1. if k==0 else rng.uniform(.94,1.06))
            progress=(3*q*q-2*q*q*q)*lengths[-1]
            samples=np.column_stack([np.interp(progress,lengths,route[:,axis]) for axis in (0,1)])
            controls.append(np.diff(samples,axis=0)/config.sampling_time)
        u=np.swapaxes(controls,0,1)
        if np.linalg.norm(u,axis=-1).max()>config.maximum_speed+1e-5:raise ValueError(f'horizon {duration:g}s too short for speed bound')
        if not obstacle_check(start,start+config.sampling_time*np.cumsum(u,axis=0),config)['clear']:raise ValueError('flow seed intersects wall')
        output.append(u)
    return np.asarray(output),[dict(mode='continuous_flow',prescribed_holds=False)]*particles


def motion_metrics(start,goal,positions,controls,dt):
    path=np.concatenate((start[None],positions));speed=np.linalg.norm(controls,axis=-1)
    waiting=(speed<.05)&(np.linalg.norm(path[:-1]-goal,axis=-1)>.5)
    before=(path[:-1,:,0]<-.4)&(path[:-1,:,0]>-4.5)
    arrival=np.linalg.norm(path-goal,axis=-1)<.5
    crossed=path[:,:,0]>.4
    return dict(waiting_robots=waiting.sum(axis=1).tolist(),
        waiting_robot_seconds=float(waiting.sum()*dt),queue_wait_robot_seconds=float((waiting&before).sum()*dt),
        crossed_robots=crossed.sum(axis=1).tolist(),arrived_robots=arrival.sum(axis=1).tolist(),
        goal_mean_error_m=float(np.linalg.norm(positions[-1]-goal,axis=-1).mean()))
