"""V7: an identical shared outward-coverage objective for every robot.

Independent of V5/V6 task generators. No leader mask, assigned destinations,
fixed core IDs, or enforced initial trajectory profile is used.
"""
from dataclasses import dataclass
import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp


@dataclass(frozen=True)
class CoverageConfig:
    targets: tuple = ((6.,0.),(0.,6.),(-6.,0.),(0.,-6.))
    center: tuple = (0.,0.)
    weight: float = 100.
    temperature: float = 1.
    spacing: float = .7
    crowding_weight: float = 5.
    centering_weight: float = 4.
    balance_weight: float = 1.

    def __post_init__(self):
        targets=np.asarray(self.targets,float);center=np.asarray(self.center,float)
        if targets.ndim!=2 or targets.shape[1]!=2 or len(targets)<2 or not np.isfinite(targets).all():
            raise ValueError('coverage targets must be finite [x,y] points')
        if center.shape!=(2,) or not np.isfinite(center).all():raise ValueError('coverage center must be finite [x,y]')
        values=np.array([self.weight,self.temperature,self.spacing,self.crowding_weight,self.centering_weight,self.balance_weight])
        if not np.isfinite(values).all() or (values<0).any() or self.temperature<=0 or self.spacing<=0:
            raise ValueError('coverage weights must be nonnegative; temperature and spacing positive')


def cost_components(positions,settings):
    """Shared soft target choice + deconcentration + centered/balanced coverage."""
    p=jnp.asarray(positions);targets=jnp.asarray(settings.targets,dtype=p.dtype)
    center=jnp.asarray(settings.center,dtype=p.dtype)
    distance_squared=jnp.sum((p[:,None]-targets[None])**2,axis=-1)
    logits=-distance_squared/settings.temperature
    attraction=-settings.temperature*logsumexp(logits,axis=-1)
    assignment=jax.nn.softmax(logits,axis=-1)  # diagnostic/soft weights, not fixed assignments
    n=len(p);pair_distance=jnp.sum((p[:,None]-p[None,:])**2,axis=-1)
    crowding=(jnp.exp(-pair_distance/(2*settings.spacing**2))*(1-jnp.eye(n))).sum()/(n*(n-1))
    centering=jnp.sum((p.mean(axis=0)-center)**2)
    radius_squared=jnp.mean(jnp.sum((targets-center)**2,axis=-1))
    balance=radius_squared*jnp.sum((assignment.mean(axis=0)-1/len(targets))**2)
    total=settings.weight*(attraction.mean()+settings.crowding_weight*settings.spacing**2*crowding
                           +settings.centering_weight*centering+settings.balance_weight*balance)
    return dict(total=total,mean_attraction=attraction.mean(),per_robot_attraction=attraction,
                crowding=crowding,centering=centering,balance=balance,soft_target_weights=assignment)


def trajectory_cost(positions,settings):
    return cost_components(positions[-1],settings)['total']


def scene(robots,seed,settings,initial_radius=1.35,minimum_separation=.26):
    if not 2<=robots<=100 or initial_radius<=0 or minimum_separation<=0:raise ValueError('invalid coverage scene')
    rng=np.random.default_rng(seed);points=[]
    for _ in range(200_000):
        angle=rng.uniform(0,2*np.pi);radius=initial_radius*np.sqrt(rng.uniform())
        point=radius*np.array([np.cos(angle),np.sin(angle)])
        if not points or np.linalg.norm(np.asarray(points)-point,axis=1).min()>=minimum_separation:
            points.append(point)
            if len(points)==robots:break
    if len(points)!=robots:raise ValueError('cannot fit initial swarm; reduce robot count/separation or increase initial_radius')
    start=np.asarray(points);start-=start.mean(axis=0);start+=np.asarray(settings.center)
    # Legacy output schema needs N goal coordinates, but these placeholders
    # receive zero base-goal weight and are never drawn as assigned goals.
    goal=start.copy()
    task=dict(kind='outward_coverage',coverage_targets=[list(t) for t in settings.targets],
              coverage_center=list(settings.center),objective_weights=[1.]*robots,
              role_policy='none',target_policy='shared soft choices; no per-robot assignment')
    return start,goal,(-8.,-8.,8.,8.),task


def proposals(start,particles,steps,config,settings,maximum_extension=6.,seed=42):
    if particles<2 or steps<2 or maximum_extension<=0:raise ValueError('invalid coverage proposal budget')
    rng=np.random.default_rng(seed);center=np.asarray(settings.center);targets=np.asarray(settings.targets)
    relative=start-center;radius=np.linalg.norm(relative,axis=-1)
    radial=relative/np.maximum(radius[:,None],1e-8)
    d2=np.sum((start[:,None]-targets[None])**2,axis=-1)
    weights=np.exp(-(d2-d2.min(axis=1,keepdims=True))/settings.temperature);weights/=weights.sum(axis=1,keepdims=True)
    target_direction=weights@targets-start
    target_direction/=np.maximum(np.linalg.norm(target_direction,axis=-1,keepdims=True),1e-8)
    phase=np.linspace(0,1,steps+1);ease=10*phase**3-15*phase**4+6*phase**5
    amplitudes=np.linspace(0,maximum_extension,max(2,int(np.ceil(particles/4))))
    output=[];metadata=[]
    for k in range(particles):
        amplitude=amplitudes[min(k//4,len(amplitudes)-1)];power=(0.,1.,2.,3.)[k%4]
        mobility=.15+.85*(radius/max(radius.max(),1e-8))**power
        angle=rng.uniform(-.18,.18);cs,sn=np.cos(angle),np.sin(angle)
        direction=.7*radial+.3*target_direction
        direction=direction@np.array([[cs,sn],[-sn,cs]])
        direction/=np.maximum(np.linalg.norm(direction,axis=-1,keepdims=True),1e-8)
        shift=amplitude*mobility[:,None]*direction
        bow=rng.normal(0,.025,start.shape)*min(amplitude,1.)
        path=start[None]+ease[:,None,None]*shift[None]+np.sin(np.pi*phase)[:,None,None]**2*bow[None]
        u=np.diff(path,axis=0)/config.sampling_time
        if np.linalg.norm(u,axis=-1).max()>config.maximum_speed+1e-6:raise ValueError('increase coverage horizon for speed bound')
        output.append(u);metadata.append(dict(extension_m=float(amplitude),radial_profile_power=power,
                                             role_mask=False,prescribed_holds=False))
    return np.asarray(output),metadata


def metrics(start,positions,settings):
    from scipy.spatial import ConvexHull,QhullError
    path=np.concatenate((start[None],np.asarray(positions)));center=np.asarray(settings.center)
    radius=np.linalg.norm(path-center,axis=-1);gain=radius-radius[0]
    diameter=np.linalg.norm(path[:,:,None]-path[:,None,:],axis=-1).max(axis=(1,2))
    area=[]
    for p in path:
        try:area.append(float(ConvexHull(p).volume))
        except QhullError:area.append(0.)
    targets=np.asarray(settings.targets);distances=np.linalg.norm(path[:,:,None]-targets[None,None],axis=-1)
    nearest=distances.argmin(axis=-1);errors=distances.min(axis=-1)
    dispersion=dict(hull_area_m2=area,diameter_m=diameter.tolist(),rms_radius_m=np.sqrt((radius**2).mean(axis=1)).tolist(),
        radial_gain_m=gain.tolist(),outward_robots=(gain>.1).sum(axis=1).tolist(),
        outward_fraction=((gain>0).sum(axis=1)/len(start)).tolist(),
        nearest_target_indices=nearest.tolist(),nearest_target_counts=[np.bincount(ids,minlength=len(targets)).tolist() for ids in nearest],
        initial_area_m2=area[0],final_area_m2=area[-1],initial_diameter_m=float(diameter[0]),final_diameter_m=float(diameter[-1]),
        final_min_radial_gain_m=float(gain[-1].min()),final_median_radial_gain_m=float(np.median(gain[-1])),
        final_max_radial_gain_m=float(gain[-1].max()),robots_with_positive_radial_gain=int((gain[-1]>0).sum()),
        robots_above_01m=int((gain[-1]>.1).sum()),changed_nearest_target_count=int((nearest[0]!=nearest[-1]).sum()))
    motion=dict(crossed_robots=dispersion['outward_robots'],arrived_robots=(errors<.5).sum(axis=1).tolist(),
        goal_mean_error_m=float(errors[-1].mean()),queue_wait_robot_seconds=0.)
    return dispersion,motion
