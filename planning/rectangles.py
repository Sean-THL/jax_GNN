"""Axis-aligned walls, in metres: (xmin, ymin, xmax, ymax).

Hard tests use exact segment/box intersections, including tangencies. The
planning surrogate samples signed box distance at segment endpoints/midpoints;
it is guidance only, never the continuous collision acceptance test.
"""
import jax
import jax.numpy as jnp
import numpy as np


def intersects(a, b, box, padding=0.):
    """Broadcastable slab test, also valid for zero-length/parallel segments."""
    lo=jnp.asarray(box[:2])-padding; hi=jnp.asarray(box[2:])+padding
    d=b-a; parallel=jnp.abs(d)<1e-12
    safe=jnp.where(parallel,1.,d)
    t0=(lo-a)/safe; t1=(hi-a)/safe
    near=jnp.where(parallel,-jnp.inf,jnp.minimum(t0,t1))
    far=jnp.where(parallel,jnp.inf,jnp.maximum(t0,t1))
    outside=jnp.any(parallel & ((a<lo)|(a>hi)),axis=-1)
    return (~outside)&(jnp.maximum(near.max(axis=-1),0.)<=jnp.minimum(far.min(axis=-1),1.))


def signed_distance(p,box):
    lo=jnp.asarray(box[:2]);hi=jnp.asarray(box[2:])
    q=jnp.abs(p-(lo+hi)/2)-(hi-lo)/2
    return jnp.sqrt(jnp.sum(jnp.maximum(q,0.)**2,axis=-1)+1e-12)+jnp.minimum(q.max(axis=-1),0.)


def rectangle_visibility(positions,boxes,smooth=False,temperature=.15):
    a=positions[..., :,None,:];b=positions[...,None,:,:]
    result=jnp.ones(positions.shape[:-2]+(positions.shape[-2],positions.shape[-2]))
    for box in boxes:
        if smooth:
            # Closest projections of all four corners supplement the endpoints
            # and midpoint, so links near a wall corner receive useful guidance.
            d=b-a;den=jnp.maximum(jnp.sum(d*d,axis=-1),1e-12)
            distances=[signed_distance(a,box),signed_distance(b,box),signed_distance((a+b)/2,box)]
            for c in ((box[0],box[1]),(box[0],box[3]),(box[2],box[1]),(box[2],box[3])):
                t=jnp.clip(jnp.sum((jnp.asarray(c)-a)*d,axis=-1)/den,0.,1.)
                distances.append(signed_distance(a+t[...,None]*d,box))
            clearance=distances[0]
            for distance in distances[1:]:clearance=jnp.minimum(clearance,distance)
            result=result*jax.nn.sigmoid(clearance/temperature)
        else:result=result*(~intersects(a,b,box))
    return result


def wall_cost(path,config):
    padding=(config.robot_radius or 0.)+config.obstacle_margin
    cost=0.
    for box in config.rectangular_obstacles:
        clearance=jnp.minimum(signed_distance(path,box)[:-1],signed_distance(path,box)[1:])
        clearance=jnp.minimum(clearance,signed_distance((path[:-1]+path[1:])/2,box))
        cost+=jnp.mean(jnp.maximum(padding-clearance,0.)**2)
    if config.workspace_bounds:
        lo=jnp.asarray(config.workspace_bounds[:2])+padding
        hi=jnp.asarray(config.workspace_bounds[2:])-padding
        cost+=jnp.mean(jnp.maximum(lo-path,0.)**2+jnp.maximum(path-hi,0.)**2)
    return config.obstacle_weight*cost


def wall_check(path,config):
    """Conservative disk clearance via square-inflated walls, continuous in time."""
    pad=(config.robot_radius or 0.)+config.obstacle_margin
    count=0
    for box in config.rectangular_obstacles:
        count+=int(np.asarray(intersects(path[:-1],path[1:],box,max(0.,pad-1e-6))).sum())
    if config.workspace_bounds:
        lo=np.asarray(config.workspace_bounds[:2])+pad-1e-6
        hi=np.asarray(config.workspace_bounds[2:])-pad+1e-6
        count+=int(np.any((path<lo)|(path>hi),axis=-1).sum())
    return count
