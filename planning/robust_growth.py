"""Conservative r-robustness certificate using a clique and r-neighbor growth.

A complete graph with at least 2r-1 vertices is r-robust. Adding a vertex with
at least r neighbors in an already r-robust graph preserves r-robustness.
See LeBlanc et al., HiCoNS 2012, Section 4.2, Theorem 1 (s=1).
"""
import numpy as np


def certify_support(support,core,required):
    support=np.asarray(support,dtype=bool)
    if support.ndim==2:support=support[None]
    if support.ndim!=3 or support.shape[1]!=support.shape[2]:raise ValueError('support must be square graphs')
    n=support.shape[-1];core=np.asarray(core,int)
    if required<1 or len(core)<max(2,2*required-1) or len(np.unique(core))!=len(core) or np.any((core<0)|(core>=n)):
        raise ValueError('certificate needs distinct core indices, at least max(2, 2r-1) vertices')
    if not np.array_equal(support,support.swapaxes(-1,-2)):raise ValueError('certificate expects undirected graphs')
    support=support.copy();support[:,np.arange(n),np.arange(n)]=False
    clique=support[:,core[:,None],core[None,:]].sum(axis=-1)==len(core)-1
    valid_core=clique.all(axis=-1)
    reached=np.zeros((len(support),n),bool);reached[:,core]=True
    for _ in range(n-len(core)):
        new=((support&reached[:,None,:]).sum(axis=-1)>=required)&~reached
        if not new.any():break
        reached|=new
    valid=valid_core&reached.all(axis=-1)
    return dict(passes=bool(valid.all()),certified_r=int(required) if valid.all() else None,
                core_size=len(core),failed_graphs=np.flatnonzero(~valid).tolist(),
                minimum_reached_nodes=int(reached.sum(axis=-1).min()))


def trajectory_certificate(start,positions,config):
    """Prove a spanning r-robust graph throughout each SI interval.

    For linearly moving SI positions, an edge within R at both interval ends
    remains within R throughout (convexity of Euclidean distance). Certify the
    intersection graph of the two endpoints. No line-of-sight obstacles allowed.
    Failure is inconclusive; this is sufficient, not an exact maximum-r solver.
    """
    if config.dynamics!='single_integrator' or config.circular_obstacles or config.rectangular_obstacles:
        raise ValueError('continuous growth certificate requires obstacle-free SI motion')
    path=np.concatenate((np.asarray(start)[None],np.asarray(positions)))
    delta=path[:,:,None,:]-path[:,None,:,:]
    support=np.sum(delta*delta,axis=-1)<=config.communication_radius**2
    support[:,np.arange(len(start)),np.arange(len(start))]=False
    common=support[:-1]&support[1:]
    result=certify_support(common,config.robust_core,config.required_robustness)
    return dict(result,continuous_time=True,intervals_checked=len(common),
                certificate='clique_core_plus_r_neighbor_growth_on_interval_support',
                limitation='Sufficient construction; failure does not prove a graph is non-robust.')
