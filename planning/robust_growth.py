"""Conservative r-robustness certificate using a clique and r-neighbor growth.

A complete graph with at least 2r-1 vertices is r-robust. Adding a vertex with
at least r neighbors in an already r-robust graph preserves r-robustness.
See LeBlanc et al., HiCoNS 2012, Section 4.2, Theorem 1 (s=1).
"""
import numpy as np
from functools import lru_cache


@lru_cache(maxsize=32768)
def _adaptive_graph(packed,n,required):
    """Bounded greedy clique search; every accepted result has a growth proof."""
    a=np.unpackbits(np.frombuffer(packed,dtype=np.uint8),count=n*n).reshape(n,n).astype(bool)
    if int(a.sum(axis=1).min())<required:return False,(),0
    size=max(2,2*required-1)
    candidates=np.flatnonzero(a.sum(axis=1)>=size-1)
    if len(candidates)<size:return False,(),0
    neighbors=[sum(1<<int(j) for j in np.flatnonzero(row)) for row in a]
    eligible=sum(1<<int(v) for v in candidates)
    ordered=sorted(map(int,candidates),key=lambda v:(-int(a[v].sum()),v))
    best_reached=0;seen_cores=set()
    for first in ordered[:12]:
        core=[first];pool=eligible&neighbors[first]
        while len(core)<size and pool.bit_count()>=size-len(core):
            options=[];remaining=pool
            while remaining:
                bit=remaining&-remaining;v=bit.bit_length()-1;options.append(v);remaining-=bit
            v=max(options,key=lambda j:((neighbors[j]&pool).bit_count(),int(a[j].sum()),-j))
            core.append(v);pool&=neighbors[v]
        if len(core)!=size:continue
        key=tuple(sorted(core))
        if key in seen_cores:continue
        seen_cores.add(key)
        result=certify_support(a,core,required)
        best_reached=max(best_reached,result['minimum_reached_nodes'])
        if result['passes']:return True,tuple(core),n
    return False,(),best_reached


def adaptive_support_certificate(support,required):
    support=np.asarray(support,dtype=bool)
    if support.ndim==2:support=support[None]
    if support.ndim!=3 or support.shape[1]!=support.shape[2]:raise ValueError('support must be square graphs')
    n=support.shape[-1]
    if required<1 or max(2,2*required-1)>n:raise ValueError('not enough vertices for the requested clique certificate')
    if not np.array_equal(support,support.swapaxes(-1,-2)):raise ValueError('certificate expects undirected graphs')
    support=support.copy();support[:,np.arange(n),np.arange(n)]=False
    packed=np.packbits(support.reshape(len(support),-1),axis=1)
    unique,inverse=np.unique(packed,axis=0,return_inverse=True)
    results=[_adaptive_graph(row.tobytes(),n,required) for row in unique]
    valid=np.array([r[0] for r in results])[inverse]
    cores=[list(results[i][1]) for i in inverse]
    return dict(passes=bool(valid.all()),certified_r=int(required) if valid.all() else None,
        core_size=max(2,2*required-1),core_selection='adaptive',failed_graphs=np.flatnonzero(~valid).tolist(),
        minimum_reached_nodes=min(results[i][2] for i in inverse),interval_core_indices=cores,
        distinct_core_sets=len({tuple(sorted(core)) for core in cores if core}))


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
    result=(adaptive_support_certificate(common,config.required_robustness) if config.adaptive_robust_core else
            certify_support(common,config.robust_core,config.required_robustness))
    return dict(result,continuous_time=True,intervals_checked=len(common),
                certificate='clique_core_plus_r_neighbor_growth_on_interval_support',
                limitation='Sufficient construction; failure does not prove a graph is non-robust.')
