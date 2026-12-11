"""Offline r-robustness of undirected binary graphs using mixed-integer search.

For disjoint nonempty sets S1,S2, minimize the larger of their reachabilities.
Memberships x,y are binary. For node i, degree_i*x_i - sum_j A_ij*x_j
is its outside-neighbor count when i belongs to S1, and is nonpositive
otherwise. Bounding these expressions for both sets by rho therefore gives
exactly min_(S1,S2) max(reach(S1),reach(S2)), the graph's r-robustness.
This is post-processing, not a planner objective or a continuous-time proof.
"""
from time import perf_counter
import math
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse.csgraph import connected_components
from planning.robust_growth import adaptive_support_certificate


def robustness_bounds(adjacency,time_limit=30.):
    a=np.asarray(adjacency)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or len(a)<2 or not np.isfinite(a).all() or not np.isin(a,[0,1]).all():
        raise ValueError('expected a binary square graph with at least two vertices')
    if not np.array_equal(a,a.T) or np.any(np.diag(a)):raise ValueError('expected an undirected graph without self loops')
    if not np.isfinite(time_limit) or time_limit<=0:raise ValueError('positive finite time limit required')
    began=perf_counter();n=len(a);a=a.astype(int);degree=a.sum(1)
    def result(lo,hi,method,**extra):return dict(lower_bound=int(lo),upper_bound=int(hi),exact=lo==hi,robustness=int(lo) if lo==hi else None,method=method,seconds=perf_counter()-began,**extra)
    if connected_components(a,directed=False,return_labels=False)>1:return result(0,0,'disconnected_graph')
    if a.sum()==n*(n-1):return result((n+1)//2,(n+1)//2,'complete_graph')
    upper=min(int(degree.min()),(n+1)//2);lower=1
    for r in range(upper,0,-1):
        if adaptive_support_certificate(a,r)['passes']:lower=r;break
    if lower==upper:return result(lower,upper,'certificate_matches_analytic_upper_bound')
    # z=[x_0..x_n-1,y_0..y_n-1,rho]. Every inactive node constraint is <=0.
    rows=[];lb=[];ub=[]
    for k in range(n):
        row=np.zeros(2*n+1);row[k]=row[n+k]=1;rows.append(row);lb.append(-np.inf);ub.append(1)
    for begin in [0,n]:
        row=np.zeros(2*n+1);row[begin:begin+n]=1;rows.append(row);lb.append(1);ub.append(np.inf)
        for i in range(n):
            row=np.zeros(2*n+1);row[begin:begin+n]=-a[i];row[begin+i]+=degree[i];row[-1]=-1
            rows.append(row);lb.append(-np.inf);ub.append(0)
    # Exchangeable set labels: choose |S1|<=|S2| without discarding optima.
    row=np.r_[np.ones(n),-np.ones(n),0];rows.append(row);lb.append(-np.inf);ub.append(0)
    c=np.zeros(2*n+1);c[-1]=1
    solver=milp(c,integrality=np.ones(2*n+1),bounds=Bounds(np.r_[np.zeros(2*n),lower],np.r_[np.ones(2*n),upper]),
        constraints=LinearConstraint(np.asarray(rows),lb,ub),options={'time_limit':time_limit,'mip_rel_gap':0.})
    extra=dict(solver_status=int(solver.status),solver_message=str(solver.message),certificate_lower_bound=lower)
    if solver.x is not None:
        x=solver.x[:n]>.5;y=solver.x[n:2*n]>.5
        if not x.any() or not y.any() or np.any(x&y):raise RuntimeError('invalid MILP set witness')
        witness=max(int((degree-a@x)[x].max()),int((degree-a@y)[y].max()))
        upper=min(upper,witness);extra.update(witness_sets=[np.flatnonzero(x).tolist(),np.flatnonzero(y).tolist()],witness_reachability=witness)
        if solver.status==0:
            if abs(solver.fun-witness)>1e-5:raise RuntimeError('objective and independent witness disagree')
            lower=upper
    dual=getattr(solver,'mip_dual_bound',None)
    if dual is not None and np.isfinite(dual):lower=max(lower,math.ceil(float(dual)-1e-6));extra['mip_dual_bound']=float(dual)
    if lower>upper:raise RuntimeError('inconsistent robustness bounds')
    return result(lower,upper,'mixed_integer_optimization',**extra)
