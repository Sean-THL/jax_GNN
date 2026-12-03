"""Centralized MPPI-style trajectory search; no model derivatives.

Cost-normalized softmax weighting follows the MPPI baseline in LeCAR-Lab's
model-based-diffusion repository. These are one-shot refinements, not MPC.
"""
import numpy as np


def weights(costs,temperature=1.):
    costs=np.asarray(costs,float)
    if temperature<=0 or not np.isfinite(temperature):raise ValueError('temperature must be finite and positive')
    finite=np.isfinite(costs)
    if not finite.any():raise FloatingPointError('all MPPI costs are non-finite')
    values=costs[finite]
    logits=-(values-values.min())/(max(float(values.std()),1e-8)*temperature)
    w=np.zeros_like(costs);w[finite]=np.exp(logits-logits.max());return w/w.sum()


def update(controls,costs,rng,noise=.15,temperature=1.,knots=16):
    """Weighted joint control mean + temporally correlated Gaussian proposals.

    Retain the best sampled trajectory and the weighted mean. Projection and
    final acceptance are performed by the shared dynamics/planning engine.
    """
    if noise<0 or not np.isfinite(noise):raise ValueError('noise must be finite and nonnegative')
    center=np.einsum('p,ptnd->tnd',weights(costs,temperature),controls)
    p,t,n,d=controls.shape;knots=max(2,min(knots,t))
    eps=rng.normal(size=(p,knots,n*d))
    grid=np.linspace(0,t-1,knots);target=np.arange(t)
    samples=np.empty_like(controls)
    for i in range(p):
        perturb=np.column_stack([np.interp(target,grid,eps[i,:,j]) for j in range(n*d)]).reshape(t,n,d)
        samples[i]=center+noise*perturb
    samples[0]=controls[int(np.argmin(costs))]
    samples[1]=center
    return samples
