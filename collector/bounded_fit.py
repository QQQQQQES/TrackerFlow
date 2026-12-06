"""Keep the action interface and certify the acceleration over the full interval."""
from math import comb
import numpy as np
from scipy.optimize import minimize
from adaptive_teacher import bernstein_label,engine

H=engine.T[-1]
T=engine.T/H


def basis(n,t):
    return np.column_stack([comb(n,k)*t**k*(1.-t)**(n-k) for k in range(n+1)])


def halve(coeff):
    levels=[coeff]
    for _ in range(len(coeff)-1):
        levels.append(.5*(levels[-1][:-1]+levels[-1][1:]))
    return np.array([v[0] for v in levels]),np.array([v[-1] for v in reversed(levels)])


# Linear map from global acceleration controls to controls on four subintervals.
pieces=[np.eye(6)]
for _ in range(2):
    pieces=[sub for a in pieces for sub in halve(a)]
SUB=np.vstack([pieces[0],*(v[1:] for v in pieces[1:])])
POSITION=basis(7,T)
VELOCITY=basis(6,T)
ACCEL=basis(5,T)
# Two integrations of degree-five acceleration in the Bernstein basis.
INTEGRAL=H**2/42.*np.maximum(0,np.arange(8)[:,None]-np.arange(6)[None,:]-1)
DESIGN=POSITION@INTEGRAL[:,1:]


def bounded_label(planned):
    controls,curve,fit=bernstein_label(planned)
    ac=42./H**2*np.diff(controls,n=2,axis=0)
    if np.max(np.linalg.norm(SUB@ac,axis=1))<=6.8:
        return controls,curve,fit
    p,v,a=planned[:,0]
    if np.linalg.norm(a)>7.:
        return controls,curve,fit  # the inherited state itself violates the hard gate
    radius=max(6.7999,np.linalg.norm(a))
    fixed=p+np.arange(8)[:,None]*(H/7.)*v+INTEGRAL[:,0,None]*a
    residual=POSITION@fixed-planned[0]
    gram=DESIGN.T@DESIGN
    linear=DESIGN.T@residual
    S=SUB[1:,1:]
    base=SUB[1:,0,None]*a
    def cost(flat):
        x=flat.reshape(5,3)
        return float(.5*np.sum(x*(gram@x))+np.sum(linear*x))
    def grad(flat):
        return (gram@flat.reshape(5,3)+linear).ravel()
    def bounds(flat):
        q=base+S@flat.reshape(5,3)
        return radius**2-np.sum(q*q,axis=1)
    def jac(flat):
        return (-2*S[:,:,None]*(base+S@flat.reshape(5,3))[:,None,:]).reshape(len(S),15)
    result=minimize(cost,ac[1:].ravel(),jac=grad,method='SLSQP',
        constraints=[dict(type='ineq',fun=bounds,jac=jac)],
        options=dict(maxiter=120,ftol=1e-10))
    x=result.x.reshape(5,3)
    if not np.isfinite(x).all():
        x=np.zeros((5,3))
    if min(bounds(x.ravel())) < -1e-7:
        # A convex blend with the feasible free controls (all zero) preserves the anchor.
        lo,hi=0.,1.
        for _ in range(40):
            mid=.5*(lo+hi)
            if min(bounds((mid*x).ravel()))>=0:lo=mid
            else:hi=mid
        x=lo*x
    controls=fixed+INTEGRAL[:,1:]@x
    ac=np.vstack((a,x))
    curve=np.stack((POSITION@controls,7./H*VELOCITY@np.diff(controls,axis=0),ACCEL@ac))
    return controls,curve,float(np.max(np.linalg.norm(curve[0]-planned[0],axis=1)))


def integrated_euler_nodes(planned):
    """Diagnostic C2 cubic integration; compare the resulting positions with the Euler QP."""
    nodes=planned[:,::5]
    p,v=nodes[:2,0].copy()
    path=[]
    for j in range(nodes.shape[1]-1):
        a=nodes[2,j]
        jerk=(nodes[2,j+1]-a)/.05
        t=np.arange(5)[:,None]*.01
        path.extend(p+t*v+.5*t*t*a+(t**3/6)*jerk)
        p=p+.05*v+.5*.05**2*a+.05**3/6*jerk
        v=v+.05*a+.5*.05**2*jerk
    return np.vstack((path,p))
