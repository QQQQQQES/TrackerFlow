"""Native1.6s teacher with soft terminal velocity, no trajectory postprocessing."""
import time
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize
from .camera_pose import camera_states
from .geometry import basis
from .geometry import evaluate as evaluate_polynomial
from . import geometry as g

def evaluate(cc,T,t):return evaluate_polynomial(cc,T,t)
def solve(world,p,v,a,heading,heading_rate,target,tv,T,previous=None, *, clearance_margin_m=.1, acceleration_limit_mps2=6., check_stop_space=False, tracking_allowance_m=0., target_track=None, enforce_braking_distance=False):
 start=time.perf_counter();T=float(T);t=np.linspace(0,T,121)
 if target_track is None:
  future=target+t[:,None]*tv
  future_velocity=np.broadcast_to(tv,future.shape)
 else:
  track_t,track_p=target_track
  track_t=np.asarray(track_t);track_p=np.asarray(track_p)
  if track_p.shape!=(len(track_t),3) or not np.isfinite(track_p).all() or np.any(np.diff(track_t)<=0) or track_t[0]>0 or track_t[-1]<T:raise ValueError('Incomplete known target route')
  future=np.stack([np.interp(t,track_t,col) for col in track_p.T],axis=1)
  if not np.allclose(future[0],target,atol=1e-6):raise ValueError('Route start and target state differ')
  future_velocity=np.gradient(future,t,axis=0)
 fixed=np.array([p,p+v*T/7,p+2*v*T/7+a*T*T/42]);B=basis(7,t/T);V=basis(6,t/T)*7/T;A=basis(5,t/T)*42/T**2;J=basis(4,t/T)*210/T**3
 # At t=0 the first three controls fix position, velocity and acceleration.
 # No optimizer seed can repair a violated initial braking constraint.
 displacement = p[:2] - target[:2]
 initial_gap = float(np.linalg.norm(displacement))
 closing_rate = float(displacement @ (v[:2] - tv[:2]) / max(initial_gap, 1e-6))
 braking_slack = 4 * (initial_gap - 2.5) - min(closing_rate, 0.)**2
 if enforce_braking_distance and braking_slack < -1e-5:
  # Preserve the return shape; this rejected placeholder must never be executed.
  controls = np.concatenate([fixed, np.repeat(fixed[-1:], 5, axis=0)])
  return controls[None], dict(method='native-horizon soft-terminal Bernstein teacher',
      feasible=False, solver_success=False, failure='initial_braking_constraint',
      initial_gap_m=initial_gap, radial_velocity_mps=closing_rate,
      constraint_min=braking_slack, equality_error=0., solve_s=time.perf_counter()-start), future, t
 R0,cam0,_,_=camera_states(p[None],a[None],target[None],np.array([0.]),heading,margin_deg=0.,heading_rate0=heading_rate);local=R0[0].T@(target-cam0[0]);available=min(np.rad2deg(np.arctan(np.tan(np.pi/6)*16/9))-abs(np.rad2deg(np.arctan2(local[1],local[0]))),30-abs(np.rad2deg(np.arctan2(local[2],local[0]))));margin0=np.clip(available-.3,0,3);margin=3-(3-margin0)*np.exp(-(t/.5)**2)
 @lru_cache(maxsize=128)
 def cached(key):
  x=np.frombuffer(key,dtype=np.float64);c=np.r_[fixed,x.reshape(5,3)];pos=B@c;vel=V@np.diff(c,axis=0);acc=A@np.diff(c,n=2,axis=0);jerk=J@np.diff(c,n=3,axis=0);R,cam,fr,yaw=camera_states(pos,acc,future,t,heading,margin_deg=margin,heading_rate0=heading_rate);delta=pos[:,:2]-future[:,:2];gap=np.linalg.norm(delta,axis=1);radial=np.sum(delta*(vel[:,:2]-tv[:2]),axis=1)/np.maximum(gap,1e-6)
  return c,pos,vel,acc,jerk,R,cam,fr,yaw,gap,radial
 def states(x):return cached(np.asarray(x,dtype=np.float64).tobytes())
 def inequalities(x,buffer=.002):
  c,pos,vel,acc,jerk,R,cam,fr,yaw,gap,radial=states(x);vc=7/T*np.diff(c,axis=0);ac=42/T**2*np.diff(c,n=2,axis=0)
  stop_margin = []
  if check_stop_space:
   # Privileged offline map check. Test a smooth nominal stopping reference
   # at four future switches. This does not certify the vehicle response.
   anchors = np.array([9, 18, 27, 36])  # .12 s increments on the 1.6 s grid
   if abs(T-1.6)>1e-8: raise ValueError('Stop-space profile requires T=1.6')
   speeds = np.linalg.norm(vel[anchors], axis=1)
   span = np.maximum(.5, speeds / 2.)
   u = np.linspace(0., 1., 25)[None, :, None]
   h = span[:, None, None]
   # Cubic Hermite velocity from (v,a) to (0,0), integrated for position.
   stop_pos = (pos[anchors,None,:] + h*vel[anchors,None,:]*(u-u**3+.5*u**4)
               + h**2*acc[anchors,None,:]*(.5*u**2-2*u**3/3+.25*u**4))
   v_bound = speeds + span*np.linalg.norm(acc[anchors],axis=1)*4/27
   stop_margin = (world.distance(stop_pos.reshape(-1,3)).reshape(len(anchors),-1)
                  -g.RADIUS-clearance_margin_m-tracking_allowance_m-buffer-(span*v_bound/48)[:,None]).ravel()
   tau = np.arange(1,25)*T/120
   weight = T*tau/6 - T*T*(1-(1-tau/T)**7)/42
   centers = (pos[anchors,None,:] + vel[anchors,None,:]*tau[None,:,None]
              + acc[anchors,None,:]*weight[None,:,None])
   radius = acceleration_limit_mps2*(tau*tau/2-weight)
   reach = (world.distance(centers.reshape(-1,3)).reshape(len(anchors),-1)
            +radius-g.RADIUS-clearance_margin_m-10*T/240-buffer-tracking_allowance_m)
   stop_margin = np.r_[stop_margin,reach.ravel()]
  return np.r_[stop_margin,100-np.sum(vc**2,axis=1),acceleration_limit_mps2**2-np.sum(ac**2,axis=1),world.distance(pos)-g.RADIUS-clearance_margin_m-10*T/120/2-buffer,fr.ravel(),gap-2.5,(4*(gap-2.5)-np.minimum(radial,0)**2 if enforce_braking_distance else np.empty(0)),1.57-np.abs(np.diff(yaw)/np.diff(t)),(c-world.domain[0]-g.RADIUS).ravel(),(world.domain[1]-g.RADIUS-c).ravel()]
 def objective(x):
  c,pos,vel,acc,jerk,R,cam,fr,yaw,gap,radial=states(x);rel=vel-future_velocity;rays=cam[::6,None]+(future[::6]-cam[::6])[:,None]*np.linspace(.03,.97,24)[None,:,None];los=world.tree.query(rays.reshape(-1,3))[0].reshape(-1,24).min(1);deficit=np.maximum(np.minimum(radial,0)**2-2*(gap-2.8),0);near=np.exp(-((gap-3)/3)**2)
  return .01*(20*np.mean(deficit**2)+np.mean((gap-3)**2)+15*(gap[-1]-3)**2+2*np.mean(near*np.sum(rel**2,axis=1))+.003*np.mean(jerk**2)+100*np.mean(np.maximum(.25-los,0)**2)+3*np.mean((pos[:,2]-future[:,2]-.3)**2)+5*near[-1]*np.sum(rel[-1]**2))
 direction=target-p;direction[2]=0;direction/=max(np.linalg.norm(direction),1e-6);end=future[-1]-3*direction;end[2]=target[2]+.3;tt=np.linspace(0,1,8);c=p+tt[:,None]*(end-p);c[:3]=fixed;seeds=[]
 if previous is not None:
  old,oldT,offset=previous;oldp=evaluate(old,oldT,t+offset)[0];free=np.linalg.lstsq(B[:,3:],oldp-B[:,:3]@fixed,rcond=None)[0];seeds.append(free.ravel())
 seeds.append(c[3:].ravel());seeds.extend([seeds[-1]+np.tile(sign*np.array([-direction[1],direction[0],0]),(5,1)).ravel() for sign in [1.,-1.]])
 # Exact terminal target velocity prevents perpetual future drift, while distance remains soft.
 def endpoint_eq(x):return 7/T*(x.reshape(5,3)[-1]-x.reshape(5,3)[-2])-tv
 best=None
 for seed in seeds:
  res=minimize(objective,seed,method='SLSQP',constraints=[{'type':'ineq','fun':inequalities}],options={'maxiter':200,'ftol':1e-7});minimum=float(inequalities(res.x,buffer=0).min());eq=0.;good=minimum>=-1e-5 and eq<1e-6;rank=(good and bool(res.success),good,-objective(res.x) if good else min(minimum,-eq))
  if best is None or rank>best[0]:best=(rank,res,minimum,eq)
  if good and res.success:break
 _,res,minimum,eq=best;c,pos,vel,acc,jerk,R,cam,fr,yaw,gap,radial=states(res.x)
 return c[None],dict(braking_distance_enforced=enforce_braking_distance,initial_braking_slack=float(braking_slack),method='native-horizon soft-terminal Bernstein teacher',feasible=minimum>=-1e-5 and eq<1e-6,solver_success=bool(res.success),constraint_min=minimum,equality_error=eq,solve_s=time.perf_counter()-start),future,t
