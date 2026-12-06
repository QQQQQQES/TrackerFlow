"""V3 reference shaping. All original corridor, state and clearance tests still apply."""
import numpy as np
from scipy.interpolate import BPoly
from env_support import LOW_XY, HIGH_XY

PULSE_YAW_LIMIT_RADPS = 1.2524


def fence_curve(curve, pva):
    """Blend only the offending horizontal axes towards a C2 stop, preserving anchor P/V/A."""
    lower, upper = LOW_XY + .1, HIGH_XY - .1
    coeff = curve.c.copy()
    horizon = curve.x[-1]
    # A quintic braking reference matches the anchor derivatives and finishes at rest.
    endpoint = pva[0] + .4*pva[1] + .04*pva[2]
    stop = BPoly.from_derivatives([0., horizon], [pva, [endpoint, np.zeros(3), np.zeros(3)]])
    derivatives = np.stack([stop(curve.x, nu=i) for i in range(3)], axis=1)
    baseline = BPoly.from_derivatives(curve.x, derivatives).c
    for axis in (0, 1):
        guide = coeff[:,:,axis]
        lo, hi = lower[axis]+1e-6, upper[axis]-1e-6
        if guide.min() >= lo and guide.max() <= hi:
            continue
        rest = baseline[:,:,axis]
        if rest.min() < lo or rest.max() > hi:
            return None
        delta = guide-rest
        alpha = 1.
        above, below = guide>hi, guide<lo
        if np.any(above):
            alpha = min(alpha,float(np.min((hi-rest[above])/delta[above])))
        if np.any(below):
            alpha = min(alpha,float(np.min((lo-rest[below])/delta[below])))
        coeff[:,:,axis] = rest + alpha*delta
    return BPoly(coeff,curve.x)


def handover_heading(heading, rate, desired, dt, target_limit=1.08):
    """Continue the final perturbation command, then slew back towards the line of sight."""
    error=(desired-heading+np.pi)%(2*np.pi)-np.pi
    target_rate=np.clip(2.8*error,-target_limit,target_limit)
    rate+=np.clip(target_rate-rate,-6.*dt,6.*dt)
    return heading+rate*dt,rate

def steer_actor_inward(start_xy, speeds, scripted_heading, warm, dt, margin=8.):
    """Turn at a bounded rate towards the interior; never teleport the actor."""
    angles=scripted_heading.copy()
    pos=start_xy.copy()
    center=(LOW_XY+HIGH_XY)*.5
    speed_vectors=np.column_stack((np.cos(angles),np.sin(angles)))*speeds[:,None]
    active=np.zeros(len(speeds),bool)
    avoiding=False
    for k in range(warm+1,len(speeds)):
        previous=angles[k-1]
        direction=np.array([np.cos(previous),np.sin(previous)])
        low=pos-LOW_XY
        high=HIGH_XY-pos
        if np.min(np.r_[low,high])>margin+.75:
            avoiding=False
        if np.any(((low<=margin)&(direction<0)) | ((high<=margin)&(direction>0))):
            avoiding=True
        desired=np.arctan2(*(center-pos)[::-1]) if avoiding else scripted_heading[k]
        delta=(desired-previous+np.pi)%(2*np.pi)-np.pi
        angles[k]=previous+np.clip(delta,-1.05*dt,1.05*dt)
        speed_vectors[k]=speeds[k]*np.array([np.cos(angles[k]),np.sin(angles[k])])
        pos+=.5*dt*(speed_vectors[k-1]+speed_vectors[k])
        active[k]=avoiding
    return angles,active


def relative_height(distance):
    return np.clip(.22*np.asarray(distance),.35,1.)


def guarded_yaw_pulse(initial_command, prefix, state, yaw, event, dynamics, pulse_command, dt, recoverable=False, handback_test=None):
    """Select an input using deterministic motor-state replay; never edit the measured attitude."""
    trials=[]
    request=float(event['delta_yaw_rad'])
    velocity_trial=not request and recoverable
    normals=np.array([(x,y,z) for x in (0,1) for y in (-1,0,1) for z in (-1,0,1)
              if not (x==0 and (y<0 or (y==0 and z<=0)))],float)
    normals/=np.linalg.norm(normals,axis=1)[:,None]
    slab=6.3/np.sqrt(1+(np.sqrt(2)-1)**2+(np.sqrt(3)-np.sqrt(2))**2)
    for scale in ((1.,.9,.8,.7,.6,.5,.4,.3,.2,.1) if request or velocity_trial else (1.,)):
        probe=dict(event,delta_yaw_rad=scale*request)
        if velocity_trial:probe['delta_v_world']=scale*np.asarray(event['delta_v_world'])
        prev=state
        peak=0.
        peak_accel=0.
        with dynamics(initial_command) as step:
            for command in prefix:restored=step(command)
            np.testing.assert_allclose(restored,state,rtol=0,atol=1e-9)
            for k in range(event['begin_tick'],event['end_tick']):
                nxt=step(pulse_command(state,yaw,probe,k))
                rates=measured_yaw_rates(prev,nxt,dt)
                peak=max(peak,*map(abs,rates))
                peak_accel=max(peak_accel,float(np.linalg.norm(nxt[6:9])))
                prev=nxt
        end_support=float(np.max(abs(normals@prev[6:9])))
        trials.append(dict(scale=scale,peak_radps=peak,peak_acceleration=peak_accel,end_accel_support=end_support))
        if peak<=PULSE_YAW_LIMIT_RADPS and (not recoverable or (peak_accel<=7. and end_support<=slab)):
            if velocity_trial and handback_test is not None:
                trials[-1]['handover_feasible']=bool(handback_test(prev))
                if not trials[-1]['handover_feasible']:
                    continue
            if velocity_trial:
                event['requested_delta_v_world']=np.asarray(event['delta_v_world']).copy()
                event['requested_delta_v_flu']=np.asarray(event['delta_v_flu']).copy()
                event['delta_v_world']=probe['delta_v_world']
                event['delta_v_flu']=scale*np.asarray(event['delta_v_flu'])
            return probe['delta_yaw_rad'],trials
    return None,trials


def measured_yaw_rates(before,after,dt):
    from scipy.spatial.transform import Rotation
    old,new=Rotation.from_quat(before[9:13]),Rotation.from_quat(after[9:13])
    f0,f1=old.as_matrix()[:,0],new.as_matrix()[:,0]
    delta=np.arctan2(f1[1],f1[0])-np.arctan2(f0[1],f0[0])
    return ((delta+np.pi)%(2*np.pi)-np.pi)/dt,(old.inv()*new).as_rotvec()[2]/dt
