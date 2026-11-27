"""One measured camera/body frame for observations and reference-anchored plans.
The observation origin never moves to the virtual reference origin. Reference
p/v/a and measured-minus-reference deviations are explicit, distinct inputs.
"""
import numpy as np
from scipy.spatial.transform import Rotation

def reference_condition(measured_position,measured_velocity,measured_acceleration,quat_xyzw,
                        reference_pva,target_position,target_velocity,*,goal_height_offset_m=None,goal_distance_m=None):
    p,v,a,q,tp,tv=[np.asarray(x,dtype=float) for x in (measured_position,measured_velocity,measured_acceleration,quat_xyzw,target_position,target_velocity)]
    rp,rv,ra=[np.asarray(x,dtype=float) for x in reference_pva]
    if not all(np.isfinite(x).all() for x in (p,v,a,q,tp,tv,rp,rv,ra)):raise ValueError('Nonfinite state')
    if abs(np.linalg.norm(q)-1)>1e-3:raise ValueError('Invalid quaternion')
    R=Rotation.from_quat(q).as_matrix();qb=q[[3,0,1,2]];qb=qb if qb[0]>=0 else -qb
    goal=tp.copy()
    if goal_distance_m is not None:
        direction=tp[:2]-rp[:2];length=np.linalg.norm(direction)
        if length<1e-6:raise ValueError('Degenerate radial range direction')
        goal[:2]-=float(goal_distance_m)*direction/length
    goal[2]=rp[2] if goal_height_offset_m is None else tp[2]+float(goal_height_offset_m);gv=tv.copy()
    if goal_height_offset_m is None:gv[2]=0
    state=np.r_[(rp-p)@R,rv@R,ra@R,np.zeros(3),qb,(goal-p)@R,gv@R,np.zeros(3)].astype(np.float32)
    context=np.r_[(p-rp)@R,(v-rv)@R,(a-ra)@R].astype(np.float32)
    T=1.6;fixed=np.array([state[:3],state[:3]+state[3:6]*T/7,state[:3]+2*state[3:6]*T/7+state[6:9]*T*T/42])
    return dict(state_goal_raw=state,reference_error_body=context,fixed_controls_body=fixed,
                position_world=p.copy(),rotation_world_body=R,goal_world=goal)

def normalize_reference_state(raw,mean,std):
    mean=np.array(mean,dtype=np.float32,copy=True);std=np.array(std,dtype=np.float32,copy=True)
    mean[:3]=0;std[:3]=1.;mean[19:22]=0;std[19:22]=4.
    if np.any(std<=0):raise ValueError('Invalid scales')
    return (np.asarray(raw,dtype=np.float32)-mean)/std
