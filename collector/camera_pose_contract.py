"""Measured rigid camera mount and shared ROS FLU planning/rendering geometry."""
import numpy as np
from scipy.spatial.transform import Rotation
UNITY_FROM_ROS=np.array([[0,-1,0],[0,0,1],[1,0,0]],float)
CAMERA_TRANSLATION_BODY=np.array([.16,0,0])
VFOV_DEG=60.;ASPECT=16/9

def initial_state_from_snapshot(row):
    # Label schema: camera position, ROS quaternion wxyz, torso position.
    r=Rotation.from_quat(np.asarray(row)[[4,5,6,3]])
    R=r.as_matrix();z=R[:,2]
    if z[2]<=.5:raise ValueError('snapshot tilt outside this probe domain')
    body=np.asarray(row[:3])-R@CAMERA_TRANSLATION_BODY
    # One physically compatible acceleration, chosen with zero vertical acceleration.
    # Orientation fixes force direction, not force magnitude; this is a sampling choice.
    acceleration=9.81*z/z[2]-[0,0,9.81]
    heading=R[:,0]-z*R[2,0]/z[2]
    return body,acceleration,float(np.arctan2(heading[1],heading[0])),r

def camera_states(position,acceleration,target,t,heading0,margin_deg=3.,heading_rate0=0.):
    position=np.asarray(position);target=np.asarray(target);t=np.asarray(t)
    want=np.arctan2(target[:,1]-position[:,1],target[:,0]-position[:,0])
    delta=(want-heading0+np.pi)%(2*np.pi)-np.pi
    # Preserves initial heading with zero initial yaw rate, and approaches look-at.
    decay=np.exp(-(t/.7)**2)
    yaw=heading0+heading_rate0*t*decay+(1-decay)*delta
    force=np.asarray(acceleration)+[0,0,9.81];z=force/np.linalg.norm(force,axis=1)[:,None]
    h=np.c_[np.cos(yaw),np.sin(yaw),np.zeros(len(yaw))];y=np.cross(z,h);y/=np.linalg.norm(y,axis=1)[:,None];x=np.cross(y,z);R=np.stack([x,y,z],axis=2)
    camera=position+np.einsum('nij,j->ni',R,CAMERA_TRANSLATION_BODY)
    local=np.einsum('nji,nj->ni',R,target-camera) # FLU: forward, left, up
    halfv=np.deg2rad(VFOV_DEG/2-margin_deg);halfh=np.arctan(np.tan(np.deg2rad(VFOV_DEG/2))*ASPECT)-np.deg2rad(margin_deg)
    depth=local[:,0]
    frustum=np.c_[depth-.5,depth*np.tan(halfh)-np.abs(local[:,1]),depth*np.tan(halfv)-np.abs(local[:,2])]
    return R,camera,frustum,yaw
