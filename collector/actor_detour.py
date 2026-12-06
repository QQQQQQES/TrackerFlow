"""Native-geometry lateral lattice for a seeded actor centreline on forest terrain."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline
from env_support import LOW_XY,HIGH_XY


def route_around_trees(route,warm,dt,ground,clearance):
    feet,vel,heading,arc,modes,segment=route
    before=float(clearance(feet[::5]+[0.,0.,.95]).min())
    audit=dict(before_probe_m=before,repaired=False)
    if before>=-.1:
        return route,audit
    run=arc[warm:]-arc[warm]
    distance,ix=np.unique(run,return_index=True)
    if len(distance)<2 or distance[-1]<.3:
        return route,audit
    station=np.linspace(0.,distance[-1],max(3,int(np.ceil(distance[-1]/.28))+1))
    center=np.stack([np.interp(station,distance,feet[warm+ix,i]) for i in (0,1)],axis=1)
    tangent=np.gradient(center,station,axis=0)
    tangent/=np.maximum(1e-8,np.linalg.norm(tangent,axis=1,keepdims=True))
    side=np.c_[-tangent[:,1],tangent[:,0]]
    offset=np.arange(-30,31)*.15
    points=center[:,None]+side[:,None]*offset[None,:,None]
    xy=points.reshape(-1,2)
    hint=np.interp(station,distance,feet[warm+ix,2])+4.
    floors=ground(np.c_[xy,np.repeat(hint,len(offset))])
    free=clearance(np.c_[xy,floors+.95]).reshape(points.shape[:2])+.33
    in_map=((points>=LOW_XY+.15)&(points<=HIGH_XY-.15)).all(axis=2)
    # Optimize offset, slope and slope changes. Starting position and tangent are fixed.
    for reserve in (.54,.72,.40):
        feasible=(free>=reserve)&in_map
        weights=.025*offset[None,:]**2+.3*np.maximum(.9-free,0.)**2
        jumps=np.arange(-2,3)
        scores=np.full((len(offset),len(jumps)),np.inf)
        zero=len(offset)//2
        scores[zero,2]=0.
        parents=np.full((len(station),len(offset),len(jumps)),-1,np.int8)
        for i in range(1,len(station)):
            new=np.full_like(scores,np.inf)
            for j,ds in enumerate(jumps):
                if i==1 and ds:continue
                dest=np.arange(max(0,ds),min(len(offset),len(offset)+ds))
                cost=scores[dest-ds]+.7*(jumps-ds)**2
                prev=np.argmin(cost,axis=1)
                new[dest,j]=cost[np.arange(len(dest)),prev]+.24*ds**2+weights[i,dest]
                parents[i,dest,j]=prev
            new[~feasible[i]]=np.inf
            scores=new
        if not np.isfinite(scores).any():
            continue
        o,j=np.unravel_index(np.argmin(scores),scores.shape)
        path=np.empty(len(station))
        for i in range(len(station)-1,0,-1):
            path[i]=offset[o]
            prev=parents[i,o,j]
            o,j=o-jumps[j],prev
        path[0]=0.
        for sigma in (3.,1.5,.7):
            lateral=gaussian_filter1d(path,sigma,mode='nearest')
            lateral[:2]=0.
            adjusted=center+side*lateral[:,None]
            spline=CubicSpline(station,adjusted,bc_type=((1,tangent[0]),(2,[0.,0.])))
            # Traverse detours at the scripted speed, including the original stop periods.
            dense=np.linspace(0.,station[-1],max(40,int(station[-1]/.025)+1))
            curve=spline(dense)
            length=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(curve,axis=0),axis=1))]
            first=spline(dense,1);second=spline(dense,2)
            curvature=abs(first[:,0]*second[:,1]-first[:,1]*second[:,0])/np.maximum(np.linalg.norm(first,axis=1)**3,1e-8)
            allowed=np.minimum(4.,1.0/np.maximum(curvature,1e-8))
            for idx in range(len(allowed)-2,-1,-1):
                allowed[idx]=min(allowed[idx],np.sqrt(allowed[idx+1]**2+2*2.*(length[idx+1]-length[idx])))
            requested=np.linalg.norm(vel[warm:,:2],axis=1)
            actual_speed=np.zeros_like(requested);actual_speed[0]=requested[0]
            progress=np.zeros_like(requested)
            for idx in range(1,len(progress)):
                look=progress[idx-1]+actual_speed[idx-1]*dt
                limit=np.interp(look,length,allowed)
                actual_speed[idx]=min(requested[idx],limit,actual_speed[idx-1]+2.*dt)
                progress[idx]=progress[idx-1]+.5*dt*(actual_speed[idx-1]+actual_speed[idx])
            param=np.interp(progress,length,dense)
            deriv=spline(param,1)
            deriv/=np.maximum(1e-8,np.linalg.norm(deriv,axis=1,keepdims=True))
            revised=feet.copy()
            revised[warm:,:2]=spline(param)+np.maximum(0,progress-length[-1])[:,None]*deriv
            if not ((revised[warm:,:2]>=LOW_XY+.1)&(revised[warm:,:2]<=HIGH_XY-.1)).all():continue
            ids=np.unique(np.r_[np.arange(0,len(feet),5),len(feet)-1])
            actual_ground=ground(np.c_[revised[ids,:2],feet[ids,2]+4.])
            revised[:,2]=np.interp(np.arange(len(feet)),ids,actual_ground)
            check=float(clearance(revised[ids]+[0.,0.,.95]).min())
            if check<-.1:continue
            new_vel=vel.copy()
            new_vel[warm:,:2]=deriv*actual_speed[:,None]
            new_heading=heading.copy()
            new_heading[warm:]=np.unwrap(np.arctan2(deriv[:,1],deriv[:,0]))
            changed=np.linalg.norm(revised[:,:2]-feet[:,:2],axis=1)>.05
            new_modes=[m+'+DETOUR' if d else m for m,d in zip(modes,changed)]
            new_seg=segment+np.cumsum(np.r_[0,changed[1:]!=changed[:-1]])
            new_arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(revised[:,:2],axis=0),axis=1))]
            audit.update(repaired=True,after_probe_m=check,lattice_clearance=reserve,
                         max_lateral_offset_m=float(abs(lateral).max()),
                         max_speed_reduction_mps=float(np.max(requested-actual_speed)),
                         max_heading_rate=float(np.max(abs(np.diff(new_heading[warm:])))/dt))
            return (revised,new_vel,new_heading,new_arc,new_modes,new_seg),audit
    return route,audit
