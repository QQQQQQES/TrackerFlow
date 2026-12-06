"""Native-clearance reference alternatives for a failed CMPCC decision.
No proposal is executed without a new CMPCC solve, curve fit and native admission.
"""
from math import comb
import numpy as np

from bounded_fit import bounded_label
from env_support import LOW_XY,HIGH_XY


def proposals(pva,target,tv,teacher,height,clearance,limit=12):
    t=teacher.engine.NOM_T
    H=t[-1]
    u=t/H
    basis=lambda n:np.column_stack([comb(n,k)*u**k*(1-u)**(n-k) for k in range(n+1)])
    pos,vel,acc=pva
    ray=target[0,:2]-pos[:2]
    ray/=max(1e-8,np.linalg.norm(ray))
    side=np.array([-ray[1],ray[0]])
    # Quintics match anchor P/V/A exactly. Vary endpoint azimuth, closing speed and
    # terminal standoff. Carry vertical reference and test native geometry in world coordinates.
    xy_terminal=target[-1,:2]
    height_goal=float(height(np.repeat(pos[None,:2],len(t),axis=0),pos[2])[-1])
    curves=[];keys=[]
    for degrees in (0,-30,30,-60,60,-90,90):
        direction=np.cos(np.deg2rad(degrees))*ray+np.sin(np.deg2rad(degrees))*side
        for distance in (2.7,3.5,5.):
            goal=xy_terminal-distance*direction
            drift=pos[:2]+H*.5*(vel[:2]+tv[-1,:2])
            for progress in (.55,1.):
                xy=drift+progress*(goal-drift)
                for speed in (.4,1.):
                    for dz in (0.,.45,-.35):
                        end=np.r_[xy,height_goal+dz]
                        ev=np.r_[speed*tv[-1,:2],0.]
                        c=np.stack([pos,pos+vel*H/5,pos+2*vel*H/5+acc*H**2/20,
                                    end-2*ev*H/5,end-ev*H/5,end])
                        curves.append(c);keys.append(f'gap{distance:g}_angle{degrees}_gain{progress}_speed{speed}_z{dz}')
    # Reachable velocity endpoints also cover a target accelerating away faster
    # than the aircraft can reach a particular geometric standoff in two seconds.
    chase=target[-1,:2]-pos[:2]
    chase/=max(1e-8,np.linalg.norm(chase))
    lateral=np.array([-chase[1],chase[0]])
    for turn in (0,-20,20,-40,40):
        angle=np.deg2rad(turn)
        direction=np.cos(angle)*chase+np.sin(angle)*lateral
        for terminal_speed in (2.5,3.8,4.8):
            ev=np.r_[terminal_speed*direction,0.]
            for fraction in (.45,.60,.72):
                end=pos+H*((1.-fraction)*vel+fraction*ev)
                end[2]=height_goal
                curves.append(np.stack([pos,pos+vel*H/5,pos+2*vel*H/5+acc*H**2/20,
                                        end-2*ev*H/5,end-ev*H/5,end]))
                keys.append(f'arc{turn}_v{terminal_speed}_advance{fraction}')
    # Braking/side-stepping near an obstructed start, even if the far follow point is unreachable.
    for coast in (.28,.55,.85,1.15):
        for shift in (0.,-.65,.65,-1.35,1.35,-2.,2.):
            for dz in (0.,.5,-.3):
                end=np.r_[pos[:2]+coast*vel[:2]+shift*side,height_goal+dz]
                ev=.15*vel
                curves.append(np.stack([pos,pos+vel*H/5,pos+2*vel*H/5+acc*H**2/20,
                                    end-2*ev*H/5,end-ev*H/5,end]))
                keys.append(f'brake{coast}_side{shift}_z{dz}')
    c=np.array(curves)
    P=np.einsum('tk,nkj->ntj',basis(5),c)
    V=np.einsum('tk,nkj->ntj',basis(4),np.diff(c,axis=1)*5/H)
    A=np.einsum('tk,nkj->ntj',basis(3),np.diff(c,n=2,axis=1)*20/H**2)
    gap=np.linalg.norm(P[:,:,:2]-target[None,:,:2],axis=2)
    speed=np.linalg.norm(V,axis=2)
    accel=np.linalg.norm(A,axis=2)
    scored=t<=teacher.engine.T[-1]+1e-9
    valid=((gap[:,scored].min(1)>=1.2)&(gap[:,scored].max(1)<=7.5)&(speed[:,scored].max(1)<=5.15)&(accel[:,scored].max(1)<=6.8)
           &((P[:,:,:2]>=LOW_XY+.1)&(P[:,:,:2]<=HIGH_XY-.1)).all(axis=(1,2)))
    ids=np.flatnonzero(valid)
    if not len(ids):
        if not (((gap[:,scored].min(1)>=1.2)&(gap[:,scored].max(1)<=7.5))).any():
            return [],'reference_gap_envelope'
        return [],'reference_dynamics_or_map'
    # Cheap native centerline preflight, followed by the solver's unchanged dense box_fit().
    coarse=P[ids,::5].reshape(-1,3)
    radii=np.concatenate([clearance(chunk) for chunk in np.array_split(coarse,1+len(coarse)//400)])
    radius=radii.reshape(len(ids),-1).min(1)
    cost=2*(gap[ids,-1]-3.)**2+np.mean((gap[ids]-3.)**2,axis=1)+.3*np.sum((V[ids,-1,:2]-tv[-1,:2])**2,axis=1)
    cost+=.09*accel[ids].max(1)**2+4.*np.maximum(1.2-radius,0.)**2
    order=np.argsort(cost)
    picks=[]
    for j in order:
        if radius[j]<.79:continue
        i=ids[j]
        # Spatially similar rows should not consume the entire fallback budget.
        if any(np.linalg.norm(P[i,::10]-P[k,::10],axis=1).max()<.30 for k in picks):continue
        picks.append(i)
        if limit and len(picks)==limit:break
    return [('native_'+keys[i],P[i]) for i in picks],'clearance_prefilter'


def try_references(teacher,pva,yaw,target,tv,output,solve,height,fb,*,remaining=False):
    from adaptive_teacher import score_pair
    target100,vel100=[np.stack([np.interp(teacher.engine.T,teacher.engine.NOM_T,col) for col in m.T],axis=1)
                      for m in (target,tv)]
    def distance(points):
        return teacher.sim.query(points)+teacher.sim.body_radius
    records={}
    alternatives,cause=proposals(pva,target,tv,teacher,height,distance,limit=None if remaining else 12)
    if remaining:
        alternatives=alternatives[12:]
        if not alternatives:return None,{}
    if not alternatives:
        return None,{'native_search':dict(reason='native_lattice_empty',diagnostics=[{'failure':cause,'stage':cause}])}
    best=None
    for name,reference in alternatives:
        diag=[]
        result=solve(reference,pva,5.15,output/name,clearance_query=distance,diagnostics=diag)
        if result is None:
            records[name]=dict(reason='corridor_or_solver_failure',diagnostics=diag)
            continue
        model=result[0];grid=np.arange(len(model))*.05
        values=np.stack([np.interp(teacher.engine.T,grid,col) for col in model[:,:9].T],axis=1)
        raw=values.reshape(-1,3,3).transpose(2,0,1)
        ctrl,cmd,fit=bounded_label(raw)
        scores=score_pair(raw,cmd,target100,vel100,teacher.engine.WORLD.native,yaw,
                   body_distance=distance,sight_clearance=teacher.sim.query_visibility,
                   visibility_commit_s=.48,camera_mount=teacher.sim.camera_mount,
                   execution_speed_limit=5.15,gap_bounds=(1.2,7.5))
        records[name]=dict(scores[0],bernstein=scores[1],bernstein_fit_max_m=fit,method='cmpcc')
        fb.observe(name,(raw,cmd),target100,vel100,yaw,None,scores,fit)
        if fit<=.12 and all(q['accepted'] for q in scores):
            if best is None or scores[1]['cost']<best[0]:
                best=scores[1]['cost'],ctrl,cmd,name,scores[1]
            if scores[1]['predicted_visible_fraction']==1. and abs(scores[1]['gap_end_m']-3.)<.25:break
    return (None if best is None else best[1:]),records
