"""Local horizontal reference repair. Only propose curves; native corridor and QP still decide."""
from math import comb
import numpy as np
from scipy.interpolate import BPoly
from env_support import LOW_XY,HIGH_XY


class ClearanceProjection:
    def __init__(self):
        self.blocked={}
        self.stats={'blocked_shapes':0,'tested':0,'dense_pass':0}

    def record(self, name, curve, radius):
        profile=np.asarray(radius)
        if profile[0]<.79:
            return
        # Keep the best near-feasible splice per candidate. No mutable solver state is shared.
        key=(round(float(profile.min()),3),-float(np.mean(np.maximum(.85-profile,0))))
        if name not in self.blocked or self.blocked[name][0]<key:
            self.blocked[name]=(key,curve,profile.copy())
        self.stats['blocked_shapes']+=1

    def projected(self, teacher, pva, target, distance):
        grid=teacher.engine.NOM_T
        # Reuse existing guides including both sides and braking. Diversify the base paths.
        bases=[]
        for name,(key,curve,r) in sorted(self.blocked.items(),key=lambda x:x[1][0],reverse=True):
            xyz=curve(grid)
            if any(np.max(np.linalg.norm(xyz-old[1],axis=1))<.35 for old in bases):
                continue
            bases.append((name,xyz,curve,r))
            if len(bases)>=4:break
        out=[]
        for name,xyz,curve,r in bases:
            worst=int(r.argmin());point=xyz[worst]
            angles=np.arange(16)*np.pi/8
            compass=np.c_[np.cos(angles),np.sin(angles),np.zeros(16)]
            probes=(point+np.array([.12,.45,1.0])[:,None,None]*compass).reshape(-1,3)
            sampled=distance(probes).reshape(3,16)
            normal=compass[np.argmax(np.sum(sampled*np.array([1.,.7,.3])[:,None],axis=0))]
            tangent=np.array([-normal[1],normal[0],0.])
            ray=target[0,:2]-pva[0,:2]
            left=np.r_[-ray[1],ray[0],0.]/max(1e-8,np.linalg.norm(ray))
            dirs=np.stack([normal,normal*.5+tangent*.866,normal*.5-tangent*.866,tangent,-tangent,left,-left])
            shapes=[]
            for finish in sorted(set([.50,1.,1.6,2.,float(np.clip(grid[worst],.28,2.))])):
                u=np.clip(grid/finish,0,1)
                shape=u**3*(10+u*(-15+6*u))
                for width in (.08,.22,.50,1.,1.65,2.5,3.2):
                    for direction in dirs:
                        shifts=width*shape[:,None]*direction
                        if np.min(xyz+shifts- np.r_[LOW_XY+.1,-1e8])<0 or np.min(np.r_[HIGH_XY-.1,1e8]-(xyz+shifts))<0:continue
                        shapes.append((width,finish,direction))
            if not shapes:continue
            ids=np.unique(np.r_[np.arange(0,len(grid),5),np.flatnonzero(r<.85),len(grid)-1])
            widths=np.array([v[0] for v in shapes]);finishes=np.array([v[1] for v in shapes])
            directions=np.array([v[2] for v in shapes])
            u=np.clip(grid[ids][None,:]/finishes[:,None],0,1)
            blend=u**3*(10+u*(-15+6*u))
            path=xyz[ids][None]+(widths[:,None]*blend)[:,:,None]*directions[:,None]
            native=np.concatenate([distance(batch) for batch in np.array_split(path.reshape(-1,3),1+path.size//(3*400))])
            minrad=native.reshape(len(shapes),-1).min(axis=1)
            # Prefer inexpensive curvature and extra clearance without changing the .79 hard prefilter.
            cost=widths+.22*widths/(finishes**2)+3*np.maximum(.99-minrad,0)**2
            # Favor pushes whose reference stays close to the solver's dynamic envelope.
            # Keep every geometrically eligible shape available to the native solver.
            timing=finishes[:,None]
            u_dense=np.clip(grid[None,:]/timing,0.,1.)
            shift_velocity=30*u_dense**2*(1-u_dense)**2/timing
            shift_accel=60*u_dense*(1-u_dense)*(1-2*u_dense)/timing**2
            offsets=widths[:,None]*directions
            v=curve(grid,nu=1)[None]+shift_velocity[:,:,None]*offsets[:,None]
            a=curve(grid,nu=2)[None]+shift_accel[:,:,None]*offsets[:,None]
            speed_excess=np.maximum(np.linalg.norm(v,axis=2).max(axis=1)-5.15,0.)
            accel_excess=np.maximum(np.linalg.norm(a,axis=2).max(axis=1)-6.3,0.)
            cost+=speed_excess**2+accel_excess**2
            blend_dense=u_dense**3*(10+u_dense*(-15+6*u_dense))
            gap=np.linalg.norm(
                xyz[None,:,:2]+blend_dense[:,:,None]*offsets[:,None,:2]-target[None,:,:2],
                axis=2,
            )
            near_excess=np.maximum(1.2-gap.min(axis=1),0.)
            far_excess=np.maximum(gap.max(axis=1)-7.5,0.)
            cost+=4*(near_excess**2+far_excess**2)
            valid=np.flatnonzero(minrad>=.79)
            witnesses=[]
            for j in valid[np.argsort(cost[valid])]:
                width,finish,direction=shapes[j]
                vec=width*direction
                if any(np.linalg.norm(vec-v)<.24 and abs(finish-t)<.4 for v,t in witnesses):continue
                nodes=np.unique(np.r_[curve.x,finish]);u=np.clip(nodes/finish,0,1)
                bump=u**3*(10+u*(-15+6*u))
                db=30*u*u*(1-u)**2/finish
                ddb=60*u*(1-u)*(1-2*u)/(finish*finish)
                derivatives=np.stack([curve(nodes,nu=k)+val[:,None]*vec for k,val in enumerate((bump,db,ddb))],axis=1)
                proposal=BPoly.from_derivatives(nodes,derivatives)
                q=proposal(grid)
                self.stats['tested']+=1
                if not teacher.engine.inside(q[:,:2],.1) or distance(q).min()<.79:continue
                self.stats['dense_pass']+=1
                witnesses.append((vec,finish))
                out.append((float(cost[j]),f'push_{name}_{j}',proposal,q))
                if len(witnesses)>=4:break
        return sorted(out,key=lambda x:x[0])


def try_projection(teacher,pva,yaw,target,tv,job,solve,fallback,projection):
    from adaptive_teacher import score_pair
    from bounded_fit import bounded_label
    def distance(points):
        return teacher.sim.query(points)+teacher.sim.body_radius
    target100,velocity100=[np.stack([np.interp(teacher.engine.T,teacher.engine.NOM_T,c) for c in a.T],axis=1) for a in (target,tv)]
    records={};best=None
    for _,name,proposal,q in projection.projected(teacher,pva,target,distance):
        diag=[]
        ret=solve(q,pva,5.15,job/name,clearance_query=distance,diagnostics=diag,prepared_curve=proposal,bridge_durations=(2.,))
        if ret is None:
            records[name]=dict(reason='corridor_or_solver_failure',diagnostics=diag)
            continue
        nodes=ret[0]; tt=np.arange(len(nodes))*.05
        sampled=np.stack([np.interp(teacher.engine.T,tt,col) for col in nodes[:,:9].T],axis=1)
        raw=sampled.reshape(-1,3,3).transpose(2,0,1)
        ctrl,action,fit=bounded_label(raw)
        scores=score_pair(raw,action,target100,velocity100,teacher.engine.WORLD.native,yaw,body_distance=distance,
                  sight_clearance=teacher.sim.query_visibility,visibility_commit_s=.48,camera_mount=teacher.sim.camera_mount,
                  execution_speed_limit=5.15,gap_bounds=(1.2,7.5))
        records[name]=dict(scores[0],bernstein=scores[1],bernstein_fit_max_m=fit,method='cmpcc')
        fallback.observe(name,(raw,action),target100,velocity100,yaw,None,scores,fit)
        if fit<=.12 and all(s['accepted'] for s in scores):
            if best is None or scores[1]['cost']<best[0]:
                best=(scores[1]['cost'],ctrl,action,name,scores[1])
    return (best[1:] if best is not None else fallback.pick()),records
