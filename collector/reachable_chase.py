"""Construct a physically timed 2D standoff guide for an opening gap, then run the native CMPCC."""
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from adaptive_teacher import engine,score_pair


def integrated_basis(times, intervals, dt):
    times=np.asarray(times)[:,None]
    left=np.maximum(0.,times-np.arange(intervals)*dt)
    right=np.maximum(0.,left-dt)
    return (left**3-right**3)/6.,(left**2-right**2)/2.,left-right


def guide(pva,forecast,target_velocity,ray):
    h=20;dt=.1;ts=dt*np.arange(1,h+1)
    P,V,A=integrated_basis(ts,h,dt)
    p,v,a=pva[:,:2]
    free_p=p+ts[:,None]*v+.5*ts[:,None]**2*a
    free_v=v+ts[:,None]*a
    tar=forecast[4::4,:2]; tv=target_velocity[4::4,:2]
    target=tar-3.*ray
    dirs=np.c_[np.cos(np.arange(16)*np.pi/8),np.sin(np.arange(16)*np.pi/8)]
    matrices=[];rhs=[]
    def add(M,b):
        matrices.append(M);rhs.append(np.asarray(b).reshape(-1))
    def slabs(basis,free,limit,normal):
        M=(basis[:,None,:,None]*normal[None,:,None,:]).reshape(h*len(normal),2*h)
        add(np.pad(M,((0,0),(0,6*h))),np.broadcast_to(limit-free@normal.T,(h,len(normal))))
    slabs(P,free_p-tar,7.49*np.cos(np.pi/16),dirs)
    slabs(P,free_p-tar,-1.21,ray[None])
    slabs(V,free_v,5.1*np.cos(np.pi/16),dirs)
    slabs(A,np.broadcast_to(a,(h,2)),6.15*np.cos(np.pi/16),dirs)
    for index,(basis,free) in enumerate(((P,free_p-target),(V,free_v-tv),(np.eye(h),np.zeros((h,2))))):
        M=np.kron(basis,np.eye(2)); ab=np.zeros((2*h,6*h))
        ab[:,2*h*index:2*h*(index+1)]=-np.eye(2*h)
        add(np.c_[M,ab],-free);add(np.c_[-M,ab],free)
    objective=np.r_[np.zeros(2*h),np.ones(2*h),np.full(2*h,.45),np.full(2*h,.012)]
    sol=linprog(objective,A_ub=csr_matrix(np.vstack(matrices)),b_ub=np.concatenate(rhs),
                bounds=[(-16,16)]*(2*h)+[(0,None)]*(6*h),method='highs')
    if not sol.success:return None
    J=sol.x[:2*h].reshape(h,2);time=engine.NOM_T[:,None]
    pos=integrated_basis(engine.NOM_T,h,dt)[0]@J+p+time*v+.5*time**2*a
    return pos


def choose(teacher,pva,forecast,tv,heading,job,solve_reference,height_reference,label_fn,gap_bounds,audit=None):
    ray=forecast[0,:2]-pva[0,:2];gap=np.linalg.norm(ray)
    report={} if audit is None else audit
    report['stage']='activation'
    if gap<2.7:return None
    ray/=gap
    if (tv[0,:2]-pva[1,:2])@ray<=.25:return None
    xy=guide(pva,forecast,tv,ray)
    report['stage']='reachable_lp'
    if xy is None:return None
    reference=np.c_[xy,height_reference(xy,pva[0,2])]
    sim=teacher.sim
    def distance(points):return sim.query(points)+sim.body_radius
    diagnostics=[]
    report.update(stage='corridor_or_qp',diagnostics=diagnostics)
    solved=solve_reference(reference,pva,5.15,Path(job)/'reachable_chase',clearance_query=distance,diagnostics=diagnostics,
                           bridge_durations=(.55,1.2))
    if solved is None:return None
    grid=np.arange(len(solved[0]))*.05
    samples=np.stack([np.interp(engine.T,grid,c) for c in solved[0][:,:9].T],axis=1)
    planned=samples.reshape(-1,3,3).transpose(2,0,1)
    ctrl,curve,fit=label_fn(planned)
    report.update(stage='position_fit',fit=float(fit))
    if fit>.12:return None
    tar,velocity=[np.stack([np.interp(engine.T,engine.NOM_T,col) for col in x.T],axis=1) for x in (forecast,tv)]
    qs=score_pair(planned,curve,tar,velocity,engine.WORLD.native,heading,body_distance=distance,
       sight_clearance=sim.query_visibility,visibility_commit_s=.48,camera_mount=sim.camera_mount,
       execution_speed_limit=5.15,gap_bounds=gap_bounds)
    report.update(stage='postsolve',raw=qs[0],reconstructed=qs[1])
    if all(q['accepted'] for q in qs):
        report['stage']='accepted'
        return ctrl,curve,'cmpcc_reachable_chase',qs[1],forecast
    return None
