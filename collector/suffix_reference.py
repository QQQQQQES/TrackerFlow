"""Replan inside the spatial suffix of the previous expert trajectory after new guides fail."""
import numpy as np
from scipy.interpolate import BPoly
from adaptive_teacher import score_pair
from bounded_fit import bounded_label


def try_suffix(teacher,controls,offset,pva,heading,target,tv,job,solve,fallback):
    if controls is None or offset<=0:return None,{}
    t=teacher.engine.NOM_T
    curve=BPoly(np.asarray(controls)[:,None,:],[0.,teacher.engine.T[-1]])
    start=offset*teacher.DT
    remaining=curve.x[-1]-start
    records={}
    # A smooth time change preserves the splice velocity and acceleration. Full native
    # corridor, solver and both trajectory checks are repeated at the current state.
    def distance(points):return teacher.sim.query(points)+teacher.sim.body_radius
    target100,vel100=[np.stack([np.interp(teacher.engine.T,t,c) for c in q.T],axis=1) for q in (target,tv)]
    for fraction in (1.,.75,.5):
        duration=2.*fraction*remaining
        if duration<=.15:continue
        u=np.clip(t/duration,0,1)
        station=start+duration*(u-u**3+.5*u**4)
        reference=curve(np.minimum(station,curve.x[-1]))
        name=f'continuation_{fraction:g}'
        diagnostics=[]
        result=solve(reference,pva,5.15,job/name,clearance_query=distance,diagnostics=diagnostics,
                     bridge_durations=(.55,1.2))
        if result is None:
            records[name]=dict(reason='corridor_or_solver_failure',diagnostics=diagnostics)
            continue
        model=result[0];grid=np.arange(len(model))*.05
        channels=np.stack([np.interp(teacher.engine.T,grid,col) for col in model[:,:9].T],axis=1)
        raw=channels.reshape(-1,3,3).transpose(2,0,1)
        ctrl,action,fit=bounded_label(raw)
        scores=score_pair(raw,action,target100,vel100,teacher.engine.WORLD.native,heading,
                    body_distance=distance,sight_clearance=teacher.sim.query_visibility,
                    visibility_commit_s=.48,camera_mount=teacher.sim.camera_mount,
                    execution_speed_limit=5.15,gap_bounds=(1.2,7.5))
        records[name]=dict(scores[0],bernstein=scores[1],bernstein_fit_max_m=fit,method='cmpcc')
        fallback.observe(name,(raw,action),target100,vel100,heading,None,scores,fit)
        if fit<=.12 and all(x['accepted'] for x in scores):
            return (ctrl,action,name,scores[1]),records
    return fallback.pick(),records
