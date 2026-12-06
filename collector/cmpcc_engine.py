"""Build a static corridor and solve a short official CMPCC trajectory."""
import os,shutil,subprocess
from pathlib import Path
import numpy as np
from scipy.interpolate import BPoly, CubicSpline
import yaml

from env_support import WORLD,inside,drive

ROOT=Path(__file__).resolve().parent
REPO_ROOT=ROOT.parent
SHARED=REPO_ROOT/'simulation'/'cmpcc_solver'
SOLVER=Path(os.environ.get('TF_V3_SOLVER_BINARY', str(REPO_ROOT/'assets'/'bin'/'cmpcc_finite_solver')))
DT=.01
T=np.arange(161)*DT
NOM_T=np.linspace(0,2.,81)
NODES=np.linspace(0,2.,6)
GUARD=.33+.45
PLANES=np.r_[np.eye(3),-np.eye(3)]
ENV_BASE=dict(os.environ)
SETTINGS=yaml.safe_load((SHARED/'config/mpcParameters.yaml').read_text())


def box_fit(points, radius_estimate):
    """Select a covering sequence of conservatively sized AABBs."""
    if radius_estimate.min()<.79:
        return None
    half=np.clip((radius_estimate-GUARD-.012)/np.sqrt(3),.024,.64)
    # Cover adjacent segments at 25 ms spacing with midpoint samples.
    i=0
    keep=[i]
    while i<len(points)-1:
        look=np.max(abs(points[i+1:]-points[i]),axis=1)
        run=np.flatnonzero(look>.74*half[i])
        j=i+int(run[0])+1 if len(run) else len(points)-1
        j=min(len(points)-1,max(i+1,j-1))
        keep.append(j)
        i=j
    centers=points[keep]
    widths=half[keep]
    distance=np.max(abs(points[:,None]-centers[None]),axis=2)
    if (widths[None]-distance).max(1).min()<0:
        return None
    return centers,widths


def write_job_config(job, curve, world_origin, boxes, speed):
    pkg=job/'cmpcc'
    cfg=pkg/'config'
    cfg.mkdir(parents=True,exist_ok=True)
    if not (pkg/'package.xml').is_file():
        shutil.copyfile(SHARED/'config'/'package.xml',pkg/'package.xml')
    span=np.diff(curve.x)
    n=len(span)
    k=8
    controls=curve.c.transpose(1,0,2).reshape(-1,3)-world_origin
    time=np.arange(1,k+1)/k*span[:,None]
    time_acc=(np.arange(k)+.5)/k*span[:,None]
    traj=dict(num_segment=n,K=[k]*n,K_max=k,range=[1.]*n,s_step=1/k,
              coef_x=controls[:,0].tolist(),coef_y=controls[:,1].tolist(),coef_z=controls[:,2].tolist(),
              time=time.ravel().tolist(),time_acc=time_acc.ravel().tolist(),a=[0.]*(n*k),
              b=np.repeat(1./span**2,k+1).tolist(),s=np.tile(np.linspace(0,1,k+1),n).tolist(),
              start_time=dict(secs=0,nsecs=0),final_time=dict(secs=2,nsecs=0))
    (cfg/'traj.yaml').write_text(yaml.safe_dump(traj))
    center,w=boxes
    cv=lambda pts:[dict(zip('xyz',map(float,v))) for v in pts]
    normal=cv(PLANES)
    polygons=[dict(points=cv(p-world_origin+width*PLANES),normals=normal) for p,width in zip(center,w)]
    (cfg/'corridor.yaml').write_text(yaml.safe_dump(dict(polyhedrons=polygons)))
    m={**SETTINGS,'stateUpper':SETTINGS['stateUpper'].copy(),'stateLower':SETTINGS['stateLower'].copy(),
       'inputUpper':SETTINGS['inputUpper'].copy(),'inputLower':SETTINGS['inputLower'].copy()}
    m['stateLower'][10]=.99
    m['stateUpper'][10]=1.
    m['inputLower'][3]=-.5
    m['inputUpper'][3]=.5
    for i in (1,4):
        m['stateLower'][i]=-max(4.,1.25*speed)
        m['stateUpper'][i]=max(4.,1.25*speed)
    return cfg,m


def reference_curve(track, inherited, duration):
    orig=CubicSpline(NOM_T,track,axis=0)
    delta=inherited-np.stack([orig(0,nu=j) for j in range(3)])
    join=BPoly.from_derivatives([0.,duration],[delta,np.zeros((3,3))])
    nodes=np.unique(np.r_[NODES,duration])
    combine=[]
    for i in range(3):
        blend=join(np.minimum(nodes,duration),nu=i)
        combine.append(orig(nodes,nu=i)+blend)
    return BPoly.from_derivatives(nodes,np.stack(combine,axis=1))


def solve(track,inherited,speed,job,*,clearance_query=None,diagnostics=None,
          bridge_durations=(2.,1.6), solver_binary=SOLVER, fence=None, blocked_observer=None, prepared_curve=None):
    if clearance_query is None:
        clearance_query = WORLD.native
    world_origin=inherited[0].copy()
    ini=np.r_[np.vstack((inherited[0]-world_origin,inherited[1:])).T.ravel(),0.,1.,0.]
    job.mkdir(parents=True,exist_ok=True)
    initial=job/'initial.txt'
    np.savetxt(initial,ini[None],fmt='%.17g')
    env=dict(ENV_BASE,ROS_PACKAGE_PATH=str(job))
    for duration in bridge_durations:
        curve=prepared_curve if prepared_curve is not None else reference_curve(track,inherited,duration)
        xyz=curve(NOM_T)
        if fence is not None and not inside(xyz[:,:2],.1):
            safe_curve=fence(curve,inherited)
            if safe_curve is not None:
                curve=safe_curve
                xyz=curve(NOM_T)
        if not inside(xyz[:,:2],.1):
            if diagnostics is not None:
                diagnostics.append({'bridge_s':duration,'failure':'outside_map'})
            continue
        clearance = clearance_query(xyz)
        boxes=box_fit(xyz,clearance)
        if boxes is None:
            if blocked_observer is not None and clearance.min()<.79:
                blocked_observer(job.name,curve,clearance)
            if diagnostics is not None:
                k=int(np.argmin(clearance))
                diagnostics.append({'bridge_s':duration,'failure':'corridor','stage':('clearance_prefilter' if clearance[k]<.79 else 'polyhedron_coverage'),
                                    'required_center_clearance_m':.79,'min_clearance_m':float(clearance[k]),
                                    'min_clearance_t_s':float(NOM_T[k]),'point':xyz[k].tolist()})
            continue
        cfg,params=write_job_config(job,curve,world_origin,boxes,speed)
        output=job/'states.txt'
        # The final ten model steps are taken from their last finite-horizon solve.
        for horizon in (10,8):
            params['horizon']=horizon
            (cfg/'mpcParameters.yaml').write_text(yaml.safe_dump(params))
            output.unlink(missing_ok=True)
            log_path = job/f'solver_{horizon}.log'
            with log_path.open('w') as log:
                try:
                    p=subprocess.run([str(solver_binary),str(output),str(initial),'32',str(horizon)],env=env,
                                     stdout=log,stderr=subprocess.STDOUT,timeout=6)
                except subprocess.TimeoutExpired:
                    if diagnostics is not None:
                        diagnostics.append(dict(bridge_s=duration,qp_horizon=horizon,failure='qp_timeout',
                                                timeout_s=6,polyhedra=len(boxes[0])))
                    continue
            if diagnostics is not None:
                diagnostics.append({'bridge_s':duration,'qp_horizon':horizon,'returncode':p.returncode,'polyhedra':len(boxes[0]),
                                    'adjacent_intersect':bool(np.all(abs(np.diff(boxes[0],axis=0))<=(boxes[1][:-1]+boxes[1][1:])[:,None])),
                                    'message':log_path.read_text()[-250:]})
            if p.returncode==0 and output.is_file():
                model=np.loadtxt(output,ndmin=2)
                if model.shape==(33,12) and np.isfinite(model).all():
                    model[:,::3][:,:3]+=world_origin
                    return model,boxes,horizon,duration
    return None


def execute(model, warm, target, yaw):
    tp=np.arange(len(model))*.05
    pva=np.stack([np.interp(T,tp,col) for col in model[:,:9].T],axis=1)
    pva=pva.reshape(-1,3,3).transpose(0,2,1)
    heading=np.empty(len(T))
    for i,rel in enumerate(target-pva[:,0]):
        error=(np.arctan2(rel[1],rel[0])-yaw+np.pi)%(2*np.pi)-np.pi
        yaw+=np.clip(error,-.012,.012)
        heading[i]=yaw
    refs=np.c_[pva.reshape(-1,9),heading]
    state=drive([*warm,*refs[:-1]])[-161:]
    return state,refs
