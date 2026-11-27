"""Privileged offline teacher for two fixed prerecorded cooperative target routes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json,numpy as np
from scipy.spatial.transform import Rotation
from trackflow.teacher import solve,evaluate
from trackflow.geometry import SnapshotMap
from trackflow import geometry as g
root=Path(__file__).resolve().parents[1]
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--plan',type=Path,default=root/'examples/collection_sources/planned_cases.json')
parser.add_argument('--limit',type=int,default=24)
parser.add_argument('--display')
parser.add_argument('--xvfb')
args=parser.parse_args()
if not 1<=args.limit<=24:parser.error('--limit must be in 1..24 for this pilot')
out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
with open(root/'assets/environment.ply','rb') as f:
 for line in f:
  if line.startswith(b'element vertex'):n=int(line.split()[-1])
  if line.strip()==b'end_header':break
 points=np.memmap(f,mode='r',offset=f.tell(),shape=(n,3),dtype='<f4')
g.RADIUS=.25;g.POINT_COVER=np.sqrt(3)*.1;world=SnapshotMap(points)

import time,subprocess,cv2,signal
from trackflow.unity_session import UnitySession
from trackflow.camera_pose import camera_states,UNITY_FROM_ROS as M
from scipy.interpolate import CubicSpline
import atexit
session=UnitySession(out/'io',display=args.display,xvfb=args.xvfb).__enter__()
atexit.register(session.close)
def query(coords):
    coords=np.asarray(coords)
    return session.geometry(coords[:,:3],preserve_height=coords.shape[1]==4)
def render(cam,R,actor,heading,phase,speed,mode):
    return session.capture(cam,Rotation.from_matrix(M@R@M.T).as_quat(),
                           actor,heading,phase,speed,mode=mode)
seed=271128;rng=np.random.default_rng(seed);report=[]
def solve_timeout(*_):raise TimeoutError('solver_timeout')
signal.signal(signal.SIGALRM,solve_timeout)
proposals=json.loads(args.plan.read_text())
(out/'proposals.json').write_text(json.dumps(proposals,indent=2))
for num,proposal in enumerate(proposals[:args.limit]):
    name=f'window_{num:03}';folder=out/name;folder.mkdir()
    source_name=proposal['source'];anchor=proposal['anchor']
    data=np.load((root/'examples/collection_sources')/(source_name+'_dynamics.npz'));tt=data['time'];actual=data['state'];robot_xy=data['robot_xy'];i=int(np.argmin(abs(tt-anchor)))
    src_ref=np.load((root/'examples/collection_sources')/(source_name+'.npz'));ref_t=src_ref['t'];cp=CubicSpline(ref_t,src_ref['ego'],axis=0);vv=cp(ref_t,1);aa=cp(ref_t,2);yy=np.unwrap(np.arctan2(vv[:,1],vv[:,0]))
    pva=actual[i,:9].reshape(3,3);q=actual[i,9:];R=Rotation.from_quat(q).as_matrix();heading=float(np.arctan2(R[1,0],R[0,0]))
    target_times=np.r_[np.linspace(-.4,0,9),np.arange(1,161)*.01];abs_t=anchor+target_times
    # Scheduled independent target routes; known to the offline teacher only.
    target_speed=proposal['speed']
    gap=proposal['gap']
    kind=proposal['motion']
    forward=R[:,0].copy();forward[2]=0.;forward/=np.linalg.norm(forward)
    left=np.array([-forward[1],forward[0],0.])
    if kind in ('left10','right10'):
        omega=(1 if kind=='left10' else -1)*np.pi/18/1.6
        target_angles=omega*np.maximum(target_times,0)
        x=np.where(target_times>0,target_speed*np.sin(target_angles)/omega,target_speed*target_times)
        y=np.where(target_times>0,target_speed*(1-np.cos(target_angles))/omega,0)
    else:
        slope=1. if kind=='accelerate' else -1. if kind in ('brake','stop') else 0.
        if kind=='stop':slope=-3.
        speed_schedule=np.maximum(0,target_speed+slope*np.maximum(target_times,0))
        x=np.zeros(len(target_times));x[:9]=target_speed*target_times[:9]
        for k in range(9,len(x)):x[k]=x[k-1]+.5*(speed_schedule[k]+speed_schedule[k-1])*(target_times[k]-target_times[k-1])
        y=np.zeros(len(x))
    start_target=pva[0]+gap*forward
    xyz=start_target+x[:,None]*forward+y[:,None]*left
    ground=query(xyz)
    assert ground[:,1].all()
    target=np.c_[xyz[:,:2],ground[:,0]-.3]
    vtarget=target_speed*forward
    rec=dict(window=name,source_group=source_name,anchor_s=anchor,seed=seed,rerun_of=proposal['rerun_of'],action_eligible=False,target_speed=target_speed,target_motion=kind,requested_gap=gap)
    own=query(np.r_[pva[0],pva[0,2]][None])
    rec['initial_agl_m']=float(pva[0,2]-(own[0,0] if False else query(pva[:1])[0,0]-1.5))
    if own[0,3]:
        rec['failure']='initial_margin';report.append(rec);(out/'report.json').write_text(json.dumps(report,indent=2));print(name,rec['failure'],flush=True);continue
    try:
        signal.setitimer(signal.ITIMER_REAL,12)
        curve,meta,_,_=solve(world,*pva,heading,0.,target[8],vtarget,1.6,clearance_margin_m=.2,target_track=(target_times,target))
    except TimeoutError:
        rec['failure']='solver_timeout';report.append(rec);(out/'report.json').write_text(json.dumps(report,indent=2));print(name,rec['failure'],flush=True);continue
    finally:signal.setitimer(signal.ITIMER_REAL,0)
    rec['solver']=meta
    if not meta['feasible']:
        rec['failure']='solver_infeasible';report.append(rec);(out/'report.json').write_text(json.dumps(report,indent=2));print(name,rec['failure'],flush=True);continue
    prefix_count=int(round(anchor/.01));future_t=np.arange(160)*.01
    refs=evaluate(curve,1.6,future_t)[:3];known=np.stack([np.interp(future_t,target_times,c) for c in target.T],1)
    _,_,_,yawn=camera_states(refs[0],refs[2],known,future_t,heading)
    commands=[np.r_[src_ref['ego'][0],vv[0],yy[0]]]+[np.r_[src_ref['ego'][k],vv[k],aa[k],yy[k]] for k in range(prefix_count)]+[np.r_[refs[0][k],refs[1][k],refs[2][k],yawn[k]] for k in range(160)]
    process=subprocess.run([str(root/'assets/bin/dynamics_driver')],input=''.join(' '.join(map(str,x))+'\n' for x in commands),capture_output=True,text=True,check=True,timeout=15)
    motion=np.loadtxt(process.stdout.splitlines());mtime=np.arange(1,len(motion)+1)*.01
    assert np.max(abs(motion[prefix_count-1]-actual[i]))<1e-7
    future=motion[prefix_count-1:];gc=query(np.c_[future[:,:3],future[:,2]])
    rec['actual_margin_hits']=int(gc[:,3].sum());rec['actual_body_hits']=int(gc[:,2].sum())
    snap_t=np.r_[np.linspace(anchor-.4,anchor,9),anchor+np.arange(1,9)*.2];idx=np.array([np.argmin(abs(mtime-t)) for t in snap_t]);assert np.max(abs(mtime[idx]-snap_t))<1e-7
    snapshots=[];truth=[];camera_pose=[];areas=[];cuts=0
    for j,k in enumerate(idx):
        state=motion[k];rot=Rotation.from_quat(state[9:]).as_matrix();cam=state[:3]+.16*rot[:,0]
        act=np.array([np.interp(mtime[k]-anchor,target_times,c) for c in target.T]);act[2]-=1.2
        at=mtime[k]-anchor
        before=np.array([np.interp(at-.02,target_times,c) for c in target.T])
        after=np.array([np.interp(at+.02,target_times,c) for c in target.T])
        tv=(after-before)/.04;speed=float(np.linalg.norm(tv[:2]));hy=np.arctan2(tv[1],tv[0]) if speed>.01 else np.arctan2(forward[1],forward[0])
        im,mm,meta=render(cam,rot,act,hy,(mtime[k]-snap_t[0])*speed/1.5,speed,'bare');_,bg,_=render(cam,rot,act,hy,(mtime[k]-snap_t[0])*speed/1.5,speed,'empty')
        assert meta[1]==meta[2] and np.linalg.norm(meta[3:6]-cam)<.001 and np.linalg.norm(meta[18:21]-rot[:,0])<1e-4
        assert cv2.imwrite(str(folder/f'{j:02}_rgb.png'),im) and cv2.imwrite(str(folder/f'{j:02}_depth.png'),mm)
        truth.append(meta[9:12]);camera_pose.append(cam);snapshots.append(state)
        local=(meta[9:12]+[0,0,.9]-cam)@rot;area=0
        if local[0]>.1:
            H,W=mm.shape;F=H/2/np.tan(np.pi/6);y,x=np.ogrid[:H,:W];u=W/2-F*local[1]/local[0];v=H/2-F*local[2]/local[0]
            mask=(mm>0)&(bg.astype(float)-mm>50)&(abs(mm*.001-local[0])<1.2)&(abs(x-u)<F*1.1/local[0])&(abs(y-v)<F*1.6/local[0])
            n,_,stats,_=cv2.connectedComponentsWithStats(mask.astype('uint8'))
            if n>1:
                box=stats[1+np.argmax(stats[1:,4])];area=int(box[4])
                if j>=8 and area>=30:
                    x0,y0,w,h=box[:4];cuts+=int(min(x0,y0,W-x0-w,H-y0-h)<=0)
        areas.append(area)
    speedcurve=np.linalg.norm(future[:,3:5],axis=1)
    targetfuture=np.stack([np.interp(mtime[prefix_count-1:]-anchor,target_times,c) for c in target.T],1)
    gap=np.linalg.norm(future[:,:2]-targetfuture[:,:2],axis=1)
    rec.update(actual_minimum_person_gap_m=float(gap.min()),initial_pva_error=float(abs(np.stack([a[0] for a in evaluate(curve,1.6,[0])[:3]])-pva).max()),peak_speed_mps=float(speedcurve.max()),gap_start_end=gap[[0,-1]].tolist(),future_visible_frames=sum(a>=30 for a in areas[8:]),future_frames=9,edge_contact_frames=cuts)
    rec['action_eligible']=bool(gap.min()>=2.5 and rec['actual_margin_hits']==0 and rec['future_visible_frames']>=8)
    rec['failure']=None if rec['action_eligible'] else 'actual_gap' if gap.min()<2.5 else 'actual_margin' if rec['actual_margin_hits'] else 'visibility'
    np.savez_compressed(folder/'clip.npz',time_s=snap_t,relative_time_s=snap_t-anchor,actual_state=snapshots,camera_position_world=camera_pose,target_root_truth_world=truth,target_reference_truth_world=np.array(truth)+[0,0,1.2],teacher_controls_world=curve[0],dense_actual_state=motion,dense_actual_time_s=mtime,target_schedule_time=target_times,target_schedule_world=target,visible_area=areas,imitation_mask=rec['action_eligible'])
    report.append(rec);(out/'report.json').write_text(json.dumps(report,indent=2));print(name,rec['failure'],rec['peak_speed_mps'],rec['future_visible_frames'],flush=True)
