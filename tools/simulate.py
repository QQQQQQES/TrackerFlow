"""Private Unity/SO3 lockstep comparison. Whole model trajectory executed without reshaping."""
from pathlib import Path
import json,sys,time,subprocess,gc,math
import numpy as np,cv2,torch
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline
root=Path(__file__).resolve().parents[1];sys.path[:0]=[str(root),str(root/'vendor/FlowPilot')]
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--checkpoint',type=Path,default=root/'weights/student.pt')
parser.add_argument('--duration',type=float,default=60.)
parser.add_argument('--min-target-speed',type=float,default=2.)
parser.add_argument('--max-target-speed',type=float,default=5.)
parser.add_argument('--seed',type=int,default=27112760)
parser.add_argument('--events-only',action='store_true',help='Continue after clearance/height/proximity events in simulation')
parser.add_argument('--display')
parser.add_argument('--xvfb')
parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
args=parser.parse_args()
if args.duration<=0 or args.duration>600 or abs(args.duration/.12-round(args.duration/.12))>1e-6:
 parser.error('Duration must be a positive multiple of .12 s, at most 600 s')
if not 0<=args.min_target_speed<=args.max_target_speed<=5:
 parser.error('Target speed range must be within 0..5 m/s')
from trackflow.trained_following_policy import TrainedFollowingPolicy
from trackflow.reference_frame_contract import reference_condition
from trackflow.depth_contract import depth_mm_to_inputs
from trackflow.camera_pose import UNITY_FROM_ROS as M
from trackflow.geometry import evaluate
from trackflow.unity_session import UnitySession
out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
torch.set_num_threads(3);cv2.setNumThreads(2)
import atexit
session=UnitySession(out/'io',display=args.display,xvfb=args.xvfb).__enter__()
atexit.register(session.close)
def query(coords):
 coords=np.asarray(coords)
 return session.geometry(coords[:,:3],preserve_height=coords.shape[1]==4)
def render(cam,R,actor,hy,phase,speed):
 im,depth,meta=session.capture(cam,Rotation.from_matrix(M@R@M.T).as_quat(),actor,hy,phase,speed)
 return im,depth,meta[9:12]

# Validate the whole walking section before running any student inference.
rng=np.random.default_rng(args.seed)
source=root/'examples/routes/forest_walk.csv'
walking=np.genfromtxt(source,names=True,delimiter=',')
path=np.stack([walking[k] for k in ('x','y','z')],1)
arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1))]
arc,idx=np.unique(arc,return_index=True);path=path[idx]
sgrid=np.arange(0,arc[-1],.05);pos=np.stack([np.interp(sgrid,arc,c) for c in path.T],1)
g=query(pos+[0,0,1.2]);feet=g[:,0]-1.5
checks=[]
for h in [.35,.8,1.25]:
    q=np.c_[pos[:,:2],feet+h];checks.append(query(np.c_[q,q[:,2]])[:,2])
good=~np.any(checks,axis=0)
parts=[];start=None
for i,x in enumerate(np.r_[good,False]):
    if x and start is None:start=i
    if not x and start is not None:
        if i-start>=240:parts.append((start,i-1))
        start=None
(out/'target_preflight.json').write_text(json.dumps(dict(source=str(source),sampled_points=len(pos),clear_points=int(good.sum()),safe_segments=[[(sgrid[a]),(sgrid[b])] for a,b in parts],body_probe_radius_m=.25),indent=2))
if not parts:raise RuntimeError('No >=12m static-clear walking segment found')
lo,hi=parts[0];low=sgrid[lo]+.3;high=sgrid[hi]-.3
current=low+2.;heading_sign=1.;speed=0.;stop_until=0.;tgrid=np.arange(-40,round(args.duration*100)+1)*.01;walk=[];speeds=[]
requests=rng.uniform(args.min_target_speed,args.max_target_speed,int(args.duration//5)+1);requests[rng.choice(len(requests),min(2,len(requests)),replace=False)]=0.
for tt in tgrid:
    req=0. if tt<.5 or tt<stop_until else requests[min(int(max(0,tt)//5),len(requests)-1)]
    speed+=float(np.clip(req-speed,-.012,.012))
    current+=heading_sign*speed*.01
    if current>high:current=high;heading_sign=-1.;speed=0.;stop_until=tt+1.
    if current<low:current=low;heading_sign=1.;speed=0.;stop_until=tt+1.
    walk.append(current);speeds.append(heading_sign*speed)
scheduled=np.stack([np.interp(walk,sgrid,c) for c in np.c_[pos[:,:2],feet].T],1)
scheduled[:,2]+=1.2
np.savez_compressed(out/'target_schedule.npz',time=tgrid,position=scheduled,arc=walk,speed=speeds,speed_requests=requests)
def route(t):
    pt=np.array([np.interp(t,tgrid,c) for c in scheduled.T])
    j=int(np.clip(np.searchsorted(tgrid,t),1,len(tgrid)-1));vel=(scheduled[j]-scheduled[j-1])/.01
    return pt,vel
tp,_=route(0);tangent=np.array([np.interp(current+.1,sgrid,c) for c in pos[:,:2].T])-np.array([np.interp(current,sgrid,c) for c in pos[:,:2].T])
# Start behind the initial forward direction of the selected walking section.
a0=float(np.interp(0,tgrid,walk));forward=np.array([np.interp(a0+.2,sgrid,c) for c in pos[:,:2].T])-tp[:2];forward/=np.linalg.norm(forward);left=np.array([-forward[1],forward[0]])
candidates=np.array([tp[:2]-dist*forward+side*left for dist in [4.,5.,3.5] for side in [0.,1.,-1.,2.,-2.]])
start_ground=query(np.c_[candidates,np.full(len(candidates),1.7)])
valid=np.flatnonzero((start_ground[:,1]>0)&(start_ground[:,3]==0))
if not valid.size:raise RuntimeError('No valid ego start near safe target segment')
k=int(valid[0]);startpos=np.r_[candidates[k],start_ground[k,0]]
heading=math.atan2(tp[1]-startpos[1],tp[0]-startpos[0])
initial=np.r_[startpos,np.zeros(6),Rotation.from_euler('z',heading).as_quat()]
R0=Rotation.from_quat(initial[9:]).as_matrix()
row=dict(requested_gap=float(np.linalg.norm(startpos[:2]-tp[:2])))
(out/'initial.json').write_text(json.dumps(dict(ego=startpos.tolist(),target=tp.tolist(),heading=heading,requests=requests.tolist(),seed=args.seed,requested_duration_s=args.duration),indent=2))
groups=['random60'];report=[]
for arm,checkpoint in [('student',args.checkpoint)]:
 p=TrainedFollowingPolicy(checkpoint,device=args.device)
 for key in groups:
  speed0=1.
  f=out/arm/key;f.mkdir(parents=True)
  proc=subprocess.Popen([str(root/'assets/bin/dynamics_driver')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
  def send(x):proc.stdin.write(' '.join(map(str,x))+'\n');proc.stdin.flush()
  send(np.r_[initial[:6],heading])
  for _ in range(100):
   send(np.r_[startpos,np.zeros(6),heading]);state=np.fromstring(proc.stdout.readline(),sep=' ')
  assert np.linalg.norm(state[:3]-startpos)<.02
  ref=None;history={};trace=[];plans=[];reason='finished';yawcmd=float(np.arctan2(R0[1,0],R0[0,0]))
  for k in range(-40,0):
   pp,vel=route(k*.01);history[k]=(pp,vel)
  enc=None
  try:
   for tick in range(0,round(args.duration*100),12):
    t=tick*.01;tp,tv=route(t);R=Rotation.from_quat(state[9:]).as_matrix();cam=state[:3]+.16*R[:,0]
    im,mm,foot=render(cam,R,tp-[0,0,1.2],math.atan2(tv[1],tv[0]),speed0*t/1.5,np.linalg.norm(tv[:2]));tp=foot+[0,0,1.2];history[tick]=(tp,tv)
    depth=depth_mm_to_inputs(mm)[0]
    if ref is None:reference=state[:9].reshape(3,3)
    else:reference=np.stack([x[0] for x in evaluate(ref[None],1.6,[.12])[:3]])
    cond=reference_condition(*state[:9].reshape(3,3),state[9:],reference,tp,tv)
    hist=[]
    for j,offset in enumerate(range(-40,1,5)):
     ht=tick+offset
     if ht not in history:history[ht]=route(ht*.01)
     point,vel=history[ht];hist.append(np.r_[(point-state[:3])@R/20,vel@R/4,1.,0.,1.,1.])
    start=time.perf_counter();ctrl=p.predict(depth,cond['state_goal_raw'],np.array(hist),seed=11,reference_error_body=cond['reference_error_body'])[0];ms=(time.perf_counter()-start)*1000
    ref=ctrl@R.T+state[:3];plans.append(dict(t=t,controls=ref.tolist(),inference_ms=ms))
    assert cv2.imwrite(str(f/f'{tick:04}_rgb.jpg'),im) and cv2.imwrite(str(f/f'{tick:04}_depth.png'),mm)
    rgb=cv2.resize(im,(480,270));dm=cv2.applyColorMap(np.uint8(255*(1-np.clip(mm/15000.,0,1))),cv2.COLORMAP_INFERNO)
    if enc is None:enc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','960x310','-r','25/3','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(f/'full.mp4')],stdin=subprocess.PIPE)
    image=np.zeros((310,960,3),np.uint8);image[:270]=np.hstack([rgb,dm]);cv2.putText(image,f'{arm} | {key} | {t:.2f}s | target truth | ego {np.linalg.norm(state[3:5]):.2f}m/s',(12,298),0,.65,(245,245,245),1,cv2.LINE_AA);enc.stdin.write(image.tobytes())
    for j in range(12):
     tau=j*.01;pp,v,a=[x[0] for x in evaluate(ref[None],1.6,[tau])[:3]]
     want=math.atan2(tp[1]-state[1],tp[0]-state[0]);delta=(want-yawcmd+np.pi)%(2*np.pi)-np.pi;yawcmd+=float(np.clip(delta,-.01,.01))
     send(np.r_[pp,v,a,yawcmd]);state=np.fromstring(proc.stdout.readline(),sep=' ');assert state.shape==(13,)
     nt=(tick+j+1)*.01;tar,tarv=route(nt);gap=np.linalg.norm(state[:2]-tar[:2])
     history[tick+j+1]=(tar,tarv);trace.append(dict(t=nt,ego=state[:3].tolist(),vel=state[3:6].tolist(),q=state[9:].tolist(),target=tar.tolist(),gap=float(gap),tracking=float(np.linalg.norm(state[:3]-pp))))
    terrain=query(np.r_[state[:3],state[2]][None]);ground=query(state[:3][None])
    trace[-1].update(body_intrusion=bool(terrain[0,2]),margin=not bool(terrain[0,3]),agl=float(state[2]-(ground[0,0]-1.5)))
    if terrain[0,3]:
     trace[-1]['clearance_event']=True
     if not args.events_only:reason='clearance_abort';break
    if abs(trace[-1]['agl']-1.5)>.6:
     trace[-1]['height_event']=True
     if not args.events_only:reason='height_abort';break
    if gap<.8:
     trace[-1]['proximity_event']=True
     if not args.events_only:reason='proximity_abort';break
  finally:
   proc.stdin.close();proc.wait()
   if enc:enc.stdin.close();assert enc.wait()==0
   (f/'trace.json').write_text(json.dumps(trace));(f/'plans.json').write_text(json.dumps(plans))
  summary=dict(arm=arm,scenario=key,duration_s=trace[-1]['t'],stop=reason,gap_start=row['requested_gap'],gap_end=trace[-1]['gap'],max_speed=float(max(np.linalg.norm(x['vel'][:2]) for x in trace)),tracking_mean=float(np.mean([x['tracking'] for x in trace])),inference_ms=float(np.median([x['inference_ms'] for x in plans])))
  report.append(summary);(out/'closed_loop.json').write_text(json.dumps(report,indent=2));print(summary,flush=True)
 del p;gc.collect();torch.cuda.empty_cache()
