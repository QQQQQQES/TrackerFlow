"""Five controlled teacher episodes on one native Unity course. SI units, FLU."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
TEACHER = REPO_ROOT / 'simulation' / 'assets'
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import unity_closedloop as sim
from adaptive_teacher import engine, plan, predict_ground_target, bernstein_label, score
# OpenCV's pretrained linear HOG/SVM pedestrian detector only sees the saved camera RGB.
HOG = cv2.HOGDescriptor()
HOG.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

OUT = Path(os.environ.get('TF_CMPCC_RUN', str(REPO_ROOT / 'outputs' / 'run')))
DRIVER = Path(os.environ.get('TF_SO3_DRIVER_BINARY', str(REPO_ROOT / 'assets' / 'bin' / 'dynamics_driver')))
DT = .01
WARM = 48
FORK = 120
SPECS = [('opening', 2.4, 3.2, 400), ('matched', 3.2, 3.2, 400),
         ('closing', 4., 3.2, 400), ('continue', 4., 4., 624), ('brake', 4., 4., 624)]


def save(path, value):
    def convert(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x))
    path.write_text(json.dumps(value, default=convert, ensure_ascii=False, allow_nan=False) + '\n')


@contextmanager
def dynamics(initial):
    with subprocess.Popen([str(DRIVER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        def send(row):
            proc.stdin.write(' '.join(map(str, row)) + '\n')
            proc.stdin.flush()
        send(initial)
        def step(command):
            send(command)
            state = np.fromstring(proc.stdout.readline(), sep=' ')
            if state.shape != (13,) or not np.isfinite(state).all():
                raise RuntimeError('Invalid SO3 state')
            return state
        try:
            yield step
        finally:
            proc.stdin.close()


def target_route(name, speed, ticks, anchor, axis):
    t = (np.arange(ticks + WARM + 1) - WARM) * DT
    elapsed = np.maximum(0., t - FORK * DT)
    if name == 'brake':
        ramp = np.minimum(elapsed, speed / 2.)
        distance = speed * np.minimum(t, FORK*DT) + speed*ramp - ramp**2
        speeds = np.maximum(0., speed - 2.*elapsed)
    else:
        distance = speed*t
        speeds = np.full_like(t, speed)
    xy = anchor[:2] + (3. + distance[:, None])*axis[:2]
    # Identical queries at shared timestamps give both fork arms the same geometry.
    support = np.unique(np.r_[np.arange(0, len(t), 4), len(t)-1])
    floor = sim.query(np.c_[xy[support], np.full(len(support), anchor[2])], False)
    feet = np.c_[xy, np.interp(np.arange(len(t)), support, floor)]
    return feet, speeds[:, None]*axis, distance


def measure_pixels(depth, empty, local):
    if local[0] <= .1:
        return 0, None
    h,w=depth.shape
    focal=h/(2*np.tan(np.pi/6))
    y,x=np.ogrid[:h,:w]
    cx,cy=w/2-focal*local[1]/local[0], h/2-focal*local[2]/local[0]
    roi=(abs(x-cx)<focal*1.1/local[0]) & (abs(y-cy)<focal*1.55/local[0])
    mask=(depth>0)&((empty.astype(float)-depth)>50)&(abs(depth/1000-local[0])<1.2)&roi
    n,_,stats,_=cv2.connectedComponentsWithStats(mask.astype('uint8'))
    if n<=1:
        return 0,None
    x,y,w,h,count=map(int,stats[1+np.argmax(stats[1:,4])])
    return count,[x,y,w,h]


def capture(dest, states, feet, velocities, distance, yaw, ticks):
    dest.mkdir()
    frames=[]
    for k in ticks:
        s=states[k]
        rot=Rotation.from_quat(s[9:13])
        cam=s[:3]+rot.apply([.16,0,0])
        view=rot.as_matrix() @ sim.camera_mount
        args=(cam,view,feet[k],yaw,(distance[k]+2.)/1.5,np.linalg.norm(velocities[k]))
        rgb,dep,placed=sim.render(*args,'bare')
        _,empty,_=sim.render(*args,'empty')
        if np.linalg.norm(placed-feet[k])>.025 or dep.dtype!=np.uint16 or dep.shape!=rgb.shape[:2]:
            raise ValueError('Target or RGB-D alignment')
        count,box=measure_pixels(dep,empty,(placed+[0,0,.9]-cam) @ view)
        rp,dp=f'{k:04d}_rgb.jpg',f'{k:04d}_depth.png'
        if not (cv2.imwrite(str(dest/rp),rgb) and cv2.imwrite(str(dest/dp),dep)):
            raise OSError(dest)
        boxes, margins=HOG.detectMultiScale(cv2.imread(str(dest/rp)),winStride=(4,4),
                                            padding=(12,12),scale=1.04,hitThreshold=0.)
        valid=len(boxes)==1
        person_box=boxes[0].tolist() if valid else None
        svm_margin=float(margins[0]) if valid else None
        k0=max(0,k-1)
        omega=(Rotation.from_quat(states[k0,9:13]).inv()*rot).as_rotvec()/DT
        frames.append(dict(tick=int(k),rgb=rp,depth=dp,stamp_s=(k-WARM)*DT,
            ego_velocity_flu=rot.inv().apply(s[3:6]),ego_omega_flu=omega,angular_rate_valid=k>0,
            gravity_direction_flu=rot.inv().apply([0,0,-1]),person_box_xywh=person_box,person_svm_margin=svm_margin,
            prompt_valid=valid,person_detections=len(boxes),teacher_person_box_xywh=box,teacher_person_pixels=count,
            camera_xyz=cam,camera_xyzw=Rotation.from_matrix(view).as_quat()))
    save(dest.parent/'frames.json',frames)
    return frames
def causal_braking_candidate(pva, target, tv, yaw, speed_limit, gap_bounds=(2.5, np.inf), height_reference=None, label_fn=bernstein_label):
    """Construct a jerk-limited response to observed target deceleration."""
    t=engine.T
    target=np.stack([np.interp(t,engine.NOM_T,y) for y in target.T],axis=1)
    tv=np.stack([np.interp(t,engine.NOM_T,y) for y in tv.T],axis=1)
    feedforward=np.gradient(tv,t,axis=0)
    p,v,a=pva.copy()
    heights=height_reference(target[:,:2]+(p[:2]-target[0,:2]),p[2],t) if height_reference else None
    path=[pva.copy()]
    for j,h in enumerate(np.diff(t)):
        ray=target[j,:2]-p[:2]
        gap=np.linalg.norm(ray)
        axis=ray/max(gap,1e-6)
        desired=tv[j,:2]+np.clip(1.2*(gap-3),-.65,.65)*axis
        goal=np.r_[feedforward[j,:2]+2.6*(desired-v[:2]),-3.*v[2]+(2.8*(heights[j]-p[2]) if heights is not None else 0.)]
        goal*=min(1.,4.8/max(np.linalg.norm(goal),1e-6))
        change=goal-a
        a_new=a+change*min(1.,12.*h/max(np.linalg.norm(change),1e-6))
        v_new=v+.5*(a+a_new)*h
        p=p+.5*(v+v_new)*h
        v,a=v_new,a_new
        path.append(np.stack([p,v,a]))
    proposed=np.asarray(path).transpose(1,0,2)
    controls,reconstructed,fit=label_fn(proposed)
    q=score(reconstructed,target,tv,engine.WORLD.native,yaw,
            body_distance=lambda pts:sim.query(pts)+sim.body_radius,
            sight_clearance=sim.query_visibility,camera_mount=sim.camera_mount,
            visibility_commit_s=.48,execution_speed_limit=speed_limit,gap_bounds=gap_bounds)
    if q['accepted'] and fit<=.10 and 2.65<=q['gap_end_m']<=3.35:
        return controls,reconstructed,q
    return None


def longitudinal_recovery(pva, forecast, target_velocity, heading, job, gap_bounds=(2.5, np.inf), solve_reference=engine.solve, height_reference=None, label_fn=bernstein_label, accelerating=False):
    """Track a 3 m moving standoff with continuous position, velocity and acceleration."""
    velocity = target_velocity[0, :2]
    ray = forecast[0, :2] - pva[0, :2]
    gap = np.linalg.norm(ray)
    if gap < 1e-6 or np.linalg.norm(velocity) < .4:
        return None
    axis = ray / gap
    # This reference models longitudinal motion. Use the general planner for turns,
    # speed changes, crossing targets and large lateral motion.
    if ((not accelerating and np.max(np.linalg.norm(target_velocity[:, :2] - velocity, axis=1)) > .10)
            or velocity @ axis < .4
            or (not accelerating and np.linalg.norm(velocity - (velocity @ axis)*axis) > .25)
            or (not accelerating and np.linalg.norm(pva[1,:2] - (pva[1,:2] @ axis)*axis) > .35)):
        return None
    times = engine.NOM_T[:, None]
    standoff = forecast[:,:2] - 3.*axis
    e0 = pva[0,:2] - standoff[0]
    v0 = pva[1,:2] - velocity
    decay = 3.
    # e(t) = (c0 + c1*t + c2*t^2) exp(-decay*t) matches measured p,v and inherited a.
    c1 = v0 + decay*e0
    target_acc=(target_velocity[1,:2]-velocity)/engine.NOM_T[1] if accelerating else 0.
    c2 = .5*(pva[2,:2] - target_acc + 2.*decay*v0 + decay**2*e0)
    xy = standoff + (e0 + times*(c1 + times*c2))*np.exp(-decay*times)
    reference = np.c_[xy, height_reference(xy,pva[0,2]) if height_reference else np.full(len(times),pva[0,2])]
    def native_distance(points):
        return sim.query(points) + sim.body_radius
    solved = solve_reference(reference,pva,5.15,job/'longitudinal',clearance_query=native_distance,
                          bridge_durations=(.55, 1.2))
    if solved is None:
        return None
    model = solved[0]
    grid = np.arange(len(model))*.05
    channels = np.stack([np.interp(engine.T,grid,col) for col in model[:,:9].T],axis=1)
    planned = channels.reshape(-1,3,3).transpose(2,0,1)
    ctrl, curve, fit = label_fn(planned)
    if fit > .12:
        return None
    target, tv = [np.stack([np.interp(engine.T,engine.NOM_T,col) for col in source.T],axis=1)
                  for source in (forecast,target_velocity)]
    def check(path):
        return score(path,target,tv,engine.WORLD.native,heading,body_distance=native_distance,
                     sight_clearance=sim.query_visibility,camera_mount=sim.camera_mount,
                     visibility_commit_s=.48,execution_speed_limit=5.15,gap_bounds=gap_bounds)
    quality = check(curve)
    if not quality['accepted'] or not check(planned)['accepted']:
        return None
    quality.update(method='cmpcc',bernstein_fit_max_m=fit,
                   prefix_velocity_along_ray_mps=float(curve[1,12,:2] @ axis),
                   prefix_gap_m=float(np.linalg.norm(target[12,:2]-curve[0,12,:2])))
    return ctrl, curve, ('cmpcc_accel_recovery' if accelerating else 'cmpcc_longitudinal_recovery'), quality, forecast


def choose(state, heading, prior_accel, target, history, job, *, gap_bounds=(2.5, np.inf), candidate_observer=None, solve_reference=engine.solve, height_policy=None, label_fn=bernstein_label, forecast_speed_limit=6., acceleration_decay_s=None, accel_reference=False, prefix_tracking=False, opening_bridge=False, chase_guide=None):
    forecast,tv=predict_ground_target(target,history,.05,responsive_braking=True,
                                      responsive_acceleration=True,target_speed_limit=forecast_speed_limit,acceleration_decay_s=acceleration_decay_s)
    pva=state[:9].reshape(3,3).copy()
    pva[2]=prior_accel
    height_reference=height_policy(forecast,pva) if height_policy else None
    braking=np.linalg.norm(history[-4,:2])-np.linalg.norm(history[-1,:2])>.12
    if braking and np.linalg.norm(state[3:5])>=2.:
        result=causal_braking_candidate(pva,forecast,tv,heading,5.15,gap_bounds,height_reference,label_fn)
        if result is not None:
            ctrl,curve,quality=result
            return ctrl,curve,'causal_feedforward_brake',quality,forecast
    gap=np.linalg.norm(target[:2]-state[:2])
    if np.linalg.norm(pva[1:])<.06 and np.linalg.norm(history[-1])<.02 and abs(gap-3.)<.18 and (height_reference is None or abs(height_reference(state[None,:2],state[2],[0.])[0]-state[2])<.12):
        ctrl=np.tile(pva[0],(8,1))
        curve=np.zeros((3,len(engine.T),3))
        curve[0]=pva[0]
        return ctrl,curve,'settled_hold',{},forecast
    if chase_guide is not None and not braking:
        candidate=chase_guide(pva,forecast,tv,heading,job,solve_reference,height_reference,label_fn,gap_bounds)
        if candidate is not None:return candidate
    if '--legacy-reference' not in sys.argv:
        opening=float((history[-1,:2]-pva[1,:2]) @ (target[:2]-pva[0,:2])/max(gap,1e-8))
        responsive=accel_reference and opening>.25 and gap>=2.7 and not braking
        recovered = longitudinal_recovery(pva,forecast,tv,heading,job,gap_bounds,solve_reference,height_reference,label_fn,accelerating=responsive)
        if recovered is not None:
            return recovered
    if opening_bridge and gap>=2.7 and not braking:
        axis=(target[:2]-pva[0,:2])/max(gap,1e-8)
        if (history[-1,:2]-pva[1,:2])@axis>.25:
            original_solve=solve_reference
            def solve_reference(track,initial,speed,path,**options):
                durations=options.get('bridge_durations',(2.,1.6))
                options['bridge_durations']=tuple(dict.fromkeys((.55,)+tuple(durations)))
                return original_solve(track,initial,speed,path,**options)
    rank_prefix=None
    if prefix_tracking and gap>=2.7:
        ray=(target[:2]-pva[0,:2])/max(gap,1e-8)
        radial_rate=float((history[-1,:2]-pva[1,:2])@ray)
        if radial_rate>.25:
            def rank_prefix(path, future, future_v):
                # Rank the actual commit interval; the full trajectory still passes the
                # same clearance, dynamics, range and visibility tests.
                line=future[:13,:2]-path[0,:13,:2]
                length=np.linalg.norm(line,axis=1)
                opening=np.sum((future_v[:13,:2]-path[1,:13,:2])*line,axis=1)/np.maximum(.001,length)
                return float(np.mean((opening+1.3*(length-3.))**2))
    best,records,_=plan(pva,forecast,tv,heading,engine.WORLD.native,job,
        body_distance=lambda p:sim.query(p)+sim.body_radius,sight_clearance=sim.query_visibility,
        visibility_commit_s=.48,reference_speed_limit=5.,execution_speed_limit=5.15,
        camera_mount=sim.camera_mount,causal_recovery=True,stop_recovery=braking or np.linalg.norm(history[-1])<.45,
        label_fn=label_fn,height_reference=height_reference,gap_bounds=gap_bounds,solve_reference=solve_reference,score_observer=candidate_observer,commit_rank=rank_prefix,fast_accept=lambda q:abs(q['gap_end_m']-3.)<.16 and q['predicted_visible_fraction']==1.)
    if best is None:
        return None,None,None,records,forecast
    ctrl,curve,fit=label_fn(best[2])
    return ctrl,curve,best[1],records[best[1]],forecast


def command_at(curve,offset,heading,state,target):
    desired=np.arctan2(target[1]-state[1],target[0]-state[0])
    heading+=np.clip((desired-heading+np.pi)%(2*np.pi)-np.pi,-.012,.012)
    return np.r_[curve[:,offset].ravel(),heading]


def metrics(states,feet,clear,frames):
    gap=np.linalg.norm(states[:,:2]-feet[:,:2],axis=1)
    return dict(min_gap_m=float(gap.min()),max_gap_m=float(gap.max()),end_gap_m=float(gap[-1]),
                min_clearance_m=float(clear.min()),lost_frames=sum(f['teacher_person_pixels']<30 for f in frames),
                n_frames=len(frames),detected_person_frames=sum(f['prompt_valid'] for f in frames),
                max_speed_mps=float(np.linalg.norm(states[:,3:6],axis=1).max()),
                max_acceleration_mps2=float(np.linalg.norm(states[:,6:9],axis=1).max()))


def acceptance(m):
    return (m['min_gap_m']>=2.5 and m['min_clearance_m']>=.45 and m['lost_frames']==0
            and m['max_speed_mps']<=5.15 and m['max_acceleration_mps2']<=7.)


def collect(spec, origin, yaw):
    name,ego_speed,target_speed,ticks=spec
    dest=OUT/'episodes'/name
    dest.mkdir()
    axis=np.array([np.cos(yaw),np.sin(yaw),0.])
    v=ego_speed*axis
    start=origin-WARM*DT*v
    init=np.r_[start,v,yaw]
    states=[np.r_[start,v,np.zeros(3),Rotation.from_euler('z',yaw).as_quat()]]
    commands=[]
    decisions=[]
    # Replay the complete input prefix when verifying a single action, including motor history.
    branch_at=0 if name in ('opening','matched','closing') else FORK+24
    branch=None
    heading=yaw
    with dynamics(init) as step, tempfile.TemporaryDirectory(dir=OUT/'tmp') as temp:
        for k in range(WARM):
            cmd=np.r_[start+k*DT*v,v,np.zeros(3),yaw]
            states.append(step(cmd))
            commands.append(cmd)
        feet,velocity,distance=target_route(name,target_speed,ticks,states[-1][:3],axis)
        curve=None
        offset=0
        for tick in range(ticks):
            k=tick+WARM
            s=states[-1]
            if tick%12==0:
                history=velocity[k-40:k+1:5]
                a=np.zeros(3) if curve is None else curve[2,offset]
                ctrl,new_curve,pick,quality,forecast=choose(s,heading,a,feet[k]+[0,0,1.15],
                                                             history,Path(temp)/str(tick))
                body=None if ctrl is None else Rotation.from_quat(s[9:13]).inv().apply(ctrl-s[:3])
                decisions.append(dict(tick=k,time_s=tick*DT,history_ticks=list(range(k-40,k+1,8)),
                    target_velocity_history_world=history,forecast_world=forecast,teacher_selected=pick,
                    measured_pva_world=s[:9].reshape(3,3),inherited_acc_world=a,controls_world=ctrl,
                    controls_anchor_flu=body,quality=quality))
                if new_curve is not None:
                    curve,offset=new_curve,0
                    if tick==branch_at:
                        branch=(k,curve.copy(),heading)
            if curve is None or offset>=curve.shape[1]-1:
                break
            cmd=command_at(curve,offset,heading,s,feet[k])
            commands.append(cmd)
            heading=cmd[-1]
            states.append(step(cmd))
            offset+=1
    x=np.array(states)
    cmd=np.asarray(commands)
    N=len(x)
    clear=np.concatenate([sim.query(chunk) for chunk in np.array_split(x[:,:3],1+N//400)])
    history_ticks={h for d in decisions for h in d['history_ticks']}
    capture_ticks=sorted(history_ticks | set(range(0,N,8)) | {N-1})
    frames=capture(dest/'rgbd',x,feet,velocity,distance,yaw,capture_ticks)
    gap=np.linalg.norm(x[:,:2]-feet[:N,:2],axis=1)
    np.savez_compressed(dest/'trace.npz',time=(np.arange(N)-WARM)*DT,states=x,feet=feet[:N],
                        target_velocity=velocity[:N],gap=gap,clearance=clear,issued_so3=cmd)
    save(dest/'decisions.json',decisions)
    m=metrics(x[WARM:],feet[WARM:N],clear[WARM:],[f for f in frames if f['tick']>=WARM])
    speed=np.linalg.norm(x[:,3:5],axis=1)
    m.update(id=name,pair='same_gap' if name in ('opening','matched','closing') else 'fork',
             split='pilot_course_0',course=0,anchor_gap_m=gap[WARM],anchor_ego_speed=speed[WARM],
             anchor_target_speed=target_speed,duration_s=(N-1-WARM)*DT,ego_speed_end=speed[-1],
             initial_radial_rate=(velocity[WARM]-x[WARM,3:6])[:2] @ axis[:2],
             completed=N==WARM+ticks+1)
    m['passed']=bool(m['completed'] and acceptance(m) and abs(m['end_gap_m']-3.)<=.3)
    if name=='brake':
        stop=WARM+FORK+round(target_speed/2./DT)
        band=np.abs(gap[stop:]-3.)<=.3
        m['post_stop_band_fraction']=float(band.mean()) if len(band) else 0.
        m['passed'] &= bool(m['post_stop_band_fraction']>=.9 and speed[-1]<=.15)
    save(dest/'result.json',m)
    print('episode',name,m,flush=True)
    if branch is None:
        return
    k,curve,heading=branch
    if k+161>len(feet):
        return
    with dynamics(init) as step:
        for old in cmd[:k]:
            restored=step(old)
        np.testing.assert_allclose(restored,x[k],atol=1e-10,rtol=0)
        bx=[restored]
        fixed=[]
        # One fixed position command; yaw uses the same target-facing controller at every step.
        for j in range(160):
            action=command_at(curve,j,heading,bx[-1],feet[k+j])
            heading=action[-1]
            fixed.append(action)
            bx.append(step(action))
    bx=np.array(bx)
    bc=sim.query(bx[:,:3])
    sub=dest/'single_action'
    sub.mkdir()
    branch_frames=capture(sub/'rgbd',np.vstack((x[:k],bx)),feet,velocity,distance,yaw,range(k,k+161,8))
    q=metrics(bx,feet[k:k+161],bc,branch_frames)
    err=np.linalg.norm(bx[:,:3]-curve[0],axis=1)
    q.update(anchor_tick=k,anchor_s=(k-WARM)*DT,max_execution_error_m=float(err.max()),
             relative_yaw_command_rad=np.unwrap(np.asarray(fixed)[:,-1])-fixed[0][-1],
             max_yaw_rate_radps=float(np.max(np.abs(np.diff(np.unwrap(np.array(fixed)[:,-1]))))/DT),
             parent_id=name,horizon_s=1.6,position_action_fixed=True,
             history_ticks=list(range(k-40,k+1,8)),teacher_action_source='decisions.json anchor_tick')
    q['physical_gate_pass']=bool(acceptance(q) and q['max_yaw_rate_radps']<=1.57)
    q['end_within_band']=abs(q['end_gap_m']-3.)<=.3
    save(sub/'report.json',q)
    np.savez_compressed(sub/'trace.npz',states=bx,issued_so3=fixed,expected_pva=curve,
                        feet=feet[k:k+161],target_velocity=velocity[k:k+161],clearance=bc)
    print('single action',name,q['physical_gate_pass'],q['end_gap_m'],flush=True)


def main():
    course=json.loads((TEACHER/'course_candidates.json').read_text())[0]
    origin=np.r_[course['origin_xy'],1.8]
    sim.write_request('obstacle.csv','none')
    sim.wait('obstacle.done').unlink()
    origin[2]=sim.query(origin[None],False)[0]+1.48
    specs = [s for s in SPECS if s[0] in ('opening','closing')] if '--recovery-pair' in sys.argv[1:] else SPECS
    save(OUT/'protocol.json',dict(version='collector2-longitudinal-2',specs=specs,
        reference_mode='legacy' if '--legacy-reference' in sys.argv else 'longitudinal_recovery',
        original_sha256=hashlib.sha256((TEACHER/'collect30/collector.py').read_bytes()).hexdigest(),
        route=course,origin=origin,desired_horizontal_gap_m=3.,camera_pitch_deg=0,camera_forward_m=.16,
        rgbd_axial_unit='mm',vertical_fov_deg=60,physics_dt_s=DT,teacher_period_s=.12,
        fork_s=FORK*DT,prehistory_s=WARM*DT,raw_sim_latency_s=0,source_times='simulation tick',
        render_mode='bare',actor_id='person_0',prompt='RGB-only OpenCV HOG/SVM, unique person box with raw margin; absent or ambiguous is invalid',
        split='all runs share course 0, keep together',open_route=True))
    for spec in specs:
        collect(spec,origin,course['heading_rad'])


if __name__=='__main__':
    main()
