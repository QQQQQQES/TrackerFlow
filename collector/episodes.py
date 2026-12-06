"""Seeded episodes sharing one Unity render server, with explicit control ownership."""
import argparse
from functools import partial
from collections import deque
import json
import os
import subprocess
from pathlib import Path
import sys
import tempfile
import traceback

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
import teacher_collect as teacher
from visibility import VisibilityFallback
from bounded_fit import bounded_label
from actor_detour import route_around_trees
from controls import PULSE_YAW_LIMIT_RADPS, fence_curve, handover_heading, steer_actor_inward, relative_height, guarded_yaw_pulse, measured_yaw_rates

sim = teacher.sim
DT = teacher.DT
WARM = 48
PLAN = 12
HISTORY = 40
BODY_CLEARANCE = .45
IMPULSE_CLEARANCE = 1.5
MIN_GAP = 1.2
MAX_GAP = 7.5


def dump(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    teacher.save(tmp, value)
    tmp.replace(path)


def geometry(points):
    return np.concatenate([sim.query(chunk) for chunk in np.array_split(points, 1+len(points)//400)])


def ground_height(points):
    return np.concatenate([sim.query(chunk,False) for chunk in np.array_split(points,1+len(points)//400)])


def adaptive_height(forecast,pva):
    # Terrain sampled under the causal forecast. No future actor script enters the teacher.
    target_floor=ground_height(np.c_[forecast[:,:2],forecast[:,2]+4.])
    targets=forecast.copy()
    targets[:,2]=target_floor+1.15
    def reference(xy,z,times=None):
        sample=teacher.engine.NOM_T if times is None else times
        tar=np.column_stack([np.interp(sample,teacher.engine.NOM_T,a) for a in targets.T])
        requested=tar[:,2]+relative_height(np.linalg.norm(xy-tar[:,:2],axis=1))
        terrain=ground_height(np.c_[xy,np.maximum(requested,z)+4.])
        desired=np.maximum(requested,terrain+sim.body_radius+BODY_CLEARANCE+.12)
        if len(sample)==1:
            return desired
        # Raw terrain triangles can have derivative jumps. A P/V/A-continuous vertical
        # reference prevents the inherited-state bridge from extrapolating a false dive.
        height,speed,accel=z,pva[1,2],pva[2,2]
        profile=[height]
        for i,step in enumerate(np.diff(sample)):
            goal_speed=np.clip(1.8*(desired[i+1]-height),-.8,.8)
            goal_accel=np.clip(3.*(goal_speed-speed),-1.8,1.8)
            jerk=np.clip((goal_accel-accel)/step,-5.,5.)
            height+=speed*step+.5*accel*step**2+jerk*step**3/6.
            speed+=accel*step+.5*jerk*step**2
            accel+=jerk*step
            profile.append(height)
        return np.array(profile)
    return reference


def make_route(rng, pilot, origin, direction, ticks, gap, *, brake_transition=False, actor_fence=False):
    """Generate the hidden actor script; choose() only receives observations through its tick."""
    n = WARM + ticks + 1
    speed = np.full(n, 1.25 if pilot else 1.8)
    angles = np.full(n, direction)
    modes = ['CRUISE'] * n
    segment_id = np.zeros(n,dtype=np.int32)
    start = WARM + int(rng.uniform(3, 5)/DT)
    while start < n and not pilot:
        length = int(rng.uniform(3, 5)/DT)
        end = min(n, start+length)
        mode = str(rng.choice(['CRUISE','ACCEL','BRAKE','TURN']))
        previous = speed[start-1]
        u = np.arange(1,end-start+1)*DT
        speed[start:end] = previous
        angles[start:end] = angles[start-1]
        if mode == 'ACCEL':
            speed[start:end] += (4.-previous)*np.minimum(1.,u/1.5)
        elif mode == 'BRAKE':
            speed[start:end] = np.maximum(0.,previous-2.5*u)
        elif mode == 'CRUISE' or mode == 'TURN':
            cruise_speed = rng.uniform(1.4,2.3)
            speed[start:end] = previous + np.clip(cruise_speed-previous,-2.*u,2.*u)
        if mode == 'TURN':
            angles[start:end] += rng.choice([-1.,1.])*np.deg2rad(rng.uniform(60,120))*np.minimum(1.,u/2.)
        modes[start:end] = [mode]*(end-start)
        segment_id[start:end] = segment_id[start-1]+1
        start=end
    if brake_transition:
        switch=WARM+120
        elapsed=np.arange(n-switch)*DT
        speed[switch:]=np.maximum(0.,speed[switch-1]-.65*elapsed)
        segment_id[switch:]=1
        modes[switch:]=['BRAKE']*(n-switch)
    if actor_fence:
        unit=np.array([np.cos(direction),np.sin(direction)])
        angles,active=steer_actor_inward(origin[:2]+gap*unit,speed,angles,WARM,DT)
        segment_id+=np.cumsum(np.r_[0,active[1:]!=active[:-1]])
        modes=[m+'+FENCE' if a else m for m,a in zip(modes,active)]
    velocity=np.c_[speed*np.cos(angles),speed*np.sin(angles),np.zeros(n)]
    travel=np.vstack((np.zeros(3),np.cumsum((velocity[1:]+velocity[:-1])*.5*DT,axis=0)))
    unit=np.array([np.cos(direction),np.sin(direction),0.])
    feet=origin+gap*unit+travel-travel[WARM]
    support=np.unique(np.r_[np.arange(0,n,5),n-1])
    surfaces=np.concatenate([sim.query(c,False) for c in np.array_split(feet[support],1+len(support)//400)])
    feet[:,2]=np.interp(np.arange(n),support,surfaces)
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(feet[:,:2],axis=0),axis=1))]
    return feet,velocity,angles,arc,modes,segment_id


def observe(state, prev, foot, velocity, angle, stride, folder, k, evaluation):
    rot=Rotation.from_quat(state[9:13])
    camera=state[:3]+rot.apply([.16,0.,0.])
    view=rot.as_matrix() @ sim.camera_mount
    args=(camera,view,foot,angle,stride/1.5,np.linalg.norm(velocity))
    rgb,depth,placed=sim.render(*args,'bare')
    rgb_sequence=sim.seq
    _,empty,_=sim.render(*args,'empty')
    if np.linalg.norm(placed-foot)>.025 or depth.dtype!=np.uint16 or rgb.shape[:2]!=depth.shape:
        raise ValueError('native_pose_or_rgbd_alignment')
    local=(placed+[0,0,.9]-camera)@view
    mask=np.zeros_like(depth,dtype=np.uint8)
    truth_box=None
    if local[0]>.1:
        h,w=depth.shape
        focal=h/(2*np.tan(np.pi/6))
        y,x=np.ogrid[:h,:w]
        cx,cy=w/2-focal*local[1]/local[0],h/2-focal*local[2]/local[0]
        roi=(abs(x-cx)<focal*1.1/local[0]) & (abs(y-cy)<focal*1.55/local[0])
        foreground=(depth>0)&((empty.astype(float)-depth)>50)&(abs(depth/1000-local[0])<1.2)&roi
        n,labels,stats,_=cv2.connectedComponentsWithStats(foreground.astype(np.uint8))
        if n>1:
            person=1+np.argmax(stats[1:,4])
            mask[labels==person]=1
            truth_box=stats[person,:4]
    visible=int(mask.sum())
    mask_file=f'{k:05d}_mask.png'
    rp,dp=f'{k:05d}_rgb.jpg',f'{k:05d}_depth.png'
    boxes,conf=[],[]
    if not evaluation:
        if not (cv2.imwrite(str(folder/mask_file),mask) and cv2.imwrite(str(folder/rp),rgb)
                and cv2.imwrite(str(folder/dp),depth)):
            raise OSError('frame write failed')
        boxes,conf=teacher.HOG.detectMultiScale(cv2.imread(str(folder/rp)),winStride=(4,4),
                                                padding=(12,12),scale=1.04,hitThreshold=0.)
    loss='visible'
    if visible<30:
        # Differentiate an off-screen torso from an in-frame but obstructed torso.
        h,w=depth.shape
        forward=local[0]
        tan_v=np.tan(np.pi/6)
        in_frustum=forward>0 and abs(local[1])<=forward*tan_v*w/h and abs(local[2])<=forward*tan_v
        if not in_frustum:
            loss='out_of_frame'
        elif sim.query_visibility(camera[None],(placed+[0.,0.,.9])[None])[0]<.1:
            loss='occluded'
        else:
            loss='in_frame_low_pixels'
    return dict(tick=k,t_s=(k-WARM)*DT,sequence=rgb_sequence,rgb=rp,depth=dp,
                camera_world=camera,camera_xyzw=rot.as_quat(),teacher_mask=mask_file,image_width=rgb.shape[1],teacher_person_pixels=visible,
                visibility_state=loss,truth_box_xywh=truth_box,person_box_xywh=boxes[0] if len(boxes)==1 else None,
                svm_margin=conf[0] if len(boxes)==1 else None,velocity_flu=rot.inv().apply(state[3:6]),
                omega_flu=(Rotation.from_quat(prev[9:13]).inv()*rot).as_rotvec()/DT,
                omega_valid=k>0,gravity_flu=rot.inv().apply([0,0,-1]))


def pulse_command(start_state, yaw, event, tick):
    """A finite SO3 command ramp. The measured state advances only in the physics driver."""
    dt=(tick-event['begin_tick'])*DT
    length=(event['end_tick']-event['begin_tick'])*DT
    dv=np.asarray(event['delta_v_world'])
    return np.r_[start_state[:3]+start_state[3:6]*dt+.5*dv*dt**2/length,
                 start_state[3:6]+dv*dt/length,dv/length,yaw+event['delta_yaw_rad']*dt/length]


def pulse_handover_test(torso, history, duration, cap, decay, solve_reference, directory):
    """Check recovery using only pre-pulse measurements and the teacher's causal forecast."""
    hints=np.asarray(history)[::5]
    fc,tv=teacher.predict_ground_target(torso,hints,.05,responsive_braking=True,
        responsive_acceleration=True,target_speed_limit=cap,acceleration_decay_s=decay)
    t=teacher.engine.NOM_T
    target=np.array([np.interp(duration,t,c) for c in fc.T])
    times=np.r_[np.arange(-8,0)*.05,t]
    speeds=np.vstack([hints[:-1],tv])
    query=duration+np.arange(-8,1)*.05
    h=np.stack([np.interp(query,times,c) for c in speeds.T],axis=1)
    def check(end_state):
        R=Rotation.from_quat(end_state[9:13]).as_matrix()
        heading=np.arctan2(R[1,0],R[0,0])
        fallback=VisibilityFallback(teacher,0.,bounded_label)
        _,curve,_,_,_=teacher.choose(end_state,heading,end_state[6:9],target,h,directory,
            candidate_observer=fallback.observe,solve_reference=solve_reference,height_policy=adaptive_height,
            label_fn=bounded_label,forecast_speed_limit=cap,acceleration_decay_s=decay,gap_bounds=(MIN_GAP,MAX_GAP))
        return curve is not None or fallback.pick() is not None
    return check


def choose_initial(rng,pilot,far_gap_range=(5.4,7.5)):
    group='normal' if pilot else str(rng.choice(['far','near_or_offset','normal'],p=[.4,.3,.3]))
    if group=='far':
        return group,rng.uniform(far_gap_range[0],far_gap_range[1]),0.
    if group=='near_or_offset':
        if rng.random()<.5:
            return 'near',rng.uniform(1.8,2.5),0.
        return 'offset',3.,np.deg2rad(rng.choice([-1.,1.])*rng.uniform(20.,35.))
    return group,3. if pilot else rng.uniform(2.75,3.5),0.


def run_episode(folder,seed,index,pilot,ticks,course,evaluation=False,brake_transition=False,paired_source=None,preflight_only=False,native_detour=False,forecast_speed_limit=4.,acceleration_decay_s=None,project_clearance=False,recover_terminal=False,accel_reference=False,prefix_tracking=False,opening_bridge=False,suffix_replan=False,reachable_chase=False,far_gap_range=(5.4,7.5)):
    rng=np.random.default_rng(seed)
    solve_reference=partial(teacher.engine.solve,solver_binary=os.environ.get('TF_V3_SOLVER_BINARY', str(teacher.engine.SOLVER)),fence=fence_curve)
    chase_guide=None
    if reachable_chase:
        from reachable_chase import choose as choose_chase
        chase_guide=partial(choose_chase,teacher)
    filtered_handover=False
    heading_rate=0.
    group,gap0,bearing=choose_initial(rng,pilot,far_gap_range=far_gap_range)
    sim.write_request('obstacle.csv','none')
    sim.wait('obstacle.done').unlink()
    available=json.loads((teacher.TEACHER/'course_candidates.json').read_text())
    preflight=[]
    paired_checks=json.loads((paired_source/'route_checks.json').read_text()) if paired_source else None
    actor_fence=not pilot
    for attempt in range(len(paired_checks) if paired_checks else 1 if pilot else 12):
        if attempt:
            course=available[int(rng.integers(len(available)))]
        if paired_checks and course!=paired_checks[attempt]['course']:
            raise ValueError('paired_route_schedule_mismatch')
        direction=course['heading_rad']
        origin=np.r_[course['origin_xy'],1.8]
        origin[2]=sim.query(origin[None],False)[0]+2.20
        feet,velocity,angles,arc,modes,segment_id=make_route(rng,pilot,origin,direction,ticks,gap0,brake_transition=brake_transition,actor_fence=actor_fence)
        selected_course=not paired_checks or attempt==len(paired_checks)-1
        route=(feet,velocity,angles,arc,modes,segment_id)
        detour={}
        if selected_course and not pilot:
            route,detour=route_around_trees(route,WARM,DT,ground_height,geometry)
            feet,velocity,angles,arc,modes,segment_id=route
        floor=origin[2]-2.20
        origin[2]=max(feet[WARM,2]+1.15+float(relative_height(gap0)),floor+sim.body_radius+BODY_CLEARANCE+.12)
        v0=velocity[0]
        start=origin-WARM*DT*v0
        ego_clear=float(sim.query(start[None])[0])
        actor_clear=float(geometry(feet[::5]+[0.,0.,.95]).min())
        valid=ego_clear>=BODY_CLEARANCE and actor_clear>=-.10
        preflight.append(dict(course=course,attempt=attempt,ego_clearance_m=ego_clear,
                              actor_probe_minus_body_radius_m=actor_clear,detour=detour,accepted=valid,
                              baseline_selected=(attempt==len(paired_checks)-1) if paired_checks else None))
        if valid and (not paired_checks or attempt==len(paired_checks)-1):
            break
    dump(folder/'route_checks.json',preflight)
    if not valid:
        raise ValueError('no_admissible_actor_route_or_initial_pose')
    if preflight_only:
        res=dict(episode=index,seed=seed,accepted=True,completed=True,preflight_only=True,route=course,
                 actor_min_clearance=actor_clear,ego_clearance=ego_clear,detour=detour)
        dump(folder/'result.json',res)
        return res
    yaw=direction+bearing
    state=np.r_[start,v0,np.zeros(3),Rotation.from_euler('z',yaw).as_quat()]
    initial=state.copy()
    # Flush identical reset poses with distinct request/response IDs, then collect real history.
    rot=Rotation.from_quat(state[9:13])
    for _ in range(3):
        _,_,placed=sim.render(start+rot.apply([.16,0,0]),rot.as_matrix()@sim.camera_mount,
                              feet[0],angles[0],0.,np.linalg.norm(v0),'bare')
        if np.linalg.norm(placed-feet[0])>.025:
            raise ValueError('reset_pose_mismatch')
    flush_sequence=sim.seq
    frames={}
    teacher_history=deque(maxlen=HISTORY+1)
    decisions=[]
    events=[]
    active=None
    active_origin=None
    pulse_yaw=None
    next_event=WARM+PLAN*int(np.ceil(rng.uniform(5,8)/(DT*PLAN)))
    recovery_end=-1
    next_plan=WARM
    curve=None
    offset=0
    source_tick=None
    active_controls=None
    states=[initial]
    issued=[]
    owner=[]
    source=[]
    failure=None
    first_unseen=None
    first_offscreen=None
    longest_offscreen=0.
    solve_failure_detail=None
    (folder/'rgbd').mkdir()
    dump(folder/'setup.json',dict(seed=seed,course=course,init_group=group,gap_requested=gap0,bearing_rad=bearing,
         actor_soft_fence=actor_fence,actor_detour=not pilot,adaptive_height=True,initial_state=initial,discarded_reset_frames=3,flush_last_sequence=flush_sequence,duration_ticks=ticks))
    with teacher.dynamics(np.r_[start,v0,yaw]) as step, tempfile.TemporaryDirectory(dir=teacher.OUT/'tmp') as tmp:
        for k in range(WARM+ticks+1):
            state=states[-1]
            teacher_history.append(velocity[k])
            gap=np.linalg.norm(feet[k,:2]-state[:2])
            if k%4==0 or k==WARM+ticks:
                f=observe(state,states[max(0,k-1)],feet[k],velocity[k],angles[k],arc[k],folder/'rgbd',k,evaluation)
                frames[k]=f
                if k>=WARM and f['teacher_person_pixels']<30:
                    if first_unseen is None:
                        first_unseen=k
                else:
                    first_unseen=None
                if k>=WARM and f['visibility_state']=='out_of_frame':
                    if first_offscreen is None:
                        first_offscreen=k
                    longest_offscreen=max(longest_offscreen,(k-first_offscreen)*DT)
                    if longest_offscreen>1.5:
                        failure='out_of_frame_over_1p5s'
                        break
                else:
                    first_offscreen=None
                if first_unseen is not None and (k-first_unseen)*DT>1.5:
                    failure='continuous_loss_over_1p5s'
                    break
            if k>=WARM and k%PLAN==0:
                clearance=float(sim.query(state[None,:3])[0])
                if clearance<BODY_CLEARANCE:
                    failure='body_clearance'
                    break
            if k>=WARM and not MIN_GAP<=gap<=MAX_GAP:
                failure='gap_hard_limit'
                break
            if k==WARM+ticks:
                break
            if active is not None and k==active['end_tick']:
                active['measured_delta_v_world']=state[3:6]-active_origin[3:6]
                initial_heading=Rotation.from_quat(active_origin[9:13]).as_matrix()
                actual_yaw0=np.arctan2(initial_heading[1,0],initial_heading[0,0])
                current_heading=Rotation.from_quat(state[9:13]).as_matrix()
                yaw=np.arctan2(current_heading[1,0],current_heading[0,0])
                active['measured_delta_yaw_rad']=(yaw-actual_yaw0+np.pi)%(2*np.pi)-np.pi
                if active['kind']=='yaw' or filtered_handover:
                    filtered_handover=True
                    yaw=issued[-1][-1]
                    heading_rate=((yaw-issued[-2][-1]+np.pi)%(2*np.pi)-np.pi)/DT
                active=None
                curve=None
                source_tick=None
                next_plan=k
                recovery_end=k+240
            if k>=next_event and k%PLAN==0 and active is None and k+36+240<=WARM+ticks:
                if clearance>IMPULSE_CLEARANCE:
                    kind=('velocity','yaw')[index%2] if pilot else str(rng.choice(['velocity','yaw']))
                    speed_change=rng.choice([-1.,1.])*rng.uniform(.30,.46 if pilot else 1.5)
                    dv=np.array([0.,speed_change,0.]) if kind=='velocity' else np.zeros(3)
                    # Lateral pulse in the current body frame; SO3 determines the response.
                    body=Rotation.from_quat(state[9:13])
                    duration=int(rng.choice([24,36]))
                    turn=rng.choice([-1.,1.])*np.deg2rad(rng.uniform(10.,20.)) if kind=='yaw' else 0.
                    active=dict(begin_tick=k,end_tick=k+duration,kind=kind,delta_v_flu=dv,
                                delta_v_world=body.apply(dv),delta_yaw_rad=turn,clearance_m=clearance)
                    requested=active['delta_yaw_rad']
                    precheck=(pulse_handover_test(feet[k]+[0,0,1.15],teacher_history,duration*DT,forecast_speed_limit,
                              acceleration_decay_s,solve_reference,Path(tmp)/'handback'/str(k))
                              if recover_terminal and kind=='velocity' else None)
                    selected,trials=guarded_yaw_pulse(np.r_[start,v0,direction+bearing],issued,state,yaw,active,
                                                       teacher.dynamics,pulse_command,DT,recoverable=recover_terminal,handback_test=precheck)
                    if selected is None:
                        events.append(dict(skipped_tick=k,reason='unrecoverable_pulse' if recover_terminal else 'unreachable_yaw_rate_cap',trials=trials))
                        active=None
                        next_event=k+PLAN
                    else:
                        active.update(requested_delta_yaw_rad=requested,delta_yaw_rad=selected,
                                      yaw_governor_trials=trials,measured_pulse_peak_radps=0.)
                if active is not None:
                    events.append(active)
                    active_origin=state.copy()
                    pulse_yaw=yaw
                    curve=None
                    source_tick=None
                    next_event=k+PLAN*int(np.ceil(rng.uniform(5,8)/(DT*PLAN)))
                elif clearance<=IMPULSE_CLEARANCE:
                    events.append(dict(skipped_tick=k,reason='clearance_le_1p5',clearance_m=clearance))
                    next_event=k+PLAN
            if k<WARM:
                cmd=np.r_[start+k*DT*v0,v0,np.zeros(3),yaw]
                actor='warmup'
            elif active is not None:
                cmd=pulse_command(active_origin,pulse_yaw,active,k)
                actor='perturbation'
            else:
                if k==next_plan:
                    history=list(range(k-HISTORY,k+1,8))
                    assert all(h in frames for h in history) and frames[k]['sequence']>flush_sequence
                    acc=state[6:9] if curve is None else curve[2,offset]
                    fallback=VisibilityFallback(teacher,0. if first_unseen is None else (k-first_unseen)*DT,label_fn=bounded_label)
                    decision_solve=solve_reference
                    if project_clearance:
                        from clearance_projection import ClearanceProjection,try_projection
                        projector=ClearanceProjection()
                        decision_solve=partial(solve_reference,blocked_observer=projector.record)
                    ctrl,new,pick,quality,_=teacher.choose(state,yaw,acc,feet[k]+[0,0,1.15],
                                     np.array(teacher_history)[::5],Path(tmp)/str(k),gap_bounds=(MIN_GAP,MAX_GAP),candidate_observer=fallback.observe,solve_reference=decision_solve,height_policy=adaptive_height,label_fn=bounded_label,forecast_speed_limit=forecast_speed_limit,acceleration_decay_s=acceleration_decay_s,accel_reference=accel_reference,prefix_tracking=prefix_tracking,opening_bridge=opening_bridge,chase_guide=chase_guide)
                    if new is None and (alternate:=fallback.pick()) is not None:
                        ctrl,new,pick,quality=alternate
                    if new is None and native_detour:
                        from clearance_reference import try_references
                        pv=state[:9].reshape(3,3).copy()
                        pv[2]=acc
                        fc,tv=teacher.predict_ground_target(feet[k]+[0,0,1.15],np.array(teacher_history)[::5],.05,
                            responsive_braking=True,responsive_acceleration=True,target_speed_limit=forecast_speed_limit,acceleration_decay_s=acceleration_decay_s)
                        extra,records=try_references(teacher,pv,yaw,fc,tv,Path(tmp)/str(k),decision_solve,
                            adaptive_height(fc,pv),fallback)
                        if extra is None:
                            extra=fallback.pick()
                        if extra is None and len(records)==12:
                            # Coarse preflight can miss an occupied point between two samples.
                            # Do not stop just because the first distinct references all failed.
                            extra,tail=try_references(teacher,pv,yaw,fc,tv,Path(tmp)/str(k),decision_solve,
                                adaptive_height(fc,pv),fallback,remaining=True)
                            records.update(tail)
                            if extra is None and tail:
                                extra=fallback.pick()
                        if extra is not None:
                            ctrl,new,pick,quality=extra
                        else:
                            quality={**quality,**records}
                    if new is None and project_clearance and projector.blocked:
                        if not native_detour:
                            pv=state[:9].reshape(3,3).copy()
                            pv[2]=acc
                            fc,tv=teacher.predict_ground_target(feet[k]+[0,0,1.15],np.array(teacher_history)[::5],.05,
                                responsive_braking=True,responsive_acceleration=True,target_speed_limit=forecast_speed_limit,acceleration_decay_s=acceleration_decay_s)
                        alt,records=try_projection(teacher,pv,yaw,fc,tv,Path(tmp)/str(k),solve_reference,fallback,projector)
                        if alt is not None:
                            ctrl,new,pick,quality=alt
                        else:
                            quality.update(records)
                    if new is None and suffix_replan and curve is not None and active_controls is not None:
                        from suffix_reference import try_suffix
                        pv=state[:9].reshape(3,3).copy()
                        pv[2]=acc
                        fc,tv=teacher.predict_ground_target(feet[k]+[0,0,1.15],np.array(teacher_history)[::5],.05,
                            responsive_braking=True,responsive_acceleration=True,target_speed_limit=forecast_speed_limit,acceleration_decay_s=acceleration_decay_s)
                        alt,records=try_suffix(teacher,active_controls,offset,pv,yaw,fc,tv,Path(tmp)/str(k),solve_reference,fallback)
                        if alt is not None:ctrl,new,pick,quality=alt
                        else:quality.update(records)
                    if new is not None:
                        active_controls=ctrl
                        curve,offset,source_tick=new,0,k
                    decisions.append(dict(tick=k,history_ticks=history,selected=pick,source_tick=source_tick,
                        recovering=k<recovery_end,visibility_tier=quality.get('visibility_tier','strict') if new is not None else None,
                        predicted_loss_duration_s=quality.get('predicted_loss_duration_s'),controls_flu=None if ctrl is None else
                        Rotation.from_quat(state[9:13]).inv().apply(ctrl-state[:3]),
                        reason=None if new is not None else 'no_new_feasible_candidate'))
                    if new is None:
                        dump(folder/'terminal_gates.json',fallback.terminal_audit())
                        solve_failure_detail=quality
                        failure='no_feasible_expert_action'
                        break
                    next_plan=k+PLAN
                if curve is None or offset>=curve.shape[1]-1:
                    failure='no_executable_expert_action'
                    break
                cmd=teacher.command_at(curve,offset,yaw,state,feet[k])
                if filtered_handover:
                    desired=np.arctan2(feet[k,1]-state[1],feet[k,0]-state[0])
                    cmd[-1],heading_rate=handover_heading(yaw,heading_rate,desired,DT)
                yaw=cmd[-1]
                offset+=1
                actor='expert' if k-source_tick<PLAN else 'held_previous'
            states.append(step(cmd))
            if active is not None:
                peak=max(map(abs,measured_yaw_rates(state,states[-1],DT)))
                active['measured_pulse_peak_radps']=max(active['measured_pulse_peak_radps'],peak)
                if peak>PULSE_YAW_LIMIT_RADPS+1e-6:
                    raise RuntimeError('pulse response diverged from verified SO3 replay')
            issued.append(cmd)
            owner.append(actor)
            source.append(source_tick if actor in ('expert','held_previous') else -1)
    states=np.array(states)
    n=len(states)
    cv=geometry(states[:,:3])
    gap=np.linalg.norm(states[:,:2]-feet[:n,:2],axis=1)
    floor=ground_height(np.c_[states[:,:2],states[:,2]+4.])
    ground_body=states[:,2]-floor-sim.body_radius
    z_reference=feet[:n,2]+1.15+relative_height(gap)
    speeds=np.linalg.norm(states[:,3:6],axis=1)
    acceleration=np.linalg.norm(states[:,6:9],axis=1)
    rotations=Rotation.from_quat(states[:,9:13])
    angular=(rotations[:-1].inv()*rotations[1:]).as_rotvec()/DT
    forward=rotations.as_matrix()[:,:,0]
    yaw_rate=np.r_[0.,np.diff(np.unwrap(np.arctan2(forward[:,1],forward[:,0])))/DT]
    missed=0
    longest_missing=0.
    last_visible=WARM
    for k,f in frames.items():
        if k>=WARM:
            if f['teacher_person_pixels']<30:
                missed+=1
                longest_missing=max(longest_missing,(k-last_visible)*DT)
            else:
                last_visible=k
    fail_reasons=[failure] if failure else []
    if not teacher.engine.inside(states[WARM:,:2],.1):
        fail_reasons.append('executed_outside_map_fence')
    if cv.min()<=0:
        fail_reasons.append('body_collision')
    if cv.min()<BODY_CLEARANCE:
        fail_reasons.append('body_clearance')
    if gap[WARM:].size and (gap[WARM:].min()<MIN_GAP or gap[WARM:].max()>MAX_GAP):
        fail_reasons.append('gap_hard_limit')
    if acceleration.max()>7. or speeds.max()>5.15 or np.max(abs(yaw_rate))>1.57:
        fail_reasons.append('dynamics_limit')
    fail_reasons=list(dict.fromkeys(fail_reasons))
    if solve_failure_detail is not None:
        dump(folder/'planner_failure.json',solve_failure_detail)
    switches=np.flatnonzero(segment_id[1:]!=segment_id[:-1])+1
    keep=[]
    for d in ([] if evaluation else decisions):
        k=d['tick']
        if k>=len(owner) or owner[k]!='expert' or d['selected'] is None or fail_reasons:
            continue
        frame=frames[k]
        box=frame['truth_box_xywh']
        width=frame['image_width']
        centered=box is not None and .2*width<=box[0]+.5*box[2]<=.8*width
        transition_near_anchor=np.any((switches>=k-40)&(switches<=k+96))
        stable=(not transition_near_anchor and not d['recovering'] and centered and frame['person_box_xywh'] is not None and
                cv[k]>IMPULSE_CLEARANCE and acceleration[k]<1. and abs(yaw_rate[k])<.2 and
                abs(gap[k]-3.)<.3 and abs(speeds[k]-np.linalg.norm(velocity[k]))<.35 and modes[k]=='CRUISE')
        if not stable or rng.random()<.18:
            keep.append(dict(tick=k,phase='recovery' if d['recovering'] else modes[k],
                 stable=bool(stable),selection_probability=.18 if stable else 1.,
                 source='issued_prefix',end_tick_exclusive=min(k+PLAN,len(owner))))
    for e in events:
        if 'end_tick' not in e:
            continue
        a=e['end_tick']; b=min(a+240,n-1)
        e['recovery_observed_s']=max(0,b-a)*DT
        e['recovery_end_gap_m']=float(gap[b]) if b>=a else None
        e['first_fresh_teacher_tick']=next((d['tick'] for d in decisions if d['tick']>=a and d['selected']),None)
        e['recovery_in_band_at_end']=bool(b>=a and abs(gap[b]-3.)<=.3)
        e['measured_recovery_duration_valid']=b-a==240
    # Store the raw attempt even when rejected. Training sees only the accepted prefix index.
    np.savez_compressed(folder/'trace.npz',states=states,time=(np.arange(n)-WARM)*DT,
        feet=feet[:n],target_velocity=velocity[:n],ground_body_clearance=ground_body,z_reference=z_reference,target_mode=modes[:n],target_segment_id=segment_id[:n],gap=gap,clearance=cv,
        issued_so3=issued,owner=owner,source_tick=source,yaw_rate_radps=yaw_rate,angular_rate_flu=angular)
    dump(folder/'frames.json',list(frames.values()))
    dump(folder/'decisions.json',decisions)
    dump(folder/'events.json',events)
    dump(folder/'prefix_index.json',keep)
    result=dict(episode=index,seed=seed,unity_pid=int(os.environ['V3_UNITY_PID']),course=course,
        completed=n==WARM+ticks+1 and not failure,accepted=not fail_reasons,reasons=fail_reasons,
        simulation_s=max(0,n-1-WARM)*DT,min_clearance_m=float(cv.min()),min_gap_m=float(gap.min()),
        min_ground_body_clearance_m=float(ground_body[WARM:].min()),
        median_abs_height_error_m=float(np.median(abs(states[WARM:,2]-z_reference[WARM:]))),
        max_pulse_yaw_radps=max([e.get('measured_pulse_peak_radps',0.) for e in events]+[0.]),
        end_gap_m=float(gap[-1]),max_gap_m=float(gap[WARM:].max()),
        end_in_band=bool(abs(gap[-1]-3.)<=.30),in_band_fraction=float(np.mean(abs(gap[WARM:]-3.)<=.3)),
        min_gap_after_reset_m=float(gap[WARM:].min()),longest_offscreen_s=longest_offscreen,
        body_collision=bool(cv.min()<=0),no_feasible_action=solve_failure_detail is not None,
        sustained_offscreen=longest_offscreen>1.5,
        target_modes=sorted(set(modes[WARM:])),executed_modes=sorted(set(modes[WARM:n])),
        lost_frames=missed,longest_missing_s=longest_missing,frames=len(frames),
        injected=sum('begin_tick' in e for e in events),recovery_anchors=sum(d['phase']=='recovery' for d in keep),
        prefix_anchors=len(keep),max_abs_yaw_rate=float(np.max(abs(yaw_rate))),max_accel=float(acceleration.max()))
    dump(folder/'result.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes',type=int,default=2)
    parser.add_argument('--teacher-eval',action='store_true',help='Count started native episodes; omit image archival and HOG, keep native visibility checks')
    parser.add_argument('--shard',type=int,default=0)
    parser.add_argument('--shards',type=int,default=1)
    parser.add_argument('--seed',type=int,default=31)
    parser.add_argument('--pilot',action='store_true',help='11 s straight runs alternating velocity/yaw injection')
    parser.add_argument('--visual-delay-ms',type=int,default=0,choices=range(0,201),metavar='0..200')
    parser.add_argument('--brake-transition',action='store_true',help='6 s causal cruise/brake slice check in pilot mode')
    parser.add_argument('--paired-manifest',type=Path,help='Replay only listed seeds on their original selected courses; no replacement')
    parser.add_argument('--preflight-only',action='store_true',help='Check the assigned native actor routes without flying')
    parser.add_argument('--native-detour',dest='native_detour',action='store_true',default=True,
                        help='Use native-clearance references after the original teacher is exhausted (default)')
    parser.add_argument('--no-native-detour',dest='native_detour',action='store_false',
                        help='Reproduce the bounded-fit-only ablation')
    parser.add_argument('--forecast-speed-limit',type=float,choices=(4.,6.),default=4.,
                        help='Causal target speed ceiling; 6 reproduces the previous benchmark')
    parser.add_argument('--acceleration-decay-s',type=float)
    parser.add_argument('--project-clearance',action='store_true')
    parser.add_argument('--recover-terminal',action='store_true',help='Guard pulse handback and soften reference-derived terminal y/z speeds only on prior QP failure')
    parser.add_argument('--accel-reference',action='store_true')
    parser.add_argument('--prefix-tracking',action='store_true')
    parser.add_argument('--opening-bridge',action='store_true')
    parser.add_argument('--qp-velocity-cost',action='store_true',help='Experimental horizontal reference velocity tracking cost in the private QP')
    parser.add_argument('--suffix-replan',action='store_true')
    parser.add_argument('--fixed-rho',action='store_true',help='Fix adaptive rho update period at 25 solver iterations')
    parser.add_argument('--reachable-chase',action='store_true')
    parser.add_argument('--speed-envelope',action='store_true')
    parser.add_argument('--far-gap-range',type=float,nargs=2,default=(5.4,7.5),metavar=('LOW','HIGH'),
                        help='Initial horizontal gap range for far-start episodes (default: 5.4 7.5)')
    parser.add_argument('--duration-range',type=int,nargs=2,default=(20,40),metavar=('MIN_S','MAX_S'),
                        help='Inclusive episode duration range in seconds for normal mode (default: 20 40)')
    args=parser.parse_args()
    if args.acceleration_decay_s is not None and args.acceleration_decay_s<=0:
        parser.error('expected positive acceleration decay time')
    if args.preflight_only and not args.paired_manifest:parser.error('preflight-only needs a paired manifest')
    if args.paired_manifest and not args.teacher_eval:
        parser.error('--paired-manifest requires --teacher-eval')
    if args.brake_transition and not args.pilot:
        parser.error('--brake-transition requires --pilot')
    if args.episodes<1 or args.seed<0 or not 0<=args.shard<args.shards:
        parser.error('episodes must be positive; seed must be nonnegative')
    courses=json.loads((teacher.TEACHER/'course_candidates.json').read_text())
    root=teacher.OUT
    runs=[]
    dump(root/'protocol.json',dict(version=3,trajectory_fit='bounded_bernstein_v1',forecast_speed_limit=args.forecast_speed_limit,acceleration_decay_s=args.acceleration_decay_s,reachable_chase=args.reachable_chase,suffix_replan=args.suffix_replan,speed_envelope=args.speed_envelope,fixed_rho=args.fixed_rho,qp_velocity_cost=args.qp_velocity_cost,accel_reference=args.accel_reference,prefix_tracking=args.prefix_tracking,opening_bridge=args.opening_bridge,project_clearance=args.project_clearance,recover_terminal=args.recover_terminal,native_detour=args.native_detour,native_retry_remaining=True,terminal_vx_solver=Path(os.environ.get('TF_V3_SOLVER_BINARY', str(teacher.engine.SOLVER))).name,
        relative_height="torso+clip(.22*d,.35,1.0)",actor_detour="native_lattice",pulse_yaw_limit_radps=PULSE_YAW_LIMIT_RADPS,preflight_only=args.preflight_only,actor_fence_margin_m=8.,acceleration_node_limit_mps2=6.3,yaw_handover_target_rate_limit=1.08,paired_manifest=str(args.paired_manifest) if args.paired_manifest else None,
        fence='C2 horizontal reference contraction within original map bounds',yaw_handover_accel_limit=6.,seed=args.seed,pilot=args.pilot,brake_transition=args.brake_transition,render='bare',unity_transport='file IPC',
        visual_delay_ms=args.visual_delay_ms,dt_s=DT,history_frames=6,frame_period_s=.08,observed_image_grid_s=.04,action_period_s=.12,
        maximum_gap_m=MAX_GAP,far_gap_range_m=list(args.far_gap_range),duration_range_s=list(args.duration_range),teacher_eval=args.teacher_eval,shard=args.shard,shards=args.shards,minimum_gap_m=MIN_GAP,minimum_clearance_m=BODY_CLEARANCE,pulse_clearance_gt_m=IMPULSE_CLEARANCE,
        stable_keep_probability=.18,label='measured future teacher motion, 12 x 80 ms',scene='native forest'))
    fixed={}
    if args.paired_manifest:
        fixed={r['episode']:r for r in json.loads(args.paired_manifest.read_text())['episodes']
               if 'simulation_s' in r and r['episode']%args.shards==args.shard}
    indices=sorted(fixed) if args.paired_manifest else (args.shard+args.shards*j for j in range(args.episodes*(10 if args.teacher_eval else 1)))
    for idx in indices:
        seq=np.random.SeedSequence(args.seed,spawn_key=(idx,))
        seed=int(seq.generate_state(1)[0])
        rng=np.random.default_rng([seed,3])
        course=courses[0 if args.pilot else int(rng.integers(len(courses)))]
        ticks=600 if args.brake_transition else 1100 if args.pilot else int(rng.integers(args.duration_range[0],args.duration_range[1]+1))*100
        paired_source=Path(fixed[idx]['path']) if idx in fixed else None
        if paired_source is not None:
            assert seed==fixed[idx]['seed']
            if tuple(args.duration_range)==(20,40):
                assert ticks==json.loads((paired_source/'setup.json').read_text())['duration_ticks']
        dest=root/'episodes'/f'{idx:04d}'
        tmp=dest.with_suffix('.partial')
        tmp.mkdir()
        try:
            result=run_episode(tmp,seed,idx,args.pilot,ticks,course,args.teacher_eval,args.brake_transition,paired_source,args.preflight_only,args.native_detour,args.forecast_speed_limit,args.acceleration_decay_s,args.project_clearance,args.recover_terminal,args.accel_reference,args.prefix_tracking,args.opening_bridge,args.suffix_replan,args.reachable_chase,far_gap_range=tuple(args.far_gap_range))
        except (ValueError,AssertionError) as ex:
            (tmp/'exception.txt').write_text(traceback.format_exc())
            result=dict(episode=idx,seed=seed,accepted=False,completed=False,reasons=[str(ex) or type(ex).__name__])
            dump(tmp/'result.json',result)
            dump(tmp/'prefix_index.json',[])
        if result.get('accepted') and not args.teacher_eval:
            env=os.environ.copy()
            env.pop('PYTHONPATH',None)
            env.pop('LD_LIBRARY_PATH',None)
            subprocess.run([sys.executable,str(Path(__file__).with_name('pack_episode.py')),
                            str(tmp),str(args.visual_delay_ms)],env=env,check=True)
        tmp.rename(dest)
        runs.append(result)
        dump(root/'summary.json',dict(requested=args.episodes,finished=len(runs),episodes=runs))
        print(json.dumps(result),flush=True)
        started=sum('simulation_s' in r for r in runs)
        if args.teacher_eval and not args.paired_manifest and started>=args.episodes:
            break


if __name__=='__main__':
    main()
