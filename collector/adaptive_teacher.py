"""Offline target-conditioned reference generator around the existing CMPCC solver."""
from math import comb
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT)]
import cmpcc_engine as engine
from camera_pose_contract import camera_states
from env_support import MOUNT


FOLLOW_GAP = 3.
SPEED_LIMIT = 5.
ACCEL_LIMIT = 3.
BRAKE_LIMIT = 2.5
MIN_BODY_CLEAR = .45
BODY_RADIUS = .33


def predict_ground_target(position, velocity_history, sample_dt, *, responsive_braking=False, responsive_acceleration=False, target_speed_limit=6., acceleration_decay_s=None):
    """Estimate longitudinal acceleration and turn rate from causal velocities."""
    if len(velocity_history) < 3 or sample_dt <= 0 or not np.isfinite(velocity_history).all():
        raise ValueError('Insufficient valid target velocity history')
    speed = np.linalg.norm(velocity_history[:, :2], axis=1)
    times = sample_dt * np.arange(1-len(speed), 1)
    t = engine.NOM_T
    angle = np.zeros(len(t))
    acceleration = np.clip(np.polyfit(times, speed, 1)[0], -2., 2.)
    if responsive_braking:
        recent = np.diff(speed[-4:]) / sample_dt
        if np.count_nonzero(recent < -.4) >= 2:
            acceleration = np.clip(min(acceleration, np.median(recent)), -4.5, 2.)
    if responsive_acceleration:
        recent = np.diff(speed[-4:]) / sample_dt
        if np.count_nonzero(recent > .30)>=2:
            acceleration=np.clip(max(acceleration,np.median(recent)),0.,3.5)
    if speed[-1] > .15:
        # A stationary sample has no heading. Including atan2(0, 0)
        # would turn straight launches into artificial heading changes.
        stationary = np.flatnonzero(speed <= .15)
        first_moving = stationary[-1] + 1 if stationary.size else 0
        moving = velocity_history[first_moving:]
        headings = np.unwrap(np.arctan2(moving[:, 1], moving[:, 0]))
        turn_rate = 0.
        if headings.size >= 3:
            turn_rate = np.clip(np.polyfit(times[first_moving:], headings, 1)[0], -.75, .75)
        angle = headings[-1] + turn_rate*t
    else:
        acceleration = 0.
    if acceleration_decay_s is not None and acceleration_decay_s<=0:
        raise ValueError('acceleration_decay_s must be positive')
    impulse=t if acceleration_decay_s is None else -acceleration_decay_s*np.expm1(-t/acceleration_decay_s)
    future_speed = np.clip(speed[-1] + acceleration*impulse, 0., target_speed_limit)
    velocity = np.c_[future_speed*np.cos(angle), future_speed*np.sin(angle), np.zeros(len(t))]
    steps = .5 * (velocity[1:] + velocity[:-1]) * np.diff(t)[:, None]
    return position + np.vstack([np.zeros(3), np.cumsum(steps, axis=0)]), velocity


def motion_reference(pva, target_positions, target_velocities, *, acceleration_limit=ACCEL_LIMIT,
                     braking_limit=BRAKE_LIMIT, speed_limit=SPEED_LIMIT, braking_lead=0.):
    """Integrate a target-relative speed reference on the solver's 2 s grid."""
    t = engine.NOM_T
    dt = t[1] - t[0]
    p = pva[0, :2].copy()
    v = pva[1, :2].copy()
    positions = [p.copy()]
    for i,(target, velocity) in enumerate(zip(target_positions[:-1], target_velocities[:-1])):
        ray = target[:2] - p
        gap = np.linalg.norm(ray)
        direction = ray / max(gap, 1e-6)
        gap_error = gap - FOLLOW_GAP
        radial_target = velocity[:2] @ direction
        # Reduce closing speed in proportion to remaining gap and braking room.
        correction = np.clip(1.3 * gap_error, -1.2, np.sqrt(2 * braking_limit * max(gap_error, 0)))
        if braking_lead:
            closing=float((v[:2]-velocity[:2])@direction)
            preview=min(len(target_velocities)-1,i+round(braking_lead/dt))
            rate=float((target_velocities[preview,:2]-velocity[:2])@direction)
            correction+=min(rate,0.)-.30*max(closing,0.)
        radial_speed = max(radial_target + correction, 0.)
        desired = velocity[:2] + (radial_speed - radial_target) * direction
        desired *= min(1., speed_limit / max(np.linalg.norm(desired), 1e-6))
        change = desired - v
        limit = braking_limit if change @ v < 0 else acceleration_limit
        v += change * min(1., limit * dt / max(np.linalg.norm(change), 1e-6))
        p += dt * v
        positions.append(p.copy())
    return np.c_[positions, np.full(len(t), pva[0, 2])]


def bernstein_label(planned):
    t = engine.T
    horizon = t[-1]
    u = t / horizon
    basis = lambda degree: np.stack([comb(degree, k) * u**k * (1-u)**(degree-k)
                                     for k in range(degree+1)], axis=1)
    p, v, a = planned[:, 0]
    fixed = np.stack([p, p + v*horizon/7, p + 2*v*horizon/7 + a*horizon**2/42])
    position_basis = basis(7)
    free = np.linalg.lstsq(position_basis[:, 3:], planned[0] - position_basis[:, :3] @ fixed, rcond=None)[0]
    controls = np.vstack([fixed, free])
    reconstructed = np.stack([position_basis @ controls,
                              7/horizon * basis(6) @ np.diff(controls, axis=0),
                              42/horizon**2 * basis(5) @ np.diff(controls, n=2, axis=0)])
    fit = float(np.linalg.norm(reconstructed[0]-planned[0], axis=1).max())
    return controls, reconstructed, fit


def stop_recovery_reference(pva, target_positions, target_velocities, speed_limit):
    """Follow a stopped or braking target while shedding lateral velocity."""
    t=engine.NOM_T
    dt=t[1]-t[0]
    p=pva[0,:2].copy()
    v=pva[1,:2].copy()
    positions=[p.copy()]
    for target,tv in zip(target_positions[:-1],target_velocities[:-1]):
        line=target[:2]-p
        gap=np.linalg.norm(line)
        direction=line/max(gap,1e-6)
        relative=v-tv[:2]
        desired=tv[:2]+np.clip(2.0*(gap-FOLLOW_GAP),-.65,1.1)*direction
        desired*=min(1.,speed_limit/max(np.linalg.norm(desired),1e-6))
        error=desired-v
        lateral=relative-(relative@direction)*direction
        acceleration=2.7*error-1.0*lateral
        acceleration*=min(1.,3.6/max(np.linalg.norm(acceleration),1e-6))
        v+=dt*acceleration
        p+=dt*v
        positions.append(p.copy())
    return np.c_[positions,np.full(len(t),pva[0,2])]


def score(pva, target, target_vel, distance, heading, *, body_rotation=None, body_distance=None, sight_clearance=None, visibility_commit_s=None, camera_mount=MOUNT, require_full_actor=False, execution_speed_limit=SPEED_LIMIT, gap_bounds=(2.5, np.inf)):
    pos, vel, acc = pva
    gap = np.linalg.norm(pos[:, :2] - target[:, :2], axis=1)
    clearance = (distance if body_distance is None else body_distance)(pos) - BODY_RADIUS
    rot, cam, _, yaw = camera_states(pos, acc, target, engine.T, heading)
    if body_rotation is not None:
        rot = body_rotation
        cam = pos + .16 * rot[:, :, 0]
        yaw = np.unwrap(np.arctan2(rot[:, 1, 0], rot[:, 0, 0]))
    local = np.einsum('nji,nj->ni', rot @ camera_mount, target - cam)
    forward = local[:, 0]
    frame_margin = np.minimum(forward * np.tan(np.deg2rad(27)) - abs(local[:, 2]),
                               forward * (np.tan(np.deg2rad(30)) * 16/9 - .10) - abs(local[:, 1]))
    rays = cam[:, None] + (target - cam)[:, None] * np.linspace(.03, .97, 32)[None, :, None]
    los_clearance = distance(rays) if sight_clearance is None else sight_clearance(cam, target)
    metrics = {
        'gap_min_m': float(gap.min()), 'gap_end_m': float(gap[-1]),
        'body_clearance_min_m': float(clearance.min()),
        'los_clearance_proxy_m': float(los_clearance.min()),
        'fov_margin_m': float(frame_margin.min()), 'forward_min_m': float(forward.min()),
        'speed_max_mps': float(np.linalg.norm(vel[:, :2], axis=1).max()),
        'accel_max_mps2': float(np.linalg.norm(acc, axis=1).max()),
        'yaw_rate_max_radps': float(np.max(abs(np.diff(yaw))) / engine.DT),
        'velocity_xy_0p4_mps': vel[40, :2].tolist(),
        'accel_xy_0p12_mps2': acc[12, :2].tolist(),
        'position_xy_1p6_m': pos[-1, :2].tolist(),
    }
    committed = engine.T <= visibility_commit_s + 1e-9 if visibility_commit_s is not None else slice(None)
    fov_visible = (forward > .5) & (frame_margin >= 0)
    if require_full_actor:
        camera_rotation = rot @ camera_mount
        # Target position represents torso, 1.15 m above local terrain.
        # Check head/foot and a horizontal half-width over the whole label.
        corners = target[:,None,:] + np.array([[0.,0.,-1.15],[0.,0.,.70]])[None]
        corners = corners[:,:,None,:] + camera_rotation[:,None,None,:,1]*np.array([-.28,.28])[None,None,:,None]
        local_box = np.einsum('nji,nabj->nabi', camera_rotation,corners-cam[:,None,None])
        box_forward = local_box[...,0]
        vertical_margin = box_forward*np.tan(np.deg2rad(28.5))-abs(local_box[...,2])
        horizontal_margin = box_forward*(np.tan(np.deg2rad(30))*16/9-.05)-abs(local_box[...,1])
        fov_visible &= ((box_forward>.5)&(vertical_margin>=0)&(horizontal_margin>=0)).all(axis=(1,2))
    sight_visible = los_clearance >= .10 if los_clearance.ndim == 1 else (los_clearance >= .10).all(axis=1)
    visible = fov_visible & sight_visible
    metrics['predicted_visible_fraction'] = float(np.mean(visible))
    metrics['first_predicted_loss_s'] = None if visible.all() else float(engine.T[np.argmax(~visible)])
    valid = (gap.min() >= gap_bounds[0] and gap.max() <= gap_bounds[1] and clearance.min() >= MIN_BODY_CLEAR
             and visible[committed].all() and metrics['speed_max_mps'] <= execution_speed_limit
             and metrics['accel_max_mps2'] <= 7. and metrics['yaw_rate_max_radps'] <= 1.57)
    relative_velocity = vel[-1, :2] - target_vel[-1, :2]
    cost = np.mean((gap - FOLLOW_GAP)**2) + 2 * (gap[-1] - FOLLOW_GAP)**2 + .3 * (relative_velocity @ relative_velocity)
    if visibility_commit_s is not None:
        cost += 15. * np.mean(~visible)
    return dict(metrics, accepted=bool(valid), cost=float(cost))


def paired_native_measurements(curves, target, heading, body_distance, sight_clearance):
    """Keep each trajectory's point order while sharing two native requests."""
    lengths=[curve.shape[1] for curve in curves]
    xyz=np.concatenate([curve[0] for curve in curves],axis=0)
    camera=np.concatenate([camera_states(curve[0],curve[2],target,engine.T,heading)[1]
                           for curve in curves],axis=0)
    clearance=np.asarray(body_distance(xyz))
    visibility=np.asarray(sight_clearance(camera,np.concatenate([target]*len(curves),axis=0)))
    if len(clearance)!=sum(lengths) or len(visibility)!=sum(lengths):
        raise ValueError('Malformed paired native measurement response')
    return tuple(zip(np.split(clearance,np.cumsum(lengths)[:-1]),
                     np.split(visibility,np.cumsum(lengths)[:-1])))


def score_pair(planned, reconstructed, target, target_vel, distance, heading, *,
               batch=False, trace=None, **kwargs):
    if not batch and trace is None:
        return tuple(score(curve,target,target_vel,distance,heading,**kwargs)
                     for curve in (planned,reconstructed))
    body_distance=kwargs.pop('body_distance')
    sight_clearance=kwargs.pop('sight_clearance')
    curves=(planned,reconstructed)
    if batch:
        measurements=paired_native_measurements(curves,target,heading,body_distance,sight_clearance)
    else:
        measurements=tuple((body_distance(curve[0]),
                            sight_clearance(camera_states(curve[0],curve[2],target,engine.T,heading)[1],target))
                           for curve in curves)
    out=tuple(score(curve,target,target_vel,distance,heading,body_distance=lambda _, b=b: b,
                    sight_clearance=lambda _, __, v=v: v,**kwargs)
              for curve,(b,v) in zip(curves,measurements))
    if trace is not None:
        trace(curves,measurements,out)
    return out


def trail_chase(pva,target_positions,target_velocities,trail,speed_cap,distance):
    """Construct follow references from the actor's measured recent path."""
    from scipy.interpolate import PchipInterpolator
    p=pva[0]
    trace=np.vstack([trail[:,:2],target_positions[1:,:2]])
    start=np.argmin(np.linalg.norm(trace-p[:2],axis=1))
    trace=trace[start:]
    points=np.vstack([p[:2],trace])
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    arc,i=np.unique(arc,return_index=True)
    if len(arc)<4 or arc[-1]<2.:return []
    trace=points[i]
    loose=[]
    delta=np.gradient(trace,arc,axis=0)
    norm=np.linalg.norm(delta,axis=1)
    side=np.c_[-delta[:,1],delta[:,0]]/np.maximum(norm[:,None],1e-7)
    for width in (0.,.7,-.7,1.4,-1.4,2.,-2.):
        u=np.clip(arc/3.,0.,1.)
        shifted=trace+width*(u*u*(3.-2.*u))[:,None]*side
        interp=PchipInterpolator(arc,shifted,axis=0)
        initial=np.linalg.norm(pva[1,:2])
        t=engine.NOM_T
        speed=np.minimum(np.minimum(speed_cap,np.linalg.norm(target_velocities[:,:2],axis=1)+1.25),initial+3.9*t)
        v=np.r_[0.,np.cumsum((speed[1:]+speed[:-1])*.5*np.diff(t))]
        xy=interp(np.clip(v,0.,arc[-1]))
        route=np.c_[xy,np.full(len(xy),p[2])]
        c=distance(route[::3]).min()
        loose.append((float(3.*max(.78-c,0.)+.4*abs(np.linalg.norm(xy[-1]-target_positions[-1,:2])-3.)),
                      f'trail_catch_{width:g}',route))
    return [(name,path) for _,name,path in sorted(loose,key=lambda row:row[0])[:4]]


def routed_chase(pva, target_positions, target_velocities, speed_cap, distance, *, high_speed=False):
    """Search a spatial bypass beyond the local polynomial candidate family."""
    import heapq
    from scipy.interpolate import PchipInterpolator

    p=pva[0].copy()
    target=target_positions[-1,:2]
    offset=target-p[:2]
    gap=np.linalg.norm(offset)
    if gap<4.:
        return []
    # Keep the spatial reference long enough for the two-second speed profile.
    # Otherwise clamping progress at its end introduces an artificial stop.
    reach = max(13., 2.*speed_cap + 1.) if high_speed else 13.
    goal=p[:2]+max(2.,min(reach,gap-2.8))*offset/gap
    low=np.minimum(p[:2],goal)-3.6
    high=np.maximum(p[:2],goal)+3.6
    step=.27
    size=np.ceil((high-low)/step).astype(int)+1
    ij=np.indices(size).transpose(1,2,0)
    points=low+step*ij
    clearance=distance(np.concatenate((points,np.broadcast_to(p[2],(*size,1))),axis=-1))
    start=tuple(np.clip(np.rint((p[:2]-low)/step).astype(int),0,size-1))
    moves=[(a,b) for a in (-1,0,1) for b in (-1,0,1) if (a,b)!=(0,0)]
    goal_idx=np.rint((goal-low)/step).astype(int)
    paths=[]
    for threshold in (.91,.81):
        score={start:0.}
        parent={}
        queue=[(0.,0.,start)]
        end=None
        while queue:
            _,cost,node=heapq.heappop(queue)
            if cost>score.get(node,float('inf')):continue
            if np.linalg.norm(np.asarray(node)-goal_idx)<2.2:
                end=node
                break
            for dx,dy in moves:
                q=(node[0]+dx,node[1]+dy)
                if not (0<=q[0]<size[0] and 0<=q[1]<size[1]):continue
                c=clearance[q]
                if c<threshold:continue
                new=cost+np.hypot(dx,dy)*(1.+.12/max(.15,c-.67))
                if new<score.get(q,float('inf')):
                    score[q]=new
                    parent[q]=node
                    priority=new+np.linalg.norm(np.asarray(q)-goal_idx)
                    heapq.heappush(queue,(priority,new,q))
        if end is None:continue
        nodes=[end]
        while nodes[-1]!=start:
            nodes.append(parent[nodes[-1]])
        path=np.asarray([p[:2]]+[points[x] for x in nodes[-2::-1]])
        if len(path)<3:continue
        # Shortcut only segments whose whole centerline clears the same map threshold.
        kept=[path[0]]
        ix=0
        while ix<len(path)-1:
            chosen=ix+1
            for j in range(len(path)-1,ix+1,-1):
                line=path[ix]+np.linspace(0,1,24)[:,None]*(path[j]-path[ix])
                if np.min(distance(np.c_[line,np.full(len(line),p[2])]))>=threshold:
                    chosen=j
                    break
            kept.append(path[chosen])
            ix=chosen
        xy=np.asarray(kept)
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        if arc[-1]<=.25:continue
        curve=PchipInterpolator(arc,xy,axis=0)
        v0=np.linalg.norm(pva[1,:2])
        mover=np.linalg.norm(target_velocities[:,:2],axis=1)
        t=engine.NOM_T
        for gain in (2.85,3.7):
            desired=np.minimum(np.minimum(speed_cap,v0+gain*t),np.maximum(v0*.9,mover+.9))
            progress=np.r_[0.,np.cumsum(.5*(desired[1:]+desired[:-1])*np.diff(t))]
            if high_speed and progress[-1]>arc[-1]:
                tangent = xy[-1]-xy[-2]
                tangent /= np.linalg.norm(tangent)
                label=curve(np.minimum(progress,arc[-1]))
                label += np.maximum(progress-arc[-1],0.)[:,None]*tangent
            else:
                label=curve(np.clip(progress,0.,arc[-1]))
            paths.append((f'routed_catch_{threshold:g}_{gain:g}',np.c_[label,np.full(len(t),p[2])]))
    return paths


def chase_corridor_candidates(pva, target_positions, target_velocities, speed_cap, map_distance, *, extended_bypass=False):
    """Propose acceleration and local detours around blocked pursuit corridors."""
    candidates=[]
    forward=target_positions[0,:2]-pva[0,:2]
    forward/=max(np.linalg.norm(forward),1e-7)
    side=np.array([-forward[1],forward[0],0.])
    grid=engine.NOM_T
    for accel in (2.6,3.6,4.3):
        chase=motion_reference(pva,target_positions,target_velocities,
            acceleration_limit=accel,braking_limit=3.5,speed_limit=speed_cap)
        candidates.append((f'catch_accel_{accel:g}',chase))
        for width in (.85,1.55,2.35):
            reaches=(.82,1.28,1.65,2.05) if extended_bypass else (.82,1.28)
            for reach in reaches:
                shape=np.clip(grid/reach,0.,1.)
                shape=shape**3*(10.-15.*shape+6.*shape**2)
                for side_sign in [-1,1]:
                    shifted=chase+side_sign*width*shape[:,None]*side
                    candidates.append((f'catch_detour_{accel:g}_{side_sign}_{width:g}_{reach:g}',shifted))
    references=np.stack([path[::4] for _,path in candidates])
    clear=map_distance(references)
    mismatch=np.linalg.norm(references[:,-1,:2]-target_positions[-1,:2],axis=1)
    speeds=np.linalg.norm(references[:,-1,:2]-pva[0,:2],axis=1)
    rank=4.*np.maximum(.79-clear.min(1),0.)+.58*abs(mismatch-3.)-.10*speeds
    if extended_bypass:
        terminal_velocity=(references[:,-1]-references[:,-2])/.1
        tail=references[:,-1,None]+terminal_velocity[:,None]*np.linspace(.08,.48,6)[None,:,None]
        rank+=6.*np.maximum(.90-map_distance(tail).min(axis=1),0.)
    # The survey only ranks possibilities. Exact geometry and all dynamic
    # gates are still applied by CMPCC and the native validation below.
    return [candidates[i] for i in np.argsort(rank)[:(13 if extended_bypass else 9)]]


def braking_corridors(pva, distance):
    """Propose checked stopping paths that can turn away from a blocked pursuit."""
    velocity = pva[1, :2]
    speed = np.linalg.norm(velocity)
    if speed < .5:
        return []
    t = engine.NOM_T
    yaw = np.arctan2(velocity[1], velocity[0])
    candidates = []
    for deceleration in (2.6, 3.6, 4.6):
        magnitude = np.maximum(speed - deceleration*t, 0.)
        for yaw_rate in (0., -.45, .45, -.85, .85):
            angle = yaw + yaw_rate*t
            velocities = magnitude[:,None] * np.c_[np.cos(angle), np.sin(angle)]
            displacements = .5*(velocities[1:] + velocities[:-1])*np.diff(t)[:,None]
            xy = pva[0,:2] + np.vstack([np.zeros(2), np.cumsum(displacements, axis=0)])
            candidates.append((f'backup_brake_{deceleration:g}_{yaw_rate:g}', np.c_[xy, np.full(len(t),pva[0,2])]))
    clearances = distance(np.stack([path[::4] for _, path in candidates])).min(axis=1)
    return [candidates[i] for i in np.argsort(-clearances)[:6]]


def narrow_bypass_candidates(reference, pva, distance):
    """Make small, early lateral shifts around narrow clearance bottlenecks."""
    direction = reference[-1,:2]-reference[0,:2]
    norm = np.linalg.norm(direction)
    if norm < 4.:
        return []
    normal = np.array([-direction[1],direction[0],0.])/norm
    times = engine.NOM_T
    forward = np.maximum(np.linalg.norm(pva[1,:2]), 2.)
    travel = np.r_[0., np.cumsum(np.linalg.norm(np.diff(reference[:,:2],axis=0),axis=1))]
    candidates = []
    for width in (.25,.45,.70,1.05,1.45):
        for sign in (-1,1):
            for length in (max(4.,forward*.8), max(6.,forward*1.3)):
                u = np.clip(travel/length,0.,1.)
                blend = u**3*(10.-15.*u+6.*u**2)
                shifted = reference+sign*width*blend[:,None]*normal
                candidates.append((f'narrow_bypass_{width:g}_{sign}_{length:g}',shifted))
    xy = np.stack([path[::2] for _,path in candidates])
    center_clearance = distance(xy).min(axis=1)
    v_end = (xy[:,-1]-xy[:,-2])/(2.*(times[1]-times[0]))
    tail = xy[:,-1,None]+v_end[:,None]*np.linspace(.1,.65,7)[None,:,None]
    tail_clearance = distance(tail).min(axis=1)
    widths = np.repeat((.25,.45,.70,1.05,1.45),4)
    cost = 12.*np.maximum(.85-center_clearance,0.) + 8.*np.maximum(.85-tail_clearance,0.) + .16*widths
    # Keep proposals from both sides so an approximation error cannot hide
    # the entire alternative side before the exact Unity corridor solve.
    signs = np.tile((-1,-1,1,1),5)
    keep = [i for s in (-1,1) for i in np.argsort(np.where(signs==s,cost,np.inf))[:2]]
    return [candidates[i] for i in keep]


def plan(pva, target_positions, target_velocities, heading, distance, output, *, body_distance=None, sight_clearance=None, terrain_recovery=False, visibility_commit_s=None, reference_speed_limit=SPEED_LIMIT, height_reference=None, camera_mount=MOUNT, require_full_actor=False, execution_speed_limit=SPEED_LIMIT, high_speed_bypass=False, causal_recovery=False, obstacle_context=None, fast_accept=None, acceleration_search=False, routed_acceleration=False, observed_trail=None, short_chase_bridge=False, brake_on_blockage=False, continuation_preference=False, stop_recovery=False,
         batch_native_score=False, score_observer=None, gap_bounds=(2.5, np.inf), solve_reference=engine.solve, label_fn=bernstein_label, commit_rank=None):
    assert target_positions.shape == target_velocities.shape == (len(engine.NOM_T), 3)
    if not np.isfinite(target_positions).all() or not np.isfinite(target_velocities).all():
        raise ValueError('Nonfinite target state')
    dt = np.diff(engine.NOM_T)[:, None]
    modeled_steps = .5 * (target_velocities[1:] + target_velocities[:-1]) * dt
    if (np.linalg.norm(np.diff(target_positions, axis=0) - modeled_steps, axis=1).max() > .015
            or np.max(abs(target_velocities[:, 2])) > 1.5):
        raise ValueError('Target position/velocity disagreement or implausible ground-target vertical speed')
    output.mkdir(parents=True, exist_ok=True)
    track = motion_reference(pva, target_positions, target_velocities, speed_limit=reference_speed_limit)
    target = np.stack([np.interp(engine.T, engine.NOM_T, x) for x in target_positions.T], axis=1)
    tv = np.stack([np.interp(engine.T, engine.NOM_T, x) for x in target_velocities.T], axis=1)
    displacement = track[-1, :2] - track[0, :2]
    heading_normal = np.array([-np.sin(heading), np.cos(heading), 0.])
    gentle = motion_reference(pva, target_positions, target_velocities,
                              acceleration_limit=1.35, braking_limit=1.25, speed_limit=reference_speed_limit)
    candidates = [('direct', track), ('gentle_direct', gentle)]
    if stop_recovery:
        candidates.insert(0,('radial_stop_recovery',
            stop_recovery_reference(pva,target_positions,target_velocities,reference_speed_limit)))

    candidates.extend(
        (f'direct_accel_{limit:g}', motion_reference(pva, target_positions, target_velocities,
                                                 acceleration_limit=limit, braking_limit=min(BRAKE_LIMIT, limit),
                                                 speed_limit=reference_speed_limit))
        for limit in (1.8, 2.2, 2.6)
    )
    if np.linalg.norm(displacement) > .6:
        sidestep = motion_reference(pva, target_positions, target_velocities,
                                   acceleration_limit=1.55, speed_limit=reference_speed_limit if high_speed_bypass else min(2.4, reference_speed_limit))
        travel = np.r_[0., np.cumsum(np.linalg.norm(np.diff(sidestep[:, :2], axis=0), axis=1))]
        progress = np.clip(travel / (max(2.1,np.linalg.norm(pva[1,:2])*.78) if high_speed_bypass else 2.1), 0., 1.)
        blend = (1 - np.cos(np.pi * progress)) / 2
        candidates.extend((name, sidestep + sign * 1.55 * blend[:, None] * heading_normal)
                          for name, sign in [('left', 1), ('right', -1)])
    if causal_recovery:
        candidates.extend(
            (f'causal_brake_{lead:g}', motion_reference(
                pva,target_positions,target_velocities,acceleration_limit=2.8,
                braking_limit=limit,speed_limit=reference_speed_limit,braking_lead=lead))
            for lead,limit in [(.12,3.2),(.23,4.),(.35,4.5)]
        )
    if obstacle_context is not None:
        # Use a fixed obstacle-relative station instead of regenerating a
        # fresh lateral wiggle at every replan while alongside the trunk.
        center,axis=obstacle_context
        normal=np.array([-axis[1],axis[0]])
        start_station=float((pva[0,:2]-center)@axis)
        start_lateral=float((pva[0,:2]-center)@normal)
        start_speed=max(.35,float(pva[1,:2]@axis))
        smooth=lambda u: (lambda a:a*a*(3.-2.*a))(np.clip(u,0.,1.))
        for speed_fraction in (1.,.83,.69):
            relative=motion_reference(pva,target_positions,target_velocities,
                                      acceleration_limit=2.75,braking_limit=3.7,
                                      speed_limit=min(reference_speed_limit,max(2.8,start_speed*speed_fraction+.8)),
                                      braking_lead=.12)
            station=(relative[:,:2]-center)@axis
            # Start the maneuver several metres upstream at high speed.
            approach=smooth((station+max(5.8,start_speed*1.4))/max(4.5,start_speed*1.05))
            leave=smooth((station-.8)/max(3.8,start_speed*.82))
            natural=(relative[:,:2]-center)@normal
            for sign in (-1,1):
                for width in (1.16,1.46,1.82):
                    lat=natural+(sign*width-natural)*approach*(1.-leave)
                    # Blend from the measured lateral coordinate, avoiding
                    # a fresh offset step when a prior bypass is in progress.
                    lat+= (start_lateral-lat[0])*np.exp(-engine.NOM_T/.42)
                    coords=center+station[:,None]*axis+lat[:,None]*normal
                    candidates.append((f'station_bypass_{sign}_{width:g}_{speed_fraction:g}',
                                       np.c_[coords,relative[:,2]]))
    if require_full_actor and np.linalg.norm(displacement) > .6:
        # A slower sidestep lets a downward-mounted camera retain the head
        # during forward tilt without giving up lateral obstacle clearance.
        for ramp_accel, cap in [(1.05, 1.45), (.8, 1.25)]:
            cautious = motion_reference(pva, target_positions, target_velocities,
                                        acceleration_limit=ramp_accel, speed_limit=cap)
            travel = np.r_[0., np.cumsum(np.linalg.norm(np.diff(cautious[:, :2], axis=0), axis=1))]
            blend = (1 - np.cos(np.pi * np.clip(travel / 1.5, 0., 1.))) / 2
            candidates.extend((f'{name}_view_{cap:g}', cautious + sign*.95*blend[:,None]*heading_normal)
                              for name,sign in [('left',1),('right',-1)])
    if terrain_recovery:
        for speed_limit in (1.6, 2.4, 3.0):
            slow = motion_reference(pva, target_positions, target_velocities, acceleration_limit=1.4,
                                    braking_limit=1.6, speed_limit=min(speed_limit, reference_speed_limit))
            candidates.append((f'direct_cap_{speed_limit:g}', slow))
        # Smoothly restore clearance over uphill terrain without a height step at the splice.
        u = np.clip(engine.NOM_T / 1.6, 0., 1.)
        rise = u**3 * (10 + u * (-15 + 6*u))
        candidates.extend((f'{name}_{height:g}m_rise', reference + rise[:,None]*[0.,0.,height])
                          for height in [.38, .65]
                          for name, reference in [('gentle_direct', gentle), ('direct', track)])
    if acceleration_search and (np.linalg.norm(target_velocities[0,:2])>1.25
            and np.linalg.norm(pva[0,:2]-target_positions[0,:2])>3.18):
        candidates=chase_corridor_candidates(pva,target_positions,target_velocities,
                  reference_speed_limit,distance,extended_bypass=continuation_preference)+candidates
    if routed_acceleration and np.linalg.norm(target_velocities[0,:2])>1.15:
        candidates=routed_chase(pva,target_positions,target_velocities,reference_speed_limit,distance,
                                high_speed=reference_speed_limit>8.)+candidates
    if continuation_preference and np.linalg.norm(pva[1,:2])>=4.:
        candidates=narrow_bypass_candidates(track,pva,distance)+candidates
    if observed_trail is not None and np.linalg.norm(target_velocities[0,:2])>1.15:
        candidates=trail_chase(pva,target_positions,target_velocities,observed_trail,
                               reference_speed_limit,distance)+candidates
    records = {}
    best = None
    if fast_accept is not None and obstacle_context is not None:
        candidates.sort(key=lambda candidate: not candidate[0].startswith('station_bypass'))
    if fast_accept is not None and obstacle_context is None and causal_recovery:
        newest=np.linalg.norm(target_velocities[0,:2])-np.linalg.norm(target_velocities[8,:2])
        if newest>.12:
            candidates.sort(key=lambda candidate: not candidate[0].startswith('causal_brake'))
    if brake_on_blockage:
        candidates.extend(braking_corridors(pva, distance))
    bridge_durations = (2., 1.6)
    current_gap = np.linalg.norm(pva[0, :2] - target_positions[0, :2])
    if short_chase_bridge and np.linalg.norm(target_velocities[0, :2]) > .25 and current_gap > 3.05:
        bridge_durations = (.8, 1.2, 2., 1.6)
    for name, reference in candidates:
        backup = name.startswith('backup_brake_')
        if backup and best is not None and not best[1].startswith('backup_brake_'):
            break
        if height_reference is not None:
            reference = reference.copy()
            height_bias = reference[:,2] - pva[0,2]
            reference[:,2] = height_reference(reference[:,:2], pva[0,2]) + height_bias
        if name.endswith('_rise') and best is not None and records[best[1]]['predicted_visible_fraction'] >= .99:
            continue
        if name in ('left', 'right') and best is not None and records[best[1]]['predicted_visible_fraction'] >= .99:
            continue
        if np.linalg.norm(pva[1:]) < 1e-8 and np.max(np.linalg.norm(reference - pva[0], axis=1)) < 1e-6:
            planned = np.repeat(pva[:, None], len(engine.T), axis=1)
            method = 'explicit_hold'
        else:
            diagnostics = []
            solved = solve_reference(reference, pva, execution_speed_limit, output / name, clearance_query=distance if body_distance is None else body_distance, diagnostics=diagnostics, bridge_durations=(.55, .8, 1.2) if backup else bridge_durations)
            if solved is None:
                records[name] = {'accepted': False, 'reason': 'corridor_or_solver_failure', 'diagnostics': diagnostics}
                continue
            model = solved[0]
            t = np.arange(len(model)) * .05
            values = np.stack([np.interp(engine.T, t, c) for c in model[:, :9].T], axis=1)
            planned = values.reshape(-1, 3, 3).transpose(2, 0, 1)
            np.testing.assert_allclose(planned[:, 0], pva, atol=1e-9)
            method = 'cmpcc'
        controls, reconstructed, fit = label_fn(planned)
        score_trace=None if score_observer is None else (
            lambda curves,measurements,scores: score_observer(name,curves,target,tv,heading,measurements,scores,fit))
        result,label = score_pair(planned,reconstructed,target,tv,distance,heading,
            batch=batch_native_score,trace=score_trace,body_distance=body_distance,
            sight_clearance=sight_clearance,visibility_commit_s=visibility_commit_s,
            camera_mount=camera_mount,require_full_actor=require_full_actor,
            execution_speed_limit=execution_speed_limit,gap_bounds=gap_bounds)
        accepted = bool(result['accepted'] and label['accepted'] and fit <= .12)
        records[name] = dict(result, accepted=accepted, method=method,
                             original_reference_accepted=result['accepted'],
                             bernstein_fit_max_m=fit, bernstein=label)
        cost = result['cost']
        if accepted and stop_recovery:
            gap=np.linalg.norm(reconstructed[0,:,:2]-target[:,:2],axis=1)
            cost+=7.*np.mean(np.maximum(gap-3.22,0.)**2)
            cost+=2.*np.mean(np.linalg.norm(reconstructed[1,:, :2]-tv[:,:2],axis=1)**2)

        if accepted and continuation_preference:
            tail = reconstructed[0,-1] + reconstructed[1,-1]*np.linspace(.08,.52,7)[:,None]
            tail_clearance = float(distance(tail).min())
            records[name]['survey_tail_center_clearance_m'] = tail_clearance
            cost += 48.*max(.97-tail_clearance,0.)**2
        if accepted and commit_rank is not None:
            cost=(commit_rank(reconstructed,target,tv),cost)
        if accepted and (best is None or cost < best[0]):
            best = cost, name, planned, controls
        if accepted and commit_rank is None and fast_accept is not None and fast_accept(label):
            best = result['cost'], name, planned, controls
            break
    return best, records, target
