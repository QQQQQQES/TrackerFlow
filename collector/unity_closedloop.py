"""Receding-horizon CMPCC and SO3 execution, with native Unity scene checks."""
from pathlib import Path
import json
import os
import sys
import time
import subprocess
import tempfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

base = Path(__file__).resolve().parent
out = Path(os.environ.get('TF_CMPCC_RUN', str(base.parent / 'outputs' / 'run')))
root = base.parent
io = out / 'io'
if str(base) not in sys.path:
    sys.path.insert(0, str(base))
from adaptive_teacher import engine, MOUNT, plan, predict_ground_target, bernstein_label
from camera_pose_contract import UNITY_FROM_ROS as M

cv2.setNumThreads(2)
seq = 0
dt = .01
replan_ticks = 24
target_stop = 16.0
body_radius = .33
mount_degrees = float(os.environ.get('TF_CMPCC_CAMERA_MOUNT_DEG', '15'))
camera_mount = Rotation.from_euler('y', -mount_degrees, degrees=True).as_matrix()


def wait(name, value=None):
    deadline = time.monotonic() + 20
    file = io / name
    while time.monotonic() < deadline:
        if file.exists() and (value is None or file.read_text().strip() == value):
            return file
        if (io/'error.txt').exists():
            raise RuntimeError((io/'error.txt').read_text())
        time.sleep(.005)
    raise TimeoutError(name)


def write_request(name, values):
    tmp = io / (name + '.tmp')
    tmp.write_text(values)
    tmp.replace(io / name)


def query(points, actual_height=True):
    rows = np.c_[points, points[:, 2]] if actual_height else points
    write_request('geometry.csv', '\n'.join(','.join(map(str, [i, *p])) for i, p in enumerate(rows)))
    wait('donegeo').unlink()
    vals = np.loadtxt(io/'geo.tmp', delimiter=',', ndmin=2)
    np.testing.assert_array_equal(vals[:, 0], np.arange(len(points)))
    if actual_height and os.environ.get('TF_V3_REJECT_UNSUPPORTED_CLEARANCE')=='1':
        # Native support can be absent for a proposed point under the terrain.
        # Reject just that point as occupied; preserve the original distance at valid points.
        return np.where(vals[:,2]==1, vals[:,5], 0.) - body_radius
    assert np.all(vals[:, 2] == 1)
    return vals[:, 5] - body_radius if actual_height else vals[:, 1] - 1.5


def query_visibility(camera, target):
    write_request('sight.csv', '\n'.join(','.join(map(str,[i,*a,*b])) for i,(a,b) in enumerate(zip(camera,target))))
    wait('donesight').unlink()
    rows = np.loadtxt(io/'sight.tmp', delimiter=',', ndmin=2)
    np.testing.assert_array_equal(rows[:,0], np.arange(len(camera)))
    return rows[:,1]


def render(camera, rot, feet, actor_heading, phase, speed, mode):
    global seq
    seq += 1
    q = Rotation.from_matrix(M @ rot @ M.T).as_quat()
    write_request('request', ','.join(map(str, [seq, *camera, 0, *feet, actor_heading, phase, speed, *q, mode])))
    wait('response', str(seq))
    meta = np.loadtxt(io/'frame_meta.csv', delimiter=',')
    np.testing.assert_allclose(meta[3:6], camera, atol=.001)
    np.testing.assert_allclose(meta[18:21], rot[:, 0], atol=.001)
    return cv2.imread(str(io/'rgb.jpg')), cv2.imread(str(io/'depth.png'), -1), meta[9:12]


def target_route(ego, mode):
    # Walking target: slow down near the drone, start again, turn, then stop.
    time_axis = np.arange(-50, 12001)*dt
    if mode == 'brake':
        knots = [-.5, .8, 2.8, 6., 7., 120.]
        speeds = [.9, .9, .18, .18, 0., 0.]
        angle = np.zeros_like(time_axis)
    elif mode in ('tree_turn','controlled_turn','heldout_right'):
        knots = [-.5, 4., 8., target_stop, 120.]
        speeds = [1., 1., .65, 0., 0.]
        angle = np.clip(.20*time_axis, -.1, 1.03)
        if mode == 'heldout_right':
            angle = -angle
    else:
        knots = [-.5, 1.3, 3.5, 5., 6.5, 9., 13., target_stop, 120.]
        speeds = [.85, .85, .22, .22, 1., 1., .65, 0., 0.]
        angle = np.interp(time_axis, [0., 7., 10., 120.], [0., 0., .95, .95])
    speed = np.interp(time_axis, knots, speeds)
    vel = np.c_[speed*np.cos(angle), speed*np.sin(angle), np.zeros(len(speed))]
    disp = np.vstack([np.zeros(3), np.cumsum(.5*(vel[1:]+vel[:-1])*dt, axis=0)])
    xy = ego[:2] + [8. if mode == 'controlled_turn' else 5. if mode in ('tree_turn','heldout_right') else 3.6, 0.] + disp[:, :2] - disp[50, :2]
    nmove = int((7. if mode == 'brake' else target_stop)/dt)+51
    ground = query(np.c_[xy[:nmove:5], np.full(len(xy[:nmove:5]), ego[2])], False)
    z = np.interp(np.arange(len(xy)), np.arange(0,nmove,5), ground)
    return np.c_[xy, z], vel, angle, speed, np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]


def roll(mode, start, duration):
    dest = out / mode
    dest.mkdir(exist_ok=True)
    feet, velocity, actor_heading, actor_speed, arc = target_route(start, mode)
    stem = feet + [0., 0., 1.15]
    n = int(round(duration/dt))
    rows, decisions = [], []
    driver = Path(os.environ.get('TF_SO3_DRIVER_BINARY', str(root/'assets'/'bin'/'dynamics_driver')))
    process = subprocess.Popen([str(driver)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    heading = 0.
    state = np.r_[start, np.zeros(6), 0., 0., 0., 1.]

    def send(values):
        process.stdin.write(' '.join(map(str, values))+'\n')
        process.stdin.flush()

    send(np.r_[start, 0., 0., 0., heading])
    previous = None
    offset = 0
    reason = 'completed'
    elapsed = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix='tf_unity_cmpcc_') as tmp:
            for tick in range(n+1):
                tar = stem[tick+50]
                gap = np.linalg.norm(tar[:2]-state[:2])
                rows.append(np.r_[state, heading, gap])
                if tick == n:
                    break
                if tick % replan_ticks == 0:
                    history = velocity[tick+10:tick+51:5]
                    forecast, tv = predict_ground_target(tar, history, .05)
                    pva = state[:9].reshape(3, 3).copy()
                    # Fuse the measured position and velocity with the acceleration of the active reference at the splice.
                    pva[2] = previous[2, offset] if previous is not None and offset < previous.shape[1] else 0.
                    selected_controls = None
                    if np.linalg.norm(pva[1:]) < .06 and np.linalg.norm(forecast[-1]-forecast[0]) < .01 and abs(gap-3.) < .18:
                        pva[1:] = 0.
                        candidate = np.repeat(pva[:, None], len(engine.T), axis=1)
                        records = {}
                        selected_controls = np.repeat(pva[0][None], 8, axis=0)
                        picked = 'settled_hold'
                        # The hold gate is rechecked against the camera and native colliders during replay.
                    else:
                        def clearance(points):
                            base_clear = engine.WORLD.native(points)
                            if mode != 'controlled_turn':
                                return base_clear
                            delta = np.maximum(abs(points[..., :2] - [13.55,-56.55]) - .26, 0.)
                            return np.minimum(base_clear, np.linalg.norm(delta, axis=-1))

                        native_distance = (lambda points: query(points)+body_radius) if os.environ.get('TF_CMPCC_NATIVE_REPLAN') == '1' else None
                        def terrain_height_reference(xy, initial_z):
                            floor = query(np.c_[xy,np.full(len(xy), initial_z+.35)], False)
                            desired = np.maximum(floor + 1.23, start[2])
                            z = float(initial_z)
                            samples = [z]
                            step = engine.NOM_T[1]-engine.NOM_T[0]
                            for goal_height in desired[1:]:
                                z += np.clip(2.4*(goal_height-z), -.45, .55)*step
                                samples.append(float(z))
                            return samples

                        best, records, _ = plan(pva, forecast, tv, heading, clearance, Path(tmp)/str(tick),
                                                body_distance=native_distance,
                                                sight_clearance=query_visibility if os.environ.get('TF_CMPCC_NATIVE_SIGHT') == '1' else None,
                                                terrain_recovery=os.environ.get('TF_CMPCC_TERRAIN_RECOVERY') == '1',
                                                visibility_commit_s=.48 if os.environ.get('TF_CMPCC_RECEDING_SIGHT') == '1' else None,
                                                reference_speed_limit=float(os.environ.get('TF_CMPCC_REFERENCE_SPEED', '5')),
                                                height_reference=terrain_height_reference if os.environ.get('TF_CMPCC_TERRAIN_HEIGHT') == '1' else None,
                                                camera_mount=camera_mount)
                        picked = None if best is None else best[1]
                        candidate = None if best is None else bernstein_label(best[2])[1]
                        selected_controls = None if best is None else best[3]
                    decisions.append({'t': tick*dt, 'selected': picked, 'candidates': records,
                                      'ego_reference_pva_world': pva.tolist(),
                                      'target_position_world': tar.tolist(),
                                      'causal_target_velocity_history_world': history.tolist(),
                                      'target_prediction_world_25ms_grid': forecast.tolist(),
                                      'teacher_controls_world': None if selected_controls is None else selected_controls.tolist()})
                    if candidate is not None:
                        previous, offset = candidate, 0
                    if tick % 240 == 0:
                        print(mode, round(tick*dt,2), 'gap', round(gap,2), 'choice',picked,'wall',round(time.monotonic()-elapsed,1),flush=True)
                if previous is None or offset >= previous.shape[1]-1:
                    reason = 'no_feasible_plan_or_remaining_prefix'
                    break
                desired = np.arctan2(tar[1]-state[1], tar[0]-state[0])
                heading += np.clip((desired-heading+np.pi)%(2*np.pi)-np.pi,-.01,.01)
                send(np.r_[previous[:,offset].ravel(), heading])
                state = np.fromstring(process.stdout.readline(), sep=' ')
                assert state.size == 13 and np.isfinite(state).all()
                offset += 1
                if tick % replan_ticks == 0:
                    if query(state[None,:3])[0] <= 0:
                        reason = 'native_body_contact'
                        rows.append(np.r_[state,heading,np.linalg.norm(stem[tick+51,:2]-state[:2])])
                        break
    finally:
        process.stdin.close()
        process.wait(timeout=5)
    states = np.array(rows)
    N = len(states)
    clear = np.concatenate([query(positions) for positions in np.array_split(states[:,:3], max(1, int(np.ceil(N/500))))])
    np.savez_compressed(dest/'trace.npz', time=np.arange(N)*dt, states=states, clearance=clear,
                        feet=feet[50:50+N], velocity=velocity[50:50+N], actor_heading=actor_heading[50:50+N],
                        actor_speed=actor_speed[50:50+N], arc=arc[50:50+N])
    (dest/'decisions.json').write_text(json.dumps(decisions))
    print(mode, 'execution done', N, reason, flush=True)
    return record_video(dest, reason, duration)


def record_video(dest, reason, requested):
    z = np.load(dest/'trace.npz')
    ego = z['states']
    timestamps = z['time']
    enc = subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24',
                            '-s','960x590','-r','25/2','-i','-','-c:v','libx264',
                            '-pix_fmt','yuv420p','-movflags','+faststart',str(dest/'follow.mp4')],stdin=subprocess.PIPE)
    observations = []
    try:
        for i in range(0,len(ego),8):
            R = Rotation.from_quat(ego[i,9:13]).as_matrix()
            cam = ego[i,:3] + .16*R[:,0]
            view = R @ camera_mount
            args = (cam,view,z['feet'][i],z['actor_heading'][i],z['arc'][i]/1.5,z['actor_speed'][i])
            rgb,dep,feet = render(*args,'bare')
            _,empty,_ = render(*args,'empty')
            local = (feet + [0.,0.,.9]-cam) @ view
            h,w = dep.shape
            focal = h/2/np.tan(np.pi/6)
            pixels = 0
            bbox = None
            if local[0] > .1:
                cx,cy = [w/2-focal*local[1]/local[0],h/2-focal*local[2]/local[0]]
                y,x = np.ogrid[:h,:w]
                roi = (abs(x-cx)<focal*1.1/local[0]) & (abs(y-cy)<focal*1.55/local[0])
                mask = (dep>0) & ((empty.astype(float)-dep)>50) & (abs(dep/1000-local[0])<1.2) & roi
                num,_,stats,_ = cv2.connectedComponentsWithStats(mask.astype('uint8'))
                if num>1:
                    bx,by,bw,bh,pixels = map(int,stats[np.argmax(stats[1:,4])+1])
                    if pixels >= 30:
                        bbox = [bx,by,bw,bh]
                        cv2.rectangle(rgb,(bx,by),(bx+bw,by+bh),(30,240,240),1)
            observations.append({'t':float(timestamps[i]),'visible':bbox is not None,'pixels':pixels,'box':bbox,
                                 'edge_touch':None if bbox is None else bool(min(bx,by,w-bx-bw,h-by-bh)<=1)})
            image = np.zeros((590,960,3),np.uint8)
            image[:540] = cv2.resize(rgb,(960,540))
            line = f'{dest.name}  {timestamps[i]:05.2f}s  gap {ego[i,-1]:.2f}m  UAV {np.linalg.norm(ego[i,3:5]):.2f}m/s  target {z["actor_speed"][i]:.2f}m/s'
            cv2.putText(image,line,(12,559),0,.61,(255,255,255),1,cv2.LINE_AA)
            cv2.putText(image,f'Unity clearance {z["clearance"][i]:.2f}m  |  person pixels {pixels}',(12,581),0,.53,(225,225,225),1,cv2.LINE_AA)
            enc.stdin.write(image.tobytes())
    finally:
        enc.stdin.close()
        assert enc.wait()==0
    (dest/'visibility.json').write_text(json.dumps(observations))
    clear = z['clearance']
    speed = np.linalg.norm(ego[:,3:5],axis=1)
    gap = ego[:,-1]
    stopped = (timestamps >= (7 if dest.name=='brake' else target_stop))
    lost = [x['t'] for x in observations if not x['visible']]
    touches = [x['t'] for x in observations if x['edge_touch']]
    report = {'requested_s':requested,'camera_mount_up_deg':mount_degrees,'duration_s':float(timestamps[-1]),'stop_reason':reason,
              'gap_range_m':[float(gap.min()),float(gap.max())],'gap_end_m':float(gap[-1]),
              'uav_speed_max_mps':float(speed.max()),'target_speed_max_mps':float(z['actor_speed'].max()),
              'body_clearance_min_m':float(clear.min()),'body_overlap_samples_100hz':int(np.sum(clear<=0)),
              'visibility_checked_frames':len(observations),'lost_frames':len(lost),
              'first_lost_s':None if not lost else lost[0],'actor_touches_image_edge_frames':len(touches),
              'after_stop_hold_seconds':float(stopped.sum()*dt),
              'after_stop_gap_range_m':None if not stopped.any() else [float(gap[stopped].min()),float(gap[stopped].max())],
              'after_stop_gap_2p7_to_3p3_fraction':None if not stopped.any() else float(np.mean((gap[stopped]>=2.7)&(gap[stopped]<=3.3))),
              'after_stop_last_uav_speed_mps':None if not stopped.any() else float(speed[-1])}
    (dest/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    wait('ready')
    results = {}
    cases = [(name, duration, [11., -56., 1.6]) for name,duration in [('brake',9.6),('main_120s',120.)]]
    if os.environ.get('TF_CMPCC_CASE') == 'hold':
        cases = [('brake',120.,[11.,-56.,1.6])]
    elif os.environ.get('TF_CMPCC_CASE') == 'heldout':
        cases = [('heldout_right',28.,[14.,-100.5,1.585])]
    elif os.environ.get('TF_CMPCC_CASE') == 'cylinder':
        cases = [('controlled_turn', 28., [11.,-56.,1.6])]
    elif out != base:
        sites = json.loads((base/'native_tree_candidates.json').read_text())
        cases = [('tree_turn', 28., sites[0]['start'])]
    for name, duration, seed in cases:
        start = np.array(seed)
        start[2] = query(start[None], False)[0] + 1.48
        if name in ('tree_turn', 'controlled_turn'):
            path = start + np.linspace(0.,3.,151)[:,None]*[1.,0.,0.]
            (out/'straight_probe.json').write_text(json.dumps({'min_unity_body_clearance_m':float(query(path).min())})+'\n')
        results[name] = roll(name, start, duration)
        (out/'result.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__ == '__main__':
    main()
