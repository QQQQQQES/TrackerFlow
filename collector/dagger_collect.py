"""Student-in-the-Loop DAgger collector for TrackFlow-Amodal (pure-E2E student + CMPCC takeover).

Protocol (Section 5.3 of CMPCC_20261204 spec):
  1. Pure-E2E TrackFlow-Amodal student flies in native Unity forest at 25 Hz (40 ms).
  2. Whenever student drifts near a tree (clr < 0.82 m), near gap bounds (< 1.85 or > 4.90 m),
     or near target visibility loss (< 150 px), the frozen CMPCC teacher immediately takes over
     for 2.16-3.12 s to demonstrate a verified safe recovery (swerve / brake / recenter).
  3. Only verified expert recovery anchors (full 0.96 s of uninterrupted expert control,
     clr >= 0.45 m, gap in [1.2, 7.5] m, accel <= 7.0, |yaw_rate| <= 1.57) are written to
     prefix_index.json and packed into episode.h5 (with student-visited depth frames in their
     6-frame causal history!), followed by 14-face SFC corridor precomputation.

Launch via:
  bash scripts/run_unity_sim.sh --dagger --fixed-rho \
      --checkpoint assets/weights/v6_best.pt \
      --episodes 30 --seed 20261206 --shards 4 --shard 0
"""
from __future__ import annotations

import argparse
from collections import deque
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
from scipy.spatial.transform import Rotation
import torch

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from episodes import (  # noqa: E402
    BODY_CLEARANCE,
    DT,
    HISTORY,
    MAX_GAP,
    MIN_GAP,
    PLAN,
    WARM,
    adaptive_height,
    choose_initial,
    dump,
    geometry,
    ground_height,
    make_route,
    route_around_trees,
    sim,
    teacher,
)
from bounded_fit import bounded_label  # noqa: E402
from clearance_reference import try_references  # noqa: E402
from controls import fence_curve, handover_heading, relative_height  # noqa: E402
from infer_unity import eval_bernstein_100hz, load_student_model, observe_student  # noqa: E402
from visibility import VisibilityFallback  # noqa: E402


def run_dagger_episode(
    model,
    device: torch.device,
    use_bf16: bool,
    folder: Path,
    seed: int,
    index: int,
    ticks: int,
    course: dict,
    far_gap_range: tuple[float, float],
    replan_ms: int = 40,
    sample_steps: int = 2,
    lead_shift: int = 1,
    takeover_clr_m: float = 0.96,
    takeover_gap_lo: float = 1.85,
    takeover_gap_hi: float = 5.75,
    takeover_px_min: int = 150,
    min_takeover_ticks: int = 216,
    max_takeover_ticks: int = 312,
):
    rng = np.random.default_rng(seed)
    solve_reference = partial(teacher.engine.solve, solver_binary=os.environ.get("TF_V3_SOLVER_BINARY", str(teacher.engine.SOLVER)), fence=fence_curve)
    group, gap0, bearing = choose_initial(rng, pilot=False, far_gap_range=far_gap_range)

    sim.write_request("obstacle.csv", "none")
    sim.wait("obstacle.done").unlink()
    available = json.loads((teacher.TEACHER / "course_candidates.json").read_text())

    preflight = []
    valid = False
    for attempt in range(12):
        if attempt:
            course = available[int(rng.integers(len(available)))]
        direction = course["heading_rad"]
        origin = np.r_[course["origin_xy"], 1.8]
        origin[2] = sim.query(origin[None], False)[0] + 2.20
        feet, velocity, angles, arc, modes, segment_id = make_route(
            rng, False, origin, direction, ticks, gap0, actor_fence=True
        )
        route, detour = route_around_trees((feet, velocity, angles, arc, modes, segment_id), WARM, DT, ground_height, geometry)
        feet, velocity, angles, arc, modes, segment_id = route
        floor = origin[2] - 2.20
        origin[2] = max(feet[WARM, 2] + 1.15 + float(relative_height(gap0)), floor + sim.body_radius + BODY_CLEARANCE + 0.12)
        v0 = velocity[0]
        start = origin - WARM * DT * v0
        ego_clear = float(sim.query(start[None])[0])
        actor_clear = float(geometry(feet[::5] + [0.0, 0.0, 0.95]).min())
        valid = ego_clear >= BODY_CLEARANCE and actor_clear >= -0.10
        preflight.append(dict(course=course, attempt=attempt, ego_clearance_m=ego_clear, actor_probe_minus_body_radius_m=actor_clear, accepted=valid))
        if valid:
            break
    dump(folder / "route_checks.json", preflight)
    if not valid:
        raise ValueError("no_admissible_actor_route_or_initial_pose")

    yaw = direction + bearing
    state = np.r_[start, v0, np.zeros(3), Rotation.from_euler("z", yaw).as_quat()]
    initial = state.copy()
    rot = Rotation.from_quat(state[9:13])
    for _ in range(3):
        _, _, placed = sim.render(
            start + rot.apply([0.16, 0.0, 0.0]),
            rot.as_matrix() @ sim.camera_mount,
            feet[0], angles[0], 0.0, np.linalg.norm(v0), "bare",
        )
        if np.linalg.norm(placed - feet[0]) > 0.025:
            raise ValueError("reset_pose_mismatch")

    (folder / "rgbd").mkdir()
    tmp_solve = folder / "tmp_solve"
    tmp_solve.mkdir()
    dump(
        folder / "setup.json",
        dict(
            seed=seed, course=course, init_group=group, gap_requested=gap0,
            bearing_rad=bearing, dagger=True, duration_ticks=ticks,
            takeover_clr_m=takeover_clr_m,
        ),
    )

    replan_ticks = max(4, int(round(replan_ms / 10.0)))
    assert replan_ticks % 4 == 0
    d_ref_t = torch.tensor([[3.0]], dtype=torch.float32, device=device)

    frames = {}
    obs_by_tick = {}
    feat_by_tick = {}
    decisions = []
    takeovers = []
    states = [initial]
    issued = []
    owner = []
    source = []
    teacher_history = deque(maxlen=HISTORY + 1)

    mode = "student"  # "student" or "expert"
    takeover_start = -1
    takeover_min_end = -1
    takeover_max_end = -1
    # CMPCC expert state
    curve = None
    offset = 0
    source_tick = -1
    next_plan = WARM
    heading_rate = 0.0
    # Student state
    plan_cmds = None
    plan_offset = 0
    plan_source = -1

    failure = None
    first_unseen = None
    first_offscreen = None
    longest_offscreen = 0.0

    with teacher.dynamics(np.r_[start, v0, yaw]) as step:
        for k in range(WARM + ticks + 1):
            state = states[-1]
            teacher_history.append(velocity[k])
            gap = float(np.linalg.norm(feet[k, :2] - state[:2]))

            if k % 4 == 0 or k == WARM + ticks:
                meta, r_obs = observe_student(
                    state, states[max(0, k - 1)], feet[k], velocity[k], angles[k], arc[k],
                    folder / "rgbd", k, WARM, save_frames=True, use_gt_prompt=False,
                )
                frames[k] = meta
                obs_by_tick[k] = r_obs

                # Cache 1-frame visual token for fast student streaming
                d_t = torch.from_numpy(r_obs["depth_norm"]).to(device, non_blocking=True)[None, None]
                pm_t = torch.from_numpy(r_obs["prompt_mask"]).to(device, non_blocking=True)[None, None]
                bf_t = torch.from_numpy(r_obs["box_feat"]).to(device, non_blocking=True)[None]
                pv_t = torch.tensor([r_obs["prompt_valid"]], dtype=torch.bool, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    feat_by_tick[k] = model.visual_encoder.encode_single_frame(d_t, pm_t, bf_t, pv_t)

                if k >= WARM and meta["teacher_person_pixels"] < 30:
                    if first_unseen is None:
                        first_unseen = k
                else:
                    first_unseen = None
                if k >= WARM and meta["visibility_state"] == "out_of_frame":
                    if first_offscreen is None:
                        first_offscreen = k
                    longest_offscreen = max(longest_offscreen, (k - first_offscreen) * DT)
                    if longest_offscreen > 1.5:
                        failure = "out_of_frame_over_1p5s"
                        break
                else:
                    first_offscreen = None
                if first_unseen is not None and (k - first_unseen) * DT > 1.5:
                    failure = "continuous_loss_over_1p5s"
                    break

            clr = float(sim.query(state[None, :3])[0]) if (k >= WARM and k % 4 == 0) else 2.0
            if k >= WARM and k % 4 == 0:
                if clr <= 0.0:
                    failure = "body_collision"
                    break
                if clr < BODY_CLEARANCE:
                    failure = "body_clearance"
                    break
            if k >= WARM and not (MIN_GAP <= gap <= MAX_GAP):
                failure = "gap_hard_limit"
                break
            if k == WARM + ticks:
                break

            if k < WARM:
                cmd = np.r_[start + k * DT * v0, v0, np.zeros(3), yaw]
                actor = "warmup"
                src = -1
            else:
                # Check DAgger takeover trigger on 40 ms camera ticks while student is flying
                if mode == "student" and k % 4 == 0 and (WARM + ticks - k) >= 120:
                    reasons = []
                    if clr < takeover_clr_m:
                        reasons.append(f"clr={clr:.2f}")
                    if gap < takeover_gap_lo:
                        reasons.append(f"gap_lo={gap:.2f}")
                    if gap > takeover_gap_hi and k >= WARM + 60:
                        reasons.append(f"gap_hi={gap:.2f}")
                    if frames[k]["teacher_person_pixels"] < takeover_px_min:
                        reasons.append(f"vis_px={frames[k]['teacher_person_pixels']}")
                    if reasons:
                        mode = "expert"
                        takeover_start = k
                        takeover_min_end = k + min_takeover_ticks
                        takeover_max_end = k + max_takeover_ticks
                        curve = None
                        offset = 0
                        next_plan = k
                        if len(issued) >= 2:
                            heading_rate = float(((issued[-1][9] - issued[-2][9] + np.pi) % (2.0 * np.pi) - np.pi) / DT)
                        else:
                            heading_rate = 0.0
                        takeovers.append(dict(start_tick=k, reasons=reasons, start_clr_m=round(clr, 3), start_gap_m=round(gap, 3)))

                # Check handback from expert -> student at clean CMPCC plan boundaries
                if mode == "expert" and k == next_plan and k >= takeover_min_end:
                    recovered = (clr >= 1.05 and 2.15 <= gap <= 4.35 and frames[k]["teacher_person_pixels"] >= 200)
                    if recovered or k >= takeover_max_end:
                        takeovers[-1]["end_tick"] = k
                        takeovers[-1]["end_clr_m"] = round(clr, 3)
                        takeovers[-1]["end_gap_m"] = round(gap, 3)
                        takeovers[-1]["recovered"] = bool(recovered)
                        mode = "student"
                        plan_cmds = None
                        plan_offset = 0

                if mode == "expert":
                    if k == next_plan:
                        history = list(range(k - HISTORY, k + 1, 8))
                        acc = state[6:9] if curve is None else curve[2, offset]
                        fallback = VisibilityFallback(teacher, 0.0 if first_unseen is None else (k - first_unseen) * DT, label_fn=bounded_label)
                        ctrl, new, pick, quality, _ = teacher.choose(
                            state, yaw, acc, feet[k] + [0.0, 0.0, 1.15],
                            np.array(teacher_history)[::5], tmp_solve / str(k),
                            gap_bounds=(MIN_GAP, MAX_GAP), candidate_observer=fallback.observe,
                            solve_reference=solve_reference, height_policy=adaptive_height,
                            label_fn=bounded_label, forecast_speed_limit=4.0,
                            opening_bridge=True,
                        )
                        if new is None and (alternate := fallback.pick()) is not None:
                            ctrl, new, pick, quality = alternate
                        if new is None:
                            pv = state[:9].reshape(3, 3).copy()
                            pv[2] = acc
                            fc, tv = teacher.predict_ground_target(
                                feet[k] + [0.0, 0.0, 1.15], np.array(teacher_history)[::5], 0.05,
                                responsive_braking=True, responsive_acceleration=True, target_speed_limit=4.0,
                            )
                            extra, records = try_references(
                                teacher, pv, yaw, fc, tv, tmp_solve / str(k), solve_reference,
                                adaptive_height(fc, pv), fallback,
                            )
                            if extra is None:
                                extra = fallback.pick()
                            if extra is None and len(records) == 12:
                                extra, tail = try_references(
                                    teacher, pv, yaw, fc, tv, tmp_solve / str(k), solve_reference,
                                    adaptive_height(fc, pv), fallback, remaining=True,
                                )
                                if extra is None and tail:
                                    extra = fallback.pick()
                            if extra is not None:
                                ctrl, new, pick, quality = extra
                        if new is not None:
                            curve, offset, source_tick = new, 0, k
                            decisions.append(dict(tick=k, owner="expert", selected=pick, source_tick=k))
                            next_plan = k + PLAN
                        else:
                            decisions.append(dict(tick=k, owner="expert", selected=None, reason="no_feasible_expert_action"))
                            failure = "no_feasible_expert_action"
                            break
                    if curve is None or offset >= curve.shape[1] - 1:
                        failure = "no_executable_expert_action"
                        break
                    cmd = teacher.command_at(curve, offset, yaw, state, feet[k])
                    desired = np.arctan2(feet[k, 1] - state[1], feet[k, 0] - state[0])
                    cmd[-1], heading_rate = handover_heading(yaw, heading_rate, desired, DT)
                    yaw = float(cmd[-1])
                    offset += 1
                    actor = "expert" if k - source_tick < PLAN else "held_previous"
                    src = source_tick
                else:
                    # Pure-E2E student flying at 25 Hz (40 ms)
                    if plan_cmds is None or plan_offset >= len(plan_cmds):
                        hist_ticks = [k - 8 * (5 - i) for i in range(6)]
                        cached_frames = [feat_by_tick[t] for t in hist_ticks]
                        rot_k = Rotation.from_quat(state[9:13])
                        fwd_k = rot_k.apply([1.0, 0.0, 0.0])
                        yaw_k = float(np.arctan2(fwd_k[1], fwd_k[0]))
                        v0_flu = rot_k.inv().apply(state[3:6])
                        decision_s = (k - WARM) * DT
                        avail_s = np.array([obs_by_tick[t]["t_s"] for t in hist_ticks], dtype=np.float32)
                        delay_t = torch.from_numpy(np.clip(decision_s - avail_s, 0.0, 2.0)).to(device)[None]
                        v0_t = torch.from_numpy(v0_flu.astype(np.float32)).to(device)[None]
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            out = model.sample_cached_multi(
                                cached_frames=cached_frames, v0=v0_t, delay_s=delay_t,
                                d_ref=d_ref_t, num_hypotheses=1, steps=sample_steps, project_dynamics=True,
                            )
                        a_ctrl = out["a_ctrl"][0].float().cpu().numpy()
                        w_ctrl = out["w_ctrl"][0].float().cpu().numpy()
                        if lead_shift > 0:
                            s_a = min(lead_shift, len(a_ctrl) - 1)
                            s_w = min(lead_shift, len(w_ctrl) - 1)
                            a_ctrl = np.concatenate([a_ctrl[s_a:], np.repeat(a_ctrl[-1:], s_a, axis=0)], axis=0)
                            w_ctrl = np.concatenate([w_ctrl[s_w:], np.repeat(w_ctrl[-1:], s_w, axis=0)], axis=0)
                        if len(issued) > 0:
                            a_prev_flu = rot_k.inv().apply(issued[-1][6:9])
                            a_ctrl = a_ctrl.copy()
                            a_ctrl[0] = 0.55 * a_prev_flu + 0.45 * a_ctrl[0]
                            a_ctrl[1] = 0.15 * a_prev_flu + 0.85 * a_ctrl[1]
                            if len(issued) >= 2:
                                w_prev = float(((issued[-1][9] - issued[-2][9] + np.pi) % (2.0 * np.pi) - np.pi) / DT)
                                w_ctrl = w_ctrl.copy()
                                w_ctrl[0] = 0.50 * w_prev + 0.50 * w_ctrl[0]
                        plan_cmds = eval_bernstein_100hz(
                            a_ctrl, w_ctrl, v0_flu, state[:3], rot_k, yaw_k, horizon_s=0.96, num_steps=replan_ticks, dt=DT
                        )
                        plan_offset = 0
                        plan_source = k
                    cmd = plan_cmds[plan_offset]
                    plan_offset += 1
                    yaw = float(cmd[9])
                    actor = "student"
                    src = plan_source

            states.append(step(cmd))
            issued.append(cmd)
            owner.append(actor)
            source.append(src)

    # Post-episode audit: extract ONLY causally independent, physics-verified expert recovery windows
    states = np.array(states)
    n = len(states)
    owner_arr = np.array(owner)
    source_arr = np.array(source, dtype=np.int64)
    cv = geometry(states[:, :3])
    gap_arr = np.linalg.norm(states[:, :2] - feet[:n, :2], axis=1)
    floor = ground_height(np.c_[states[:, :2], states[:, 2] + 4.0])
    ground_body = states[:, 2] - floor - sim.body_radius
    z_reference = feet[:n, 2] + 1.15 + relative_height(gap_arr)
    speeds = np.linalg.norm(states[:, 3:6], axis=1)
    acceleration = np.linalg.norm(states[:, 6:9], axis=1)
    rotations = Rotation.from_quat(states[:, 9:13])
    angular = (rotations[:-1].inv() * rotations[1:]).as_rotvec() / DT
    forward = rotations.as_matrix()[:, :, 0]
    yaw_rate = np.r_[0.0, np.diff(np.unwrap(np.arctan2(forward[:, 1], forward[:, 0]))) / DT]

    body_collision = bool(cv.min() <= 0.0)
    sustained_offscreen = bool(longest_offscreen > 1.5)

    # Keep EVERY verified expert recovery anchor with full 0.96 s safe expert execution
    # (and >= 0.40 s safety buffer before any failure termination so failed tails never leak in)
    safe_horizon_end = n - 1 if failure is None else max(WARM, n - 40)
    keep = []
    if not body_collision and not sustained_offscreen:
        for d in decisions:
            if d.get("owner") != "expert" or d.get("selected") is None:
                continue
            k = int(d["tick"])
            stop = k + 96
            if k < WARM or stop >= safe_horizon_end or k + PLAN > len(owner_arr):
                continue
            if not (np.all(owner_arr[k:stop] == "expert") and np.all(source_arr[k : k + PLAN] == k)):
                continue
            # Per-window hard safety & dynamics verification (Section 4 & 5.2 of spec)
            if (
                cv[k : stop + 1].min() < BODY_CLEARANCE
                or gap_arr[k : stop + 1].min() < MIN_GAP
                or gap_arr[k : stop + 1].max() > MAX_GAP
                or acceleration[k : stop + 1].max() > 7.0
                or speeds[k : stop + 1].max() > 5.15
                or np.max(np.abs(yaw_rate[k : stop + 1])) > 1.57
            ):
                continue
            if not teacher.engine.inside(states[k : stop + 1, :2], 0.1):
                continue
            keep.append(dict(tick=k, end_tick_exclusive=k + PLAN, dagger_recovery=True))

    accepted = bool(len(keep) >= 3 and not body_collision and not sustained_offscreen)
    np.savez_compressed(
        folder / "trace.npz",
        states=states,
        time=(np.arange(n) - WARM) * DT,
        feet=feet[:n],
        target_velocity=velocity[:n],
        ground_body_clearance=ground_body,
        z_reference=z_reference,
        target_mode=modes[:n],
        target_segment_id=segment_id[:n],
        gap=gap_arr,
        clearance=cv,
        issued_so3=issued,
        owner=owner_arr,
        source_tick=source_arr,
        yaw_rate_radps=yaw_rate,
        angular_rate_flu=angular,
    )
    dump(folder / "frames.json", list(frames.values()))
    dump(folder / "decisions.json", decisions)
    dump(folder / "events.json", takeovers)
    dump(folder / "prefix_index.json", keep)

    # Cleanup temp CMPCC solver subdirs to save disk space
    import shutil
    shutil.rmtree(tmp_solve, ignore_errors=True)

    result = dict(
        episode=index,
        seed=seed,
        dagger=True,
        completed=(n == WARM + ticks + 1 and failure is None),
        accepted=accepted,
        failure=failure,
        simulation_s=max(0, n - 1 - WARM) * DT,
        takeover_count=len(takeovers),
        dagger_anchors=len(keep),
        body_collision=body_collision,
        min_clearance_m=float(cv.min()),
        min_gap_m=float(gap_arr[WARM:].min()) if n > WARM else 0.0,
        max_gap_m=float(gap_arr[WARM:].max()) if n > WARM else 0.0,
        student_ticks=int(np.sum(owner_arr == "student")),
        expert_ticks=int(np.sum(owner_arr == "expert")),
    )
    dump(folder / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--duration-range", type=int, nargs=2, default=(14, 22))
    parser.add_argument("--far-gap-range", type=float, nargs=2, default=(4.5, 6.0))
    parser.add_argument("--takeover-clr", type=float, default=0.96)
    parser.add_argument("--fixed-rho", action="store_true")
    parser.add_argument("--recover-terminal", action="store_true")
    parser.add_argument("--visual-delay-ms", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model = load_student_model(args.checkpoint, device)

    courses = json.loads((teacher.TEACHER / "course_candidates.json").read_text())
    root = teacher.OUT
    dump(
        root / "protocol.json",
        dict(
            mode="student_dagger_round1",
            checkpoint=str(args.checkpoint),
            seed=args.seed,
            episodes=args.episodes,
            shard=args.shard,
            shards=args.shards,
            duration_range_s=list(args.duration_range),
            far_gap_range_m=list(args.far_gap_range),
            takeover_clr_m=args.takeover_clr,
        ),
    )

    runs = []
    for j in range(args.episodes):
        idx = args.shard + args.shards * j
        seq = np.random.SeedSequence(args.seed, spawn_key=(idx,))
        seed = int(seq.generate_state(1)[0])
        rng = np.random.default_rng([seed, 3])
        course = courses[int(rng.integers(len(courses)))]
        ticks = int(rng.integers(args.duration_range[0], args.duration_range[1] + 1)) * 100
        dest = root / "episodes" / f"{idx:04d}"
        tmp = dest.with_suffix(".partial")
        tmp.mkdir()
        try:
            result = run_dagger_episode(
                model=model, device=device, use_bf16=use_bf16,
                folder=tmp, seed=seed, index=idx, ticks=ticks, course=course,
                far_gap_range=tuple(args.far_gap_range),
                takeover_clr_m=args.takeover_clr,
            )
        except (ValueError, AssertionError) as ex:
            (tmp / "exception.txt").write_text(traceback.format_exc())
            result = dict(episode=idx, seed=seed, dagger=True, accepted=False, completed=False, reasons=[str(ex) or type(ex).__name__])
            dump(tmp / "result.json", result)
            dump(tmp / "prefix_index.json", [])

        if result.get("accepted"):
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            env.pop("LD_LIBRARY_PATH", None)
            subprocess.run(
                [sys.executable, str(SRC_DIR / "pack_episode.py"), str(tmp), str(args.visual_delay_ms)],
                env=env, check=True,
            )

        tmp.rename(dest)
        runs.append(result)
        dump(root / "summary.json", dict(requested=args.episodes, finished=len(runs), episodes=runs))
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
