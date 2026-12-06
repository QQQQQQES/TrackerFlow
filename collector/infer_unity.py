"""Closed-loop Unity evaluation bridge for TrackFlow-Amodal student checkpoints.

Runs TrackFlow-Amodal in the exact same native Unity forest, 100 Hz SO3 dynamics,
bare-actor renderer, and HOG prompt detector as the CMPCC v3 teacher—with ZERO
privileged information leaked to the student policy.

Launch via:
  bash scripts/run_unity_sim.sh --infer-unity \
      --checkpoint assets/weights/v6_best.pt \
      --episodes 20 --seed 1204 --duration-range 12 20 --far-gap-range 4.5 6.0
"""
from __future__ import annotations

import argparse
from collections import deque
import json
from math import comb
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import torch.nn.functional as F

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
    choose_initial,
    dump,
    geometry,
    ground_height,
    make_route,
    relative_height,
    route_around_trees,
    sim,
    teacher,
)
from trackflow.amodal_model import TrackFlowAmodal  # noqa: E402
from trackflow.local_bev import depth_frame_to_world_points, minpool2x2_depth_mm, rasterize_local_bev  # noqa: E402


def _bernstein_row(u: float, degree: int) -> np.ndarray:
    return np.array([comb(degree, i) * (u ** i) * ((1.0 - u) ** (degree - i)) for i in range(degree + 1)], dtype=np.float64)


def eval_bernstein_100hz(
    a_ctrl: np.ndarray,
    w_ctrl: np.ndarray,
    v0_flu: np.ndarray,
    anchor_pos: np.ndarray,
    anchor_rot: Rotation,
    anchor_yaw: float,
    horizon_s: float = 0.96,
    num_steps: int = 12,
    dt: float = 0.01,
) -> np.ndarray:
    """Analytically evaluate C1-anchored 5th-order Bernstein controls into 100 Hz world SO3 cmds.

    Returns: (num_steps, 10) array of [px, py, pz, vx, vy, vz, ax, ay, az, yaw] in WORLD frame.
    """
    c = np.zeros((6, 3), dtype=np.float64)
    c[1] = (horizon_s / 5.0) * v0_flu
    beta = (horizon_s ** 2) / 20.0
    for i in range(4):
        c[i + 2] = 2.0 * c[i + 1] - c[i] + beta * a_ctrl[i]

    v_ctrl = (5.0 / horizon_s) * (c[1:] - c[:-1])  # (5, 3)

    psi_ctrl = np.zeros(6, dtype=np.float64)
    for i in range(5):
        psi_ctrl[i + 1] = psi_ctrl[i] + (horizon_s / 5.0) * w_ctrl[i]

    cmds = np.zeros((num_steps, 10), dtype=np.float64)
    for s in range(num_steps):
        u = ((s + 1) * dt) / horizon_s
        p_flu = _bernstein_row(u, 5) @ c
        v_flu = _bernstein_row(u, 4) @ v_ctrl
        a_flu = _bernstein_row(u, 3) @ a_ctrl
        psi_rel = float(_bernstein_row(u, 5) @ psi_ctrl)
        cmds[s, 0:3] = anchor_pos + anchor_rot.apply(p_flu)
        cmds[s, 3:6] = anchor_rot.apply(v_flu)
        cmds[s, 6:9] = anchor_rot.apply(a_flu)
        cmds[s, 9] = anchor_yaw + psi_rel
    return cmds


def observe_student(state, prev, foot, velocity, angle, stride, folder, k, warm_ticks, save_frames, max_depth=15.0, use_gt_prompt=False):
    """Render native RGB-D, run deployed HOG detector, and log audit-only visibility."""
    rot = Rotation.from_quat(state[9:13])
    camera = state[:3] + rot.apply([0.16, 0.0, 0.0])
    view = rot.as_matrix() @ sim.camera_mount
    args = (camera, view, foot, angle, stride / 1.5, np.linalg.norm(velocity))
    rgb, depth, placed = sim.render(*args, "bare")
    rgb_sequence = sim.seq
    _, empty, _ = sim.render(*args, "empty")
    if np.linalg.norm(placed - foot) > 0.025 or depth.dtype != np.uint16 or rgb.shape[:2] != depth.shape:
        raise ValueError("native_pose_or_rgbd_alignment")

    # Audit-only visibility mask (NEVER passed to student)
    local = (placed + [0.0, 0.0, 0.9] - camera) @ view
    mask = np.zeros_like(depth, dtype=np.uint8)
    truth_box = None
    if local[0] > 0.1:
        h, w = depth.shape
        focal = h / (2.0 * np.tan(np.pi / 6.0))
        y, x = np.ogrid[:h, :w]
        cx, cy = w / 2.0 - focal * local[1] / local[0], h / 2.0 - focal * local[2] / local[0]
        roi = (abs(x - cx) < focal * 1.1 / local[0]) & (abs(y - cy) < focal * 1.55 / local[0])
        foreground = (depth > 0) & ((empty.astype(float) - depth) > 50) & (abs(depth / 1000.0 - local[0]) < 1.2) & roi
        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(foreground.astype(np.uint8))
        if n_cc > 1:
            person = 1 + np.argmax(stats[1:, 4])
            mask[labels == person] = 1
            truth_box = stats[person, :4]
    visible = int(mask.sum())

    # Deployed HOG detector on native RGB (matching episodes.py exact JPEG roundtrip or direct BGR)
    rp, dp, mask_file = f"{k:05d}_rgb.jpg", f"{k:05d}_depth.png", f"{k:05d}_mask.png"
    if save_frames:
        cv2.imwrite(str(folder / mask_file), mask)
        cv2.imwrite(str(folder / rp), rgb)
        cv2.imwrite(str(folder / dp), depth)
    boxes, conf = teacher.HOG.detectMultiScale(
        rgb, winStride=(4, 4), padding=(12, 12), scale=1.04, hitThreshold=0.0
    )
    hog_box = boxes[0] if len(boxes) == 1 else None
    hog_conf = float(conf[0]) if len(boxes) == 1 else None

    loss = "visible"
    if visible < 30:
        h, w = depth.shape
        forward = local[0]
        tan_v = np.tan(np.pi / 6.0)
        in_frustum = forward > 0 and abs(local[1]) <= forward * tan_v * w / h and abs(local[2]) <= forward * tan_v
        if not in_frustum:
            loss = "out_of_frame"
        elif sim.query_visibility(camera[None], (placed + [0.0, 0.0, 0.9])[None])[0] < 0.1:
            loss = "occluded"
        else:
            loss = "in_frame_low_pixels"

    # Build deployment-only preprocessed tensors for this frame (or GT box for diagnostic ablation)
    depth_norm = np.clip(depth.astype(np.float32) * 0.001, 0.0, max_depth) / float(max_depth)
    h, w = depth_norm.shape
    prompt_mask = np.zeros((h, w), dtype=np.float32)
    box_feat = np.zeros((6,), dtype=np.float32)
    prompt_valid = False
    active_box = truth_box if (use_gt_prompt and truth_box is not None and visible >= 30) else hog_box
    active_conf = 2.0 if (use_gt_prompt and truth_box is not None and visible >= 30) else hog_conf
    if active_box is not None:
        bx, by, bw, bh = [float(v) for v in active_box]
        x0, x1 = int(np.clip(round(bx), 0, w)), int(np.clip(round(bx + bw), 0, w))
        y0, y1 = int(np.clip(round(by), 0, h)), int(np.clip(round(by + bh), 0, h))
        if x1 > x0 and y1 > y0:
            prompt_mask[y0:y1, x0:x1] = 1.0
            roi_d = depth_norm[y0:y1, x0:x1]
            pos_d = roi_d[roi_d > 0]
            d_box = float(np.median(pos_d)) if pos_d.size > 0 else 0.0
            margin = float(active_conf) if (active_conf is not None and np.isfinite(active_conf)) else 0.0
            box_feat[:] = [
                (0.5 * (x0 + x1)) / w,
                (0.5 * (y0 + y1)) / h,
                (x1 - x0) / w,
                (y1 - y0) / h,
                d_box,
                np.clip(margin, -2.0, 4.0) / 4.0,
            ]
            prompt_valid = True

    meta = dict(
        tick=k,
        t_s=(k - warm_ticks) * DT,
        sequence=rgb_sequence,
        rgb=rp,
        depth=dp,
        camera_world=camera,
        camera_xyzw=rot.as_quat(),
        teacher_mask=mask_file,
        image_width=rgb.shape[1],
        teacher_person_pixels=visible,
        visibility_state=loss,
        truth_box_xywh=truth_box,
        person_box_xywh=hog_box,
        svm_margin=hog_conf,
        velocity_flu=rot.inv().apply(state[3:6]),
        omega_flu=(Rotation.from_quat(prev[9:13]).inv() * rot).as_rotvec() / DT,
        omega_valid=k > 0,
        gravity_flu=rot.inv().apply([0.0, 0.0, -1.0]),
    )
    rgb_obs = np.ascontiguousarray(rgb[:, :, ::-1]).transpose(2, 0, 1).astype(np.float32) / np.float32(255.0)
    runtime_obs = dict(
        rgb_obs=rgb_obs,
        depth_norm=depth_norm,
        prompt_mask=prompt_mask,
        box_feat=box_feat,
        prompt_valid=prompt_valid,
        ego_state=np.concatenate([meta["velocity_flu"], meta["omega_flu"], meta["gravity_flu"]]).astype(np.float32),
        omega_valid=bool(meta["omega_valid"]),
        t_s=float(meta["t_s"]),
    )
    return meta, runtime_obs


def build_student_batch(
    obs_by_tick: dict,
    hist_ticks: list[int],
    state: np.ndarray,
    decision_s: float,
    visual_delay_s: float,
    device: torch.device,
    use_rgb: bool = False,
) -> dict[str, torch.Tensor]:
    rot = Rotation.from_quat(state[9:13])
    anchor_va = np.concatenate([rot.inv().apply(state[3:6]), rot.inv().apply(state[6:9])]).astype(np.float32)

    depth_seq = np.stack([obs_by_tick[t]["depth_norm"] for t in hist_ticks], axis=0)[:, None]  # (6, 1, H, W)
    pm_seq = np.stack([obs_by_tick[t]["prompt_mask"] for t in hist_ticks], axis=0)[:, None]
    bf_seq = np.stack([obs_by_tick[t]["box_feat"] for t in hist_ticks], axis=0)
    pv_seq = np.array([obs_by_tick[t]["prompt_valid"] for t in hist_ticks], dtype=bool)
    ego_seq = np.stack([obs_by_tick[t]["ego_state"] for t in hist_ticks], axis=0)
    ov_seq = np.array([obs_by_tick[t]["omega_valid"] for t in hist_ticks], dtype=bool)
    avail_s = np.array([obs_by_tick[t]["t_s"] + visual_delay_s for t in hist_ticks], dtype=np.float64)

    batch = {
        "depth_obs": torch.from_numpy(depth_seq).unsqueeze(0).to(device),
        "prompt_mask": torch.from_numpy(pm_seq).unsqueeze(0).to(device),
        "person_box_feat": torch.from_numpy(bf_seq).unsqueeze(0).to(device),
        "prompt_valid": torch.from_numpy(pv_seq).unsqueeze(0).to(device),
        "ego_state": torch.from_numpy(ego_seq).unsqueeze(0).to(device),
        "omega_valid": torch.from_numpy(ov_seq).unsqueeze(0).to(device),
        "anchor_ego_vel_acc_flu": torch.from_numpy(anchor_va).unsqueeze(0).to(device),
        "d_ref": torch.tensor([[3.0]], dtype=torch.float32, device=device),
        "available_s": torch.from_numpy(avail_s).unsqueeze(0).to(device),
        "decision_s": torch.tensor([decision_s], dtype=torch.float64, device=device),
    }
    if use_rgb:
        rgb_seq = np.stack([obs_by_tick[t]["rgb_obs"] for t in hist_ticks], axis=0)
        batch["rgb_obs"] = torch.from_numpy(rgb_seq).unsqueeze(0).to(device)
    return batch


def extract_onboard_obstacle_points_world(
    depth_norm: np.ndarray,
    hm_prob_small: np.ndarray,
    prompt_mask: np.ndarray,
    state: np.ndarray,
    max_depth: float = 15.0,
    stride: int = 5,
) -> np.ndarray:
    """Pure onboard depth-camera 3D obstacle extraction (zero privileged info, <0.4 ms).

    Masks out the tracked person (via learned depth heatmap + optional HOG mask) and ground,
    back-projects remaining foreground depth pixels into FLU -> VIO world frame.
    """
    h, w = depth_norm.shape
    d_m = depth_norm[::stride, ::stride] * float(max_depth)
    sh, sw = d_m.shape

    # Mask out person using dilated learned heatmap + HOG mask so we never repel away from the target
    hm_up = cv2.resize(hm_prob_small.astype(np.float32), (sw, sh), interpolation=cv2.INTER_LINEAR)
    hm_bin = (hm_up > 0.22).astype(np.uint8)
    hm_dil = cv2.dilate(hm_bin, np.ones((5, 5), np.uint8), iterations=1) > 0
    pm_sub = prompt_mask[::stride, ::stride] > 0.5
    person_mask = hm_dil | pm_sub

    valid = (d_m > 0.35) & (d_m < 5.5) & (~person_mask)
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float32)

    ys, xs = np.nonzero(valid)
    d_val = d_m[ys, xs]
    focal = h / (2.0 * np.tan(np.pi / 6.0))
    u = xs.astype(np.float32) * stride
    v = ys.astype(np.float32) * stride

    x_flu = d_val + 0.16
    y_flu = -(u - 0.5 * w) * d_val / focal
    z_flu = -(v - 0.5 * h) * d_val / focal

    # Keep obstacles near drone flight band (ignore far below ground / far above canopy)
    band = (z_flu > -0.75) & (z_flu < 0.85)
    if not np.any(band):
        return np.empty((0, 3), dtype=np.float32)
    pts_flu = np.stack([x_flu[band], y_flu[band], z_flu[band]], axis=-1)
    # Cap points per frame for O(1) GPU memory/latency
    if len(pts_flu) > 384:
        idx = np.linspace(0, len(pts_flu) - 1, 384, dtype=np.int64)
        pts_flu = pts_flu[idx]
    rot = Rotation.from_quat(state[9:13])
    return (state[:3] + rot.apply(pts_flu)).astype(np.float32)


@torch.no_grad()
def select_safe_hypothesis_gpu(
    model: TrackFlowAmodal,
    out: dict,
    v0_t: torch.Tensor,
    obs_pts_flu: Optional[torch.Tensor],
    a_prev_flu: Optional[torch.Tensor],
    lead_shift: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, int, float]:
    """GPU-vectorized Depth-Space Multi-Hypothesis Flow Selection (<0.3 ms).

    Evaluates K=4 parallel Flow Matching hypotheses plus structured lateral/braking bypass
    proposals (all strictly inside the 13-face Bernstein polytope) against the onboard 3D
    depth obstacle cloud, choosing the safest trajectory that stays locked on the predicted target.
    """
    device = v0_t.device
    a_hyps = out["a_ctrl"].float()          # (K, 4, 3)
    w_hyps = out["w_ctrl"].float()          # (K, 5)
    tgt_hyps = out["target_traj"].float()   # (K, 12, 3)
    vis_hyps = out["vis_prob"].float()      # (K, 12)
    k_flow = a_hyps.shape[0]

    # Build 6 structured lateral/braking clearance proposals around primary flow hypothesis 0
    a0 = a_hyps[0:1]  # (1, 4, 3)
    w0 = w_hyps[0:1]
    t0 = tgt_hyps[0:1]
    v0_vis = vis_hyps[0:1]
    deltas = torch.tensor(
        [
            [0.0,  1.4, 0.0],
            [0.0, -1.4, 0.0],
            [0.0,  2.8, 0.0],
            [0.0, -2.8, 0.0],
            [-1.8, 1.8, 0.0],
            [-1.8, -1.8, 0.0],
        ],
        device=device,
        dtype=torch.float32,
    ).view(6, 1, 3)
    a_prop = a0.expand(6, -1, -1) + deltas
    w_prop = w0.expand(6, -1)
    a_prop, w_prop = model.bernstein.project_controls(a_prop, w_prop)

    a_all = torch.cat([a_hyps, a_prop], dim=0)  # (K+6, 4, 3)
    w_all = torch.cat([w_hyps, w_prop], dim=0)  # (K+6, 5)
    t_all = torch.cat([tgt_hyps, t0.expand(6, -1, -1)], dim=0)
    vis_all = torch.cat([vis_hyps, v0_vis.expand(6, -1)], dim=0)
    n_cand = a_all.shape[0]

    # Apply lead_shift before computing executed waypoints so we score the EXACT trajectory we will fly
    if lead_shift > 0:
        s_a = min(lead_shift, a_all.shape[1] - 1)
        s_w = min(lead_shift, w_all.shape[1] - 1)
        a_exec = torch.cat([a_all[:, s_a:], a_all[:, -1:].expand(-1, s_a, -1)], dim=1)
        w_exec = torch.cat([w_all[:, s_w:], w_all[:, -1:].expand(-1, s_w)], dim=1)
    else:
        a_exec, w_exec = a_all, w_all

    ego_all = model.bernstein.evaluate_waypoints(a_exec, w_exec, v0_t.float().expand(n_cand, -1), project=False)  # (N, 12, 4)
    pos_all = ego_all[:, :10, :3]  # score first 0.80 s (10 waypoints)

    # 1) Onboard depth-cloud 3D clearance cost (body radius ~0.30 m + 0.65 m target margin = 0.95 m)
    if obs_pts_flu is not None and obs_pts_flu.shape[0] > 0:
        # Pairwise 3D Euclidean distances: (N, 10, M)
        dists = torch.cdist(pos_all, obs_pts_flu.unsqueeze(0).expand(n_cand, -1, -1))
        min_d_per_step = dists.amin(dim=-1)  # (N, 10)
        min_d = min_d_per_step.amin(dim=-1)  # (N,)
        # Strong barrier below 0.95 m + gentle push below 1.25 m
        coll_cost = (
            80.0 * F.relu(0.95 - min_d_per_step).pow(2).mean(dim=-1)
            + 40.0 * F.relu(0.95 - min_d).pow(2)
            + 8.0 * F.relu(1.25 - min_d).pow(2)
        )
    else:
        min_d = torch.full((n_cand,), 5.0, device=device)
        coll_cost = torch.zeros((n_cand,), device=device)

    # 2) Coupled target tracking gap cost (keep target around 3.0 m, never lose target)
    rel_xy = t_all[:, :10, :2] - pos_all[:, :, :2]
    pred_gap = torch.linalg.norm(rel_xy, dim=-1)
    gap_cost = 1.0 * (pred_gap - 3.0).abs().mean(dim=-1) + 15.0 * F.relu(1.6 - pred_gap).pow(2).mean(dim=-1)

    # 3) Fidelity to primary Flow Matching policy (stay on nominal flow when space is clear)
    prior_cost = 0.25 * (a_exec - a_exec[0:1]).pow(2).mean(dim=(1, 2))
    # Slight preference for genuine flow samples over hand-offset proposals when equally safe
    prop_bias = torch.zeros((n_cand,), device=device)
    prop_bias[k_flow:] = 0.12

    # 4) C2 temporal smoothness cost against previous issued acceleration
    if a_prev_flu is not None:
        smooth_cost = 0.25 * (a_exec[:, 0] - a_prev_flu.view(1, 3)).pow(2).mean(dim=-1)
    else:
        smooth_cost = torch.zeros((n_cand,), device=device)

    total_cost = coll_cost + gap_cost + prior_cost + prop_bias + smooth_cost
    best_idx = int(torch.argmin(total_cost).item())
    cert = model.bernstein.continuous_bounds_certificate(a_exec[best_idx : best_idx + 1], w_exec[best_idx : best_idx + 1])

    return (
        a_exec[best_idx].cpu().numpy(),
        w_exec[best_idx].cpu().numpy(),
        t_all[best_idx].cpu().numpy(),
        vis_all[best_idx].cpu().numpy(),
        float(cert["max_accel_hull"][0].item()),
        float(cert["max_yaw_rate_hull"][0].item()),
        best_idx,
        float(min_d[best_idx].item()),
    )


def load_student_model(checkpoint_path: Path, device: torch.device, use_raw_model: bool = False):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    grid_cfg = cfg.get("grid_size", [6, 10])
    grid_size = (int(grid_cfg[0]), int(grid_cfg[1]))
    model = TrackFlowAmodal(
        history_len=6,
        horizon=12,
        d_model=int(cfg.get("d_model", 256)),
        num_dit_layers=int(cfg.get("dit_layers", 4)),
        grid_size=grid_size,
        dropout=float(cfg.get("dropout", 0.10)),
        use_bev=bool(cfg.get("use_bev", False)),
    ).to(device)
    state_dict = ckpt["model"] if use_raw_model or "ema_model" not in ckpt else ckpt["ema_model"]
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    model.use_rgb = bool(cfg.get("use_rgb", False))
    model.input_depth_hw = tuple(cfg.get("input_depth_hw", [270, 480]))
    return model


def run_student_episode(
    model: TrackFlowAmodal,
    device: torch.device,
    use_bf16: bool,
    folder: Path,
    seed: int,
    index: int,
    ticks: int,
    course: dict,
    far_gap_range: tuple[float, float],
    visual_delay_ms: int,
    sample_steps: int,
    project_dynamics: bool,
    save_frames: bool,
    lead_shift: int = 0,
    use_gt_prompt: bool = False,
    smooth_replan: bool = False,
    replan_ms: int = 120,
    fast_depth_select: bool = False,
    pure_e2e: bool = False,
    num_hypotheses: int = 4,
    depth_cloud_window_s: float | None = None,
):
    rng = np.random.default_rng(seed)
    group, gap0, bearing = choose_initial(rng, pilot=False, far_gap_range=far_gap_range)
    sim.write_request("obstacle.csv", "none")
    sim.wait("obstacle.done").unlink()
    available = json.loads((teacher.TEACHER / "course_candidates.json").read_text())

    delay_ticks = int(round(visual_delay_ms / 10.0))
    warm_ticks = WARM + delay_ticks
    # Round warm_ticks up to multiple of 4 so 40 ms grid aligns
    warm_ticks = int(np.ceil(warm_ticks / 4.0) * 4)

    preflight = []
    valid = False
    for attempt in range(12):
        if attempt:
            course = available[int(rng.integers(len(available)))]
        direction = course["heading_rad"]
        origin = np.r_[course["origin_xy"], 1.8]
        origin[2] = sim.query(origin[None], False)[0] + 2.20
        feet, velocity, angles, arc, modes, segment_id = make_route(
            rng, False, origin, direction, ticks + (warm_ticks - WARM), gap0, actor_fence=True
        )
        route, detour = route_around_trees((feet, velocity, angles, arc, modes, segment_id), warm_ticks, DT, ground_height, geometry)
        feet, velocity, angles, arc, modes, segment_id = route
        floor = origin[2] - 2.20
        origin[2] = max(feet[warm_ticks, 2] + 1.15 + float(relative_height(gap0)), floor + sim.body_radius + BODY_CLEARANCE + 0.12)
        v0 = velocity[0]
        start = origin - warm_ticks * DT * v0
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
            feet[0],
            angles[0],
            0.0,
            np.linalg.norm(v0),
            "bare",
        )
        if np.linalg.norm(placed - feet[0]) > 0.025:
            raise ValueError("reset_pose_mismatch")

    (folder / "rgbd").mkdir()
    dump(
        folder / "setup.json",
        dict(
            seed=seed,
            course=course,
            init_group=group,
            gap_requested=gap0,
            bearing_rad=bearing,
            visual_delay_ms=visual_delay_ms,
            sample_steps=sample_steps,
            project_dynamics=project_dynamics,
            duration_ticks=ticks,
            warm_ticks=warm_ticks,
            depth_cloud_window_s=depth_cloud_window_s,
        ),
    )

    frames = {}
    obs_by_tick = {}
    feat_by_tick = {}
    obs_cloud_ring = deque(maxlen=8 if depth_cloud_window_s is None else None)  # (obs_t_s, pts_w) rolling local VIO onboard depth obstacle cloud
    decisions = []
    states = [initial]
    issued = []
    owner = []
    source = []
    failure = None
    first_unseen = None
    first_offscreen = None
    longest_offscreen = 0.0
    plan_cmds = None
    plan_offset = 0
    plan_source = -1
    infer_ms_list = []
    amodal_errs = []
    hull_accels = []
    hull_yaws = []
    replan_ticks = max(4, int(round(replan_ms / 10.0)))
    assert replan_ticks % 4 == 0, "replan_ms must be a multiple of 40 ms camera grid"
    d_ref_t = torch.tensor([[3.0]], dtype=torch.float32, device=device)
    use_rgb = getattr(model, "use_rgb", False)
    use_bev = getattr(model, "use_bev", False)
    half_res = tuple(getattr(model, "input_depth_hw", (270, 480))) == (135, 240)
    bev_cloud_ring = deque()  # pure-onboard rolling 0.8s obstacle clouds for Local BEV encoder

    gen = torch.Generator(device=device)
    gen.manual_seed(seed % (2**31 - 1))

    with teacher.dynamics(np.r_[start, v0, yaw]) as step:
        for k in range(warm_ticks + ticks + 1):
            state = states[-1]
            gap = float(np.linalg.norm(feet[k, :2] - state[:2]))
            frame_enc_ms = 0.0
            if k % 4 == 0 or k == warm_ticks + ticks:
                meta, r_obs = observe_student(
                    state, states[max(0, k - 1)], feet[k], velocity[k], angles[k], arc[k],
                    folder / "rgbd", k, warm_ticks, save_frames=save_frames, use_gt_prompt=use_gt_prompt
                )
                frames[k] = meta
                obs_by_tick[k] = r_obs
                if fast_depth_select or pure_e2e:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    t_enc0 = time.perf_counter()
                    if half_res:
                        d_mm_full = np.round(r_obs["depth_norm"] * 15000.0).astype(np.uint16)
                        d_mm_half = minpool2x2_depth_mm(d_mm_full)
                        d_in_np = (d_mm_half.astype(np.float32) * 0.001 / 15.0)
                        pm_in_np = cv2.resize(r_obs["prompt_mask"], (240, 135), interpolation=cv2.INTER_NEAREST)
                    else:
                        d_mm_half = None
                        d_in_np = r_obs["depth_norm"]
                        pm_in_np = r_obs["prompt_mask"]
                    d_t = torch.from_numpy(d_in_np).to(device, non_blocking=True)[None, None]
                    pm_t = torch.from_numpy(pm_in_np).to(device, non_blocking=True)[None, None]
                    bf_t = torch.from_numpy(r_obs["box_feat"]).to(device, non_blocking=True)[None]
                    pv_t = torch.tensor([r_obs["prompt_valid"]], dtype=torch.bool, device=device)
                    rgb_t = torch.from_numpy(r_obs["rgb_obs"]).to(device, non_blocking=True)[None] if use_rgb else None
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        f_tok = model.visual_encoder.encode_single_frame(d_t, pm_t, bf_t, pv_t, rgb_frame=rgb_t)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    frame_enc_ms = (time.perf_counter() - t_enc0) * 1000.0
                    feat_by_tick[k] = f_tok
                    if use_bev:
                        d_bev = d_mm_half if d_mm_half is not None else np.round(r_obs["depth_norm"] * 15000.0).astype(np.uint16)
                        pm_bev = (pm_in_np > 0.5).astype(np.uint8)
                        pts_bev = depth_frame_to_world_points(
                            d_bev, pm_bev, state[:3], state[9:13], stride=2 if half_res else 4, max_depth_m=6.5
                        )
                        bev_cloud_ring.append((float(meta["t_s"]), pts_bev))
                        cutoff_bev = float(meta["t_s"]) - 1.3
                        while bev_cloud_ring and bev_cloud_ring[0][0] < cutoff_bev:
                            bev_cloud_ring.popleft()
                    if fast_depth_select and not pure_e2e:
                        hm_np = f_tok["hm_prob"][0].float().cpu().numpy()
                        pts_w = extract_onboard_obstacle_points_world(
                            r_obs["depth_norm"], hm_np, r_obs["prompt_mask"], state, max_depth=15.0
                        )
                        if len(pts_w) > 0:
                            obs_cloud_ring.append((float(meta["t_s"]), pts_w))
                            if depth_cloud_window_s is not None:
                                cutoff_keep = float(meta["t_s"]) - max(float(depth_cloud_window_s), 0.0) - 0.5
                                while obs_cloud_ring and obs_cloud_ring[0][0] < cutoff_keep:
                                    obs_cloud_ring.popleft()
                if k >= warm_ticks and meta["teacher_person_pixels"] < 30:
                    if first_unseen is None:
                        first_unseen = k
                else:
                    first_unseen = None
                if k >= warm_ticks and meta["visibility_state"] == "out_of_frame":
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

            if k >= warm_ticks and k % PLAN == 0:
                clr = float(sim.query(state[None, :3])[0])
                if clr <= 0.0:
                    failure = "body_collision"
                    break
                if clr < BODY_CLEARANCE:
                    failure = "body_clearance"
                    break
            if k >= warm_ticks and not (MIN_GAP <= gap <= MAX_GAP):
                failure = "gap_hard_limit"
                break
            if k == warm_ticks + ticks:
                break

            if k < warm_ticks:
                cmd = np.r_[start + k * DT * v0, v0, np.zeros(3), yaw]
                actor = "warmup"
            else:
                if (k - warm_ticks) % replan_ticks == 0:
                    latest_obs_tick = ((k - delay_ticks) // 4) * 4
                    hist_ticks = [latest_obs_tick - 8 * (5 - i) for i in range(6)]
                    assert all(t in obs_by_tick for t in hist_ticks), f"missing history {hist_ticks}"
                    rot_k = Rotation.from_quat(state[9:13])
                    fwd_k = rot_k.apply([1.0, 0.0, 0.0])
                    yaw_k = float(np.arctan2(fwd_k[1], fwd_k[0]))
                    v0_flu = rot_k.inv().apply(state[3:6])

                    if pure_e2e:
                        # 100% pure end-to-end neural forward (<7 ms, B=1, ZERO point clouds, ZERO anchors)
                        cached_frames = [feat_by_tick[t] for t in hist_ticks]
                        decision_s = (k - warm_ticks) * DT
                        avail_s = np.array([obs_by_tick[t]["t_s"] + visual_delay_ms / 1000.0 for t in hist_ticks], dtype=np.float32)
                        delay_t = torch.from_numpy(np.clip(decision_s - avail_s, 0.0, 2.0)).to(device)[None]
                        v0_t = torch.from_numpy(v0_flu.astype(np.float32)).to(device)[None]
                        bev_t = None
                        if use_bev:
                            latest_t_s = float(obs_by_tick[latest_obs_tick]["t_s"])
                            bev_np = rasterize_local_bev(list(bev_cloud_ring), latest_t_s, state[:3], state[9:13], window_s=0.8)
                            bev_t = torch.from_numpy(bev_np).to(device)[None]
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        t_inf0 = time.perf_counter()
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            out = model.sample_cached_multi(
                                cached_frames=cached_frames,
                                v0=v0_t,
                                delay_s=delay_t,
                                d_ref=d_ref_t,
                                num_hypotheses=1,
                                steps=sample_steps,
                                project_dynamics=project_dynamics,
                                local_bev=bev_t,
                            )
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        infer_ms = frame_enc_ms + (time.perf_counter() - t_inf0) * 1000.0
                        infer_ms_list.append(infer_ms)

                        a_ctrl = out["a_ctrl"][0].float().cpu().numpy()
                        w_ctrl = out["w_ctrl"][0].float().cpu().numpy()
                        tgt_pred = out["target_traj"][0].float().cpu().numpy()
                        vis_prob = out["vis_prob"][0].float().cpu().numpy()
                        max_a_hull = float(out["max_accel_hull"][0].item())
                        max_w_hull = float(out["max_yaw_rate_hull"][0].item())
                        hull_accels.append(max_a_hull)
                        hull_yaws.append(max_w_hull)
                        chosen_hyp = 0
                        min_obs_d = -1.0

                        a_ctrl_exec, w_ctrl_exec = a_ctrl, w_ctrl
                        if lead_shift > 0:
                            s_a = min(lead_shift, len(a_ctrl) - 1)
                            s_w = min(lead_shift, len(w_ctrl) - 1)
                            a_ctrl_exec = np.concatenate([a_ctrl[s_a:], np.repeat(a_ctrl[-1:], s_a, axis=0)], axis=0)
                            w_ctrl_exec = np.concatenate([w_ctrl[s_w:], np.repeat(w_ctrl[-1:], s_w, axis=0)], axis=0)
                        if smooth_replan and len(issued) > 0:
                            a_prev_flu = rot_k.inv().apply(issued[-1][6:9])
                            a_ctrl_exec = a_ctrl_exec.copy()
                            a_ctrl_exec[0] = 0.55 * a_prev_flu + 0.45 * a_ctrl_exec[0]
                            a_ctrl_exec[1] = 0.15 * a_prev_flu + 0.85 * a_ctrl_exec[1]
                            if len(issued) >= 2:
                                w_prev = float(((issued[-1][9] - issued[-2][9] + np.pi) % (2.0 * np.pi) - np.pi) / DT)
                                w_ctrl_exec = w_ctrl_exec.copy()
                                w_ctrl_exec[0] = 0.50 * w_prev + 0.50 * w_ctrl_exec[0]
                    elif fast_depth_select:
                        cached_frames = [feat_by_tick[t] for t in hist_ticks]
                        decision_s = (k - warm_ticks) * DT
                        avail_s = np.array([obs_by_tick[t]["t_s"] + visual_delay_ms / 1000.0 for t in hist_ticks], dtype=np.float32)
                        delay_t = torch.from_numpy(np.clip(decision_s - avail_s, 0.0, 2.0)).to(device)[None]
                        v0_t = torch.from_numpy(v0_flu.astype(np.float32)).to(device)[None]
                        latest_obs_t_s = float(obs_by_tick[latest_obs_tick]["t_s"])
                        if depth_cloud_window_s is None:
                            selected_clouds = [pts for _, pts in obs_cloud_ring]
                        else:
                            lo_t = latest_obs_t_s - float(depth_cloud_window_s) - 1e-6
                            hi_t = latest_obs_t_s + 1e-6
                            selected_clouds = [pts for ts, pts in obs_cloud_ring if lo_t <= ts <= hi_t]
                        if len(selected_clouds) > 0:
                            all_w = np.concatenate(selected_clouds, axis=0)
                            pts_flu = rot_k.inv().apply(all_w - state[:3]).astype(np.float32)
                            # Keep only nearby points within 4.5 m forward/lateral
                            near = (pts_flu[:, 0] > -0.5) & (pts_flu[:, 0] < 4.5) & (np.abs(pts_flu[:, 1]) < 3.5)
                            obs_pts_t = torch.from_numpy(pts_flu[near]).to(device) if np.any(near) else None
                        else:
                            obs_pts_t = None
                        a_prev_t = (
                            torch.from_numpy(rot_k.inv().apply(issued[-1][6:9]).astype(np.float32)).to(device)
                            if len(issued) > 0
                            else None
                        )
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        t_inf0 = time.perf_counter()
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            out = model.sample_cached_multi(
                                cached_frames=cached_frames,
                                v0=v0_t,
                                delay_s=delay_t,
                                d_ref=d_ref_t,
                                num_hypotheses=num_hypotheses,
                                steps=sample_steps,
                                project_dynamics=project_dynamics,
                            )
                        (
                            a_ctrl_exec,
                            w_ctrl_exec,
                            tgt_pred,
                            vis_prob,
                            max_a_hull,
                            max_w_hull,
                            chosen_hyp,
                            min_obs_d,
                        ) = select_safe_hypothesis_gpu(
                            model, out, v0_t, obs_pts_t, a_prev_t, lead_shift=lead_shift
                        )
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        infer_ms = frame_enc_ms + (time.perf_counter() - t_inf0) * 1000.0
                        infer_ms_list.append(infer_ms)
                        hull_accels.append(max_a_hull)
                        hull_yaws.append(max_w_hull)
                        if smooth_replan and len(issued) > 0:
                            a_prev_flu = rot_k.inv().apply(issued[-1][6:9])
                            a_ctrl_exec = a_ctrl_exec.copy()
                            # Gentle C2 handoff tuned for 25 Hz (40 ms) replanning
                            a_ctrl_exec[0] = 0.55 * a_prev_flu + 0.45 * a_ctrl_exec[0]
                            a_ctrl_exec[1] = 0.15 * a_prev_flu + 0.85 * a_ctrl_exec[1]
                            if len(issued) >= 2:
                                w_prev = float(((issued[-1][9] - issued[-2][9] + np.pi) % (2.0 * np.pi) - np.pi) / DT)
                                w_ctrl_exec = w_ctrl_exec.copy()
                                w_ctrl_exec[0] = 0.50 * w_prev + 0.50 * w_ctrl_exec[0]
                    else:
                        batch = build_student_batch(
                            obs_by_tick, hist_ticks, state, (k - warm_ticks) * DT, visual_delay_ms / 1000.0, device,
                            use_rgb=use_rgb,
                        )
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        if smooth_replan:
                            gen.manual_seed(0)
                        t_inf0 = time.perf_counter()
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            out = model.sample(batch, steps=sample_steps, project_dynamics=project_dynamics, generator=gen)
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        infer_ms = (time.perf_counter() - t_inf0) * 1000.0
                        infer_ms_list.append(infer_ms)

                        a_ctrl = out["a_ctrl"][0].float().cpu().numpy()
                        w_ctrl = out["w_ctrl"][0].float().cpu().numpy()
                        tgt_pred = out["target_traj"][0].float().cpu().numpy()
                        vis_prob = out["vis_prob"][0].float().cpu().numpy()
                        max_a_hull = float(out["max_accel_hull"][0].item())
                        max_w_hull = float(out["max_yaw_rate_hull"][0].item())
                        hull_accels.append(max_a_hull)
                        hull_yaws.append(max_w_hull)
                        chosen_hyp = 0
                        min_obs_d = -1.0

                        a_ctrl_exec = a_ctrl
                        w_ctrl_exec = w_ctrl
                        if lead_shift > 0:
                            s_a = min(lead_shift, len(a_ctrl) - 1)
                            s_w = min(lead_shift, len(w_ctrl) - 1)
                            a_ctrl_exec = np.concatenate([a_ctrl[s_a:], np.repeat(a_ctrl[-1:], s_a, axis=0)], axis=0)
                            w_ctrl_exec = np.concatenate([w_ctrl[s_w:], np.repeat(w_ctrl[-1:], s_w, axis=0)], axis=0)
                        if smooth_replan and len(issued) > 0:
                            a_prev_flu = rot_k.inv().apply(issued[-1][6:9])
                            a_ctrl_exec = a_ctrl_exec.copy()
                            a_ctrl_exec[0] = 0.75 * a_prev_flu + 0.25 * a_ctrl_exec[0]
                            a_ctrl_exec[1] = 0.25 * a_prev_flu + 0.75 * a_ctrl_exec[1]
                            if len(issued) >= 2:
                                w_prev = float(((issued[-1][9] - issued[-2][9] + np.pi) % (2.0 * np.pi) - np.pi) / DT)
                                w_ctrl_exec = w_ctrl_exec.copy()
                                w_ctrl_exec[0] = 0.65 * w_prev + 0.35 * w_ctrl_exec[0]

                    future_ticks = np.minimum(k + np.arange(8, 97, 8), len(feet) - 1)
                    tgt_gt_flu = rot_k.inv().apply((feet[future_ticks] + np.array([0.0, 0.0, 1.15])) - state[:3])
                    amodal_err = float(np.linalg.norm(tgt_pred - tgt_gt_flu, axis=-1).mean())
                    amodal_errs.append(amodal_err)

                    plan_cmds = eval_bernstein_100hz(
                        a_ctrl_exec, w_ctrl_exec, v0_flu, state[:3], rot_k, yaw_k, horizon_s=0.96, num_steps=replan_ticks, dt=DT
                    )
                    plan_offset = 0
                    plan_source = k
                    decisions.append(
                        dict(
                            tick=k,
                            hist_ticks=hist_ticks,
                            infer_ms=round(infer_ms, 2),
                            max_accel_hull=round(max_a_hull, 3),
                            max_yaw_rate_hull=round(max_w_hull, 3),
                            amodal_target_ade_m=round(amodal_err, 3),
                            mean_vis_prob=round(float(vis_prob.mean()), 3),
                            prompt_valid_latest=bool(obs_by_tick[hist_ticks[-1]]["prompt_valid"]),
                            chosen_hyp=int(chosen_hyp),
                            min_onboard_obs_d_m=round(float(min_obs_d), 3),
                        )
                    )

                cmd = plan_cmds[plan_offset]
                plan_offset += 1
                yaw = float(cmd[9])
                actor = "student"

            states.append(step(cmd))
            issued.append(cmd)
            owner.append(actor)
            source.append(plan_source if actor == "student" else -1)

    states = np.array(states)
    n = len(states)
    cv = geometry(states[:, :3])
    gap = np.linalg.norm(states[:, :2] - feet[:n, :2], axis=1)
    floor = ground_height(np.c_[states[:, :2], states[:, 2] + 4.0])
    ground_body = states[:, 2] - floor - sim.body_radius
    z_reference = feet[:n, 2] + 1.15 + relative_height(gap)
    speeds = np.linalg.norm(states[:, 3:6], axis=1)
    acceleration = np.linalg.norm(states[:, 6:9], axis=1)
    rotations = Rotation.from_quat(states[:, 9:13])
    angular = (rotations[:-1].inv() * rotations[1:]).as_rotvec() / DT
    forward = rotations.as_matrix()[:, :, 0]
    yaw_rate = np.r_[0.0, np.diff(np.unwrap(np.arctan2(forward[:, 1], forward[:, 0]))) / DT]

    missed = 0
    longest_missing = 0.0
    last_visible = warm_ticks
    for tk, f in frames.items():
        if tk >= warm_ticks:
            if f["teacher_person_pixels"] < 30:
                missed += 1
                longest_missing = max(longest_missing, (tk - last_visible) * DT)
            else:
                last_visible = tk

    fail_reasons = [failure] if failure else []
    if n > warm_ticks and not teacher.engine.inside(states[warm_ticks:, :2], 0.1):
        fail_reasons.append("executed_outside_map_fence")
    if cv.min() <= 0:
        fail_reasons.append("body_collision")
    if cv.min() < BODY_CLEARANCE:
        fail_reasons.append("body_clearance")
    if gap[warm_ticks:].size and (gap[warm_ticks:].min() < MIN_GAP or gap[warm_ticks:].max() > MAX_GAP):
        fail_reasons.append("gap_hard_limit")
    if acceleration.max() > 7.0 or speeds.max() > 5.15 or np.max(abs(yaw_rate)) > 1.57:
        fail_reasons.append("dynamics_limit")
    fail_reasons = list(dict.fromkeys(fail_reasons))

    np.savez_compressed(
        folder / "trace.npz",
        states=states,
        time=(np.arange(n) - warm_ticks) * DT,
        feet=feet[:n],
        target_velocity=velocity[:n],
        ground_body_clearance=ground_body,
        z_reference=z_reference,
        target_mode=modes[:n],
        target_segment_id=segment_id[:n],
        gap=gap,
        clearance=cv,
        issued_so3=issued,
        owner=owner,
        source_tick=source,
        yaw_rate_radps=yaw_rate,
        angular_rate_flu=angular,
    )
    dump(folder / "frames.json", list(frames.values()))
    dump(folder / "decisions.json", decisions)

    result = dict(
        episode=index,
        seed=seed,
        completed=(n == warm_ticks + ticks + 1 and not failure),
        accepted=(not fail_reasons),
        reasons=fail_reasons,
        simulation_s=max(0, n - 1 - warm_ticks) * DT,
        body_collision=bool(cv.min() <= 0),
        min_clearance_m=float(cv.min()),
        min_gap_m=float(gap[warm_ticks:].min()) if n > warm_ticks else 0.0,
        max_gap_m=float(gap[warm_ticks:].max()) if n > warm_ticks else 0.0,
        mean_abs_gap_err_m=float(np.mean(np.abs(gap[warm_ticks:] - 3.0))) if n > warm_ticks else 0.0,
        in_band_fraction=float(np.mean(np.abs(gap[warm_ticks:] - 3.0) <= 0.3)) if n > warm_ticks else 0.0,
        longest_offscreen_s=longest_offscreen,
        longest_missing_s=longest_missing,
        max_accel=float(acceleration.max()),
        max_abs_yaw_rate=float(np.max(np.abs(yaw_rate))),
        mean_infer_ms=float(np.mean(infer_ms_list)) if infer_ms_list else 0.0,
        p95_infer_ms=float(np.percentile(infer_ms_list, 95)) if infer_ms_list else 0.0,
        mean_amodal_target_ade_m=float(np.mean(amodal_errs)) if amodal_errs else 0.0,
        max_planned_accel_hull=float(np.max(hull_accels)) if hull_accels else 0.0,
        planned_accel_viol_rate=float(np.mean(np.array(hull_accels) > 7.0)) if hull_accels else 0.0,
    )
    dump(folder / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1204, help="Held-out eval seed (disjoint from training)")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--duration-range", type=int, nargs=2, default=(12, 20), metavar=("MIN_S", "MAX_S"))
    parser.add_argument("--far-gap-range", type=float, nargs=2, default=(4.5, 6.0), metavar=("LOW", "HIGH"))
    parser.add_argument("--visual-delay-ms", type=int, default=0, choices=range(0, 201), metavar="0..200")
    parser.add_argument("--steps", type=int, default=4, help="ODE sampling steps (2 for <10ms Euler fast mode)")
    parser.add_argument("--lead-shift", type=int, default=0, help="Bernstein control-point phase lead shift (1 inverts realized SO3 lag)")
    parser.add_argument("--replan-ms", type=int, default=120, help="Replanning period in ms (40 = 25 Hz camera sync, 120 = legacy teacher)")
    parser.add_argument("--fast-depth-select", action="store_true", help="Enable <10ms 1-frame feature cache + parallel multi-hypothesis onboard depth-space selection")
    parser.add_argument("--pure-e2e", action="store_true", help="100%% pure end-to-end neural forward (<7 ms, B=1, ZERO point clouds, ZERO hand-crafted anchors)")
    parser.add_argument("--num-hypotheses", type=int, default=4, help="Parallel Flow Matching hypotheses for depth-space selection")
    parser.add_argument("--depth-cloud-window-s", type=float, default=None,
                        help="Strict timestamp retention window (s) for onboard depth cloud cache (0.0=current frame only, 0.8=last 0.8s; None=legacy maxlen=8)")
    parser.add_argument("--gt-prompt", action="store_true", help="Diagnostic ablation: use simulation GT person box instead of HOG")
    parser.add_argument("--smooth-replan", action="store_true", help="Fixed-noise ODE + C2 acceleration handoff smoothing across 120ms replans")
    parser.add_argument("--no-project", action="store_true", help="Disable Bernstein 13-face polytope projection (Ablation 3)")
    parser.add_argument("--use-raw-model", action="store_true", help="Use raw model weights instead of EMA")
    parser.add_argument("--save-frames", action="store_true", help="Archive RGB-D frames for visualization")
    parser.add_argument("--render-video", action="store_true", help="Render MP4 preview per episode (implies --save-frames)")
    args = parser.parse_args()

    save_frames = bool(args.save_frames or args.render_video)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model = load_student_model(args.checkpoint, device, use_raw_model=args.use_raw_model)

    courses = json.loads((teacher.TEACHER / "course_candidates.json").read_text())
    root = teacher.OUT
    dump(
        root / "protocol.json",
        dict(
            mode="student_closed_loop",
            checkpoint=str(args.checkpoint),
            seed=args.seed,
            episodes=args.episodes,
            duration_range_s=list(args.duration_range),
            far_gap_range_m=list(args.far_gap_range),
            visual_delay_ms=args.visual_delay_ms,
            sample_steps=args.steps,
            project_dynamics=not args.no_project,
            fast_depth_select=args.fast_depth_select,
            pure_e2e=args.pure_e2e,
            replan_ms=args.replan_ms,
            lead_shift=args.lead_shift,
            num_hypotheses=args.num_hypotheses,
            depth_cloud_window_s=args.depth_cloud_window_s,
            device=str(device),
            bf16=use_bf16,
        ),
    )

    runs = []
    for j in range(args.episodes * 5):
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
            result = run_student_episode(
                model=model,
                device=device,
                use_bf16=use_bf16,
                folder=tmp,
                seed=seed,
                index=idx,
                ticks=ticks,
                course=course,
                far_gap_range=tuple(args.far_gap_range),
                visual_delay_ms=args.visual_delay_ms,
                sample_steps=args.steps,
                project_dynamics=not args.no_project,
                save_frames=save_frames,
                lead_shift=args.lead_shift,
                use_gt_prompt=args.gt_prompt,
                smooth_replan=args.smooth_replan,
                replan_ms=args.replan_ms,
                fast_depth_select=args.fast_depth_select,
                pure_e2e=args.pure_e2e,
                num_hypotheses=args.num_hypotheses,
                depth_cloud_window_s=args.depth_cloud_window_s,
            )
        except (ValueError, AssertionError) as ex:
            (tmp / "exception.txt").write_text(traceback.format_exc())
            result = dict(episode=idx, seed=seed, accepted=False, completed=False, reasons=[str(ex) or type(ex).__name__])
            dump(tmp / "result.json", result)
        tmp.rename(dest)
        if args.render_video and "simulation_s" in result:
            subprocess.run(
                [sys.executable, str(SRC_DIR / "render_preview_video.py"), str(dest), str(root / f"ep_{idx:04d}.mp4")],
                check=False,
            )
        runs.append(result)
        dump(root / "summary.json", dict(requested=args.episodes, finished=len(runs), episodes=runs))
        print(json.dumps(result), flush=True)
        started = sum("simulation_s" in r for r in runs)
        if started >= args.episodes:
            break


if __name__ == "__main__":
    main()
