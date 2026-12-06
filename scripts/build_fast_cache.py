#!/usr/bin/env python3
"""Build a compact RAM-disk (/dev/shm) memmap cache for 10x faster TrackFlow-Amodal training.

Precomputes once (in ~30-45 s across 10 CPU workers):
  - Exact 2x2 valid-MinPool 135x240 uint16 depth frames (preserves thin trees, 4x fewer pixels)
  - Downsampled 16x30 uint8 person_mask targets (matching ResNet layer4 output directly)
  - Clean visibility truth_box_xywh (derived from audit/person_mask >= 30 px; vanishes on real occlusion!)
  - Original deployed HOG person_box_xywh & svm_margin (both truth & hog selectable at train time)
  - Causal 0.8 s pure-onboard Local BEV obstacle grids (3x32x32 float16, anchored in current FLU)
  - All trajectory, privileged target, SFC 14-face corridor, and causal switch metadata
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import sys
import time
from typing import List, Tuple

import cv2
import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trackflow.local_bev import depth_frame_to_world_points, minpool2x2_depth_mm, rasterize_local_bev  # noqa: E402


def discover_h5(manifests: List[Path]) -> List[Path]:
    found: List[Path] = []
    for m in manifests:
        for line in m.read_text().splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            r = Path(s)
            if r.is_file() and r.name == "episode.h5":
                found.append(r)
            elif r.is_dir():
                for p in sorted(r.rglob("episode.h5")):
                    if all(not part.endswith(".partial") for part in p.parts):
                        found.append(p)
    return list(dict.fromkeys(found))


def split_episodes(files: List[Path], val_ratio: float, seed: int):
    rng = random.Random(seed)
    shuffled = list(files)
    rng.shuffle(shuffled)
    if len(shuffled) <= 1:
        return shuffled, shuffled
    n_val = max(1, min(len(shuffled) - 1, int(round(len(shuffled) * val_ratio))))
    return sorted(shuffled[n_val:]), sorted(shuffled[:n_val])


def _extract_truth_box(mask: np.ndarray) -> Tuple[np.ndarray, bool]:
    ys, xs = np.nonzero(mask > 0)
    if len(xs) < 30:
        return np.array([-1.0, -1.0, -1.0, -1.0], dtype=np.float32), False
    x0, x1 = float(xs.min()), float(xs.max() + 1)
    y0, y1 = float(ys.min()), float(ys.max() + 1)
    return np.array([x0, y0, x1 - x0, y1 - y0], dtype=np.float32), True


def process_one_episode(args_tuple):
    h5_path, is_dagger, split_name, bev_window_s = args_tuple
    ep_dir = h5_path.parent
    trace_path = ep_dir / "trace.npz"
    sfc_path = ep_dir / "sfc_corridors.npz"
    if not trace_path.exists():
        return None

    with h5py.File(h5_path, "r") as h:
        obs, train, priv, audit = h["observations"], h["training"], h["privileged"], h["audit"]
        n_anchors = len(train["anchor_tick"])
        if n_anchors == 0:
            return None
        ticks = obs["tick"][:].astype(np.int32)
        n_frames = len(ticks)
        depth_full = obs["depth"][:]  # (F, 270, 480) uint16
        pm_full = audit["person_mask"][:]  # (F, 270, 480) uint8
        exp_s = obs["exposure_s"][:].astype(np.float64)
        avail_s = obs["available_s"][:].astype(np.float64)
        hog_boxes = obs["person_box_xywh"][:].astype(np.float32)
        hog_valid = obs["prompt_valid"][:].astype(bool)
        svm_margin = obs["svm_margin"][:].astype(np.float32) if "svm_margin" in obs else np.zeros(n_frames, np.float32)

        anchor_ticks = train["anchor_tick"][:].astype(np.int32)
        hist_idx = train["history_frame_index"][:].astype(np.int32)  # (N, 6)
        decision_s = train["decision_s"][:].astype(np.float64)
        d_ref = train["d_ref_m"][:].astype(np.float32)
        expert_traj = train["realized_xyz_yaw_flu"][:].astype(np.float32)
        anchor_va = train["anchor_ego_vel_acc_flu"][:].astype(np.float32)

        tgt_fut = priv["target_future_xyz_flu"][:].astype(np.float32)
        tgt_vis_mask = priv["target_future_visible_mask"][:].astype(np.uint8)
        tgt_anchor_xv = priv["target_anchor_xyz_vel_flu"][:].astype(np.float32)
        blind_switch = (
            audit["latest_switch_after_last_image"][:].astype(bool)
            if "latest_switch_after_last_image" in audit
            else np.zeros(n_anchors, dtype=bool)
        )

    with np.load(trace_path) as tr:
        states = tr["states"]  # (T_ticks, 13)

    # Frame-level downsampling & world obstacle clouds
    depth_half = np.empty((n_frames, 135, 240), dtype=np.uint16)
    pm_small = np.empty((n_frames, 16, 30), dtype=np.uint8)
    truth_boxes = np.empty((n_frames, 4), dtype=np.float32)
    truth_valid = np.empty((n_frames,), dtype=bool)
    world_clouds: list[tuple[float, np.ndarray]] = []

    for i in range(n_frames):
        depth_half[i] = minpool2x2_depth_mm(depth_full[i])
        # Max-pool person mask to 16x30 (roughly ResNet layer4 resolution on 135x240 -> 5x8, resize cleanly)
        pm_small[i] = (cv2.resize(pm_full[i], (30, 16), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
        tb, tv = _extract_truth_box(pm_full[i])
        truth_boxes[i] = tb
        truth_valid[i] = tv

        tk = min(int(ticks[i]), len(states) - 1)
        pts_w = depth_frame_to_world_points(
            depth_half[i],
            (cv2.resize(pm_full[i], (240, 135), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8),
            states[tk, :3],
            states[tk, 9:13],
            stride=2,
            max_depth_m=6.5,
        )
        world_clouds.append((float(avail_s[i]), pts_w))

    # Anchor-level 0.8 s Local BEV obstacle grids (3x32x32 float16)
    local_bev = np.empty((n_anchors, 3, 32, 32), dtype=np.float16)
    for j in range(n_anchors):
        ak = min(int(anchor_ticks[j]), len(states) - 1)
        latest_f = int(hist_idx[j, -1])
        latest_t = float(avail_s[latest_f])
        # Strictly causal: only clouds with ts <= latest_t within window_s
        bev = rasterize_local_bev(
            world_clouds,
            anchor_t_s=latest_t,
            anchor_pos=states[ak, :3],
            anchor_quat_xyzw=states[ak, 9:13],
            window_s=bev_window_s,
        )
        local_bev[j] = bev.astype(np.float16)

    # Load SFC corridors if present
    if sfc_path.exists():
        with np.load(sfc_path) as sfc:
            sfc_b = sfc["b_flu"].astype(np.float32)
            sfc_valid = sfc["valid"].astype(bool)
    else:
        sfc_b = np.zeros((n_anchors, 4, 14), dtype=np.float32)
        sfc_valid = np.zeros((n_anchors,), dtype=bool)

    return dict(
        path=str(h5_path),
        split=split_name,
        is_dagger=bool(is_dagger),
        n_frames=n_frames,
        n_anchors=n_anchors,
        depth_half=depth_half,
        pm_small=pm_small,
        ticks=ticks,
        avail_s=avail_s,
        hog_boxes=hog_boxes,
        hog_valid=hog_valid,
        svm_margin=svm_margin,
        truth_boxes=truth_boxes,
        truth_valid=truth_valid,
        anchor_ticks=anchor_ticks,
        hist_idx=hist_idx,
        decision_s=decision_s,
        d_ref=d_ref,
        expert_traj=expert_traj,
        anchor_va=anchor_va,
        tgt_fut=tgt_fut,
        tgt_vis_mask=tgt_vis_mask,
        tgt_anchor_xv=tgt_anchor_xv,
        blind_switch=blind_switch,
        local_bev=local_bev,
        sfc_b=sfc_b,
        sfc_valid=sfc_valid,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-manifest", type=Path, required=True)
    p.add_argument("--dagger-manifest", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("/dev/shm/trackflow_fast_cache"))
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--bev-window-s", type=float, default=0.8)
    p.add_argument("--workers", type=int, default=10)
    args = p.parse_args()

    t0 = time.time()
    base_files = discover_h5([args.runs_manifest])
    tr_base, va_base = split_episodes(base_files, args.val_ratio, args.seed)
    tasks = [(f, False, "train", args.bev_window_s) for f in tr_base] + [
        (f, False, "val", args.bev_window_s) for f in va_base
    ]
    if args.dagger_manifest is not None:
        dag_files = discover_h5([args.dagger_manifest])
        tr_dag, va_dag = split_episodes(dag_files, args.val_ratio, args.seed + 1)
        tasks += [(f, True, "train", args.bev_window_s) for f in tr_dag] + [
            (f, True, "val", args.bev_window_s) for f in va_dag
        ]

    print(f"Building fast RAM cache for {len(tasks)} episodes -> {args.out_dir} ({args.workers} workers)...", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(process_one_episode, tasks), start=1):
            if res is not None:
                results.append(res)
            if i % 40 == 0 or i == len(tasks):
                print(f"  processed {i}/{len(tasks)} episodes ({time.time() - t0:.1f}s)", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"bev_window_s": args.bev_window_s, "seed": args.seed, "splits": {}}

    for split_name in ("train", "val"):
        items = [r for r in results if r["split"] == split_name]
        tot_f = sum(r["n_frames"] for r in items)
        tot_a = sum(r["n_anchors"] for r in items)
        sdir = args.out_dir / split_name
        sdir.mkdir(parents=True, exist_ok=True)

        # Allocate contiguous memmaps
        depth_mm = np.memmap(sdir / "depth_135x240.dat", dtype=np.uint16, mode="w+", shape=(tot_f, 135, 240))
        pm_mm = np.memmap(sdir / "pm_16x30.dat", dtype=np.uint8, mode="w+", shape=(tot_f, 16, 30))
        bev_mm = np.memmap(sdir / "local_bev.dat", dtype=np.float16, mode="w+", shape=(tot_a, 3, 32, 32))

        avail_s = np.empty((tot_f,), dtype=np.float64)
        ticks = np.empty((tot_f,), dtype=np.int32)
        hog_boxes = np.empty((tot_f, 4), dtype=np.float32)
        hog_valid = np.empty((tot_f,), dtype=bool)
        svm_margin = np.empty((tot_f,), dtype=np.float32)
        truth_boxes = np.empty((tot_f, 4), dtype=np.float32)
        truth_valid = np.empty((tot_f,), dtype=bool)

        hist_idx = np.empty((tot_a, 6), dtype=np.int32)
        ep_frame_bounds = np.empty((tot_a, 2), dtype=np.int32)  # [f_lo, f_hi) for causal delay jitter
        anchor_frame_idx = np.empty((tot_a,), dtype=np.int32)
        is_dagger = np.empty((tot_a,), dtype=bool)
        decision_s = np.empty((tot_a,), dtype=np.float64)
        d_ref = np.empty((tot_a,), dtype=np.float32)
        expert_traj = np.empty((tot_a, 12, 4), dtype=np.float32)
        anchor_va = np.empty((tot_a, 6), dtype=np.float32)
        tgt_fut = np.empty((tot_a, 12, 3), dtype=np.float32)
        tgt_vis_mask = np.empty((tot_a, 12), dtype=np.uint8)
        tgt_anchor_xv = np.empty((tot_a, 6), dtype=np.float32)
        blind_switch = np.empty((tot_a,), dtype=bool)
        sfc_b = np.empty((tot_a, 4, 14), dtype=np.float32)
        sfc_valid = np.empty((tot_a,), dtype=bool)

        f_off = 0
        a_off = 0
        for r in items:
            nf, na = r["n_frames"], r["n_anchors"]
            depth_mm[f_off : f_off + nf] = r["depth_half"]
            pm_mm[f_off : f_off + nf] = r["pm_small"]
            ticks[f_off : f_off + nf] = r["ticks"]
            avail_s[f_off : f_off + nf] = r["avail_s"]
            hog_boxes[f_off : f_off + nf] = r["hog_boxes"]
            hog_valid[f_off : f_off + nf] = r["hog_valid"]
            svm_margin[f_off : f_off + nf] = r["svm_margin"]
            truth_boxes[f_off : f_off + nf] = r["truth_boxes"]
            truth_valid[f_off : f_off + nf] = r["truth_valid"]

            bev_mm[a_off : a_off + na] = r["local_bev"]
            hist_idx[a_off : a_off + na] = r["hist_idx"] + f_off
            ep_frame_bounds[a_off : a_off + na, 0] = f_off
            ep_frame_bounds[a_off : a_off + na, 1] = f_off + nf
            anchor_frame_idx[a_off : a_off + na] = r["hist_idx"][:, -1] + f_off
            is_dagger[a_off : a_off + na] = r["is_dagger"]
            decision_s[a_off : a_off + na] = r["decision_s"]
            d_ref[a_off : a_off + na] = r["d_ref"]
            expert_traj[a_off : a_off + na] = r["expert_traj"]
            anchor_va[a_off : a_off + na] = r["anchor_va"]
            tgt_fut[a_off : a_off + na] = r["tgt_fut"]
            tgt_vis_mask[a_off : a_off + na] = r["tgt_vis_mask"]
            tgt_anchor_xv[a_off : a_off + na] = r["tgt_anchor_xv"]
            blind_switch[a_off : a_off + na] = r["blind_switch"]
            sfc_b[a_off : a_off + na] = r["sfc_b"]
            sfc_valid[a_off : a_off + na] = r["sfc_valid"]

            f_off += nf
            a_off += na

        depth_mm.flush()
        pm_mm.flush()
        bev_mm.flush()
        np.savez(
            sdir / "arrays.npz",
            ticks=ticks,
            avail_s=avail_s,
            hog_boxes=hog_boxes,
            hog_valid=hog_valid,
            svm_margin=svm_margin,
            truth_boxes=truth_boxes,
            truth_valid=truth_valid,
            hist_idx=hist_idx,
            ep_frame_bounds=ep_frame_bounds,
            anchor_frame_idx=anchor_frame_idx,
            is_dagger=is_dagger,
            decision_s=decision_s,
            d_ref=d_ref,
            expert_traj=expert_traj,
            anchor_va=anchor_va,
            tgt_fut=tgt_fut,
            tgt_vis_mask=tgt_vis_mask,
            tgt_anchor_xv=tgt_anchor_xv,
            blind_switch=blind_switch,
            sfc_b=sfc_b,
            sfc_valid=sfc_valid,
        )
        meta["splits"][split_name] = {
            "episodes": len(items),
            "dagger_episodes": sum(1 for r in items if r["is_dagger"]),
            "frames": int(tot_f),
            "anchors": int(tot_a),
            "truth_valid_rate": float(truth_valid.mean()),
            "hog_valid_rate": float(hog_valid.mean()),
            "sfc_valid_rate": float(sfc_valid.mean()),
        }
        print(
            f"  [{split_name}] {len(items)} eps | {tot_f} frames | {tot_a} anchors | "
            f"truth_valid={truth_valid.mean()*100:.1f}% vs hog_valid={hog_valid.mean()*100:.1f}%",
            flush=True,
        )

    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"DONE in {time.time() - t0:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
