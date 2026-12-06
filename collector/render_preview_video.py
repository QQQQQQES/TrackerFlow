"""Render a side-by-side RGB + Depth preview MP4 for a v3 collected episode."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np


def render_episode(ep_dir: Path, out_mp4: Path, max_depth_m: float = 15.0, fps: int = 25):
    frames = json.loads((ep_dir / "frames.json").read_text())
    result = json.loads((ep_dir / "result.json").read_text())
    with np.load(ep_dir / "trace.npz") as raw:
        gap = raw["gap"]
        owner = raw["owner"]
        modes = raw["target_mode"]
        states = raw["states"]
        clearance = raw["clearance"]

    first_rgb = cv2.imread(str(ep_dir / "rgbd" / frames[0]["rgb"]))
    if first_rgb is None:
        raise FileNotFoundError(f"Could not read {ep_dir / 'rgbd' / frames[0]['rgb']}")
    h, w = first_rgb.shape[:2]
    out_w, out_h = w * 2, h + 44

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{out_w}x{out_h}", "-r", str(fps),
        "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    for f in frames:
        rgb = cv2.imread(str(ep_dir / "rgbd" / f["rgb"]))
        depth_mm = cv2.imread(str(ep_dir / "rgbd" / f["depth"]), cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(str(ep_dir / "rgbd" / f["teacher_mask"]), cv2.IMREAD_UNCHANGED)
        if rgb is None or depth_mm is None:
            continue

        # Draw ground-truth box (cyan, thin) and deployed HOG box (green, thick)
        tb = f.get("truth_box_xywh")
        if tb is not None:
            x, y, bw, bh = [int(round(v)) for v in tb]
            cv2.rectangle(rgb, (x, y), (x + bw, y + bh), (255, 255, 0), 1)
        hb = f.get("person_box_xywh")
        if hb is not None:
            x, y, bw, bh = [int(round(v)) for v in hb]
            cv2.rectangle(rgb, (x, y), (x + bw, y + bh), (0, 255, 0), 2)

        depth_m = depth_mm.astype(np.float32) * 0.001
        depth_norm = np.clip(depth_m / max_depth_m, 0.0, 1.0)
        depth_u8 = (depth_norm * 255.0).astype(np.uint8)
        depth_vis = cv2.applyColorMap(depth_u8, cv2.COLORMAP_TURBO)
        depth_vis[depth_mm == 0] = 0
        if mask is not None and mask.shape[:2] == (h, w):
            m = mask if mask.ndim == 2 else mask[:, :, 0]
            depth_vis[m > 0] = (0.5 * depth_vis[m > 0] + np.array([0, 0, 128])).astype(np.uint8)

        canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        canvas[44:, :w] = rgb
        canvas[44:, w:] = depth_vis

        k = min(int(f["tick"]), len(gap) - 1)
        v_ego = float(np.linalg.norm(states[k, 3:6]))
        ow = str(owner[k]) if k < len(owner) else "end"
        md = str(modes[k])
        pix = int(f.get("teacher_person_pixels", 0))
        vis = f.get("visibility_state", "")
        hog_str = "HOG:OK" if hb is not None else "HOG:MISS"
        status = "PASS" if result.get("accepted") else "FAIL"

        line1 = (
            f"ep={result.get('episode')} [{status}] t={f['t_s']:5.2f}s | "
            f"gap={gap[k]:4.2f}m | v={v_ego:4.2f}m/s | clr={clearance[k]:4.2f}m | mode={md}"
        )
        line2 = (
            f"owner={ow} | {hog_str} | vis={vis} ({pix}px) | "
            f"Left: RGB (Cyan=GT, Green=HOG) | Right: Depth (Red=Mask)"
        )
        color1 = (80, 255, 80) if ow == "expert" else (0, 165, 255)
        cv2.putText(canvas, line1, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color1, 1, cv2.LINE_AA)
        cv2.putText(canvas, line2, (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)
        proc.stdin.write(canvas.tobytes())

    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore")
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed ({ret}): {err[-500:]}")
    print(f"Rendered {out_mp4} ({len(frames)} frames, accepted={result.get('accepted')})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("episode_dir", type=Path)
    p.add_argument("out_mp4", type=Path)
    args = p.parse_args()
    render_episode(args.episode_dir, args.out_mp4)
