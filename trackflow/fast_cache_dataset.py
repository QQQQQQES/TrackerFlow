"""Ultra-fast RAM-disk (/dev/shm) Dataset + GPU-vectorized Batch Augmentation for TrackFlow-Amodal."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

# Exact y-flip permutation for the 14-face SFC normals in precompute_sfc_corridors.py
SFC_YFLIP_PERM = [0, 1, 3, 2, 4, 5, 7, 6, 9, 8, 11, 10, 13, 12]


class FastCacheDataset(Dataset):
    """Zero-HDD-I/O memmap reader for /dev/shm/trackflow_fast_cache."""

    def __init__(
        self,
        cache_dir: str | Path,
        split: str = "train",
        prompt_source: str = "truth",
        dagger_repeat: int = 2,
        delay_jitter: bool = False,
        max_anchors: int = 0,
    ):
        assert split in ("train", "val")
        assert prompt_source in ("truth", "hog")
        self.sdir = Path(cache_dir) / split
        self.prompt_source = prompt_source
        self.delay_jitter = bool(delay_jitter and split == "train")

        arr = np.load(self.sdir / "arrays.npz")
        self.ticks = arr["ticks"]
        self.avail_s = arr["avail_s"]
        self.boxes = arr["truth_boxes"] if prompt_source == "truth" else arr["hog_boxes"]
        self.valid = arr["truth_valid"] if prompt_source == "truth" else arr["hog_valid"]
        self.svm_margin = (
            np.ones_like(arr["svm_margin"]) * 2.0
            if prompt_source == "truth"
            else np.nan_to_num(arr["svm_margin"], nan=0.0)
        )

        self.hist_idx = arr["hist_idx"]
        self.ep_bounds = arr["ep_frame_bounds"]
        self.is_dagger = arr["is_dagger"]
        self.decision_s = arr["decision_s"]
        self.d_ref = arr["d_ref"]
        self.expert_traj = arr["expert_traj"]
        self.anchor_va = arr["anchor_va"]
        self.tgt_fut = arr["tgt_fut"]
        self.tgt_vis_mask = arr["tgt_vis_mask"]
        self.tgt_anchor_xv = arr["tgt_anchor_xv"]
        self.blind_switch = arr["blind_switch"]
        self.sfc_b = arr["sfc_b"]
        self.sfc_valid = arr["sfc_valid"]

        self.n_frames = len(self.ticks)
        self.n_raw_anchors = len(self.decision_s)
        self._depth = None
        self._pm = None
        self._bev = None

        # Build index map with optional dagger repeat
        indices = []
        for i in range(self.n_raw_anchors):
            rep = dagger_repeat if (split == "train" and self.is_dagger[i]) else 1
            indices.extend([i] * max(1, rep))
        if max_anchors > 0:
            indices = indices[:max_anchors]
        self.indices = np.asarray(indices, dtype=np.int32)

    def _ensure_memmaps(self):
        if self._depth is None:
            self._depth = np.memmap(
                self.sdir / "depth_135x240.dat", dtype=np.uint16, mode="r", shape=(self.n_frames, 135, 240)
            )
            self._pm = np.memmap(
                self.sdir / "pm_16x30.dat", dtype=np.uint8, mode="r", shape=(self.n_frames, 16, 30)
            )
            self._bev = np.memmap(
                self.sdir / "local_bev.dat", dtype=np.float16, mode="r", shape=(self.n_raw_anchors, 3, 32, 32)
            )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        self._ensure_memmaps()
        row = int(self.indices[idx])
        f_idx = self.hist_idx[row]
        if self.delay_jitter:
            # Shift frame indices back by 1 (40 ms) or 2 (80 ms) within same episode bounds
            shift = 1 if np.random.randint(0, 2) == 0 else 2
            lo = int(self.ep_bounds[row, 0])
            if int(f_idx[0]) - shift >= lo:
                f_idx = f_idx - shift

        depth_u16 = np.array(self._depth[f_idx], copy=True)  # (6, 135, 240)
        pm_u8 = np.array(self._pm[f_idx], copy=True)  # (6, 16, 30)
        bev_f32 = np.array(self._bev[row], dtype=np.float32, copy=True)  # (3, 32, 32)

        # Raw pixel boxes in 270x480 coordinates -> normalized [cx, cy, w, h] in [0, 1]
        boxes = self.boxes[f_idx].copy()  # (6, 4) xywh in 270x480
        valid = self.valid[f_idx].copy()  # (6,)
        margin = self.svm_margin[f_idx].copy()

        # Normalize boxes to [x0, y0, x1, y1] in [0, 1] for fast GPU rasterization & jitter
        box_xyxy = np.zeros((6, 4), dtype=np.float32)
        for i in range(6):
            if valid[i]:
                x, y, w, h = boxes[i]
                x0 = np.clip(x / 480.0, 0.0, 1.0)
                y0 = np.clip(y / 270.0, 0.0, 1.0)
                x1 = np.clip((x + w) / 480.0, 0.0, 1.0)
                y1 = np.clip((y + h) / 270.0, 0.0, 1.0)
                if x1 > x0 and y1 > y0:
                    box_xyxy[i] = [x0, y0, x1, y1]
                else:
                    valid[i] = False

        return {
            "depth_u16": torch.from_numpy(depth_u16.astype(np.int32)),
            "person_mask_gt": torch.from_numpy(pm_u8),
            "local_bev": torch.from_numpy(bev_f32),
            "box_xyxy_norm": torch.from_numpy(box_xyxy),
            "prompt_valid": torch.from_numpy(valid),
            "svm_margin": torch.from_numpy(margin.astype(np.float32)),
            "available_s": torch.from_numpy(self.avail_s[f_idx].astype(np.float64)),
            "decision_s": torch.tensor(self.decision_s[row], dtype=torch.float64),
            "d_ref": torch.tensor([self.d_ref[row]], dtype=torch.float32),
            "expert_traj": torch.from_numpy(self.expert_traj[row].copy()),
            "anchor_ego_vel_acc_flu": torch.from_numpy(self.anchor_va[row].copy()),
            "target_future_xyz_flu": torch.from_numpy(self.tgt_fut[row].copy()),
            "target_future_visible_mask": torch.from_numpy(self.tgt_vis_mask[row].copy()),
            "target_anchor_xyz_vel_flu": torch.from_numpy(self.tgt_anchor_xv[row].copy()),
            "latest_switch_after_last_image": torch.tensor(bool(self.blind_switch[row])),
            "sfc_b_flu": torch.from_numpy(self.sfc_b[row].copy()),
            "sfc_valid": torch.tensor(bool(self.sfc_valid[row])),
        }


_SOBEL_X = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
_SOBEL_Y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)


@torch.no_grad()
def prepare_gpu_batch(
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    augment: bool = True,
    max_depth: float = 15.0,
) -> Dict[str, torch.Tensor]:
    """Transfer fast-cache batch to GPU and run all depth/occlusion/box/HFlip augmentations in <1 ms."""
    b_gpu = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    depth_m = b_gpu.pop("depth_u16").float() * 0.001  # (B, 6, 135, 240)
    b, k, h, w = depth_m.shape
    box_xyxy = b_gpu.pop("box_xyxy_norm").float()  # (B, 6, 4)
    present = b_gpu["prompt_valid"].bool().clone()  # (B, 6)
    margin = b_gpu.pop("svm_margin").float()  # (B, 6)

    if augment:
        # 1) Distance-squared Gaussian noise on valid depth pixels
        valid = depth_m > 0.0
        clean = depth_m.clone()
        sigma = 0.004 * torch.clamp(depth_m, max=max_depth).pow(2) + 0.01
        depth_m = torch.where(valid, torch.clamp(depth_m + sigma * torch.randn_like(depth_m), min=0.0), depth_m)

        # 2) Vectorized GPU Sobel edge dropouts (replaces 90k CPU cv2.Sobel calls/epoch!)
        sx = _SOBEL_X.to(device=device, dtype=depth_m.dtype)
        sy = _SOBEL_Y.to(device=device, dtype=depth_m.dtype)
        c_flat = clean.reshape(b * k, 1, h, w)
        grad = F.conv2d(c_flat, sx, padding=1).abs() + F.conv2d(c_flat, sy, padding=1).abs()
        edge_drop = (grad.reshape(b, k, h, w) > 1.5) & (torch.rand((b, k, h, w), device=device) < 0.30)
        depth_m = depth_m.masked_fill(edge_drop, 0.0)

        # 3) Fast random rectangular depth holes (3 holes per batch shared-shape randomized per frame)
        for _ in range(3):
            dh = int(torch.randint(4, max(5, h // 8), ()).item())
            dw = int(torch.randint(6, max(7, w // 8), ()).item())
            y0 = torch.randint(0, h - dh + 1, (b, k), device=device)
            x0 = torch.randint(0, w - dw + 1, (b, k), device=device)
            yy = torch.arange(h, device=device).view(1, 1, h, 1)
            xx = torch.arange(w, device=device).view(1, 1, 1, w)
            hole = (yy >= y0[:, :, None, None]) & (yy < (y0 + dh)[:, :, None, None]) & (xx >= x0[:, :, None, None]) & (xx < (x0 + dw)[:, :, None, None])
            depth_m = depth_m.masked_fill(hole, 0.0)

        # 4) Contiguous trailing occlusion (20%, 2..5 frames) + consistent foreground depth trunk
        occ_batch = torch.rand((b,), device=device) < 0.20
        if occ_batch.any():
            drop_lens = torch.randint(2, min(6, k + 1), (b,), device=device)
            frame_idx = torch.arange(k, device=device).view(1, k)
            occ_mask = occ_batch.unsqueeze(1) & (frame_idx >= (k - drop_lens).unsqueeze(1))
            present = present & (~occ_mask)
            # Foreground vertical depth strip over person columns
            xx_norm = torch.linspace(0.0, 1.0, w, device=device).view(1, 1, 1, w)
            bw = (box_xyxy[:, :, 2] - box_xyxy[:, :, 0]).clamp(min=0.04)
            x_lo = (box_xyxy[:, :, 0] - 0.25 * bw).clamp(0.0, 1.0).unsqueeze(-1).unsqueeze(-1)
            x_hi = (box_xyxy[:, :, 2] + 0.25 * bw).clamp(0.0, 1.0).unsqueeze(-1).unsqueeze(-1)
            col_hit = occ_mask.unsqueeze(-1).unsqueeze(-1) & (xx_norm >= x_lo) & (xx_norm <= x_hi)
            d_fg = (torch.rand((b, 1, 1, 1), device=device) * 2.1 + 1.2).expand(b, k, h, w)
            depth_m = torch.where(col_hit, torch.minimum(torch.where(depth_m > 0, depth_m, d_fg), d_fg), depth_m)

        # 5) 10% short random 1-2 frame prompt drop (non-occluded samples)
        short_drop = (~occ_batch) & (torch.rand((b,), device=device) < 0.10)
        if short_drop.any():
            beg = torch.randint(0, k, (b,), device=device)
            ln = torch.randint(1, 3, (b,), device=device)
            fi = torch.arange(k, device=device).view(1, k)
            dm = short_drop.unsqueeze(1) & (fi >= beg.unsqueeze(1)) & (fi < (beg + ln).unsqueeze(1))
            present = present & (~dm)

        # 6) Box center/scale jitter
        bw = (box_xyxy[:, :, 2] - box_xyxy[:, :, 0]).clamp(min=0.02)
        bh = (box_xyxy[:, :, 3] - box_xyxy[:, :, 1]).clamp(min=0.02)
        cx = 0.5 * (box_xyxy[:, :, 0] + box_xyxy[:, :, 2]) + (torch.rand((b, k), device=device) * 0.10 - 0.05) * bw
        cy = 0.5 * (box_xyxy[:, :, 1] + box_xyxy[:, :, 3]) + (torch.rand((b, k), device=device) * 0.10 - 0.05) * bh
        bw = bw * (torch.rand((b, k), device=device) * 0.20 + 0.90)
        bh = bh * (torch.rand((b, k), device=device) * 0.20 + 0.90)
        box_xyxy = torch.stack(
            [
                (cx - 0.5 * bw).clamp(0.0, 1.0),
                (cy - 0.5 * bh).clamp(0.0, 1.0),
                (cx + 0.5 * bw).clamp(0.0, 1.0),
                (cy + 0.5 * bh).clamp(0.0, 1.0),
            ],
            dim=-1,
        )

    depth_norm = torch.clamp(depth_m, 0.0, max_depth) / float(max_depth)

    # 7) 50% Horizontal Flip (consistent across depth, prompt, mask, Local BEV, ego/target FLU, and 14-face SFC!)
    if augment:
        flip = torch.rand((b,), device=device) < 0.5
        if flip.any():
            f_idx = flip
            depth_norm[f_idx] = depth_norm[f_idx].flip(-1)
            b_gpu["person_mask_gt"][f_idx] = b_gpu["person_mask_gt"][f_idx].flip(-1)
            b_gpu["local_bev"][f_idx] = b_gpu["local_bev"][f_idx].flip(-1)
            x0_old = box_xyxy[f_idx, :, 0].clone()
            x1_old = box_xyxy[f_idx, :, 2].clone()
            box_xyxy[f_idx, :, 0] = 1.0 - x1_old
            box_xyxy[f_idx, :, 2] = 1.0 - x0_old
            b_gpu["anchor_ego_vel_acc_flu"][f_idx, 1] *= -1.0
            b_gpu["anchor_ego_vel_acc_flu"][f_idx, 4] *= -1.0
            b_gpu["expert_traj"][f_idx, :, 1] *= -1.0
            b_gpu["expert_traj"][f_idx, :, 3] *= -1.0
            b_gpu["target_future_xyz_flu"][f_idx, :, 1] *= -1.0
            b_gpu["target_anchor_xyz_vel_flu"][f_idx, 1] *= -1.0
            b_gpu["target_anchor_xyz_vel_flu"][f_idx, 4] *= -1.0
            perm = torch.tensor(SFC_YFLIP_PERM, device=device, dtype=torch.long)
            b_gpu["sfc_b_flu"][f_idx] = b_gpu["sfc_b_flu"][f_idx][:, :, perm]

    # Rasterize prompt_mask (B, 6, 1, H, W) and compute box_feat [cx, cy, w, h, d_box_norm, margin_norm] on GPU
    yy_n = torch.linspace(0.5 / h, 1.0 - 0.5 / h, h, device=device).view(1, 1, h, 1)
    xx_n = torch.linspace(0.5 / w, 1.0 - 0.5 / w, w, device=device).view(1, 1, 1, w)
    in_box = (
        present[:, :, None, None]
        & (xx_n >= box_xyxy[:, :, 0:1, None])
        & (xx_n <= box_xyxy[:, :, 2:3, None])
        & (yy_n >= box_xyxy[:, :, 1:2, None])
        & (yy_n <= box_xyxy[:, :, 3:4, None])
    )
    prompt_mask = in_box.float()
    # Mean valid depth inside box (fast GPU approximation of median depth)
    valid_in_box = in_box & (depth_norm > 0.0)
    d_sum = (depth_norm * valid_in_box.float()).sum(dim=(2, 3))
    d_cnt = valid_in_box.float().sum(dim=(2, 3)).clamp(min=1.0)
    d_box = torch.where(valid_in_box.any(dim=(2, 3)), d_sum / d_cnt, torch.zeros_like(d_sum))

    cx_f = 0.5 * (box_xyxy[:, :, 0] + box_xyxy[:, :, 2])
    cy_f = 0.5 * (box_xyxy[:, :, 1] + box_xyxy[:, :, 3])
    w_f = (box_xyxy[:, :, 2] - box_xyxy[:, :, 0]).clamp(min=0.0)
    h_f = (box_xyxy[:, :, 3] - box_xyxy[:, :, 1]).clamp(min=0.0)
    m_f = torch.clamp(margin, -2.0, 4.0) / 4.0
    box_feat = torch.stack([cx_f, cy_f, w_f, h_f, d_box, m_f], dim=-1) * present.float().unsqueeze(-1)

    b_gpu["depth_obs"] = depth_norm.unsqueeze(2)  # (B, 6, 1, 135, 240)
    b_gpu["prompt_mask"] = prompt_mask.unsqueeze(2)  # (B, 6, 1, 135, 240)
    b_gpu["person_box_feat"] = box_feat  # (B, 6, 6)
    b_gpu["prompt_valid"] = present
    return b_gpu
