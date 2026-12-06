"""Pure-onboard 0.8 s Local BEV Obstacle Grid (shared between offline cache and live Unity inference).

Grid specification in current anchor FLU frame (3 x 32 x 32, float32):
  - X (rows, forward):  x in [-1.5, +6.5] m  (32 cells, 0.25 m/cell; row 0 = -1.5 m, row 31 = +6.5 m)
  - Y (cols, left):     y in [-4.0, +4.0] m  (32 cells, 0.25 m/cell; col 0 = -4.0 m right, col 31 = +4.0 m left)
    (Horizontal left-right flip simply reverses the last axis `bev[..., ::-1]` / `bev.flip(-1)`!)
  - Channels:
      ch 0: rolling 0.8 s hit density (clipped to [0, 1] by / 4.0)
      ch 1: recency of newest hit in cell: 1.0 - age_s / window_s in [0, 1]
      ch 2: latest-frame-only hit density (separates live front FOV from blind-side memory)
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

BEV_SIZE = 32
BEV_X_MIN, BEV_X_MAX = -1.5, 6.5
BEV_Y_MIN, BEV_Y_MAX = -4.0, 4.0
BEV_RES_X = (BEV_X_MAX - BEV_X_MIN) / BEV_SIZE  # 0.25 m
BEV_RES_Y = (BEV_Y_MAX - BEV_Y_MIN) / BEV_SIZE  # 0.25 m


def minpool2x2_depth_mm(depth_mm: np.ndarray) -> np.ndarray:
    """Exact 2x2 valid-only MinPool downsampling of uint16 mm depth (270x480 -> 135x240).

    Preserves thin tree trunks without averaging them into background depth.
    Zero (invalid) pixels are ignored unless all 4 pixels in a 2x2 block are zero.
    """
    h, w = depth_mm.shape
    h2, w2 = h // 2, w // 2
    d = depth_mm[: h2 * 2, : w2 * 2].reshape(h2, 2, w2, 2)
    # Replace 0 with sentinel 65535 before taking min
    d_inf = np.where(d > 0, d, np.uint16(65535))
    mn = d_inf.min(axis=(1, 3))
    return np.where(mn < 65535, mn, np.uint16(0)).astype(np.uint16)


def depth_frame_to_world_points(
    depth_mm: np.ndarray,
    person_mask: np.ndarray | None,
    ego_pos: np.ndarray,
    ego_quat_xyzw: np.ndarray,
    stride: int = 4,
    max_depth_m: float = 6.5,
) -> np.ndarray:
    """Unproject one onboard depth frame (full 270x480 or half 135x240) to world 3D obstacle points."""
    h, w = depth_mm.shape
    d_m = depth_mm[::stride, ::stride].astype(np.float32) * 0.001
    valid = (d_m > 0.35) & (d_m < max_depth_m)
    if person_mask is not None:
        pm = person_mask[::stride, ::stride] > 0
        # Simple 1-pixel morphological dilation via shifts to avoid edge bleed around target
        pm_dil = pm.copy()
        pm_dil[1:, :] |= pm[:-1, :]
        pm_dil[:-1, :] |= pm[1:, :]
        pm_dil[:, 1:] |= pm[:, :-1]
        pm_dil[:, :-1] |= pm[:, 1:]
        valid &= ~pm_dil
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

    band = (z_flu > -0.75) & (z_flu < 0.85)
    if not np.any(band):
        return np.empty((0, 3), dtype=np.float32)
    pts_flu = np.stack([x_flu[band], y_flu[band], z_flu[band]], axis=-1)
    if len(pts_flu) > 512:
        idx = np.linspace(0, len(pts_flu) - 1, 512, dtype=np.int64)
        pts_flu = pts_flu[idx]
    rot = Rotation.from_quat(ego_quat_xyzw)
    return (ego_pos + rot.apply(pts_flu)).astype(np.float32)


def rasterize_local_bev(
    world_clouds: list[tuple[float, np.ndarray]],
    anchor_t_s: float,
    anchor_pos: np.ndarray,
    anchor_quat_xyzw: np.ndarray,
    window_s: float = 0.8,
) -> np.ndarray:
    """Rasterize recent world obstacle clouds within [anchor_t_s - window_s, anchor_t_s] into 3x32x32 FLU BEV."""
    bev = np.zeros((3, BEV_SIZE, BEV_SIZE), dtype=np.float32)
    if not world_clouds:
        return bev

    rot_inv = Rotation.from_quat(anchor_quat_xyzw).inv()
    lo_t = anchor_t_s - window_s - 1e-6
    hi_t = anchor_t_s + 1e-6
    newest_t = max((t for t, pts in world_clouds if lo_t <= t <= hi_t and len(pts) > 0), default=-1e9)

    for ts, pts_w in world_clouds:
        if ts < lo_t or ts > hi_t or len(pts_w) == 0:
            continue
        pts_flu = rot_inv.apply(pts_w - anchor_pos)
        mask = (
            (pts_flu[:, 0] >= BEV_X_MIN)
            & (pts_flu[:, 0] < BEV_X_MAX)
            & (pts_flu[:, 1] >= BEV_Y_MIN)
            & (pts_flu[:, 1] < BEV_Y_MAX)
            & (pts_flu[:, 2] >= -0.85)
            & (pts_flu[:, 2] <= 0.95)
        )
        if not np.any(mask):
            continue
        p = pts_flu[mask]
        ix = ((p[:, 0] - BEV_X_MIN) / BEV_RES_X).astype(np.int32)
        iy = ((p[:, 1] - BEV_Y_MIN) / BEV_RES_Y).astype(np.int32)
        np.clip(ix, 0, BEV_SIZE - 1, out=ix)
        np.clip(iy, 0, BEV_SIZE - 1, out=iy)

        # Channel 0: hit count density
        np.add.at(bev[0], (ix, iy), 1.0)
        # Channel 1: recency in [0, 1]
        recency = float(np.clip(1.0 - max(0.0, anchor_t_s - ts) / max(window_s, 1e-3), 0.0, 1.0))
        np.maximum.at(bev[1], (ix, iy), recency)
        # Channel 2: latest-frame-only density
        if abs(ts - newest_t) < 0.025:
            np.add.at(bev[2], (ix, iy), 1.0)

    bev[0] = np.clip(bev[0] / 4.0, 0.0, 1.0)
    bev[2] = np.clip(bev[2] / 3.0, 0.0, 1.0)
    return bev
