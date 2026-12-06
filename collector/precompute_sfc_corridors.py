"""Precompute exact local convex SFC corridor half-spaces (14-face polyhedra) in anchor FLU frame.

For every training anchor in finalized v3 episodes, takes the 4 free 5th-order Bernstein position
control points c_2..c_5 of the realized expert trajectory and ray-marches outward along 14 unit
directions in anchor FLU frame against the exact offline native forest clearance field
(train_field.npz) until clearance reaches d_guard = body_radius(0.30) + safety_margin(0.55) = 0.85 m.

Saves a tiny sidecar `sfc_corridors.npz` next to each `episode.h5`:
  - normals_flu: (14, 3) float32 unit outward normals
  - b_flu:       (N, 4, 14) float32 half-space RHS such that n_m^T c_{j+2} <= b_flu[i, j, m]
  - valid:       (N,) bool (True when all 4 control points have positive safe corridor)
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import h5py
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trackflow.bernstein_dynamics import BoundedBernsteinHead  # noqa: E402


def sfc_14_normals() -> np.ndarray:
    """14 unit outward normals in anchor FLU: 6 cardinal axes + 8 horizontal/vertical diagonals."""
    dirs = [
        (1, 0, 0), (-1, 0, 0),
        (0, 1, 0), (0, -1, 0),
        (0, 0, 1), (0, 0, -1),
        (1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0),
        (0, 1, 1), (0, -1, 1), (0, 1, -1), (0, -1, -1),
    ]
    n = np.asarray(dirs, dtype=np.float64)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return n


class OfflineForestMap:
    def __init__(self, map_path: Path):
        f = np.load(map_path)
        self.origin = np.array([float(f["xa"][0]), float(f["ya"][0]), float(f["hz"][0])], dtype=np.float64)
        self.step_xyz = np.array(
            [float(f["xa"][1] - f["xa"][0]), float(f["ya"][1] - f["ya"][0]), float(f["hz"][1] - f["hz"][0])],
            dtype=np.float64,
        )
        # Use exact physical collider field (`physics`), which matches Unity native sim.query to ~0.01 m median.
        # Do NOT min() with `surface`, whose overhead foliage/leaves pull clearance down by 0.3-1.6 m.
        self.phys = f["physics"].astype(np.float32)

    def clearance(self, pts_world: np.ndarray) -> np.ndarray:
        """Exact physical obstacle clearance (meters from physical collider surface to body center)."""
        p = np.asarray(pts_world, dtype=np.float64)
        flat = p.reshape(-1, 3)
        q = (flat - self.origin) / self.step_xyz
        b = map_coordinates(self.phys, q.T, order=1, mode="nearest")
        return b.reshape(p.shape[:-1])


def precompute_episode(
    ep_dir: Path,
    forest: OfflineForestMap,
    bernstein: BoundedBernsteinHead,
    normals: np.ndarray,
    d_guard: float = 0.85,
    max_reach: float = 2.0,
    march_step: float = 0.08,
) -> tuple[int, int]:
    h5_path = ep_dir / "episode.h5"
    trace_path = ep_dir / "trace.npz"
    if not h5_path.exists() or not trace_path.exists():
        return 0, 0

    with h5py.File(h5_path, "r") as h:
        anchors = h["training/anchor_tick"][:]
        ego_gt = torch.from_numpy(h["training/realized_xyz_yaw_flu"][:])
        anchor_va = torch.from_numpy(h["training/anchor_ego_vel_acc_flu"][:])
    with np.load(trace_path) as raw:
        states = raw["states"]

    n_anc = len(anchors)
    if n_anc == 0:
        return 0, 0

    v0 = anchor_va[:, :3]
    a_gt, _ = bernstein.fit_gt_controls(ego_gt, v0)
    # Compute exact 5th-order Bernstein position control points c_0..c_5 in anchor FLU
    t_h = bernstein.horizon_s
    c = torch.zeros((n_anc, 6, 3), dtype=torch.float32)
    c[:, 1, :] = (t_h / 5.0) * v0.float()
    c[:, 2:, :] = c[:, 1:2, :] * torch.arange(2, 6, dtype=torch.float32).view(1, 4, 1) + torch.einsum(
        "ji,bid->bjd", bernstein.m_a[2:], a_gt.float()
    )
    c_free = c[:, 2:, :].numpy().astype(np.float64)  # (N, 4, 3)

    # Transform c_free and 14 normals to world frame for each anchor
    p0_w = states[anchors, :3]  # (N, 3)
    rots = Rotation.from_quat(states[anchors, 9:13]).as_matrix()  # (N, 3, 3)
    # c_free_world: (N, 4, 3)
    c_world = p0_w[:, None, :] + np.einsum("nij,nkj->nki", rots, c_free)
    # normals_world: (N, 14, 3)
    n_world = np.einsum("nij,mj->nmi", rots, normals)

    # Vectorized ray-marching along 14 directions for all N*4 control points simultaneously
    radii = np.arange(0.0, max_reach + 1e-6, march_step, dtype=np.float64)  # (R,)
    n_r = len(radii)
    # Probe points: (N, 4, 14, R, 3)
    probes = c_world[:, :, None, None, :] + n_world[:, None, :, None, :] * radii[None, None, None, :, None]
    clr = forest.clearance(probes)  # (N, 4, 14, R)

    # First index where clearance drops below d_guard along each ray
    unsafe = clr < d_guard  # (N, 4, 14, R)
    any_unsafe = unsafe.any(axis=-1)
    first_bad = np.argmax(unsafe, axis=-1)  # (N, 4, 14)
    # Safe march distance = one step before first_bad (or 0 if already at boundary)
    safe_idx = np.where(any_unsafe, np.maximum(first_bad - 1, 0), n_r - 1)
    safe_dist = radii[safe_idx]  # (N, 4, 14)

    # If the expert control point itself is slightly below d_guard, allow small slack so expert stays feasible
    c_clr = clr[:, :, :, 0]  # (N, 4, 14) -> same across 14
    valid = (c_clr[:, :, 0] >= 0.45).all(axis=1)

    # In anchor FLU: n_m^T c_j <= n_m^T c_j* + safe_dist[i, j, m]
    proj_star = np.einsum("njd,md->njm", c_free, normals)  # (N, 4, 14)
    b_flu = (proj_star + safe_dist).astype(np.float32)

    out_path = ep_dir / "sfc_corridors.npz"
    np.savez_compressed(
        out_path,
        normals_flu=normals.astype(np.float32),
        b_flu=b_flu,
        valid=valid.astype(bool),
        d_guard=np.float32(d_guard),
        c_free_clr=c_clr[:, :, 0].astype(np.float32),
    )
    return n_anc, int(valid.sum())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-manifest", type=Path, required=True)
    parser.add_argument(
        "--map-file",
        type=Path,
        default=REPO_ROOT / "simulation/assets/train_field.npz",
    )
    parser.add_argument("--d-guard", type=float, default=0.85, help="Target body-center clearance (0.30 radius + 0.55 margin)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    forest = OfflineForestMap(args.map_file)
    bernstein = BoundedBernsteinHead()
    normals = sfc_14_normals()

    roots = [Path(x.strip()) for x in args.runs_manifest.read_text().splitlines() if x.strip() and not x.startswith("#")]
    h5_files = []
    for r in roots:
        for p in sorted(r.rglob("episode.h5")):
            if all(not part.endswith(".partial") for part in p.parts):
                h5_files.append(p)

    tot_anc = tot_val = 0
    for idx, h5 in enumerate(h5_files, 1):
        na, nv = precompute_episode(h5.parent, forest, bernstein, normals, d_guard=args.d_guard)
        tot_anc += na
        tot_val += nv
        if idx % 20 == 0 or idx == len(h5_files):
            print(f"[{idx:3d}/{len(h5_files)}] total_anchors={tot_anc} valid_sfc={tot_val} ({tot_val/max(tot_anc,1)*100:.1f}%) elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
