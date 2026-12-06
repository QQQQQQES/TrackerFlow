"""End-to-end smoke tests for TrackFlow-Amodal v6 model, losses, BEV, collector imports, and C++ binaries."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "collector") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "collector"))


def _make_dummy_batch(batch_size: int = 2, h: int = 135, w: int = 240):
    return {
        "depth_obs": torch.rand(batch_size, 6, 1, h, w),
        "local_bev": torch.rand(batch_size, 3, 32, 32),
        "prompt_mask": torch.zeros(batch_size, 6, 1, h, w),
        "person_box_feat": torch.zeros(batch_size, 6, 6),
        "prompt_valid": torch.ones(batch_size, 6),
        "obs_age_s": torch.linspace(0.24, 0.04, 6).unsqueeze(0).repeat(batch_size, 1),
        "ego_state": torch.zeros(batch_size, 6, 9),
        "anchor_ego_vel_acc_flu": torch.zeros(batch_size, 6),
        "d_ref_m": torch.full((batch_size, 1), 3.0),
        "expert_traj": torch.zeros(batch_size, 12, 4),
        "target_future_xyz_flu": torch.tensor([[[3.0, 0.0, 0.0]]] * batch_size).repeat(1, 12, 1),
        "target_future_visible_mask": torch.ones(batch_size, 12),
        "target_anchor_xyz_vel_flu": torch.tensor([[3.0, 0.0, 0.0, 1.0, 0.0, 0.0]] * batch_size),
        "person_mask_small": torch.zeros(batch_size, 6, 16, 30),
        "sfc_b_flu": torch.full((batch_size, 4, 14), 5.0),
        "sfc_valid": torch.ones(batch_size, dtype=torch.bool),
        "latest_switch_after_last_image": torch.zeros(batch_size, dtype=torch.bool),
    }


def test_v6_model_loss_and_sample():
    from trackflow.amodal_losses import TrackFlowAmodalLoss
    from trackflow.amodal_model import TrackFlowAmodal

    model = TrackFlowAmodal(
        history_len=6,
        horizon=12,
        d_model=128,
        num_dit_layers=2,
        grid_size=(6, 10),
        use_bev=True,
    )
    criterion = TrackFlowAmodalLoss()
    batch = _make_dummy_batch(batch_size=2)

    losses = criterion(model, batch)
    assert torch.isfinite(losses["total"]).all()
    losses["total"].backward()

    model.eval()
    with torch.no_grad():
        pred = model.sample(batch, steps=2, project_dynamics=True)
    assert pred["ego_traj"].shape == (2, 12, 4)
    assert pred["target_traj"].shape == (2, 12, 3)
    assert float(pred["max_accel_hull"].max()) <= 7.0 + 1e-4
    assert float(pred["max_yaw_rate_hull"].max()) <= 1.57 + 1e-4


def test_local_bev_and_minpool():
    from trackflow.local_bev import depth_frame_to_world_points, minpool2x2_depth_mm, rasterize_local_bev

    depth = np.full((270, 480), 4000, dtype=np.uint16)
    depth[100:120, 200:220] = 1500
    small = minpool2x2_depth_mm(depth)
    assert small.shape == (135, 240)
    assert int(small[50, 100]) == 1500

    pts = depth_frame_to_world_points(
        small,
        np.zeros((135, 240), dtype=np.uint8),
        np.array([0.0, 0.0, 1.5]),
        np.array([0.0, 0.0, 0.0, 1.0]),
    )
    assert pts.ndim == 2 and pts.shape[1] == 3 and len(pts) > 0
    bev = rasterize_local_bev([(0.5, pts)], 0.5, np.array([0.0, 0.0, 1.5]), np.array([0.0, 0.0, 0.0, 1.0]))
    assert bev.shape == (3, 32, 32)
    assert np.isfinite(bev).all()


def test_collector_modules_and_assets_import():
    import adaptive_teacher  # noqa: F401
    import cmpcc_engine  # noqa: F401
    import dagger_collect  # noqa: F401
    import dataset  # noqa: F401
    import env_support
    import episodes  # noqa: F401
    import infer_unity  # noqa: F401
    import precompute_sfc_corridors  # noqa: F401

    assert (REPO_ROOT / "simulation" / "assets" / "train_field.npz").is_file()
    assert (REPO_ROOT / "simulation" / "assets" / "course_candidates.json").is_file()
    assert env_support.inside(np.array([25.0, -80.0]))
    clr = env_support.WORLD.native(np.array([[25.0, -80.0, 1.8]]))
    assert np.isfinite(clr).all()


def test_so3_driver_binary_if_built():
    driver = REPO_ROOT / "assets" / "bin" / "dynamics_driver"
    if not driver.is_file():
        return
    cmds = "0 0 1.5 0 0 0 0\n0 0 1.5 0 0 0 0 0 0 0\n"
    proc = subprocess.run([str(driver)], input=cmds, capture_output=True, text=True, check=True, timeout=10)
    vals = np.fromstring(proc.stdout.strip(), sep=" ")
    assert vals.shape == (13,) and np.isfinite(vals).all()


def test_cmpcc_solver_binary_if_built():
    import tempfile
    import cmpcc_engine as engine

    solver = REPO_ROOT / "assets" / "bin" / "cmpcc_finite_solver"
    if not solver.is_file():
        return
    for x in np.linspace(10.0, 45.0, 20):
        for y in np.linspace(-135.0, -15.0, 30):
            t = engine.NOM_T
            track = np.c_[x + 2.0 * t, np.full_like(t, y), np.full_like(t, 2.0)]
            if engine.WORLD.native(track).min() > 1.2:
                inherited = np.array([[x, y, 2.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
                with tempfile.TemporaryDirectory() as d:
                    res = engine.solve(track, inherited, 2.0, Path(d), solver_binary=solver)
                assert res is not None
                model, boxes, horizon, _ = res
                assert model.shape == (33, 12) and np.isfinite(model).all()
                assert len(boxes[0]) >= 1 and horizon in (8, 10)
                return
    raise AssertionError("No clear forest test segment found in train_field.npz")

