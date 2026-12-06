"""Standalone forest map, workspace bounds, camera mount, and SO3 dynamics helper for TrackFlow v6."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "simulation" / "assets"
MAP_FILE = Path(os.environ.get("TF_FOREST_MAP_FILE", str(ASSETS_DIR / "train_field.npz")))
DRIVER_BINARY = Path(
    os.environ.get("TF_SO3_DRIVER_BINARY", str(REPO_ROOT / "assets" / "bin" / "dynamics_driver"))
)

# Native forest training region XY bounds (meters, ROS FLU world frame)
LOW_XY = np.array([4.0, -144.0], dtype=float)
HIGH_XY = np.array([50.0, -6.0], dtype=float)

# Default reference camera mount matrix (15 deg upward pitch in ROS FLU)
MOUNT = Rotation.from_euler("y", -15.0, degrees=True).as_matrix()


class ForestMap:
    """Offline 3D clearance & terrain height field sampled from the native Unity forest."""

    def __init__(self, data):
        self.lo = data["lo"]
        self.step = float(data["cell"])
        self.dist = data["surface"]
        self.x = data["xa"]
        self.y = data["ya"]
        self.h = data["height"]
        self.road = data["road"]
        self.phys = data["physics"]
        self.z = data["hz"]

    def g(self, xy, kind: str = "height"):
        q = (np.asarray(xy) - [self.x[0], self.y[0]]) / 0.4
        field = self.h if kind == "height" else self.road
        return map_coordinates(field, q.reshape(-1, 2).T, order=1, mode="constant", cval=-10.0).reshape(
            q.shape[:-1]
        )

    def native(self, points):
        p = np.asarray(points)
        a = map_coordinates(
            self.dist, ((p - self.lo) / self.step).reshape(-1, 3).T, order=1, mode="constant", cval=0.0
        )
        q = (p - [self.x[0], self.y[0], self.z[0]]) / [0.4, 0.4, 0.45]
        b = map_coordinates(self.phys, q.reshape(-1, 3).T, order=1, mode="nearest")
        return np.minimum(a, b).reshape(p.shape[:-1])


class _LazyWorld:
    """Loads train_field.npz on first attribute access so lightweight imports stay fast."""

    def __init__(self) -> None:
        self._map: ForestMap | None = None

    def _load(self) -> ForestMap:
        if self._map is None:
            if not MAP_FILE.is_file():
                raise FileNotFoundError(f"Forest clearance map not found: {MAP_FILE}")
            with np.load(MAP_FILE) as data:
                self._map = ForestMap({k: data[k] for k in data.files})
        return self._map

    def __getattr__(self, name: str):
        return getattr(self._load(), name)


WORLD = _LazyWorld()


def inside(xy, reserve: float = 0.0) -> bool:
    xy = np.asarray(xy)
    return bool(((xy >= LOW_XY + reserve) & (xy <= HIGH_XY - reserve)).all())


def drive(commands) -> np.ndarray:
    """Run batch 100 Hz SO3 quadrotor dynamics via the compiled C++ driver."""
    binary = Path(os.environ.get("TF_SO3_DRIVER_BINARY", str(DRIVER_BINARY)))
    if not binary.is_file():
        raise FileNotFoundError(
            f"SO3 dynamics driver not found at {binary}. Build it with: bash scripts/build_all.sh"
        )
    data = "".join(" ".join(map(str, row)) + "\n" for row in commands)
    proc = subprocess.run(
        [str(binary)],
        input=data,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return np.loadtxt(proc.stdout.splitlines())
