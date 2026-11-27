from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
DEFAULT_CHECKPOINT = ROOT / "weights/student.pt"
DRIVER = ASSETS / "bin/dynamics_driver"
PLAYER = ASSETS / "unity/player/Tracker.x86_64"
MAP = ASSETS / "environment.ply"
