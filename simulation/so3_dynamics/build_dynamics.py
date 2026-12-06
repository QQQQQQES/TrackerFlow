#!/usr/bin/env python3
"""Build the standalone 100 Hz SO3/motor quadrotor dynamics driver (with quadratic drag feedforward)."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    here = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "assets" / "bin" / "dynamics_driver",
        help="Output binary path",
    )
    args = parser.parse_args()

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "c++",
        "-O2",
        "-std=c++17",
        f"-I{here}",
        f"-I{here / 'vendor_yopo' / 'include'}",
        "-I/usr/include/eigen3",
        str(here / "driver.cpp"),
        str(here / "vendor_yopo" / "src" / "Quadrotor.cpp"),
        str(here / "vendor_yopo" / "src" / "SO3Control.cpp"),
        "-o",
        str(output),
    ]
    subprocess.run(cmd, check=True)
    print(output)


if __name__ == "__main__":
    main()
