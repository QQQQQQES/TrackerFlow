#!/usr/bin/env python3
"""Compile the Unity bridge C# plugin (AuthorAutoCollect.cs) into assets/unity/player."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mcs", default="mcs", help="Path to Mono C# compiler (mono-mcs)")
    parser.add_argument("--player", type=Path, default=root / "assets" / "unity" / "player")
    args = parser.parse_args()

    managed = args.player.resolve() / "Tracker_Data" / "Managed"
    source = root / "simulation" / "unity_bridge" / "AuthorAutoCollect.cs"
    names = [
        "mscorlib",
        "System",
        "UnityEngine.CoreModule",
        "UnityEngine.PhysicsModule",
        "UnityEngine.TerrainModule",
        "UnityEngine.TerrainPhysicsModule",
        "UnityEngine.ImageConversionModule",
        "UnityEngine.AnimationModule",
    ]
    output = managed / "AuthorAutoCollect.dll"
    subprocess.run(
        [
            args.mcs,
            "-nostdlib",
            "-target:library",
            *[f"-r:{managed / (name + '.dll')}" for name in names],
            f"-out:{output}",
            str(source),
        ],
        check=True,
    )
    manifest = {
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "plugin_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    out_meta = root / "assets" / "unity" / "capture_build.json"
    out_meta.parent.mkdir(parents=True, exist_ok=True)
    out_meta.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Compiled {output}")


if __name__ == "__main__":
    main()
