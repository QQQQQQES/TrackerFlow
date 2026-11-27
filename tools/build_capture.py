"""Compile the shipped Unity capture plugin into the imported player."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument("--mcs",default="mcs")
args=parser.parse_args()
managed=root/"assets/unity/player/Tracker_Data/Managed"
source=root/"simulation/UnityCapture.cs"
names=["mscorlib","System","UnityEngine.CoreModule","UnityEngine.PhysicsModule",
       "UnityEngine.TerrainModule","UnityEngine.TerrainPhysicsModule",
       "UnityEngine.ImageConversionModule","UnityEngine.AnimationModule"]
output=managed/"AuthorAutoCollect.dll"
subprocess.run([args.mcs,"-nostdlib","-target:library",
                *["-r:"+str(managed/(name+".dll")) for name in names],
                "-out:"+str(output),str(source)],check=True)
manifest=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
              plugin_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
(root/"assets/unity/capture_build.json").write_text(json.dumps(manifest,indent=2))
print("Compiled",output)
