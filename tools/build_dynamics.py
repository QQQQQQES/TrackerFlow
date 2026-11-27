"""Build the SO3/motor dynamics driver used by the recorded simulation."""
import argparse
import subprocess
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument("--output",type=Path,default=Path("assets/bin/dynamics_driver"))
args=parser.parse_args()
root=Path(__file__).resolve().parents[1]
output=args.output.resolve()
output.parent.mkdir(parents=True,exist_ok=True)
subprocess.run(["c++","-O2","-std=c++17",
                "-I"+str(root/"vendor/yopo_dynamics/include"),
                "-I/usr/include/eigen3",
                str(root/"simulation/dynamics_driver.cpp"),
                str(root/"vendor/yopo_dynamics/src/Quadrotor.cpp"),
                str(root/"vendor/yopo_dynamics/src/SO3Control.cpp"),
                "-o",str(output)],check=True)
print(output)
