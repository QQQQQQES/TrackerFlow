#!/usr/bin/env python3
"""Build the standalone ROS-free CMPCC v3 finite-horizon OSQP solver from bundled C/C++ sources."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
OSQP_SRC = HERE / "osqp"
CMPCC_SRC = HERE / "cmpcc_src" / "src"
CMPCC_INC = HERE / "cmpcc_src" / "include"
ROS_SHIM = HERE / "ros_shim"
V3_HEADERS = HERE / "v3_headers"
FINITE_MAIN = HERE / "finite_course.cpp"


def ensure_osqp_built(build_root: Path) -> tuple[Path, Path]:
    """Build bundled OSQP C library once and return (include_dir, libosqp.a)."""
    osqp_build = build_root / "osqp_build"
    osqp_install = build_root / "osqp_install"
    lib_candidates = [
        osqp_install / "lib" / "libosqp.a",
        osqp_install / "lib64" / "libosqp.a",
        osqp_build / "out" / "libosqp.a",
    ]
    inc_dir = osqp_install / "include"
    for lib in lib_candidates:
        if lib.is_file() and (inc_dir / "osqp" / "osqp.h").is_file():
            return inc_dir, lib

    osqp_build.mkdir(parents=True, exist_ok=True)
    osqp_install.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "cmake",
            "-S",
            str(OSQP_SRC),
            "-B",
            str(osqp_build),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DUNITTESTS=OFF",
            "-DBUILD_SHARED_LIBS=OFF",
            f"-DCMAKE_INSTALL_PREFIX={osqp_install}",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        ["cmake", "--build", str(osqp_build), "--target", "install", f"-j{os.cpu_count() or 4}"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    for lib in lib_candidates:
        if lib.is_file():
            return inc_dir, lib
    raise FileNotFoundError(f"libosqp.a not found after building OSQP in {osqp_build}")


def build_solver(
    output: Path | None = None,
    *,
    use_yz: bool = False,
    track_velocity: bool = False,
    fixed_rho: bool = False,
    speed_envelope: bool = False,
) -> Path:
    build_root = REPO_ROOT / "assets" / "build" / "cmpcc_solver"
    build_root.mkdir(parents=True, exist_ok=True)

    lock_file = build_root / "build.lock"
    with lock_file.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        osqp_inc, osqp_lib = ensure_osqp_built(build_root)

        source = CMPCC_SRC / "mpc_solver.cpp"
        interface = CMPCC_SRC / "osqp_interface.cpp"
        other_srcs = [
            FINITE_MAIN,
            CMPCC_SRC / "model.cpp",
            CMPCC_SRC / "map.cpp",
            CMPCC_SRC / "my_spline.cpp",
            CMPCC_SRC / "bezier_base.cpp",
            CMPCC_SRC / "corridor.cpp",
        ]
        headers = [
            V3_HEADERS / "terminal_vx.hpp",
            V3_HEADERS / "acceleration.hpp",
            V3_HEADERS / "speed_envelope.hpp",
        ]

        key = hashlib.sha256(str((use_yz, track_velocity, fixed_rho, speed_envelope)).encode())
        for p in [Path(__file__), source, interface, *other_srcs, *headers]:
            key.update(p.read_bytes())

        if output is None:
            out_dir = REPO_ROOT / "assets" / "bin"
            out_dir.mkdir(parents=True, exist_ok=True)
            exe = out_dir / f"cmpcc_finite_solver_{key.hexdigest()[:12]}"
        else:
            exe = output.resolve()
            exe.parent.mkdir(parents=True, exist_ok=True)

        if exe.is_file() and output is None:
            return exe

        marker = "        auto solPtr = osqpInterface.solPtr();"
        retry = """
        if (solveStatus != OSQP_SOLVED) {
            const int row = numState*(horizon-1)+1;
            const auto reach = v3::reachableVelocity(stateTmp.coeff(1,0),stateTmp.coeff(2,0),
                model.ts,horizon,{inputLower[0],inputUpper[0]},{stateLower[2],stateUpper[2]},
                {stateLower[1],stateUpper[1]});
            if (reach.lo <= reach.hi) {
                const Eigen::VectorXd free = AA*Eigen::VectorXd(stateTmp);
                v3::softenTerminalX(Q,c,C,clow,cupp,row,free[row],reach);
                osqpInterface.updateMatrices(Q,c,A,b,C,clow,cupp,ul,uu);
                osqpInterface.solveQP();
                solveStatus = osqpInterface.solveStatus();
            }
        }
"""
        if use_yz:
            retry += """
        if (solveStatus != OSQP_SOLVED && C.cols()==horizon*numInput+1) {
            const Eigen::VectorXd free = AA*Eigen::VectorXd(stateTmp);
            for (int dim=1;dim<=2;++dim) {
                const int axis=3*dim+1, row=numState*(horizon-1)+axis;
                const auto reach=v3::reachableVelocity(stateTmp.coeff(axis,0),stateTmp.coeff(axis+1,0),
                    model.ts,horizon,{inputLower[dim],inputUpper[dim]},
                    {stateLower[axis+1],stateUpper[axis+1]},{stateLower[axis],stateUpper[axis]});
                if (reach.lo<=reach.hi) v3::softenTerminalX(Q,c,C,clow,cupp,row,free[row],reach);
            }
            osqpInterface.updateMatrices(Q,c,A,b,C,clow,cupp,ul,uu);
            osqpInterface.solveQP();
            solveStatus=osqpInterface.solveStatus();
        }
"""
        text = source.read_text()
        if text.count(marker) != 1:
            raise RuntimeError("Source changed: terminal solve hook must be reviewed")
        if track_velocity:
            cost_hook = "        sp::colMajor::setBlock(Qk, Qn, numState*horizon_, numState*horizon_);"
            if text.count(cost_hook) != 1:
                raise RuntimeError("Velocity tracking cost hook changed")
            velocity_cost = """
        // Match horizontal reference velocity at the state predicted for the next tick.
        Eigen::Vector3d scheduledPosition,scheduledVelocity;
        map.getGlobalCommand(std::min(theta_+model.ts,map.thetaMax-1.e-6),scheduledPosition,scheduledVelocity);
        for(int axis=0;axis<2;++axis) {
            const int vrow=3*axis+1;
            const double weight=0.16; // square of the 0.4 s shortest QP horizon
            Qn.coeffRef(vrow,vrow)+=weight;
            qn.coeffRef(vrow,0)-=weight*scheduledVelocity(axis);
        }
"""
            text = text.replace(cost_hook, velocity_cost + cost_hook)

        hook = "        clock_t t_osqp_start = clock();"
        if text.count(hook) != 1:
            raise RuntimeError("Acceleration constraint insertion point changed")
        add = "        v3::constrainAcceleration(C,clow,cupp,BB,Eigen::VectorXd(AA*stateTmp),horizon,numState);\n"
        if speed_envelope:
            text = '#include "speed_envelope.hpp"\n' + text
            add += "        v3::constrainSpeed(C,clow,cupp,BB,Eigen::VectorXd(AA*stateTmp),horizon,numState);\n"
        patched_mpc = (
            '#include "terminal_vx.hpp"\n#include "acceleration.hpp"\n'
            + text.replace(hook, add + hook).replace(marker, retry + marker)
        )

        patched_osqp = interface.read_text()
        if fixed_rho:
            rho_hook = "if (settings) osqp_set_default_settings(settings);"
            if patched_osqp.count(rho_hook) != 1:
                raise RuntimeError("OSQP settings hook changed")
            patched_osqp = patched_osqp.replace(
                rho_hook,
                "if (settings) { osqp_set_default_settings(settings); settings->adaptive_rho_interval=25; }",
            )

        with tempfile.TemporaryDirectory(dir=build_root) as tmp_str:
            tmp = Path(tmp_str)
            mpc_file = tmp / "mpc_solver.cpp"
            osqp_iface_file = tmp / "osqp_interface.cpp"
            mpc_file.write_text(patched_mpc)
            osqp_iface_file.write_text(patched_osqp)

            cxx_flags = [
                "c++",
                "-O3",
                "-DNDEBUG",
                "-std=gnu++14",
                f"-I{ROS_SHIM}",
                f"-I{CMPCC_INC}",
                f"-I{V3_HEADERS}",
                f"-I{osqp_inc}",
                "-I/usr/include/eigen3",
            ]
            objs: list[Path] = []
            for src_file in [mpc_file, osqp_iface_file, *other_srcs]:
                obj = tmp / (src_file.stem + ".o")
                subprocess.run([*cxx_flags, "-c", str(src_file), "-o", str(obj)], check=True)
                objs.append(obj)

            out_tmp = tmp / "solver"
            subprocess.run(
                [
                    "c++",
                    "-O3",
                    "-DNDEBUG",
                    *[str(o) for o in objs],
                    str(osqp_lib),
                    "-lyaml-cpp",
                    "-lpthread",
                    "-lm",
                    "-ldl",
                    "-o",
                    str(out_tmp),
                ],
                check=True,
            )
            out_tmp.replace(exe)
        return exe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--fixed-rho", action="store_true", default=os.environ.get("TF_V3_FIXED_RHO") == "1")
    parser.add_argument("--speed-envelope", action="store_true", default=os.environ.get("TF_V3_SPEED_ENVELOPE") == "1")
    parser.add_argument("--qp-velocity-cost", action="store_true", default=os.environ.get("TF_V3_GUIDE_VELOCITY_COST") == "1")
    parser.add_argument("--recover-terminal", action="store_true", default=os.environ.get("TF_V3_RECOVER_TERMINAL_YZ") == "1")
    args = parser.parse_args()
    exe = build_solver(
        output=args.output,
        use_yz=args.recover_terminal,
        track_velocity=args.qp_velocity_cost,
        fixed_rho=args.fixed_rho,
        speed_envelope=args.speed_envelope,
    )
    print(exe)


if __name__ == "__main__":
    main()
