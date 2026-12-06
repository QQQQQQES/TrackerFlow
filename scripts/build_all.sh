#!/usr/bin/env bash
# Build native C++ backends:
#   1) 100 Hz SO3 quadrotor dynamics driver (with quadratic drag feedforward)
#   2) ROS-free CMPCC finite-horizon OSQP trajectory solver (with v3 acceleration/terminal/fixed-rho patches)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "[1/2] Building SO3 quadrotor dynamics driver..."
"$PYTHON_BIN" "$REPO_ROOT/simulation/so3_dynamics/build_dynamics.py" \
  --output "$REPO_ROOT/assets/bin/dynamics_driver"

echo "[2/2] Building standalone CMPCC v3 OSQP solver (fixed-rho)..."
"$PYTHON_BIN" "$REPO_ROOT/simulation/cmpcc_solver/build_solver.py" \
  --fixed-rho \
  --output "$REPO_ROOT/assets/bin/cmpcc_finite_solver"

echo "Done. Binaries built under $REPO_ROOT/assets/bin/"
ls -lh "$REPO_ROOT/assets/bin/dynamics_driver" "$REPO_ROOT/assets/bin/cmpcc_finite_solver"
