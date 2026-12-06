#!/usr/bin/env bash
# Unified launcher for TrackFlow-Amodal v6 Unity forest simulation:
#   - Expert CMPCC teacher data collection (default / --collect)
#   - Pure-E2E closed-loop student evaluation (--infer-unity)
#   - Student-in-the-loop DAgger data collection (--dagger)
#
# Examples:
#   bash scripts/run_unity_sim.sh --fixed-rho --episodes 10 --seed 2026
#   bash scripts/run_unity_sim.sh --infer-unity --checkpoint assets/weights/v6_best.pt --episodes 4 --seed 20261206 --replan-ms 40 --steps 2 --pure-e2e --gt-prompt --render-video
#   bash scripts/run_unity_sim.sh --dagger --fixed-rho --checkpoint assets/weights/v6_best.pt --episodes 10 --seed 20261206
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
PLAYER_DIR="${TF_UNITY_PLAYER:-$REPO_ROOT/assets/unity/player}"
OUT_BASE="${TF_RUN_OUT_BASE:-$REPO_ROOT/outputs/unity_runs}"
XVFB_BIN="${TF_XVFB_BIN:-$(command -v Xvfb || true)}"
USE_DISPLAY="${TF_DISPLAY:-}"
VK_ICD="${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/nvidia_icd.json}"

ENTRY="$REPO_ROOT/collector/episodes.py"
PASS_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --collect)
      ENTRY="$REPO_ROOT/collector/episodes.py"
      shift
      ;;
    --infer-unity)
      ENTRY="$REPO_ROOT/collector/infer_unity.py"
      shift
      ;;
    --dagger)
      ENTRY="$REPO_ROOT/collector/dagger_collect.py"
      shift
      ;;
    --player)
      PLAYER_DIR="$2"
      shift 2
      ;;
    --out-base)
      OUT_BASE="$2"
      shift 2
      ;;
    --display)
      USE_DISPLAY="$2"
      shift 2
      ;;
    --speed-envelope)
      export TF_V3_SPEED_ENVELOPE=1
      PASS_ARGS+=("$1")
      shift
      ;;
    --fixed-rho)
      export TF_V3_FIXED_RHO=1
      PASS_ARGS+=("$1")
      shift
      ;;
    --qp-velocity-cost)
      export TF_V3_GUIDE_VELOCITY_COST=1
      PASS_ARGS+=("$1")
      shift
      ;;
    --recover-terminal)
      export TF_V3_RECOVER_TERMINAL_YZ=1
      PASS_ARGS+=("$1")
      shift
      ;;
    *)
      PASS_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ ! -x "$PLAYER_DIR/Tracker.x86_64" ]]; then
  echo "ERROR: Unity player not found at $PLAYER_DIR/Tracker.x86_64" >&2
  echo "Run: bash scripts/download_sim_assets.sh   (or pass --player /path/to/player)" >&2
  exit 1
fi

# Ensure C++ SO3 dynamics driver and CMPCC solver are built
SO3_BIN="$REPO_ROOT/assets/bin/dynamics_driver"
if [[ ! -x "$SO3_BIN" ]]; then
  echo "Building SO3 dynamics driver..."
  "$PYTHON_BIN" "$REPO_ROOT/simulation/so3_dynamics/build_dynamics.py" --output "$SO3_BIN"
fi
export TF_SO3_DRIVER_BINARY="$SO3_BIN"

SOLVER_BIN="$("$PYTHON_BIN" "$REPO_ROOT/simulation/cmpcc_solver/build_solver.py")"
export TF_V3_SOLVER_BINARY="$SOLVER_BIN"
export TF_V3_REJECT_UNSUPPORTED_CLEARANCE=1

mkdir -p "$OUT_BASE"
RUN_DIR="$(mktemp -d "$OUT_BASE/trackflow_v6_XXXXXX")"
echo "OUTPUT=$RUN_DIR"
mkdir -p "$RUN_DIR"/{io,tmp,config,cache,episodes}

export TF_CMPCC_RUN="$RUN_DIR"
export TF_CMPCC_CAMERA_MOUNT_DEG="${TF_CMPCC_CAMERA_MOUNT_DEG:-0}"
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$RUN_DIR/tmp"
export XDG_CONFIG_HOME="$RUN_DIR/config"
export XDG_CACHE_HOME="$RUN_DIR/cache"
export MPLCONFIGDIR="$RUN_DIR/cache/mpl"

XP=""
SP=""
cleanup() {
  touch "$RUN_DIR/io/stop" 2>/dev/null || true
  if [[ -n "$SP" ]]; then kill -TERM "$SP" 2>/dev/null || true; fi
  if [[ -n "$XP" ]]; then kill -TERM "$XP" 2>/dev/null || true; fi
}
trap cleanup EXIT

if [[ -n "$USE_DISPLAY" ]]; then
  DISP="$USE_DISPLAY"
elif [[ -n "$XVFB_BIN" ]]; then
  "$XVFB_BIN" -displayfd 3 -screen 0 800x600x24 -nolisten tcp 3>"$RUN_DIR/display" >"$RUN_DIR/xvfb.log" 2>&1 &
  XP=$!
  for _ in {1..100}; do
    [[ -s "$RUN_DIR/display" ]] && break
    kill -0 "$XP"
    sleep 0.1
  done
  DISP=":$(cat "$RUN_DIR/display")"
elif [[ -n "${DISPLAY:-}" ]]; then
  DISP="$DISPLAY"
else
  echo "ERROR: Neither Xvfb nor DISPLAY is available. Install xvfb or pass --display :0" >&2
  exit 1
fi

# Unity initializes an actor material even in bare mode (hidden in every capture).
cp "$REPO_ROOT/simulation/assets/tag17.png" "$RUN_DIR/io/"

(
  cd "$PLAYER_DIR"
  exec env -u LD_LIBRARY_PATH -u PYTHONPATH \
    OFFLINE_WEARABLE_TAG=17 \
    OFFLINE_BADGE_SHAPE=NONE \
    OFFLINE_RENDER_ROOT="$RUN_DIR/io" \
    VK_ICD_FILENAMES="$VK_ICD" \
    DISPLAY="$DISP" \
    ./Tracker.x86_64 -batchmode -force-vulkan -job-worker-count 2 \
      -screen-width 320 -screen-height 240 -logFile "$RUN_DIR/unity.log"
) >"$RUN_DIR/console.log" 2>&1 &
SP=$!

for _ in {1..250}; do
  [[ -f "$RUN_DIR/io/ready" ]] && break
  if [[ -s "$RUN_DIR/io/error.txt" ]]; then
    cat "$RUN_DIR/io/error.txt" >&2
    exit 1
  fi
  kill -0 "$SP"
  sleep 0.4
done
test -f "$RUN_DIR/io/ready"

export V3_UNITY_PID="$SP"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/collector${PYTHONPATH:+:$PYTHONPATH}"

"$PYTHON_BIN" -u "$ENTRY" "${PASS_ARGS[@]}" | tee "$RUN_DIR/run.log"
