#!/usr/bin/env bash
# Download TrackFlow-Amodal v6 large binary assets from GitHub Releases:
#   - Unity Forest Simulator Linux Player (Tracker.x86_64 + Tracker_Data + environment.ply)
#   - Trained TrackFlow-Amodal v6 Checkpoint (best.pt)
#
# Usage:
#   bash scripts/download_sim_assets.sh             # download both simulator & v6 weights
#   bash scripts/download_sim_assets.sh --sim-only  # download Unity simulator only
#   bash scripts/download_sim_assets.sh --weights-only
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GH_REPO="${TRACKFLOW_GH_REPO:-QQQQQQES/TrackerFlow}"
RELEASE_TAG="${TRACKFLOW_RELEASE_TAG:-v6.0.0}"

SIM_ARCHIVE="trackflow_unity_forest_player_linux.tar.gz"
WEIGHTS_FILE="trackflow_amodal_v6_best.pt"
CHECKSUM_FILE="SHA256SUMS.txt"

DL_SIM=1
DL_WEIGHTS=1
for arg in "$@"; do
  case "$arg" in
    --sim-only) DL_WEIGHTS=0 ;;
    --weights-only) DL_SIM=0 ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

ASSETS_DIR="$REPO_ROOT/assets"
DL_DIR="$ASSETS_DIR/downloads"
mkdir -p "$DL_DIR" "$ASSETS_DIR/unity" "$ASSETS_DIR/weights"

download_asset() {
  local filename="$1"
  local dest="$DL_DIR/$filename"
  if [[ -f "$dest" ]]; then
    echo "[skip] Already downloaded: $dest"
    return 0
  fi
  echo "[download] $filename from $GH_REPO ($RELEASE_TAG)..."
  if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
    gh release download "$RELEASE_TAG" --repo "$GH_REPO" --pattern "$filename" --dir "$DL_DIR"
  else
    local url="https://github.com/${GH_REPO}/releases/download/${RELEASE_TAG}/${filename}"
    curl -fL --retry 3 --progress-bar -o "$dest.part" "$url"
    mv "$dest.part" "$dest"
  fi
}

download_asset "$CHECKSUM_FILE" || true

if [[ "$DL_SIM" -eq 1 ]]; then
  download_asset "$SIM_ARCHIVE"
  if [[ -f "$DL_DIR/$CHECKSUM_FILE" ]]; then
    (cd "$DL_DIR" && grep "$SIM_ARCHIVE" "$CHECKSUM_FILE" | sha256sum -c -)
  fi
  echo "[extract] Extracting Unity forest simulator -> $ASSETS_DIR/unity/player ..."
  rm -rf "$ASSETS_DIR/unity/player"
  tar -xzf "$DL_DIR/$SIM_ARCHIVE" -C "$ASSETS_DIR/unity"
  chmod +x "$ASSETS_DIR/unity/player/Tracker.x86_64"
  echo "[ok] Unity player ready at $ASSETS_DIR/unity/player/Tracker.x86_64"
fi

if [[ "$DL_WEIGHTS" -eq 1 ]]; then
  download_asset "$WEIGHTS_FILE"
  if [[ -f "$DL_DIR/$CHECKSUM_FILE" ]]; then
    (cd "$DL_DIR" && grep "$WEIGHTS_FILE" "$CHECKSUM_FILE" | sha256sum -c -)
  fi
  cp "$DL_DIR/$WEIGHTS_FILE" "$ASSETS_DIR/weights/v6_best.pt"
  echo "[ok] v6 checkpoint ready at $ASSETS_DIR/weights/v6_best.pt"
fi

echo "All requested TrackFlow-Amodal v6 assets are ready!"
