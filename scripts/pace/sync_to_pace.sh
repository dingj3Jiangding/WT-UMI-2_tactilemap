#!/usr/bin/env bash
# On the local machine: copy tactile-map source to PACE (one way; nothing remote is deleted).
# Usage: bash scripts/pace/sync_to_pace.sh [--dry-run]
# Defaults: host "pace" (see ~/.ssh/config), remote dir "projects/tactile-map" (relative to the remote home).
# Override with TACTILE_PACE_HOST / TACTILE_PACE_DIR.
set -euo pipefail
cd "$(dirname "$0")/../.."
host="${TACTILE_PACE_HOST:-pace}"
remote="${TACTILE_PACE_DIR:-projects/tactile-map}"
extra=()
[[ "${1:-}" == "--dry-run" ]] && extra+=(--dry-run)
rsync -az --checksum --itemize-changes "${extra[@]}" \
  --exclude '.git/' --exclude '.venv/' --exclude 'runs/' --exclude '__pycache__/' \
  --exclude '.pytest_cache/' --exclude '*.egg-info/' --exclude 'MUJOCO_LOG.TXT' \
  ./ "$host:$remote/"
echo "synced to $host:$remote ${extra[*]:-}"
