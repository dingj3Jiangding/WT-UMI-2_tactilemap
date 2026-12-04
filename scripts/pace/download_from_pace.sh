#!/usr/bin/env bash
# On the local machine: fetch run directories from PACE scratch into runs/pace/.
# Usage: bash scripts/pace/download_from_pace.sh --list
#        bash scripts/pace/download_from_pace.sh probe_123456 [more run names...]
set -euo pipefail
cd "$(dirname "$0")/../.."
host="${TACTILE_PACE_HOST:-pace}"
# rsync does not expand variables in remote paths, so resolve $USER on PACE once.
remote_runs="${TACTILE_PACE_RUNS:-$(ssh "$host" 'echo /storage/ice1/5/0/$USER/tactile-map/runs')}"
if [[ "${1:-}" == "--list" || $# -eq 0 ]]; then
  ssh "$host" "ls -lt $remote_runs"
  exit 0
fi
mkdir -p runs/pace
for name in "$@"; do
  [[ "$name" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "invalid run name: $name" >&2; exit 1; }
  rsync -az --info=progress2 "$host:$remote_runs/$name" runs/pace/
  echo "downloaded runs/pace/$name"
done
