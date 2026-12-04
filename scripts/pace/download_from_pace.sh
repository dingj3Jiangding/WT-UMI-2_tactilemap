#!/usr/bin/env bash
# On the local machine: fetch selected files of PACE run directories into runs/pace/.
# By default only small summary files are copied; large files need an explicit choice.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  download_from_pace.sh --list                 list runs on PACE with their total size
  download_from_pace.sh --index                fetch PACE's runs/index.csv (one row per run) and print it
  download_from_pace.sh --files RUN            list the files of one run with their sizes
  download_from_pace.sh [options] RUN [RUN...] download selected files into runs/pace/RUN/

What to download (--what, comma-separated; default: summary):
  summary   manifest.json and *.png                     (metrics, plots; a few hundred KB)
  replay    summary + trajectory.npz                    (enough for view_probe.py and render_video.py)
  video     summary + *.mp4                             (the rendered video)
  map       summary + tactile_layer.npz, tactile_cells.ply, events.npz
  all       every file in the run

Options:
  --include GLOB    also download files matching GLOB (repeatable), e.g. --include 'events.npz'
  --max-size SIZE   never download files larger than SIZE (e.g. 20M), whatever was selected
  --dry-run         show what would be downloaded, without copying
Environment: TACTILE_PACE_HOST (default: pace), TACTILE_PACE_RUNS (default: PACE scratch runs/).
EOF
}

cd "$(dirname "$0")/../.."
host="${TACTILE_PACE_HOST:-pace}"
remote_runs="${TACTILE_PACE_RUNS:-}"
resolve_remote() {
  # rsync does not expand variables in remote paths, so resolve $USER on PACE once.
  [[ -n "$remote_runs" ]] || remote_runs="$(ssh "$host" 'echo /storage/ice1/5/0/$USER/tactile-map/runs')"
}

what="summary"
includes=()
max_size=""
dry_run=()
runs=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --list)
      resolve_remote
      ssh "$host" "cd '$remote_runs' 2>/dev/null && du -sh -- */ 2>/dev/null | sort -k2 || echo 'no runs yet'"
      exit 0 ;;
    --index)
      resolve_remote
      mkdir -p runs/pace
      rsync -a "$host:$remote_runs/index.csv" runs/pace/index_remote.csv
      python="python3"; [[ -x .venv/bin/python ]] && python=".venv/bin/python"
      "$python" scripts/build_index.py --show runs/pace/index_remote.csv
      echo "(saved as runs/pace/index_remote.csv)"
      exit 0 ;;
    --files)
      [[ $# -ge 2 ]] || { usage >&2; exit 1; }
      [[ "$2" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "invalid run name: $2" >&2; exit 1; }
      resolve_remote
      ssh "$host" "cd '$remote_runs/$2' && du -ah --max-depth=1 . | sort -k2"
      exit 0 ;;
    --what) what="$2"; shift ;;
    --include) includes+=("$2"); shift ;;
    --max-size) max_size="$2"; shift ;;
    --dry-run) dry_run=(--dry-run) ;;
    -*) echo "unknown option: $1" >&2; usage >&2; exit 1 ;;
    *) runs+=("$1") ;;
  esac
  shift
done
[[ ${#runs[@]} -gt 0 ]] || { usage; exit 0; }

patterns=()
all=false
IFS=',' read -ra choices <<< "$what"
for choice in "${choices[@]}"; do
  case "$choice" in
    summary) patterns+=("manifest.json" "*.png") ;;
    replay)  patterns+=("manifest.json" "*.png" "trajectory.npz") ;;
    video)   patterns+=("manifest.json" "*.png" "*.mp4") ;;
    map)     patterns+=("manifest.json" "*.png" "tactile_layer.npz" "tactile_cells.ply" "events.npz") ;;
    all)     all=true ;;
    *) echo "unknown --what choice: $choice" >&2; exit 1 ;;
  esac
done
patterns+=("${includes[@]}")

filters=()
if ! $all; then
  filters+=(--include='*/')
  for pattern in "${patterns[@]}"; do filters+=(--include="$pattern"); done
  filters+=(--exclude='*' --prune-empty-dirs)
fi
[[ -n "$max_size" ]] && filters+=(--max-size="$max_size")

resolve_remote
mkdir -p runs/pace
for name in "${runs[@]}"; do
  [[ "$name" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "invalid run name: $name" >&2; exit 1; }
  rsync -a --human-readable --itemize-changes "${dry_run[@]}" "${filters[@]}" \
    "$host:$remote_runs/$name" runs/pace/
  if [[ ${#dry_run[@]} -eq 0 ]]; then
    echo "downloaded ($what${includes[*]:+ + ${includes[*]}}) -> runs/pace/$name ($(du -sh "runs/pace/$name" | cut -f1) locally)"
  fi
done
