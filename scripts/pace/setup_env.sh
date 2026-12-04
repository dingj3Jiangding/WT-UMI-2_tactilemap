#!/usr/bin/env bash
# On PACE, from the project root: bash scripts/pace/setup_env.sh
# Creates (or updates) the environment on scratch from uv.lock and runs the CPU tests.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/pace/pace_env.sh
[[ -d ../WT-UMI-2_rgbd2voxel ]] || { echo "missing ../WT-UMI-2_rgbd2voxel (clone it next to this project)" >&2; exit 1; }
uv sync --frozen --python 3.12 --extra cu130 --extra test
"$UV_PROJECT_ENVIRONMENT/bin/python" -m pytest -q
echo "environment ready: $UV_PROJECT_ENVIRONMENT"
