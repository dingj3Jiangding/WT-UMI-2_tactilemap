# Source on PACE (login or compute node): `source scripts/pace/pace_env.sh`.
# Large files live on scratch; the code stays in ~/projects next to WT-UMI-2_rgbd2voxel.
# Override TACTILE_SCRATCH before sourcing to use another location.

# The module function reads unset variables, so relax `set -u` around it if the caller enabled it.
case $- in *u*) _tactile_nounset=1; set +u ;; esac
module load python/3.12.5 >/dev/null 2>&1 || echo "warning: could not load python/3.12.5" >&2
if [[ -n "${_tactile_nounset:-}" ]]; then set -u; unset _tactile_nounset; fi
export PATH="$HOME/.local/bin:$PATH"
export TACTILE_SCRATCH="${TACTILE_SCRATCH:-/storage/ice1/5/0/$USER/tactile-map}"
export TACTILE_RUNS="$TACTILE_SCRATCH/runs"
export UV_PROJECT_ENVIRONMENT="$TACTILE_SCRATCH/venv"   # the Python environment (several GB)
export UV_CACHE_DIR="$TACTILE_SCRATCH/uv-cache"
export WARP_CACHE_PATH="$TACTILE_SCRATCH/warp-cache"     # compiled MuJoCo-Warp kernels
export MUJOCO_GL=egl                                     # headless rendering on GPU nodes
export PYOPENGL_PLATFORM=egl
mkdir -p "$TACTILE_RUNS" "$UV_CACHE_DIR" "$WARP_CACHE_PATH" "$TACTILE_SCRATCH/logs"
