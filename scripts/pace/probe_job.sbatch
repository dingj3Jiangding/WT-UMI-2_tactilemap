#!/usr/bin/env bash
# Submit on PACE from the project root:  sbatch scripts/pace/probe_job.sbatch [extra run_scripted_probe.py args]
# One NVIDIA GPU with a CUDA 13 driver (the `cuda13` node feature excludes the AMD and CUDA 12 nodes).
#SBATCH --job-name=tactile-probe
#SBATCH --gres=gpu:1
#SBATCH --constraint=cuda13
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/storage/ice1/5/0/%u/tactile-map/logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/pace/pace_env.sh
PY="$UV_PROJECT_ENVIRONMENT/bin/python"
RUN="$TACTILE_RUNS/probe_${SLURM_JOB_ID:-manual}"

echo "== node $(hostname)  job ${SLURM_JOB_ID:-none}  $(date -Is)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
"$PY" -c "import torch, mujoco, warp; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| mujoco', mujoco.__version__, '| warp', warp.__version__)"

echo "== simulation tests"
"$PY" -m pytest -q -m sim
echo "== scripted probe -> $RUN"
"$PY" scripts/run_scripted_probe.py --output "$RUN" "$@"
echo "== video"
"$PY" scripts/render_video.py "$RUN"
echo "== done $(date -Is): $RUN"
