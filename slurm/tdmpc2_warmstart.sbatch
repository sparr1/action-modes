#!/bin/bash
# Request a GPU and measured resources at submission. One warm/cold pair per task.
set -euo pipefail
umask 077
root=${1:?campaign root}
python=${2:?locked python}
commit=${3:?tested revision}
steps=${4:-0}
: "${SLURM_ARRAY_TASK_ID:?missing array index}"
test "$(git rev-parse HEAD)" = "$commit"
test -z "$(git --no-optional-locks status --porcelain --untracked-files=all)"
export WANDB_MODE=disabled MUJOCO_GL=egl PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cache=$(mktemp -d "/ltmp/tdmpc2-${SLURM_JOB_ID}.XXXXXXXX")
trap 'rm -rf -- "$cache"' EXIT
export TMPDIR="$cache" XDG_CACHE_HOME="$cache" MPLCONFIGDIR="$cache/mpl" CUDA_CACHE_PATH="$cache/cuda" HOME="$cache"
echo "Start $(date -Is) $(hostname) $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID"
srun --unbuffered --kill-on-bad-exit=1 "$python" -B -m slurm.tdmpc2_warmstart "$root" "$SLURM_ARRAY_TASK_ID" --smoke-steps "$steps" "${@:5}"
echo "Complete $(date -Is)"
