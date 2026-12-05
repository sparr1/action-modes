#!/usr/bin/env bash
# Submit from the verified experiment checkout. Request resources with sbatch.
set -euo pipefail
: "${CAMPAIGN_ROOT:?Required}"
: "${EXPECTED_ACTION_MODES_SHA:?Required}"
: "${PYTHON_BIN:?Required}"
: "${SLURM_JOB_ID:?Run inside a Slurm allocation}"
: "${SLURM_CPUS_PER_TASK:?Request explicit CPUs}"
[[ "$(git rev-parse HEAD)" == "$EXPECTED_ACTION_MODES_SHA" ]]
[[ -z "$(git status --porcelain)" ]]
export WANDB_MODE=disabled
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"
export MUJOCO_GL=egl
export TORCHINDUCTOR_CACHE_DIR="$CAMPAIGN_ROOT/cache/${SLURM_JOB_ID}"

case "$1" in
    episodes)
        shift
        srun --unbuffered "$PYTHON_BIN" slurm/ambi_actor_taper_eval.py evaluate "$@"
        ;;
    assay)
        shift
        srun --unbuffered "$PYTHON_BIN" evaluate_ambi_actor_taper.py --device cpu --threads "$SLURM_CPUS_PER_TASK" "$@"
        ;;
    summarize)
        srun --unbuffered "$PYTHON_BIN" slurm/ambi_actor_taper_eval.py summarize "$CAMPAIGN_ROOT"
        ;;
    *) echo "Expected episodes, assay, or summarize." >&2; exit 2 ;;
esac
