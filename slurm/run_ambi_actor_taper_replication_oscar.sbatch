#!/usr/bin/env bash
# Use the campaign's checkpoint and task inventories from a pinned checkout.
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
export TORCHINDUCTOR_CACHE_DIR="$CAMPAIGN_ROOT/cache/$SLURM_JOB_ID"

stage="$1"
case "$stage" in
    summarize)
        srun --unbuffered "$PYTHON_BIN" slurm/summarize_ambi_actor_taper_replication.py "$CAMPAIGN_ROOT"
        exit
        ;;
    smoke|episodes) ;;
    *) echo "Expected smoke, episodes, or summarize." >&2; exit 2 ;;
esac

: "${SLURM_ARRAY_TASK_ID:?Require an explicit task index}"
task=$(awk -F '\t' -v index_id="$SLURM_ARRAY_TASK_ID" '$1 == index_id && NR > 1 { print $2 "\t" $3 }' "$CAMPAIGN_ROOT/tasks-$stage.tsv")
[[ -n "$task" && "$task" != *$'\n'* ]]
IFS=$'\t' read -r seed setting <<< "$task"
checkpoint_row=$(awk -F '\t' -v selected_seed="$seed" '$1 == selected_seed && NR > 1 { print $2 "\t" $3 "\t" $4 }' "$CAMPAIGN_ROOT/checkpoints.tsv")
[[ -n "$checkpoint_row" && "$checkpoint_row" != *$'\n'* ]]
IFS=$'\t' read -r checkpoint checkpoint_sha256 metadata_sha256 <<< "$checkpoint_row"

output="$CAMPAIGN_ROOT/$stage/$seed/${setting/\//-}"
args=(--checkpoint "$checkpoint" --checkpoint-sha256 "$checkpoint_sha256" --metadata-sha256 "$metadata_sha256"
      --training-seed "$seed" --setting "$setting" --output "$output")
if [[ "$stage" == smoke ]]; then args+=(--smoke); fi
srun --unbuffered "$PYTHON_BIN" slurm/ambi_actor_taper_replication.py "${args[@]}"
