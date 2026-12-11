#!/usr/bin/env bash
#SBATCH --job-name=ambi-assembly-eval
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
set -Eeuo pipefail
umask 077

if [[ $# != 7 ]]; then
    echo "Usage: $0 ROOT PYTHON COMMIT TREE NATIVE_ENV MANIFEST {smoke|full}" >&2
    exit 2
fi
root=$1
python=$2
expected_commit=$3
expected_tree=$4
native_env=$5
manifest=$6
stage=$7
task_index=${SLURM_ARRAY_TASK_ID:?Submit as a Slurm job array}
: "${SLURM_JOB_ID:?Submit via Slurm}"

[[ "$stage" == smoke || "$stage" == full ]]
[[ "$task_index" =~ ^(0|[1-9][0-9]*)$ ]]
[[ "$root" == /* && "$manifest" == /* && "$python" == /* && "$native_env" == /* ]]
[[ -x "$python" && -r "$native_env" && -r "$manifest" ]]
[[ "$(git rev-parse HEAD)" == "$expected_commit" ]]
[[ "$(git rev-parse 'HEAD^{tree}')" == "$expected_tree" ]]
[[ -z "$(git status --porcelain --untracked-files=all)" ]]

root=$(realpath -m -- "$root")
scratch=$(realpath -m -- "/oscar/scratch/${USER:?Missing Oscar account}")
checkout=$(git rev-parse --show-toplevel)
[[ "$root" == "$scratch/"* && "$root" != "$checkout" && "$root" != "$checkout/"* ]]
cd "$checkout"

row=$(sed -n "$((task_index + 1))p" "$manifest")
IFS=$'\t' read -r training_seed source_run checkpoint checkpoint_sha256 metadata_sha256 setting extra <<< "$row"
if [[ ! "$training_seed" =~ ^(55|56|57)$ || -z "$source_run" || "$checkpoint" != /* \
        || ! "$checkpoint_sha256" =~ ^[[:xdigit:]]{64}$ || ! "$metadata_sha256" =~ ^[[:xdigit:]]{64}$ \
        || ! "$setting" =~ ^(full-mean|five-mean|two-mean|full-sampled)$ || -n "$extra" ]]; then
    echo "Invalid Assembly eval manifest row for array index $task_index" >&2
    exit 2
fi

result_dir="$root/results/$stage/seed_$training_seed"
output="$result_dir/$setting.json"
mkdir -p "$result_dir" "$root/cache"
exec 9>"$result_dir/$setting.lock"
if ! flock -n 9 || [[ -e "$output" ]]; then
    echo "Assembly eval result is owned by another worker or already exists: $output" >&2
    exit 1
fi

source "$native_env"
cache=$(mktemp -d "$root/cache/$stage-${SLURM_JOB_ID}-${task_index}.XXXXXXXX")
trap 'rm -rf -- "$cache"' EXIT
mkdir -p "$cache"/{inductor,triton,tmp,xdg,wandb,wandb-data,wandb-artifacts,cuda}
export TORCHINDUCTOR_CACHE_DIR="$cache/inductor" TRITON_CACHE_DIR="$cache/triton"
export TMPDIR="$cache/tmp" TMP="$cache/tmp" TEMP="$cache/tmp"
export XDG_CACHE_HOME="$cache/xdg" CUDA_CACHE_PATH="$cache/cuda"
export WANDB_MODE=disabled WANDB_DIR="$cache/wandb" WANDB_CACHE_DIR="$cache/xdg"
export WANDB_DATA_DIR="$cache/wandb-data" WANDB_ARTIFACT_DIR="$cache/wandb-artifacts"
unset WANDB_RUN_ID WANDB_RESUME TDMPC2_EVAL_CSV CUDA_LAUNCH_BLOCKING
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$checkout${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS" NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE TORCHINDUCTOR_COMPILE_THREADS=1

args=(--training-seed "$training_seed" --source-run "$source_run" --checkpoint "$checkpoint"
    --checkpoint-sha256 "$checkpoint_sha256" --metadata-sha256 "$metadata_sha256"
    --setting "$setting" --output "$output")
if [[ "$stage" == smoke ]]; then
    args+=(--smoke)
fi
printf 'Evaluating Assembly seed %s (%s, %s) on %s\n' "$training_seed" "$setting" "$stage" "$(hostname)"
srun --kill-on-bad-exit=1 --unbuffered "$python" slurm/eval_metaworld_assembly.py "${args[@]}"
