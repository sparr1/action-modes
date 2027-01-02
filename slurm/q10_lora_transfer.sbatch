#!/bin/bash
# Every task owns a single checkpoint, budget, and LoRA transfer setting.
set -euo pipefail
umask 077
root=$1
python=$2
sha=$3
smoke=${4:-0}
index=${SLURM_ARRAY_TASK_ID:?missing cell index}
case "${5:-components}" in
    components) study=() ;;
    adapter-lr) study=(--lr-sweep) ;;
    adapters-j8) study=(--adapter-sweep) ;;
    adapters-j6) study=(--adapter-sweep --rounds 6) ;;
    *) exit 2 ;;
esac
test "$(git rev-parse HEAD)" = "$sha"
test -z "$(git --no-optional-locks status --porcelain --untracked-files=all)"
export WANDB_MODE=disabled PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MUJOCO_GL=egl
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
cluster=${6:-oscar}
case "$cluster" in
    hydra) scratch=/ltmp ;;
    oscar) scratch="$root/cache" ;;
    *) exit 2 ;;
esac
cache=$(mktemp -d "$scratch/q10-lora-$SLURM_JOB_ID.XXXXXXXX")
trap 'rm -rf --one-file-system -- "$cache"' EXIT
mkdir -p "$cache"/{tmp,inductor,triton,xdg,cuda,extensions,wandb}
export TMPDIR="$cache/tmp" TMP="$cache/tmp" TEMP="$cache/tmp"
export TORCHINDUCTOR_CACHE_DIR="$cache/inductor" TRITON_CACHE_DIR="$cache/triton" TRITON_HOME="$cache"
export CUDA_CACHE_PATH="$cache/cuda" TORCH_EXTENSIONS_DIR="$cache/extensions"
export XDG_CACHE_HOME="$cache/xdg" WANDB_DIR="$cache/wandb" HOME="$cache"
echo "Start $(date -Is) $(hostname) job $SLURM_JOB_ID cell $index LoRA"
if [[ "$smoke" == 0 ]]; then
    exec 9>"$root/logs/cell-$index.lock"
    flock -n 9
    if [[ -f "$root/results/$(printf 'cell-%03d.json' "$index")" ]]; then
        echo "Already completed"
        exit 0
    fi
fi
if [[ "$smoke" == tests ]]; then
    srun --unbuffered --kill-on-bad-exit=1 "$python" -B -m pytest -q -p no:cacheprovider tests/test_lora_transfer_graph.py tests/test_q10_lora_transfer.py tests/test_transfer_probes.py
else
    srun --unbuffered --kill-on-bad-exit=1 "$python" -B -m slurm.q10_lora_transfer "$root" "$index" --cluster "$cluster" --smoke-steps "$smoke" "${study[@]}"
fi
echo "Finish $(date -Is)"
