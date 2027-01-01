#!/bin/bash
# Every task owns a single checkpoint, budget, and pair of retention coefficients.
set -euo pipefail
umask 077
root=$1
python=$2
sha=$3
cluster=$4
smoke=${5:-0}
backend=${6:-compiled}
index=${SLURM_ARRAY_TASK_ID:?missing cell index}
test "$(git rev-parse HEAD)" = "$sha"
test -z "$(git --no-optional-locks status --porcelain --untracked-files=all)"
export WANDB_MODE=disabled PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MUJOCO_GL=egl
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
case "$cluster" in
    hydra) scratch=/ltmp ;;
    oscar) scratch="$root/cache" ;;
    *) exit 2 ;;
esac
cache=$(mktemp -d "$scratch/q10-transfer-$SLURM_JOB_ID.XXXXXXXX")
trap 'rm -rf --one-file-system -- "$cache"' EXIT
mkdir -p "$cache"/{tmp,inductor,triton,xdg,cuda,extensions,wandb}
export TMPDIR="$cache/tmp" TMP="$cache/tmp" TEMP="$cache/tmp"
export TORCHINDUCTOR_CACHE_DIR="$cache/inductor" TRITON_CACHE_DIR="$cache/triton" TRITON_HOME="$cache"
export CUDA_CACHE_PATH="$cache/cuda" TORCH_EXTENSIONS_DIR="$cache/extensions"
export XDG_CACHE_HOME="$cache/xdg" WANDB_DIR="$cache/wandb" HOME="$cache"
echo "Start $(date -Is) $(hostname) job $SLURM_JOB_ID cell $index $cluster $backend"
if [[ "$backend" == prefix ]]; then
    if [[ "$smoke" == tests ]]; then
        srun --unbuffered --kill-on-bad-exit=1 "$python" -B -m pytest -q -p no:cacheprovider tests/test_transfer_prefix.py tests/test_transfer_score.py tests/test_q10_matched.py
    else
        args=()
        if [[ "$smoke" == 0 ]]; then
            exec 9>"$root/logs/prefix-$index.lock"
            flock -n 9
            if [[ -f "$root/prefix/group-$index.json" ]]; then
                echo "Already completed"
                exit 0
            fi
        else
            args+=(--smoke)
        fi
        srun --unbuffered --kill-on-bad-exit=1 "$python" -B -m slurm.q10_matched "$root" "$index" "$cluster" "${args[@]}"
    fi
    echo "Finish $(date -Is)"
    exit 0
fi
if [[ "$smoke" == 0 ]]; then
    exec 9>"$root/logs/cell-$index.lock"
    flock -n 9
    if [[ -f "$root/results/$(printf 'cell-%03d.json' "$index")" ]]; then
        echo "Already completed"
        exit 0
    fi
fi
if [[ "$backend" == critic-grid ]]; then
    if [[ "$smoke" == tests ]]; then
        srun --unbuffered --kill-on-bad-exit=1 "$python" -B -m pytest -q -p no:cacheprovider tests/test_q10_critic_grid.py tests/test_transfer_graph.py tests/test_q10_transfer.py tests/test_transfer_probes.py
    else
        srun --unbuffered --kill-on-bad-exit=1 "$python" -B -m slurm.q10_transfer "$root" "$index" "$cluster" --smoke-steps "$smoke" --backend eager --critic-grid
    fi
elif [[ "$backend" == bernoulli ]]; then
    if [[ "$smoke" == tests ]]; then
        srun --unbuffered --kill-on-bad-exit=1 "$python" -B -m pytest -q -p no:cacheprovider tests/test_bernoulli_graph.py tests/test_q10_bernoulli.py tests/test_transfer_probes.py
    else
        srun --unbuffered --kill-on-bad-exit=1 "$python" -B -m slurm.q10_transfer "$root" "$index" "$cluster" --smoke-steps "$smoke" --backend eager --bernoulli-study
    fi
elif [[ "$smoke" == tests ]]; then
    srun --unbuffered --kill-on-bad-exit=1 "$python" -B -m pytest -q -p no:cacheprovider tests/test_transfer_graph.py tests/test_transfer_probes.py tests/test_q10_transfer.py
else
    srun --unbuffered --kill-on-bad-exit=1 "$python" -B -m slurm.q10_transfer "$root" "$index" "$cluster" --smoke-steps "$smoke" --backend "$backend"
fi
echo "Finish $(date -Is)"
