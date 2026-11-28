#!/usr/bin/env bash
# One step of the qaccuracy search (plan, a GPU shard, or select), on the CS cluster. Started
# through scripts/slurm/run_frozen.sh by submit_dream_qaccuracy_cs.sh. In a job array the shard
# is the array index.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Start through scripts/slurm/run_frozen.sh}"
export PYTHONPATH="$PWD/ecad-dlm:$PWD"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
export HF_HOME=/bigtemp/gqs7zr/cache/huggingface
# Dream's remote code is copied per job, so concurrent shards never write the same module cache.
export HF_MODULES_CACHE="${TMPDIR:-/tmp}/dream-modules-${SLURM_JOB_ID:-local}-${SLURM_ARRAY_TASK_ID:-0}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# A shard array's index is the shard; the --dense_ahead array's index is the generation (shard 0).
shard=()
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    if [[ "${ARRAY_AS:-shard}" == generation ]]; then
        shard=(--generation "$SLURM_ARRAY_TASK_ID" --shard 0)
    else
        shard=(--shard "$SLURM_ARRAY_TASK_ID")
    fi
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
fi
exec /u/gqs7zr/.conda/envs/ecad-dlm/bin/python -u -m experiments.dream_reasoning "$@" "${shard[@]}"
