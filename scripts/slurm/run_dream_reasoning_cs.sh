#!/usr/bin/env bash
# CS cluster paths. Started through scripts/slurm/run_frozen.sh; resources are explicit in sbatch.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Start through scripts/slurm/run_frozen.sh}"
export PYTHONPATH="$PWD/ecad-dlm:$PWD"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HOME=/bigtemp/gqs7zr/cache/huggingface
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi
exec /u/gqs7zr/.conda/envs/ecad-dlm/bin/python -u -m experiments.dream_reasoning "$@"
