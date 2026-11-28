#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/ecad-dlm"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export HF_MODULES_CACHE="${TMPDIR:-/tmp}/dream-pilot-modules-${SLURM_JOB_ID}"
exec /u/gqs7zr/.conda/envs/ecad-dlm/bin/python -u -m experiments.dream_commit_pilot.verify "$@"
