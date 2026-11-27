#!/usr/bin/env bash
# CS cluster paths. Run 4's latest population, run 3's best and the hand-tuned policies on
# the audit set, in one job (experiments/hand_tuned_comparison.py). Base tests and measured
# batch-8 speed. Started through scripts/slurm/run_frozen.sh; resources are explicit in sbatch.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Start through scripts/slurm/run_frozen.sh}"
export PYTHONPATH="$PWD/ecad-dlm:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export APPTAINER_CACHEDIR=/bigtemp/gqs7zr/ecad-dlm/apptainer/cache
export APPTAINER_TMPDIR=/bigtemp/gqs7zr/ecad-dlm/apptainer/tmp
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
# The base tests run in EvalPlus's container from inside this GPU job.
if ! command -v apptainer >/dev/null 2>&1; then
    set +u; source /etc/profile.d/modules.sh; module load apptainer; set -u
fi
PYTHON_BIN=/u/gqs7zr/.conda/envs/ecad-dlm/bin/python
RESULTS=/bigtemp/gqs7zr/ecad-dlm/results/dlm_kv_policy
nvidia-smi
"$PYTHON_BIN" -u -m experiments.hand_tuned_comparison \
    --config "$PWD/ecad-dlm/experiments/configs/diffucoder7b_audit_96tasks_cs.yaml" \
    --search "$RESULTS/constrained_kv_search_v4" --output "$RESULTS/v4_hand_tuned_comparison"
