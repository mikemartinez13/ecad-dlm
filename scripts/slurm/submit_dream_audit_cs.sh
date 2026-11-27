#!/usr/bin/env bash
# Freeze the source (freeze_source.sh) and submit the Dream GSM8K audit on the CS cluster's
# A100 80GB, the GPU of the search: stage finish, i.e. the audit on gsm8k_test (dense, the
# literature controls, the selected policies), then timing on gsm8k_timing. One job, no
# successors. See DREAM_REASONING.md, "Literature controls for the audit".
set -euo pipefail
REPO="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
RUN="${RUN:-dream_gsm8k_audit_top3_cs_v1}"
CONFIG="${CONFIG:-$REPO/ecad-dlm/experiments/configs/dream7b_gsm8k_audit_top3_cs.yaml}"
PY=/u/gqs7zr/.conda/envs/ecad-dlm/bin/python
ARTIFACTS=/bigtemp/gqs7zr/ecad-dlm
OUT="${OUTPUT:-$ARTIFACTS/results/dream_reasoning/$RUN}"
RECORD="$ARTIFACTS/logs/runs/$RUN.txt"
"$PY" "$REPO/scripts/check_dream_scope.py" "$CONFIG"
[[ ! -e "$OUT/provenance.json" ]] || { echo "$OUT already holds a run; choose a new RUN" >&2; exit 1; }
# Ignored checkouts are added explicitly: the Dream file the provenance hashes and its
# license, the whole dllm_cache package (its __init__ imports every hook) and its license.
SOURCE="$("$REPO/scripts/slurm/freeze_source.sh" \
    --force Dream/eval_instruct/lm_eval/tasks/minerva_math/utils.py --force Dream/LICENSE \
    --force dLLM-cache/dllm_cache --force dLLM-cache/LICENSE \
    --include assets/docs/dream_sources.json --include assets/docs/dllm_cache_sources.json \
    --file "config.yaml=$CONFIG" "$RUN")"
mkdir -p "$OUT" "$(dirname "$RECORD")"
# Slurm variables from an interactive allocation and the login TMPDIR must not leak into the job.
for name in $(compgen -e | grep -E '^(SLURM|SBATCH)_' | grep -vx SLURM_CONF || true); do unset "$name"; done
unset TMPDIR
cd "$REPO"
job=$(sbatch --parsable --export=ALL --job-name=dream-audit --partition=gpu --constraint=a100_80gb \
    --gres=gpu:1 --cpus-per-task=8 --mem=96G --time=24:00:00 --output="$OUT/slurm-%j.out" \
    "$REPO/scripts/slurm/run_frozen.sh" "$REPO" "$SOURCE" \
    bash scripts/slurm/run_dream_reasoning_cs.sh finish --config config.yaml --output "$OUT")
printf 'source %s\njob %s\noutput %s\n' "$SOURCE" "$job" "$OUT" | tee "$RECORD"
echo "Log: $OUT/slurm-$job.out"
