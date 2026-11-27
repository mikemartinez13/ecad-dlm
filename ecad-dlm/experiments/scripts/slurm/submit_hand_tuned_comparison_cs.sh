#!/usr/bin/env bash
# Freeze the source (scripts/slurm/freeze_source.sh) and submit the hand-tuned comparison
# (run_hand_tuned_comparison_cs.sh) on the CS cluster's A100 80GB, then EvalPlus's extra
# tests on its programs once it succeeds. The comparison refuses any GPU but the A100 SXM4
# 80GB, the GPU of the Rivanna audits. Default account (no --account).
set -euo pipefail
REPO="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
NAME=v4_hand_tuned_comparison_cs_v2
ARTIFACTS=/bigtemp/gqs7zr/ecad-dlm
LOGS="$ARTIFACTS/logs"
OUTPUT="$ARTIFACTS/results/dlm_kv_policy/v4_hand_tuned_comparison"
RECORD="$LOGS/runs/$NAME.txt"
SOURCE="$("$REPO/scripts/slurm/freeze_source.sh" "$NAME")"
FROZEN=("$REPO/scripts/slurm/run_frozen.sh" "$REPO" "$SOURCE")
mkdir -p "$LOGS/runs" "$OUTPUT"
# Slurm variables from an interactive allocation and the login TMPDIR must not leak into these jobs.
for name in $(compgen -e | grep -E '^(SLURM|SBATCH)_' | grep -vx SLURM_CONF || true); do unset "$name"; done
unset TMPDIR
cd "$REPO"
# About 8 h on an A100 80GB; 16 h leaves room.
compare=$(sbatch --parsable --export=ALL --job-name=hand-tuned-cmp --partition=gpu \
    --constraint=a100_80gb --gres=gpu:1 --cpus-per-task=8 --mem=96G --time=16:00:00 \
    --output="$LOGS/%x-%j.out" "${FROZEN[@]}" bash ecad-dlm/experiments/scripts/slurm/run_hand_tuned_comparison_cs.sh)
plus=$(sbatch --parsable --export=ALL --job-name=hand-tuned-plus --partition=cpu \
    --cpus-per-task=8 --mem=32G --time=12:00:00 --dependency="afterok:$compare" --output="$LOGS/%x-%j.out" \
    "${FROZEN[@]}" bash ecad-dlm/experiments/scripts/slurm/run_proxy_cost_prerequisites_cs.sh search-plus \
    --config ecad-dlm/experiments/configs/diffucoder7b_audit_96tasks_cs.yaml --output "$OUTPUT")
printf 'source %s\ncompare %s\nplus %s\n' "$SOURCE" "$compare" "$plus" | tee "$RECORD"
echo "Log: $LOGS/hand-tuned-cmp-$compare.out"
