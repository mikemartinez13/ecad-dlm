#!/usr/bin/env bash
# The block-32 check (experiments/dream_commit_pilot/blocks.py): a one-batch smoke run that replays
# every arm's commits, then the 96-question run, which starts only if the smoke run succeeds.
# A100 40GB, as both crossed-pilot runs, so wall times compare.
set -euo pipefail
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$repo"
run=dream-blocks-$(date -u +%Y%m%dT%H%M%S%N)
out=/bigtemp/gqs7zr/ecad-dlm/results/dream_reasoning/$run
model=/bigtemp/gqs7zr/cache/huggingface/hub/models--Dream-org--Dream-v0-Instruct-7B/snapshots/05334cb9faaf763692dcf9d8737c642be2b2a6ae
data=/bigtemp/gqs7zr/ecad-dlm/dream_reasoning/data_v3_96/gsm8k_search_96.jsonl
for var in $(compgen -e | grep -E '^(SLURM|SBATCH)_' | grep -vx SLURM_CONF || true); do unset "$var"; done
unset TMPDIR
source_ref=$(scripts/slurm/freeze_source.sh "$run")
mkdir -p "$out/smoke" "$out/full"
submit() {  # MODE TIME [sbatch options...]
    local mode=$1 time=$2; shift 2
    sbatch --parsable --partition=gpu --gres=gpu:1 --constraint=a100_40gb "$@" --job-name="dream-blocks-$mode" \
        --time="$time" --cpus-per-task=4 --mem=48G --output="$out/$mode/slurm-%j.out" \
        scripts/slurm/run_frozen.sh "$repo" "$source_ref" \
        env PYTHONPATH=ecad-dlm HF_HUB_OFFLINE=1 HF_HOME=/bigtemp/gqs7zr/cache/huggingface OMP_NUM_THREADS=1 \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /u/gqs7zr/.conda/envs/ecad-dlm/bin/python -u \
        -m experiments.dream_commit_pilot.blocks "$model" "$data" "$out/$mode" "$mode"
}
smoke=$(submit smoke 01:00:00)
full=$(submit full 04:00:00 --dependency="afterok:$smoke" --kill-on-invalid-dep=yes)
printf 'smoke %s\nfull %s\nsource %s\noutput %s\n' "$smoke" "$full" "$source_ref" "$out" | tee "$out/submission.txt"
