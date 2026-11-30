#!/usr/bin/env bash
# Submit one grid after the supplied Dream verification job succeeds.
set -euo pipefail
verify=${1:?Usage: submit_dream_crossed_cs.sh VERIFY_JOB|none [DENSE_RUN_DIR]}  # none: the verify job already passed
dense_run=("${@:2}")  # a finished run: rerun only the cutoff arms, against its dense answers
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$repo"
run=dream-crossed-$(date -u +%Y%m%dT%H%M%S%N)
out=/bigtemp/gqs7zr/ecad-dlm/results/dream_reasoning/$run
model=/bigtemp/gqs7zr/cache/huggingface/hub/models--Dream-org--Dream-v0-Instruct-7B/snapshots/05334cb9faaf763692dcf9d8737c642be2b2a6ae
data=/bigtemp/gqs7zr/ecad-dlm/dream_reasoning/data_v3_96/gsm8k_search_96.jsonl
for var in $(compgen -e | grep -E '^(SLURM|SBATCH)_' | grep -vx SLURM_CONF || true); do unset "$var"; done
unset TMPDIR
source_ref=$(scripts/slurm/freeze_source.sh "$run")
mkdir -p "$out"
dependency=()
[[ $verify != none ]] && dependency=(--dependency="afterok:$verify" --kill-on-invalid-dep=yes)
job=$(sbatch --parsable --partition=gpu --gres=gpu:1 --constraint='h100_94gb|a100_80gb|a100_40gb|a40' \
    ${dependency[@]+"${dependency[@]}"} --job-name=dream-crossed --time=04:00:00 \
    --cpus-per-task=4 --mem=48G --output="$out/slurm-%j.out" scripts/slurm/run_frozen.sh "$repo" "$source_ref" \
    env PYTHONPATH=ecad-dlm HF_HUB_OFFLINE=1 HF_HOME=/bigtemp/gqs7zr/cache/huggingface OMP_NUM_THREADS=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /u/gqs7zr/.conda/envs/ecad-dlm/bin/python -u \
    -m experiments.dream_commit_pilot.crossed "$model" "$data" "$out" ${dense_run[@]+"${dense_run[@]}"})
printf 'job %s\nverify %s\nsource %s\noutput %s\n' "$job" "$verify" "$source_ref" "$out" | tee "$out/submission.txt"
