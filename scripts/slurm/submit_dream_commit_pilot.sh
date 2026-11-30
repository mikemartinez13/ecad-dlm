#!/usr/bin/env bash
# One frozen correctness job or one upstream GSM8K arm per invocation.
set -euo pipefail
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$repo"
arm=${1:?Pass verify, dense, parallel, prefix_parallel, or dual_parallel}
limit=${2:-full}
[[ $limit == full || $limit =~ ^[1-9][0-9]*$ ]] || exit 2
cache=/bigtemp/gqs7zr/cache/huggingface/hub
pin=a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b
run="dream-commit-$arm-$limit-$(date -u +%Y%m%dT%H%M%S%N)"
out="$repo/results/job-outputs/$run"
freeze=()
case "$arm" in
verify)
    modeldir="$cache/models--Dream-org--Dream-v0-Instruct-7B"
    runtime=00:10:00
    # Correctness only: any H100 or A40. Timing arms stay on the A100 80GB.
    constraint="h100_94gb|a40"
    ;;
dense|parallel|prefix_parallel|dual_parallel)
    modeldir="$cache/models--Dream-org--Dream-v0-Base-7B"
    # Freeze the exact tracked upstream Dream files, including its license.
    [[ $(git -C Fast-dLLM rev-parse HEAD) == "$pin" ]]
    git -C Fast-dLLM diff --quiet "$pin" -- v1/dream LICENSE
    while IFS= read -r file; do
        freeze+=(--file "Fast-dLLM/$file=$repo/Fast-dLLM/$file")
    done < <(git -C Fast-dLLM ls-files -- v1/dream LICENSE)
    runtime=1-00:00:00
    constraint=a100_80gb
    if [[ $limit != full && $limit -le 16 ]]; then runtime=00:20:00; fi
    ;;
*) exit 2 ;;
esac
model="$modeldir/snapshots/$(cat "$modeldir/refs/main")"
/usr/bin/python3 - "$model" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
for shard in set(json.loads((p/'model.safetensors.index.json').read_text())['weight_map'].values()):
    if not (p/shard).is_file():
        sys.exit(f'Missing weight shard: {p/shard}')
PY
if [[ $arm == verify ]]; then
    command=(bash scripts/slurm/run_dream_commit_tests.sh "$model" "$out/checks.json")
else
    command=(bash scripts/slurm/run_dream_commit_reference.sh "$model" "$arm" "$limit" "$out")
fi
for name in $(compgen -e | grep -E '^(SLURM|SBATCH)_' | grep -vx SLURM_CONF || true); do unset "$name"; done
unset TMPDIR
source_ref=$(scripts/slurm/freeze_source.sh "${freeze[@]}" "$run")
mkdir -p "$out"
job=$(sbatch --parsable --partition=gpu --constraint="$constraint" --gres=gpu:1 --cpus-per-task=4 \
    --mem=64G --time="$runtime" --job-name="dream-$arm" --output="$out/slurm-%j.out" \
    scripts/slurm/run_frozen.sh "$repo" "$source_ref" "${command[@]}")
printf 'job %s\nsource %s\nmodel %s\noutput %s\n' "$job" "$source_ref" "$model" "$out" | tee "$out/submission.txt"
