#!/usr/bin/env bash
# Submit the free-running accuracy search (--optimize_qaccuracy) as one Slurm chain, CS cluster.
#
#   scripts/slurm/submit_dream_qaccuracy_cs.sh CONFIG RUN [ENGINEERING OPTIMIZATIONS...]
#
# plan (CPU) -> per generation: shard array (GPU, shard 0 = dense) -> select (CPU), each after the
# previous succeeds. The source is frozen once (freeze_source.sh); every job runs that commit.
# Engineering optimizations are passed to every job, unchanged, and must stay the same for a run:
#   --batch_size N  --cap_parent_tests N  --dense_ahead  --early_stop (needs --dense_ahead)
# With --dense_ahead, dense runs for every generation's draw in its own array (index = generation)
# and each generation's shards start once its dense record and the previous selection exist.
# To resume after a failure, run the same command again: the frozen commit is reused, finished
# generations are skipped, and shards skip candidates that already have records.
#
# Environment: GPU_TYPE (default rtx_4000_ada; one type per search), BATCH_TIME (default 03:00:00),
# REFREEZE=1 to resume with the current source instead of the run's frozen commit.
set -euo pipefail
config=${1:?Usage: submit_dream_qaccuracy_cs.sh CONFIG RUN [OPTIONS...]}
run=${2:?Usage: submit_dream_qaccuracy_cs.sh CONFIG RUN [OPTIONS...]}
shift 2
options=("$@")
dense_ahead=0
for option in "${options[@]}"; do [[ $option == --dense_ahead ]] && dense_ahead=1; done
for option in "${options[@]}"; do
    if [[ $option == --early_stop && $dense_ahead == 0 ]]; then echo "--early_stop needs --dense_ahead" >&2; exit 2; fi
done
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$repo"
out=/bigtemp/gqs7zr/ecad-dlm/results/dream_reasoning/$run
py=/u/gqs7zr/.conda/envs/ecad-dlm/bin/python
read -r generations population < <("$py" -c 'import sys, yaml; s = yaml.safe_load(open(sys.argv[1]))["search"]; print(s["generations"], s["population_size"])' "$config")
shards=$((population + 1))
for var in $(compgen -e | grep -E '^(SLURM|SBATCH)_' | grep -vx SLURM_CONF || true); do unset "$var"; done
unset TMPDIR
# REFREEZE=1 freezes the current source again (to resume with a fix); otherwise the run keeps its commit.
source_ref=$(scripts/slurm/freeze_source.sh "$([[ -n ${REFREEZE:-} ]] && echo --again || echo --reuse)" --file config.yaml="$config" "$run")
mkdir -p "$out"
frozen=(scripts/slurm/run_frozen.sh "$repo" "$source_ref" bash scripts/slurm/run_dream_qaccuracy_cs.sh search --config config.yaml --output "$out")
cpu=(--partition=cpu --cpus-per-task=2 --mem=16G --time=00:30:00)
gpu=(--partition=gpu --constraint="${GPU_TYPE:-rtx_4000_ada}" --gres=gpu:1 --cpus-per-task=4 --mem=32G --time="${BATCH_TIME:-03:00:00}")

start=0
while [[ $start -lt $generations && -f "$out/qsearch/generation_$(printf %03d $start)/summary.json" ]]; do start=$((start + 1)); done
if [[ $start -ge $generations ]]; then echo "All $generations generations are complete: $out"; exit 0; fi
dense=""
first_shard=0
if [[ $dense_ahead == 1 ]]; then
    dense=$(sbatch --parsable "${gpu[@]}" --array="$start-$((generations - 1))" --export=ALL,ARRAY_AS=generation \
        --job-name=q-dense --output="$out/dense-g%a-%A.out" "${frozen[@]}" --shards "$shards" "${options[@]}")
    printf 'dense\t%s\n' "$dense" | tee -a "$out/jobs.tsv"
    first_shard=1
fi
last=""
if [[ $start -eq 0 && ! -f "$out/qsearch/generation_000/plan.json" ]]; then
    last=$(sbatch --parsable "${cpu[@]}" --job-name=q-plan --output="$out/plan-%j.out" "${frozen[@]}" --plan "${options[@]}")
    printf 'plan\t%s\n' "$last" >> "$out/jobs.tsv"
fi
for ((g = start; g < generations; g++)); do
    after=()
    [[ -n "$last" ]] && after+=("$last")
    [[ -n "$dense" ]] && after+=("${dense}_$g")
    dependency=()
    if ((${#after[@]})); then
        dependency=(--dependency="afterok:$(IFS=:; echo "${after[*]}")" --kill-on-invalid-dep=yes)
    fi
    tag=$(printf g%03d "$g")
    array=$(sbatch --parsable "${gpu[@]}" ${dependency[@]+"${dependency[@]}"} --array=$first_shard-$((shards - 1)) \
        --job-name="q-$tag" --output="$out/$tag-shard%a-%A.out" "${frozen[@]}" --generation "$g" --shards "$shards" "${options[@]}")
    last=$(sbatch --parsable "${cpu[@]}" --dependency="afterok:$array" --kill-on-invalid-dep=yes \
        --job-name="q-$tag-select" --output="$out/$tag-select-%j.out" "${frozen[@]}" --generation "$g" --select "${options[@]}")
    printf '%s\tshards %s\tselect %s\n' "$tag" "$array" "$last" | tee -a "$out/jobs.tsv"
done
printf 'source %s\noutput %s\noptions %s\n' "$source_ref" "$out" "${options[*]:-none}" | tee -a "$out/jobs.tsv"
