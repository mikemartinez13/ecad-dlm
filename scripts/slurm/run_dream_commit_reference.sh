#!/usr/bin/env bash
# Official v1/Dream eval.py, with the stock lm-eval GSM8K YAML pointing at offline splits.
set -euo pipefail
model=${1:?} arm=${2:?} limit=${3:?} out=${4:?}
envdir="$ECAD_REPO/results/job-outputs/dream-pilot-env"
py="${REFERENCE_PYTHON:-$envdir/.venv/bin/python}"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=1
export HF_HOME="${TMPDIR:-/tmp}/fast-dllm-hf-${SLURM_JOB_ID}"
"$py" - "$envdir/gsm8k" "$out/task.yaml" <<'PY'
import sys
from importlib.metadata import distribution
from pathlib import Path
import pyarrow.parquet as pq
import torch
import yaml
gpu = torch.cuda.get_device_properties(0)
if "A100" not in gpu.name or not 75 < gpu.total_memory / 2**30 < 85:
    sys.exit(f"Expected A100 80GB, found {gpu}")
print(gpu, flush=True)
data, dest = map(Path, sys.argv[1:])
cfg = yaml.safe_load(distribution("lm_eval").locate_file("lm_eval/tasks/gsm8k/gsm8k.yaml").read_text())
files = {s: str(data / f"{s}.parquet") for s in ("test", "train")}
for split, count in (("test", 1319), ("train", 7473)):
    if pq.read_metadata(files[split]).num_rows != count:
        sys.exit(f"Incomplete {split} split")
cfg.update(dataset_path="parquet", dataset_name=None, dataset_kwargs={"data_files": files})
dest.write_text(yaml.safe_dump(cfg))
PY
args="pretrained=$model,max_new_tokens=256,add_bos_token=true,temperature=0.0,show_speed=True"
case "$arm" in
dense) args+=",diffusion_steps=256,alg=entropy" ;;
parallel|prefix_parallel|dual_parallel)
    args+=",diffusion_steps=8,alg=confidence_threshold,threshold=0.9"
    if [[ $arm != parallel ]]; then args+=",use_cache=true"; fi
    if [[ $arm == dual_parallel ]]; then args+=",dual_cache=true"; fi ;;
*) exit 2 ;;
esac
subset=()
if [[ $limit != full ]]; then subset+=(--limit "$limit"); fi
"$py" -u Fast-dLLM/v1/dream/eval.py --model dream --model_args "$args" \
    --num_fewshot 5 --tasks "$out" --batch_size 1 --log_samples --output_path "$out/eval" \
    "${subset[@]}" 2>&1 | tee "$out/eval.log"
"$py" - "$out" "$arm" "$limit" <<'PY'
import json
import math
import os
from pathlib import Path
import re
import sys
out = Path(sys.argv[1])
results, = (out/'eval').rglob('results_*.json')
data = json.loads(results.read_text())
samples, = (out/'eval').rglob('samples_gsm8k_*.jsonl')
n = len({json.loads(line)['doc_id'] for line in samples.open()})  # one line per question and filter
expected = 1319 if sys.argv[3] == 'full' else int(sys.argv[3])
assert n == expected, (n, expected)
log = (out/'eval.log').read_text()
seconds = float(re.findall(r'Time taken: ([\d.]+) seconds', log)[-1])
tps = float(re.findall(r'Generated token num per second: ([\d.]+)', log)[-1])
metrics = {k:v for k,v in data['results']['gsm8k'].items() if k.startswith('exact_match,')}
assert len(metrics) == 2 and all(math.isfinite(v) and 0 <= v <= 1 for v in metrics.values())
assert seconds > 0 and tps > 0
record = dict(samples=n, arm=sys.argv[2], seconds=seconds, tokens_per_second=tps, accuracy=metrics,
              source=os.environ['ECAD_SOURCE_COMMIT'], slurm_job=os.environ['SLURM_JOB_ID'])
(out/'reference.json').write_text(json.dumps(record, indent=2)+'\n')
print(record)
PY
