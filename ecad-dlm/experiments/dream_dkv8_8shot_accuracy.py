"""8-shot GSM8K accuracy of dkv8, the policy the search's EAR floor is anchored to.

On 8-shot prompts searched #3 lost about 11 points while its teacher-forced EAR sat next to
dkv8's (dream_ear_shift_check). If dkv8 also loses accuracy on 8-shot, EAR is consistent and the
zero-shot floor was the problem; if dkv8 holds, EAR cannot tell the two apart.

dkv8 generates free-running on 240 of the 1,319 8-shot test questions: the 48 of the quick EAR
check plus 192 more, all from seeded samples. Settings are the 8-shot audit's (BOS prompt,
temperature 0.2, top-p 0.95, 256 steps, entropy ordering); batch 4 fits 20 GB GPUs. Dense,
dKV-Cache and searched #3 come from the 8-shot audit (dream_gsm8k_cot8_audit_cs_v1) on the same
questions, so the comparison is per question but not same-run (different batching, seeds, GPU).
Run from the repository root:
  PYTHONPATH=ecad-dlm python -m experiments.dream_dkv8_8shot_accuracy --output DIR
"""
from __future__ import annotations

import argparse
import glob
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from evolution.nsga2_kv_policy_search import KVRefreshPolicyGenome as Genome
from language_models.dream_adapter import DreamAdapter
from language_models.reasoning_tasks import load_tasks, score_response
from utils.results_io import save

MODEL = ("/bigtemp/gqs7zr/cache/huggingface/hub/models--Dream-org--Dream-v0-Instruct-7B/snapshots/"
         "05334cb9faaf763692dcf9d8737c642be2b2a6ae")
DATA = Path("/bigtemp/gqs7zr/ecad-dlm/dream_reasoning/data_v3_gsm8k_cot_8shot/gsm8k_test.jsonl")
AUDIT = Path("/bigtemp/gqs7zr/ecad-dlm/results/dream_reasoning/dream_gsm8k_cot8_audit_cs_v1/gsm8k_test")
AUDITED = {"dense": "dense", "dkv_decode_r4_un": "dkv_decode_r4_un", "dllm_cache": "dllm_cache",
           "searched_3": "ga_d3_r32_l1_t0_n2_w16_m8_split+recent_pad32_h1local"}
EAR_SAMPLE_SEED, EXTRA_SEED, SEED = 20261128, 20261129, 20261116


def questions(all_ids):
    ear = set(random.Random(EAR_SAMPLE_SEED).sample(all_ids, 48))  # the quick EAR check's sample
    rest = sorted(set(all_ids) - ear)
    return ear, ear | set(random.Random(EXTRA_SEED).sample(rest, 192))


def audited(name, ids):
    out = {}
    for path in glob.glob(str(AUDIT / name / "batch_*.json")):
        for task in json.loads(Path(path).read_text())["tasks"]:
            if task["task_id"] in ids:
                out[task["task_id"]] = task["score"]["flexible_extract"]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(DATA)
    ear_ids, ids = questions(sorted(t["task_id"] for t in tasks))
    adapter = DreamAdapter(MODEL, prompt_format="bos")
    tasks = sorted((t for t in tasks if t["task_id"] in ids), key=lambda t: (len(adapter.tokenizer.encode(t["prompt"])), t["task_id"]))
    generation = SimpleNamespace(steps=256, gen_length=256, temperature=0.2, top_p=0.95, top_k=None,
                                 algorithm="entropy", algorithm_temperature=0.0, ear_top_k=None, eps=1e-3)
    save(args.output / "questions.json", {"task_ids": sorted(ids), "ear_check_ids": sorted(ear_ids),
                                          "gpu": torch.cuda.get_device_name(), "generation": vars(generation)})
    for start in range(0, len(tasks), args.batch):
        path = args.output / f"batch_{start // args.batch:04d}.json"
        if path.exists():
            continue
        real = tasks[start:start + args.batch]
        group = real + [real[-1]] * (args.batch - len(real))
        ids_, mask = adapter.prepare([t["prompt"] for t in group])
        torch.manual_seed(SEED + start // args.batch)
        result = adapter.generate(ids_, mask, generation, Genome(1, 8, 1, 0))
        tokens = result.sequences[:, ids_.shape[1]:].tolist()
        rows = []
        for b, task in enumerate(real):
            response = adapter.response(tokens[b], task["until"])
            rows.append({"task_id": task["task_id"], "response": response, "score": score_response(task, response)})
        save(path, {"tasks": rows, "seconds": result.elapsed_seconds})
        print(f"batch {start // args.batch}: {sum(r['score']['flexible_extract'] for r in rows)}/{len(rows)} correct", flush=True)

    dkv8 = {}
    for path in sorted(args.output.glob("batch_*.json")):
        for row in json.loads(path.read_text())["tasks"]:
            dkv8[row["task_id"]] = row["score"]["flexible_extract"]
    summary = {"questions": len(dkv8), "dkv8": float(np.mean(list(dkv8.values())))}
    dense = audited("dense", ids)
    for name, folder in AUDITED.items():
        scores = audited(folder, ids)
        shared = sorted(set(scores) & set(dense))
        summary[name] = {"questions": len(scores), "accuracy": float(np.mean(list(scores.values()))) if scores else None,
                         "change_vs_dense_same_questions": float(np.mean([scores[i] - dense[i] for i in shared])) if shared else None}
    shared = sorted(set(dkv8) & set(dense))
    diffs = np.array([dkv8[i] - dense[i] for i in shared], dtype=float)
    rng = np.random.default_rng(SEED)
    means = diffs[rng.integers(len(diffs), size=(2000, len(diffs)))].mean(1)
    summary["dkv8_change_vs_audit_dense"] = {"change": float(diffs.mean()), "paired_95_ci": [float(np.quantile(means, .025)), float(np.quantile(means, .975))],
                                             "lost": int((diffs < 0).sum()), "gained": int((diffs > 0).sum())}
    save(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
