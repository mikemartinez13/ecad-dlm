"""Full-canvas Dream-Instruct GSM8K pilot, 12 decode/cache combinations (sampled proposals).

With a fourth argument, a finished run's directory, only the probability-cutoff arms run and
agreement is measured against that run's dense fixed-count answers (same questions and seeds)."""
import json
import os
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from language_models.dream_adapter import DreamAdapter
from language_models.reasoning_tasks import gsm_extract, load_tasks, normalize_gsm
from utils.results_io import save
from .decoder import DecodePolicy, generate
from .verify import CACHES


def run(adapter, tasks, out, dense_run=None):
    tasks = sorted(tasks, key=lambda t: (len(adapter.tokenizer.encode(t["prompt"])), t["task_id"]))
    if len(tasks) != 96 or any(t["gen_length"] != 256 or t["dataset"] != "gsm8k" for t in tasks):
        raise ValueError("Expected the 96 GSM8K search questions with 256-token canvases")
    dense_answers, summary = {}, {}
    if dense_run is not None:
        rows = json.loads((Path(dense_run) / "dense_fixed_count.json").read_text())["questions"]
        dense_answers = {r["task_id"]: r["answer"] for r in rows}
    for cache in ("dense", "dkv_decode_r4_un", "searched_3"):
        backend = adapter.backend(CACHES[cache])
        for cutoff in (None, .95, .9, .8)[dense_run is not None:]:
            one = cutoff is None
            # Sampled proposals (T 0.1, top-p 0.9), as in Dream's official eval and our audits; greedy
            # decoding (the first run) left dense at 34% on these questions.
            policy = DecodePolicy("fixed_count" if one else "probability_cutoff", proposal_mode="sampled", cutoff=cutoff)
            name = f"{cache}_{policy.commit_rule}" + ("" if one else f"_{cutoff}")
            rows, decode_seconds, batch_forwards = [], 0., 0
            available_slots = 0
            generate(backend, *adapter.prepare([t["prompt"] for t in tasks[:8]]), 8, policy, one_per_step=one)
            start = perf_counter()
            for i in range(0, 96, 8):
                batch = tasks[i:i + 8]
                ids, mask = adapter.prepare([t["prompt"] for t in batch])
                torch.manual_seed(20261116 + i // 8)  # the same seed per batch in every arm: paired with dense
                result = generate(backend, ids, mask, 256, policy, one_per_step=one)
                decode_seconds += result.elapsed_seconds
                batch_forwards += result.diagnostics["forwards"]
                available_slots += len(batch) * result.diagnostics["forwards"]
                tokens = result.sequences[:, ids.shape[1]:].tolist()
                for task, seq, forwards in zip(batch, tokens, result.diagnostics["request_forwards"], strict=True):
                    answer = normalize_gsm(gsm_extract(adapter.response(seq, task["until"]), flexible=True))
                    key = task["task_id"]
                    if cache == "dense" and one:
                        dense_answers[key] = answer
                    rows.append(dict(task_id=key, answer=answer, forwards=forwards,
                                     correct=answer == normalize_gsm(task["answer"]),
                                     agrees=answer != "[invalid]" and answer == dense_answers[key]))
            metrics = dict(wall_seconds=perf_counter() - start, decode_seconds=decode_seconds,
                           batch_forwards=batch_forwards, mean_request_forwards=mean(r["forwards"] for r in rows),
                           slot_occupancy=sum(r["forwards"] for r in rows) / available_slots,
                           accuracy=mean(r["correct"] for r in rows), agreement=mean(r["agrees"] for r in rows))
            save(out / f"{name}.json", dict(**metrics, questions=rows))
            summary[name] = metrics
            save(out / "summary.json", summary)
            print(name, metrics, flush=True)


if __name__ == "__main__":
    model, dataset, output, *dense_run = sys.argv[1:]
    out = Path(output)
    save(out / "run.json", dict(model=model, dataset=dataset, gpu=torch.cuda.get_device_name(),
                                source=os.environ["ECAD_SOURCE_COMMIT"], job=os.environ["SLURM_JOB_ID"],
                                batch_size=8, gen_length=256, proposals="sampled", prompt_format="chat",
                                cutoff_score="plain softmax probability of the sampled proposal",
                                dense_run=dense_run[0] if dense_run else None))
    run(DreamAdapter(model), load_tasks(dataset), out, *dense_run)
