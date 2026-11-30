"""Fast-dLLM block decoding on Dream-Instruct GSM8K: the block-32 check.

Faithful arms follow Fast-dLLM v1's Dream settings (eval_gsm8k.sh and diffusion_generate defaults):
256-token canvas, 32-token blocks, greedy proposals (temperature 0, no top-p), and either the
confidence-threshold rule at 0.9 ("parallel") or upstream's one-per-forward entropy schedule in
blocks (its use_cache baseline with diffusion_steps 256). Each runs on dense, dKV-Cache-Decode
(refresh 4) and the zero-shot search's third finalist. Two dense arms repeat both rules with the
sampled proposals (temperature 0.1, top-p 0.9) of Dream's official Instruct eval; their cutoff is
on the plain softmax probability. Prompt and questions are the crossed pilot's (0-shot chat).
"""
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
from .decoder import DecodePolicy, generate_blocks
from .verify import CACHES

BLOCK, LENGTH, BATCH = 32, 256, 8
ARMS = ([(cache, "greedy", rule) for cache in ("dense", "dkv_decode_r4_un", "searched_3")
         for rule in ("fixed_count", "probability_cutoff")]
        + [("dense", "sampled", rule) for rule in ("fixed_count", "probability_cutoff")])


def check_trajectory(history, prompt, width, mask_id, name):
    """Replays one batch's commits: committed tokens never change, a row fills its blocks strictly in
    order, every forward's commits lie in the row's current block, and a block's first commit is its
    leftmost position (as upstream's block-opening forward)."""
    previous = torch.nn.functional.pad(prompt.cpu(), (0, LENGTH), value=mask_id)
    block_of = (torch.arange(previous.shape[1]) - width).div(BLOCK, rounding_mode="floor")
    for step, current in enumerate(history):
        changed = previous.ne(current)
        if (changed & previous.ne(mask_id)).any():
            raise AssertionError(f"{name}: forward {step} overwrote a committed or prompt token")
        if current.eq(mask_id)[:, :width].any() or changed[:, :width].any():
            raise AssertionError(f"{name}: forward {step} touched the prompt")
        for r in range(current.shape[0]):
            positions = torch.where(changed[r])[0]
            if not len(positions):
                continue
            blocks = block_of[positions].unique()
            if len(blocks) != 1:
                raise AssertionError(f"{name}: forward {step} row {r} committed in blocks {blocks.tolist()}")
            b = int(blocks)
            start = width + b * BLOCK
            if previous[r, width:start].eq(mask_id).any():
                raise AssertionError(f"{name}: forward {step} row {r} opened block {b} before the last filled")
            if previous[r, start:start + BLOCK].eq(mask_id).all() and positions.tolist() != [start]:
                raise AssertionError(f"{name}: forward {step} row {r} opened block {b} at {positions.tolist()}")
        previous = current
    if previous[:, width:].eq(mask_id).any():
        raise AssertionError(f"{name}: canvas unfinished")


def smoke(adapter, tasks, out):
    """One batch of the longest prompts through every arm, with each trajectory replayed."""
    tasks = sorted(tasks, key=lambda t: (len(adapter.tokenizer.encode(t["prompt"])), t["task_id"]))[-BATCH:]
    mask_id = adapter.model.config.mask_token_id
    report = {}
    for cache, mode, rule in ARMS:
        policy = DecodePolicy(rule, mode, .9 if rule == "probability_cutoff" else None, block_length=BLOCK)
        name = f"{cache}_{mode}_{rule}"
        ids, mask = adapter.prepare([t["prompt"] for t in tasks])
        torch.manual_seed(0)
        result = generate_blocks(adapter.backend(CACHES[cache]), ids, mask, LENGTH, policy, history=True)
        check_trajectory(result.history, ids, ids.shape[1], mask_id, name)
        if rule == "fixed_count" and result.diagnostics["stalls"] == [0] * BATCH:
            # Upstream's schedule per 32-token block is 32 forwards: 8 blocks, 256 in all.
            assert result.diagnostics["request_forwards"] == [LENGTH] * BATCH, result.diagnostics
        responses = [adapter.response(s, t["until"]) for s, t in zip(result.sequences[:, ids.shape[1]:].tolist(), tasks)]
        correct = [normalize_gsm(gsm_extract(r, flexible=True)) == normalize_gsm(t["answer"]) for r, t in zip(responses, tasks)]
        report[name] = dict(diagnostics=result.diagnostics, correct=correct, responses=responses)
        print(name, "ok", result.diagnostics, sum(correct), "of", BATCH, flush=True)
    save(out / "smoke.json", report)


def run(adapter, tasks, out):
    tasks = sorted(tasks, key=lambda t: (len(adapter.tokenizer.encode(t["prompt"])), t["task_id"]))
    if len(tasks) != 96 or any(t["gen_length"] != LENGTH or t["dataset"] != "gsm8k" for t in tasks):
        raise ValueError("Expected the 96 GSM8K search questions with 256-token canvases")
    reference, summary = {}, {}
    for cache, mode, rule in ARMS:
        policy = DecodePolicy(rule, mode, .9 if rule == "probability_cutoff" else None, block_length=BLOCK)
        name = f"{cache}_{mode}_block{BLOCK}_" + ("cutoff_0.9" if rule == "probability_cutoff" else "one_per_forward")
        backend = adapter.backend(CACHES[cache])
        generate_blocks(backend, *adapter.prepare([t["prompt"] for t in tasks[:BATCH]]), BLOCK, policy)  # warm-up
        rows, decode_seconds, batch_forwards = [], 0., 0
        start = perf_counter()
        for i in range(0, len(tasks), BATCH):
            batch = tasks[i:i + BATCH]
            ids, mask = adapter.prepare([t["prompt"] for t in batch])
            torch.manual_seed(20261116 + i // BATCH)  # as the crossed pilot: the same seed per batch in every arm
            result = generate_blocks(backend, ids, mask, LENGTH, policy)
            decode_seconds += result.elapsed_seconds
            batch_forwards += result.diagnostics["forwards"]
            canvases = result.sequences[:, ids.shape[1]:]
            if canvases.eq(adapter.model.config.mask_token_id).any():
                raise RuntimeError(f"{name}: a finished canvas still holds MASK")
            for task, seq, forwards, stalls in zip(batch, canvases.tolist(), result.diagnostics["request_forwards"],
                                                   result.diagnostics["stalls"], strict=True):
                response = adapter.response(seq, task["until"])
                answer = normalize_gsm(gsm_extract(response, flexible=True))
                rows.append(dict(task_id=task["task_id"], answer=answer, forwards=forwards, stalls=stalls,
                                 correct=answer == normalize_gsm(task["answer"]), response=response))
        # Agreement: with dense under the same proposals, one position per forward.
        if cache == "dense" and rule == "fixed_count":
            reference[mode] = {r["task_id"]: r["answer"] for r in rows}
        for r in rows:
            r["agrees"] = r["answer"] != "[invalid]" and r["answer"] == reference[mode][r["task_id"]]
        metrics = dict(wall_seconds=perf_counter() - start, decode_seconds=decode_seconds,
                       batch_forwards=batch_forwards, mean_request_forwards=mean(r["forwards"] for r in rows),
                       mean_stalls=mean(r["stalls"] for r in rows), accuracy=mean(r["correct"] for r in rows),
                       agreement=mean(r["agrees"] for r in rows),
                       invalid=sum(r["answer"] == "[invalid]" for r in rows))
        save(out / f"{name}.json", dict(**metrics, policy=dict(cache=cache, proposals=mode, rule=rule,
                                        cutoff=policy.cutoff, block_length=BLOCK), questions=rows))
        summary[name] = metrics
        save(out / "summary.json", summary)
        print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}, flush=True)


if __name__ == "__main__":
    model, dataset, output, mode = sys.argv[1:]
    out = Path(output)
    save(out / "run.json", dict(model=model, dataset=dataset, gpu=torch.cuda.get_device_name(),
                                source=os.environ["ECAD_SOURCE_COMMIT"], job=os.environ["SLURM_JOB_ID"],
                                batch_size=BATCH, gen_length=LENGTH, block_length=BLOCK, prompt_format="chat",
                                upstream="Fast-dLLM v1 a9b81e4, v1/dream/model/generation_utils_block.py",
                                arms=[list(a) for a in ARMS], mode=mode))
    {"smoke": smoke, "full": run}[mode](DreamAdapter(model), load_tasks(dataset), out)
