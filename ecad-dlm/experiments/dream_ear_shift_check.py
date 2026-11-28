"""Does EAR see the 8-shot failure? Teacher-forced EAR for the audited policies, zero-shot and 8-shot.

Searched #3 lost about 11 points of GSM8K accuracy under the 8-shot protocol while dKV-Cache
and dLLM-Cache held (dream_gsm8k_cot8_audit_cs_v1). Zero-shot it lost 1.1. If EAR on 8-shot
prompts puts searched #3 clearly below the controls, the search's fidelity measure works under
this shift and the failure came from searching on zero-shot prompts only. If not, EAR is blind
to it and must be fixed before any new search.

The same 96 GSM8K test questions (seeded sample) run in both formats, each with its audit's
generation settings:
  zero_shot:  chat template, temperature 0.1, top-p 0.9 (dream7b_gsm8k_audit_top3_cs.yaml)
  eight_shot: lm-eval gsm8k_cot 8-shot prefix, BOS, temperature 0.2, top-p 0.95
              (dream7b_gsm8k_cot8_audit_cs.yaml)
Per batch of 8: dense generates with history, then every policy is teacher-forced along it
(EAR as in the search: full vocabulary, temperature 1, answer commits only). The answer ends
at dense's first stop token or the first `until` string, whichever is earlier, so 8-shot text
after a new "Q:" is not scored. dkv8 is included because the search's EAR floor is its lower
95% bound; the summary recomputes that floor per format.

dLLM-Cache hooks the shared model's layers, so its teacher forcing runs in its own pass, with the
dense reference temporarily unhooked. Run from the repository root:
  PYTHONPATH=ecad-dlm python -m experiments.dream_ear_shift_check --output DIR
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from dlm_kv_policy.batched_teacher_forcing import commit_steps, teacher_force_batch
from dlm_kv_policy.dense_diffucoder_baseline import BatchedDenseDiffuCoderBaseline
from dlm_kv_policy.dkv_decode_refresh_policy import DKVDecodeRefreshPolicy
from dlm_kv_policy.dllm_cache_dream_backend import DLLMCacheControl, DLLMCacheDreamBackend
from dlm_kv_policy.fixed_token_refresh_policy import TokenRefreshDecision
from evolution.nsga2_kv_policy_search import KVRefreshPolicyGenome as Genome
from experiments.ear_validity import task_metrics
from language_models.dream_adapter import DreamAdapter
from language_models.reasoning_tasks import load_tasks
from utils.results_io import save

MODEL = ("/bigtemp/gqs7zr/cache/huggingface/hub/models--Dream-org--Dream-v0-Instruct-7B/snapshots/"
         "05334cb9faaf763692dcf9d8737c642be2b2a6ae")
ROOT = Path(__file__).resolve().parents[2]
FORMATS = {
    "zero_shot": dict(data="/bigtemp/gqs7zr/ecad-dlm/dream_reasoning/data_v3_96/gsm8k_test.jsonl",
                      prompt_format="chat", temperature=0.1, top_p=0.9),
    "eight_shot": dict(data="/bigtemp/gqs7zr/ecad-dlm/dream_reasoning/data_v3_gsm8k_cot_8shot/gsm8k_test.jsonl",
                       prompt_format="bos", temperature=0.2, top_p=0.95),
}
QUESTIONS, SAMPLE_SEED, SEED, BATCH = 96, 20261128, 20261116, 8
SEARCHED = json.loads((ROOT / "ecad-dlm/experiments/configs/dream7b_gsm8k_audit_top3.json").read_text())[-1]
POLICIES = {
    "dkv8": Genome(1, 8, 1, 0),  # the search's EAR-floor anchor
    "dkv_decode_r4_un": DKVDecodeRefreshPolicy(name="dkv_decode_r4_un", cache_reloading_step=4,
                                               additional_decoded_forwards=1, shift="un"),
    "searched_3": Genome.from_dict(SEARCHED["genome"]),
}
DLLM = DLLMCacheControl(name="dllm_cache", prompt_interval_steps=25, gen_interval_steps=2, transfer_ratio=0.25)


class UnhookedDense(BatchedDenseDiffuCoderBaseline):
    """Dense with dLLM-Cache's layer hooks swapped out for the forward, then restored."""

    def forward_mask_logits(self, **inputs):
        saved = []
        for layer in self.model.model.layers:
            for module in (layer, layer.self_attn):
                if hasattr(module, "_old_forward"):
                    saved.append((module, module.forward))
                    module.forward = module._old_forward
        try:
            return super().forward_mask_logits(**inputs)
        finally:
            for module, forward in saved:
                module.forward = forward


class DLLMTeacher(DLLMCacheDreamBackend):
    """dLLM-Cache in teacher forcing's interface: no row decision, so every row counts as active."""

    def forward_mask_logits(self, *, input_ids, **inputs):
        result = super().forward_mask_logits(input_ids=input_ids, **inputs)
        active = torch.ones_like(input_ids, dtype=torch.bool)
        return SimpleNamespace(mask_logits=result.mask_logits, candidates=None,
                               decision=TokenRefreshDecision(active, torch.ones_like(input_ids), {}))


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


def answer_end(adapter, tokens, until):
    """First stop token, or the first token at which the decoded text contains an `until` string."""
    end = next((p + 1 for p, t in enumerate(tokens) if t in adapter.stop_ids), len(tokens))
    for k in range(1, end + 1):
        if any(stop and stop in adapter.tokenizer.decode(tokens[:k]) for stop in until):
            return k
    return end


def records(result, name, trajectories, real):
    out = []
    for row, res in zip(trajectories[:real], result[:real]):
        outside = sum(p < row["answer_end"] for step in res["policies"][name] for p in step.get("outside_positions", []))
        out.append({"task_id": row["task_id"], **task_metrics(res["policies"][name], row["answer_end"]),
                    "answer_coverage": 1 - outside / max(row["answer_end"], 1)})
    return out


def run_format(adapter, fmt, settings, ids_wanted, output, batch=BATCH, dllm_pass=True):
    tasks = [t for t in load_tasks(Path(settings["data"])) if t["task_id"] in ids_wanted]
    adapter.prompt_format = settings["prompt_format"]
    tasks.sort(key=lambda t: (len(adapter.tokenizer.encode(t["prompt"])), t["task_id"]))
    generation = SimpleNamespace(steps=256, gen_length=256, temperature=settings["temperature"], top_p=settings["top_p"],
                                 top_k=None, algorithm="entropy", algorithm_temperature=0.0, ear_top_k=None, eps=1e-3)
    for index in range(0, len(tasks), batch):
        path = output / fmt / f"batch_{index // batch:04d}.json"
        if path.exists():
            continue
        real = tasks[index:index + batch]
        group = real + [real[-1]] * (batch - len(real))
        ids, mask = adapter.prepare([t["prompt"] for t in group])
        seed(SEED + index // batch)
        dense = adapter.generate(ids, mask, generation, history=True)
        tokens = dense.sequences[:, ids.shape[1]:].tolist()
        trajectories = [{"task_id": t["task_id"], "dense_token_ids": tokens[b],
                         "commit_steps": commit_steps([h[b:b + 1] for h in dense.history], ids.shape[1],
                                                      adapter.model.config.mask_token_id),
                         "answer_end": answer_end(adapter, tokens[b], t["until"])} for b, t in enumerate(group)]
        del dense
        ends = [t["answer_end"] for t in trajectories]
        backends = {name: adapter.backend(policy, generation) for name, policy in POLICIES.items()}
        with torch.no_grad():
            result = teacher_force_batch(adapter.model, adapter.backend(), backends, ids, mask, trajectories,
                                         generation, adapter.top_p_logits, answer_ends=ends)
        out = {"format": fmt, "generation": vars(generation),
               "dense": [{k: t[k] for k in ("task_id", "answer_end")} for t in trajectories[:len(real)]],
               "policies": {name: records(result, name, trajectories, len(real)) for name in POLICIES}}
        del backends, result
        dllm = DLLMTeacher(adapter.model, DLLM) if dllm_pass else None
        try:
            if dllm is None:
                raise RuntimeError("skipped (--no-dllm)")
            with torch.no_grad():
                result = teacher_force_batch(adapter.model, UnhookedDense(adapter.model), {"dllm_cache": dllm}, ids, mask,
                                             trajectories, generation, adapter.top_p_logits, answer_ends=ends)
            out["policies"]["dllm_cache"] = records(result, "dllm_cache", trajectories, len(real))
        except Exception as error:  # keep the other policies' results if this adapter breaks
            out["dllm_cache_error"] = repr(error)
            print("dLLM-Cache teacher forcing failed:", repr(error), flush=True)
        finally:
            if dllm is not None:
                dllm.close()
        save(path, out)
        means = {name: round(float(np.nanmean([r["ear"] for r in rows])), 4) for name, rows in out["policies"].items()}
        print(fmt, "batch", index // batch, "prompt tokens", ids.shape[1], "EAR", means, flush=True)
        torch.cuda.empty_cache()


def bootstrap(values):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(SEED)
    means = values[rng.integers(len(values), size=(2000, len(values)))].mean(axis=1)
    return [float(x) for x in np.quantile(means, [.025, .975])]


def summarize(output, formats=tuple(FORMATS)):
    summary = {}
    for fmt in formats:
        rows = {}
        for path in sorted((output / fmt).glob("batch_*.json")):
            for name, items in json.loads(path.read_text())["policies"].items():
                rows.setdefault(name, []).extend(items)
        summary[fmt] = {}
        for name, items in rows.items():
            ear = [r["ear"] for r in items if np.isfinite(r["ear"])]
            summary[fmt][name] = {"tasks": len(items), "ear": float(np.mean(ear)), "ear_95_ci": bootstrap(ear),
                                  "tail_ear": float(np.quantile(ear, .1)),
                                  "answer_coverage": float(np.mean([r["answer_coverage"] for r in items]))}
        if "dkv8" in summary[fmt]:
            summary[fmt]["floor_from_dkv8"] = {"min_ear": summary[fmt]["dkv8"]["ear_95_ci"][0],
                                               "min_tail_ear": summary[fmt]["dkv8"]["tail_ear"]}
    save(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--formats", nargs="+", default=list(FORMATS), choices=list(FORMATS))
    parser.add_argument("--questions", type=int, default=QUESTIONS)
    parser.add_argument("--batch", type=int, default=BATCH, help="Smaller batches fit 20 GB GPUs")
    parser.add_argument("--no-dllm", action="store_true", help="Skip the dLLM-Cache pass")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    all_ids = sorted(t["task_id"] for t in load_tasks(Path(FORMATS["eight_shot"]["data"])))
    ids = set(random.Random(SAMPLE_SEED).sample(all_ids, args.questions))
    save(args.output / "questions.json", {"seed": SAMPLE_SEED, "task_ids": sorted(ids),
                                          "searched_policy": SEARCHED["policy_name"], "gpu": torch.cuda.get_device_name()})
    adapter = DreamAdapter(MODEL)
    for fmt in args.formats:
        run_format(adapter, fmt, FORMATS[fmt], ids, args.output, args.batch, not args.no_dllm)
    summarize(args.output, args.formats)


if __name__ == "__main__":
    main()
