# Records which canvas rows each DiffuCoder policy recomputes at every denoising step, for one task.
# Feeds recompute_maps_diffucoder.py. One GPU, a few minutes; any GPU works (decisions, not timing).
#   PYTHONPATH=ecad-dlm python ecad-dlm/plotting/record_recompute_maps_diffucoder.py
#
# The task, HumanEval/17, passes its base tests under dense, dKV-Cache (refresh 8) and the searched
# policy in the run-4 audit (v4_hand_tuned_comparison), and its answer ends near token 97 of 256.
# Generation follows that audit: greedy, batch one, the batch-one backends.

import json
import time
from pathlib import Path

import numpy as np
import torch

from dlm_kv_policy.dense_diffucoder_baseline import DenseDiffuCoderBaseline
from dlm_kv_policy.diffucoder_active_token_backend import DiffuCoderActiveTokenKVBackend
from dlm_kv_policy.diffucoder_denoising_sampler import DiffuCoderDenoisingSampler
from dlm_kv_policy.dkv_decode_refresh_policy import DKVDecodeRefreshPolicy
from evolution.nsga2_kv_policy_search import KVRefreshPolicyGenome
from language_models.code_tasks_and_response_processing import load_code_task_dataset
from language_models.diffucoder_loader import load_diffucoder_model_and_tokenizer, prepare_diffucoder_prompt_batch

TASK = "HumanEval/17"
MODEL = "/bigtemp/gqs7zr/cache/huggingface/hub/models--apple--DiffuCoder-7B-cpGRPO/snapshots/98bc42bfd871eeec92fd0a8439ab34f75b405204"
TASKS = "/u/gqs7zr/ecad-dlm/ecad-dlm/experiments/task_sets/audit_96_seed20261107.jsonl"
AUDIT = Path("/bigtemp/gqs7zr/ecad-dlm/results/dlm_kv_policy/v4_hand_tuned_comparison/audit/audit.json")
OUT = Path("/bigtemp/gqs7zr/ecad-dlm/results/recompute_maps/diffucoder")
OUT.mkdir(parents=True, exist_ok=True)

# The searched policy on the bar chart: the run-4 policy with the best pass@1 change, ties broken by speed.
rows = [r for r in json.loads(AUDIT.read_text())["policies"] if r["kind"].startswith("run")]
searched = max(rows, key=lambda r: (r["fail_to_pass"] - r["pass_to_fail"], r["measured_speedup"]))
print("searched policy:", searched["policy"])

model, tokenizer = load_diffucoder_model_and_tokenizer(MODEL, device="cuda", dtype="bfloat16")
stop_ids = {t for t in (tokenizer.eos_token_id, tokenizer.pad_token_id) if t is not None}
task = next(t for t in load_code_task_dataset(TASKS) if t.task_id == TASK)
ids, mask = prepare_diffucoder_prompt_batch(tokenizer, [task.prompt], "cuda")
settings = dict(steps=256, gen_length=256, temperature=0.0, top_p=1.0, top_k=None, algorithm="entropy",
                algorithm_temperature=0.0)

dkv = DKVDecodeRefreshPolicy(name="dkv_reference_un", cache_reloading_step=8, shift="un")
reuse = KVRefreshPolicyGenome.from_dict(searched["genome"]).policy(stop_ids)
backends = {
    "dense": lambda: DenseDiffuCoderBaseline(model),
    "dkv_cache": lambda: DiffuCoderActiveTokenKVBackend(model, dkv, collect_diagnostics=False),
    "searched": lambda: reuse.make_backend(model),
}


class Recorder:
    """Stands in for the backend's policy and keeps a copy of every decision."""

    def __init__(self, policy):
        self.policy, self.active = policy, []

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def decide(self, **kwargs):
        decision = self.policy.decide(**kwargs)
        self.active.append(decision.active[0].cpu().numpy())
        return decision


for name, make in backends.items():
    torch.manual_seed(0)
    backend = make()
    recorder = None
    if name != "dense":
        recorder = Recorder(backend.policy)
        backend.policy = recorder
    started = time.time()
    result = DiffuCoderDenoisingSampler(backend).generate(ids, attention_mask=mask, collect_history=True, **settings)
    history = torch.stack([h[0] for h in result.history]).cpu()
    is_mask = history.eq(model.config.mask_token_id)
    commit = torch.where(is_mask.any(0), is_mask.sum(0), -1)
    commit[:ids.shape[1]] = -1
    tokens = result.sequences[0, ids.shape[1]:].tolist()
    answer_end = next((p for p, t in enumerate(tokens) if t in stop_ids), len(tokens))
    response = tokenizer.decode(tokens, skip_special_tokens=True)
    arrays = {"commit_step": commit.numpy(), "prompt_length": np.array(ids.shape[1]), "answer_end": np.array(answer_end)}
    if recorder is not None:
        arrays["active"] = np.stack(recorder.active)
    np.savez_compressed(OUT / f"{name}.npz", **arrays)
    (OUT / f"{name}.json").write_text(json.dumps({"task_id": TASK, "policy": name, "response": response,
        "gpu": torch.cuda.get_device_name(), "seconds": time.time() - started,
        "searched_policy": searched["policy"] if name == "searched" else None}, indent=2))
    print(name, f"{time.time() - started:.1f}s", "answer_end", answer_end, "|", response[:300].replace("\n", " | "), flush=True)
