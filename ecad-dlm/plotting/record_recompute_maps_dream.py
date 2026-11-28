# Records which canvas rows each policy recomputes at every denoising step, for one GSM8K question.
# Feeds the recompute_maps_dream.py figures. One GPU, a few minutes. Any GPU works: this records
# decisions, not timing.
#   PYTHONPATH=ecad-dlm python ecad-dlm/plotting/record_recompute_maps_dream.py
#
# The question, gsm8k/test/1200, is answered correctly by dense, dKV-Cache and searched #3 in the
# zero-shot audit, and its answer ends near token 160 of 256, so the padding tail is visible.

import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from dlm_kv_policy.dkv_decode_refresh_policy import DKVDecodeRefreshPolicy
from dlm_kv_policy.diffucoder_denoising_sampler import DiffuCoderDenoisingSampler
from evolution.nsga2_kv_policy_search import KVRefreshPolicyGenome
from language_models.dream_adapter import DreamAdapter

TASK = "gsm8k/test/1200"
MODEL = "/bigtemp/gqs7zr/cache/huggingface/hub/models--Dream-org--Dream-v0-Instruct-7B/snapshots/05334cb9faaf763692dcf9d8737c642be2b2a6ae"
OUT = Path("/bigtemp/gqs7zr/ecad-dlm/results/recompute_maps/dream")
OUT.mkdir(parents=True, exist_ok=True)

task = next(t for t in map(json.loads, open("/bigtemp/gqs7zr/ecad-dlm/dream_reasoning/data_v3_96/gsm8k_test.jsonl"))
            if t["task_id"] == TASK)
searched = json.loads(Path("ecad-dlm/experiments/configs/dream7b_gsm8k_audit_top3.json").read_text())[-1]
print("searched policy:", searched["policy_name"])

# The zero-shot audit's generation settings (dream7b_gsm8k_audit_top3_cs.yaml).
generation = SimpleNamespace(steps=task["gen_length"], gen_length=task["gen_length"], temperature=0.1, top_p=0.9,
                             top_k=None, algorithm="entropy", algorithm_temperature=0.0, ear_top_k=None, eps=1e-3)

adapter = DreamAdapter(MODEL)
ids, mask = adapter.prepare([task["prompt"]])
policies = {
    "dense": None,
    "dkv_cache": DKVDecodeRefreshPolicy(name="dkv_decode_r4_un", cache_reloading_step=4,
                                        additional_decoded_forwards=1, shift="un"),
    "searched": KVRefreshPolicyGenome.from_dict(searched["genome"]),
}


class Recorder:
    """Stands in for the backend's policy and keeps a copy of every decision."""

    def __init__(self, policy):
        self.policy, self.active, self.depth = policy, [], []

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def decide(self, **kwargs):
        decision = self.policy.decide(**kwargs)
        self.active.append(decision.active[0].cpu().numpy())
        self.depth.append(decision.refresh_depth[0].cpu().numpy())
        return decision


for name, policy in policies.items():
    torch.manual_seed(20261116)
    backend = adapter.backend(policy, generation)
    recorder = None
    if policy is not None:
        recorder = Recorder(backend.policy)
        backend.policy = recorder
    started = time.time()
    result = DiffuCoderDenoisingSampler(backend).generate(ids, attention_mask=mask, collect_history=True,
                                                          **adapter.settings(generation))
    # Step at which each canvas position stops being a mask (-1 for prompt positions).
    history = torch.stack([h[0] for h in result.history]).cpu()
    is_mask = history.eq(adapter.model.config.mask_token_id)
    commit = torch.where(is_mask.any(0), is_mask.sum(0), -1)
    commit[:ids.shape[1]] = -1
    tokens = result.sequences[0, ids.shape[1]:].tolist()
    answer_end = next((p + 1 for p, t in enumerate(tokens) if t in adapter.stop_ids), len(tokens))
    response = adapter.response(tokens, task["until"])
    arrays = {"commit_step": commit.numpy(), "prompt_length": np.array(ids.shape[1]),
              "answer_end": np.array(answer_end), "num_layers": np.array(adapter.model.config.num_hidden_layers)}
    if recorder is not None:
        arrays["active"] = np.stack(recorder.active)
        arrays["refresh_depth"] = np.stack(recorder.depth)
    np.savez_compressed(OUT / f"{name}.npz", **arrays)
    (OUT / f"{name}.json").write_text(json.dumps({"task_id": TASK, "policy": name, "response": response,
        "answer": task.get("answer"), "gpu": torch.cuda.get_device_name(), "seconds": time.time() - started,
        "searched_policy": searched["policy_name"] if name == "searched" else None}, indent=2))
    print(name, f"{time.time() - started:.1f}s", "answer_end", answer_end, "|", response[-120:].replace("\n", " "), flush=True)
