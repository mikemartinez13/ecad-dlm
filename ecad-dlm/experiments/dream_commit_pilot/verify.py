"""Both commit rules on the real Instruct checkpoint; the cutoff rule also through the crossed pilot's cache policies."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path

import torch
from dlm_kv_policy.dkv_decode_refresh_policy import DKVDecodeRefreshPolicy
from evolution.nsga2_kv_policy_search import KVRefreshPolicyGenome
from language_models.dream_adapter import DreamAdapter
from .decoder import DecodePolicy, cutoff_positions, generate


def selector_checks(device):
    scores = torch.tensor([[.9, .91, .1], [.4, .3, .99], [1., 1., 1.]], device=device)
    allowed = torch.tensor([[1, 1, 1], [1, 1, 0], [0, 0, 0]], device=device, dtype=torch.bool)
    expected = torch.tensor([[1, 1, 0], [1, 0, 0], [0, 0, 0]], device=device, dtype=torch.bool)
    torch.testing.assert_close(cutoff_positions(scores, allowed, .9), expected)


# The crossed pilot's cache policies: dKV-Cache-Decode and the zero-shot search's third finalist.
SEARCHED = Path(__file__).parents[2] / "experiments/configs/dream7b_gsm8k_cot8_audit.json"
CACHES = {"dense": None,
          "dkv_decode_r4_un": DKVDecodeRefreshPolicy(name="dkv_decode_r4_un", cache_reloading_step=4,
                                                     additional_decoded_forwards=1, shift="un"),
          "searched_3": KVRefreshPolicyGenome.from_dict(json.loads(SEARCHED.read_text())[0]["genome"])}


def run(model_path, device):
    selector_checks(device)
    adapter = DreamAdapter(model_path, device=device)
    ids, mask = adapter.prepare(["What is two plus two?", "Compute the sum of twenty-three and seven."])
    length = 16
    rows = []
    for mode in ("greedy", "sampled"):
        for rule, cache in [("fixed_count", "dense")] + [("probability_cutoff", c) for c in CACHES]:
            policy = DecodePolicy(rule, mode, .9 if rule == "probability_cutoff" else None)
            torch.manual_seed(2026)
            output = generate(adapter.backend(CACHES[cache]), ids, mask, length, policy, history=True)
            prev = torch.nn.functional.pad(ids.cpu(), (0, length), value=adapter.model.config.mask_token_id)
            counts = []
            for current in output.history:
                pending = prev.eq(adapter.model.config.mask_token_id)
                pending[:, :ids.shape[1]] = False
                changed = prev.ne(current)
                assert not (changed & ~pending).any(), "Committed or prompt token overwritten"
                n = changed.sum(1)
                if rule == "probability_cutoff":
                    assert torch.equal(n.gt(0), pending.any(1)), "Unfinished request stalled"
                counts.append(n.tolist())
                prev = current
            assert not prev[:, -length:].eq(adapter.model.config.mask_token_id).any()
            rows.append(dict(policy=asdict(policy), cache=cache, commits_per_forward=counts,
                             request_forwards=output.diagnostics.get("request_forwards")))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    gpu = torch.cuda.get_device_properties(0)
    # A correctness check, not a timing run, so any GPU with room for the 7B model will do.
    if gpu.total_memory / 2**30 < 40:
        raise RuntimeError(f"Expected a GPU with at least 40 GB, found {gpu}")
    rows = run(args.checkpoint, "cuda")
    report = dict(gpu=gpu.name, memory_bytes=gpu.total_memory, checkpoint=args.checkpoint,
                  source=os.environ.get("ECAD_SOURCE_COMMIT"), job=os.environ.get("SLURM_JOB_ID"),
                  tests=rows)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("PASS", args.output, flush=True)
