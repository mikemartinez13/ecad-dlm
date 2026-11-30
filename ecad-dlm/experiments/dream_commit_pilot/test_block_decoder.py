"""The block port against Fast-dLLM's own block sampler, token for token.

Upstream's DreamGenerationMixin._sample (Fast-dLLM/v1/dream/model/generation_utils_block.py) runs
on a scripted model whose output at each position depends only on the position and on how many
forwards came before. Its prefix cache then changes nothing, so upstream and the port, which runs
full-canvas forwards, must commit the same tokens in the same number of forwards. The port runs
the requests as one left-padded batch; upstream runs each alone, as its batch of one requires.
"""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from .decoder import DecodePolicy, generate, generate_blocks

UPSTREAM = Path(__file__).resolve().parents[3] / "Fast-dLLM/v1/dream/model/generation_utils_block.py"
VOCAB, MASK, PAD = 7, 6, 0


def load_upstream():
    spec = importlib.util.spec_from_file_location("fast_dllm_generation_utils_block", UPSTREAM)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def script(seed, calls, length):
    """Logits for each forward and canvas position; varied scales put confidences on both sides of cutoffs."""
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(calls, length, VOCAB, generator=generator)
    scale = torch.tensor([.3, 1., 3., 8.])[torch.randint(0, 4, (calls, length, 1), generator=generator)]
    logits = logits * scale
    logits[..., MASK] = -1e4
    return logits


class UpstreamModel:
    """What upstream calls as `self`: full-canvas calls, then calls on x[:, block_start:] with a prefix cache."""
    device = torch.device("cpu")

    def __init__(self, table, prompt_length):
        self.table, self.prompt_length, self.calls = table, prompt_length, 0

    def __call__(self, x, attention_mask, tok_idx, past_key_values=None, use_cache=False, **kwargs):
        offset = 0 if past_key_values is None else past_key_values[0][0].shape[1]
        out = torch.zeros(1, x.shape[1], VOCAB)
        for k in range(x.shape[1]):
            # The output at absolute position p predicts p + 1 (upstream shifts logits right by one).
            q = offset + k + 1 - self.prompt_length
            if 0 <= q < self.table.shape[1]:
                out[0, k] = self.table[self.calls, q]
        self.calls += 1
        return SimpleNamespace(logits=out, past_key_values=[(torch.zeros(1, offset + x.shape[1], 1),)])


class ScriptedBackend:
    """The port's side: shifted mask logits for every masked canvas position, from the same scripts."""
    supports_batch = True
    model = SimpleNamespace(config=SimpleNamespace(mask_token_id=MASK))

    def __init__(self, tables, width):
        self.tables, self.width, self.calls = tables, width, 0

    def start_generation(self, *args, **kwargs):
        pass

    def forward_mask_logits(self, *, input_ids, state, **kwargs):
        masked = state.generated_mask & input_ids.eq(MASK)
        logits = torch.zeros(*input_ids.shape, VOCAB)
        for r, table in enumerate(self.tables):
            logits[r, self.width:] = table[self.calls]
        self.calls += 1
        return SimpleNamespace(mask_logits=logits[masked])


def upstream_run(module, prompt, table, length, block, alg, threshold):
    model = UpstreamModel(table, len(prompt))
    steps = length if alg == "entropy" else length // block
    config = SimpleNamespace(output_history=False, return_dict_in_generate=False, max_length=len(prompt) + length,
                             mask_token_id=MASK, steps=steps, temperature=0.0, top_p=None, top_k=None, alg=alg,
                             alg_temp=0.0, eps=1e-3)
    x = module.DreamGenerationMixin._sample(model, torch.tensor([prompt]), None, config, threshold=threshold,
                                            block_length=block, dual_cache=False)
    return x[0, len(prompt):].tolist(), model.calls


@unittest.skipUnless(UPSTREAM.exists(), "Fast-dLLM checkout unavailable")
class UpstreamEquivalence(unittest.TestCase):
    def test_tokens_and_forwards_match_upstream(self):
        module = load_upstream()
        prompts = [[1, 2, 3], [4, 5], [2, 2, 2, 3, 1]]
        width = max(map(len, prompts))
        ids = torch.tensor([[PAD] * (width - len(p)) + p for p in prompts])
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts])
        cases = 0
        for length, block in [(16, 1), (16, 4), (16, 8), (16, 16), (32, 8)]:
            for alg, threshold in [("confidence_threshold", .9), ("confidence_threshold", .5), ("entropy", .9)]:
                for seed in range(4):
                    tables = [script(1000 * seed + r, 4 * length + 8, length) for r in range(len(prompts))]
                    expected = [upstream_run(module, p, t, length, block, alg, threshold)
                                for p, t in zip(prompts, tables)]
                    rule = "fixed_count" if alg == "entropy" else "probability_cutoff"
                    policy = DecodePolicy(rule, "greedy", None if alg == "entropy" else threshold, block_length=block)
                    with patch("dlm_kv_policy.diffucoder_denoising_sampler._sample_tokens",
                               return_value=module.sample_tokens):
                        result = generate_blocks(ScriptedBackend(tables, width), ids, mask, length, policy)
                    with self.subTest(length=length, block=block, alg=alg, threshold=threshold, seed=seed):
                        for r, (tokens, calls) in enumerate(expected):
                            self.assertEqual(result.sequences[r, width:].tolist(), tokens)
                            self.assertEqual(result.diagnostics["request_forwards"][r], calls)
                        self.assertEqual(result.diagnostics["stalls"], [0] * len(prompts))
                        torch.testing.assert_close(result.sequences[:, :width], ids)
                    cases += 1
        self.assertEqual(cases, 60)

    def test_cutoff_boundary_matches_upstream(self):
        """Confidences exactly at the cutoff: two tied tokens give probability 0.5, which commits at 0.5."""
        module = load_upstream()
        prompts = [[1, 2, 3], [4, 5]]
        width = 3
        ids = torch.tensor([[1, 2, 3], [PAD, 4, 5]])
        mask = torch.tensor([[1, 1, 1], [0, 1, 1]])
        for seed in range(6):
            tables = [script(50 + 10 * seed + r, 80, 16) for r in range(2)]
            for table in tables:
                tie = torch.rand(table.shape[:2], generator=torch.Generator().manual_seed(seed)).lt(.4)
                table[tie] = -1e4
                table[..., 1][tie] = 2.
                table[..., 4][tie] = 2.
            expected = [upstream_run(module, p, t, 16, 8, "confidence_threshold", .5) for p, t in zip(prompts, tables)]
            policy = DecodePolicy("probability_cutoff", "greedy", .5, block_length=8)
            with patch("dlm_kv_policy.diffucoder_denoising_sampler._sample_tokens", return_value=module.sample_tokens):
                result = generate_blocks(ScriptedBackend(tables, width), ids, mask, 16, policy)
            with self.subTest(seed=seed):
                for r, (tokens, calls) in enumerate(expected):
                    self.assertEqual(result.sequences[r, width:].tolist(), tokens)
                    self.assertEqual(result.diagnostics["request_forwards"][r], calls)

    def test_upstream_schedule_is_one_per_forward(self):
        """Upstream's entropy schedule over a 32-token block: the first forward, a 0, then 1s, then 2."""
        module = load_upstream()
        table = script(7, 512, 64)
        tokens, calls = upstream_run(module, [1, 2], table, 64, 32, "entropy", .9)
        self.assertEqual(calls, 64)
        self.assertNotIn(MASK, tokens)


class Guards(unittest.TestCase):
    def test_policy_and_canvas_checks(self):
        with self.assertRaises(ValueError):
            DecodePolicy("probability_cutoff", "greedy", .9, block_length=0)
        backend = ScriptedBackend([script(0, 8, 8)], 1)
        ids, mask = torch.tensor([[1]]), torch.tensor([[1]])
        with self.assertRaises(ValueError):
            generate_blocks(backend, ids, mask, 8, DecodePolicy("probability_cutoff", "greedy", .9, block_length=3))
        with self.assertRaises(ValueError):
            generate(backend, ids, mask, 8, DecodePolicy("probability_cutoff", "greedy", .9, block_length=4))
        with self.assertRaises(ValueError):
            generate_blocks(backend, ids, mask, 8, DecodePolicy("probability_cutoff", "greedy", .9))


class CandidateStalls(unittest.TestCase):
    """A cache backend may mark positions stale; the port then waits rather than commit stale logits."""

    @patch("dlm_kv_policy.diffucoder_denoising_sampler._sample_tokens")
    def test_stale_block_waits(self, sample):
        sample.return_value = load_upstream().sample_tokens if UPSTREAM.exists() else None
        if sample.return_value is None:
            self.skipTest("Fast-dLLM checkout unavailable")

        class Stale(ScriptedBackend):
            def forward_mask_logits(self, *, input_ids, state, **kwargs):
                result = super().forward_mask_logits(input_ids=input_ids, state=state, **kwargs)
                masked = state.generated_mask & input_ids.eq(MASK)
                fresh = torch.ones_like(masked)
                if self.calls in (1, 2):  # the first block's start is stale for two forwards
                    fresh[:, 1] = False
                result.candidates = fresh[masked]
                return result

        policy = DecodePolicy("probability_cutoff", "greedy", .9, block_length=4)
        result = generate_blocks(Stale([script(3, 64, 8)], 1), torch.tensor([[1]]), torch.tensor([[1]]), 8, policy,
                                 history=True)
        self.assertEqual(result.diagnostics["stalls"], [2])
        self.assertTrue(all(h[0, 1] == MASK for h in result.history[:2]))
        self.assertNotEqual(int(result.history[2][0, 1]), MASK)
        self.assertNotIn(MASK, result.sequences[0, 1:].tolist())
        # Commits stay inside the current block: nothing past position 4 before the first block fills.
        filled = next(i for i, h in enumerate(result.history) if not h[0, 1:5].eq(MASK).any())
        self.assertTrue(all(h[0, 5:].eq(MASK).all() for h in result.history[:filled + 1]))
