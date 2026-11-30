"""End-to-end decoder checks with known logits and unequal finish times."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from .decoder import DecodePolicy, generate
from .verify import selector_checks


class ScriptedBackend:
    """First request has confident proposals. Second must advance by fallback."""
    supports_batch = True
    model = SimpleNamespace(config=SimpleNamespace(mask_token_id=3))

    def start_generation(self, *args, **kwargs):
        pass

    def forward_mask_logits(self, *, input_ids, state, **kwargs):
        masked = state.generated_mask & input_ids.eq(3)
        logits = torch.zeros((*input_ids.shape, 4), device=input_ids.device)
        logits[0, :, 1] = 9
        logits[1, :, 2] = .1
        # High-confidence position 1 in the first response is stale on step 0.
        candidates = masked.clone()
        if kwargs["step"] == 0:
            candidates[0, -2] = False
        return SimpleNamespace(mask_logits=logits[masked], candidates=candidates[masked])


def propose(logits, **kwargs):
    return logits.softmax(-1).max(-1)


class CommitTests(unittest.TestCase):
    def test_cutoff_boundary_and_empty_row(self):
        selector_checks("cpu")

    def test_inactive_cutoffs_and_invalid_modes(self):
        for args in [("fixed_count", "greedy", .9), ("probability_cutoff", "greedy", None),
                     ("probability_cutoff", "greedy", float("nan")), ("typo", "greedy", None)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                DecodePolicy(*args)

    @patch("dlm_kv_policy.diffucoder_denoising_sampler._sample_tokens", return_value=propose)
    def test_request_local_fallback_protection_padding_and_completion(self, _):
        prompt = torch.tensor([[0, 7], [9, 8]])
        result = generate(ScriptedBackend(), prompt, prompt.ne(0), 3,
                          DecodePolicy("probability_cutoff", cutoff=.9), history=True)
        self.assertEqual(result.diagnostics["forwards"], 3)
        self.assertEqual([x[:, -3:].tolist() for x in result.history], [
            [[1, 3, 1], [2, 3, 3]], [[1, 1, 1], [2, 2, 3]], [[1, 1, 1], [2, 2, 2]]])
        for x in result.history:
            torch.testing.assert_close(x[:, :2], prompt)
