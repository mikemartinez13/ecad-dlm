"""dLLM-Cache control: the authors' Dream hook on tiny random Dream weights (CPU).

Needs the dLLM-cache/ checkout at the repository root and Dream model source (set
DIFFUCODER_SOURCE_DIR, as for test_batched_dream_cpu; DiffuCoder's modeling_dream.py is
byte-identical to Dream-v0-Instruct-7B's). Tests skip when either is unavailable.
"""
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch
import yaml

from dlm_kv_policy import dllm_cache_dream_backend as dllm
from dlm_kv_policy.dense_diffucoder_baseline import BatchedDenseDiffuCoderBaseline
from dlm_kv_policy.denoising_token_state import DenoisingTokenState
from dlm_kv_policy.diffucoder_denoising_sampler import DiffuCoderDenoisingSampler
from dlm_kv_policy.dkv_decode_refresh_policy import DKVDecodeRefreshPolicy

MASK, PAD, GEN = 63, 0, 12


class DLLMCacheDreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (dllm.SOURCE / "dllm_cache").is_dir():
            raise unittest.SkipTest("dLLM-cache checkout unavailable")
        config_path = Path(__file__).parents[1] / "experiments/configs/diffucoder7b_output_variance_greedy_64tasks.yaml"
        root = Path(os.environ.get("DIFFUCODER_SOURCE_DIR", yaml.safe_load(config_path.read_text())["model"]["path"]))
        if not (root / "modeling_dream.py").is_file():
            raise unittest.SkipTest("Dream model source unavailable")
        package = types.ModuleType("ecad_test_dllm_dream")
        package.__path__ = [str(root)]
        sys.modules[package.__name__] = package
        previous = sys.dont_write_bytecode
        try:
            sys.dont_write_bytecode = True
            cls.module = importlib.import_module("ecad_test_dllm_dream.modeling_dream")
        finally:
            sys.dont_write_bytecode = previous

    def setUp(self):
        # The authors' hook hard-codes the key width as hidden_size // 7 (Dream 7B: 3584 // 7 = 512).
        config = self.module.DreamConfig(vocab_size=64, hidden_size=56, intermediate_size=64, num_hidden_layers=3,
            num_attention_heads=7, num_key_value_heads=1, max_position_embeddings=128, mask_token_id=MASK, pad_token_id=PAD)
        config._attn_implementation = "sdpa"
        torch.manual_seed(3)
        self.model = self.module.DreamModel(config).eval()
        self.padded = (torch.tensor([[PAD, PAD, 5, 9, 11], [5, 6, 7, 8, 12]]), torch.tensor([[0, 0, 1, 1, 1], [1] * 5]))
        self.control = dllm.DLLMCacheControl(prompt_interval_steps=5, gen_interval_steps=2, transfer_ratio=0.25)

    def generate(self, backend, prompt, mask):
        try:
            return DiffuCoderDenoisingSampler(backend).generate(prompt, attention_mask=mask, steps=GEN, gen_length=GEN,
                temperature=0, top_p=1, top_k=None, algorithm="entropy", algorithm_temperature=0, collect_history=True)
        finally:
            if isinstance(backend, dllm.DLLMCacheDreamBackend):
                backend.close()

    def replay(self, backend, prompt, mask, history):
        """Per-step masked-row logits along a fixed token trajectory, split per request."""
        _, attention, positions = DiffuCoderDenoisingSampler._attention_inputs(prompt, mask, GEN)
        x = torch.nn.functional.pad(prompt, (0, GEN), value=MASK)
        state = DenoisingTokenState.create(prompt.shape[1], x.shape[1], mask, MASK, batch_size=prompt.shape[0])
        backend.start_generation(x.shape[1], batch_size=prompt.shape[0])
        steps = []
        try:
            for step, after in enumerate(history):
                logits = backend.forward_mask_logits(input_ids=x, attention_mask=attention, position_ids=positions,
                                                     state=state, step=step, total_steps=GEN).mask_logits
                steps.append(list(logits.split(x.eq(MASK).sum(-1).tolist())))
                state.update_after_sampling(x, after, step)
                x = after.clone()
        finally:
            if isinstance(backend, dllm.DLLMCacheDreamBackend):
                backend.close()
        return steps

    def trajectory(self, prompt, mask):
        return self.generate(dllm.DLLMCacheDreamBackend(self.model, self.control), prompt, mask).history

    def test_refreshing_every_step_is_dense(self):
        prompt, mask = self.padded
        history = self.trajectory(prompt, mask)
        dense = self.replay(BatchedDenseDiffuCoderBaseline(self.model), prompt, mask, history)
        always = dllm.DLLMCacheControl(prompt_interval_steps=1, gen_interval_steps=1, transfer_ratio=0.0)
        cached = self.replay(dllm.DLLMCacheDreamBackend(self.model, always), prompt, mask, history)
        for a, b in zip(dense, cached):
            for x, y in zip(a, b):
                torch.testing.assert_close(x, y, atol=1e-5, rtol=1e-5)

    def test_without_padding_it_is_the_authors_code_exactly(self):
        prompt, mask = torch.tensor([[5, 9, 11, 4], [5, 6, 7, 8]]), None
        history = self.trajectory(prompt, mask)
        ours = self.replay(dllm.DLLMCacheDreamBackend(self.model, self.control), prompt, mask, history)
        with mock.patch.object(dllm, "masked_attention", dllm.upstream()[1].attention):
            theirs = self.replay(dllm.DLLMCacheDreamBackend(self.model, self.control), prompt, mask, history)
        dense = self.replay(BatchedDenseDiffuCoderBaseline(self.model), prompt, mask, history)
        self.assertTrue(all(torch.equal(x, y) for a, b in zip(ours, theirs) for x, y in zip(a, b)))
        # The schedule really caches: some step's logits differ from dense.
        self.assertFalse(all(torch.allclose(x, y, atol=1e-5) for a, b in zip(ours, dense) for x, y in zip(a, b)))

    def test_padding_fix_makes_a_padded_request_match_it_alone(self):
        prompt, mask = self.padded
        history = self.trajectory(prompt, mask)
        alone = self.replay(dllm.DLLMCacheDreamBackend(self.model, self.control), prompt[:1, 2:], None,
                            [x[:1, 2:] for x in history])
        ours = self.replay(dllm.DLLMCacheDreamBackend(self.model, self.control), prompt, mask, history)
        with mock.patch.object(dllm, "masked_attention", dllm.upstream()[1].attention):
            theirs = self.replay(dllm.DLLMCacheDreamBackend(self.model, self.control), prompt, mask, history)
        for a, b in zip(alone, ours):
            torch.testing.assert_close(a[0], b[0], atol=1e-5, rtol=1e-5)
        # Unmodified, the padded request attends its two padding keys.
        self.assertFalse(all(torch.allclose(a[0], c[0], atol=1e-5) for a, c in zip(alone, theirs)))

    def test_close_restores_the_shared_model(self):
        prompt, mask = self.padded
        history = self.trajectory(prompt, mask)
        before = self.replay(BatchedDenseDiffuCoderBaseline(self.model), prompt, mask, history)
        from language_models.dream_adapter import DreamAdapter
        adapter = DreamAdapter.__new__(DreamAdapter)
        adapter.model, adapter.stop_ids, adapter.top_p_logits = self.model, {PAD}, None
        generation = types.SimpleNamespace(steps=GEN, gen_length=GEN, temperature=0.1, top_p=0.9, top_k=None,
                                           algorithm="entropy", algorithm_temperature=0.0, eps=1e-3)
        adapter.generate(prompt, mask, generation, self.control)
        for layer in self.model.model.layers:
            self.assertFalse(hasattr(layer, "_old_forward") or hasattr(layer.self_attn, "_old_forward"))
        after = self.replay(BatchedDenseDiffuCoderBaseline(self.model), prompt, mask, history)
        self.assertTrue(all(torch.equal(x, y) for a, b in zip(before, after) for x, y in zip(a, b)))

    def test_audit_controls_build_both_kinds(self):
        from experiments.dream_reasoning import Experiment
        with tempfile.TemporaryDirectory() as folder:
            finalists = Path(folder) / "finalists.json"
            finalists.write_text(json.dumps([]))
            experiment = Experiment.__new__(Experiment)
            experiment.output = Path(folder)
            experiment.config = {"finalists_path": str(finalists), "audit_controls": {
                "dkv_un": {"cache_reloading_step": 4, "shift": "un"},
                "dllm_cache": {"kind": "dllm_cache", "prompt_interval_steps": 25, "gen_interval_steps": 2,
                               "transfer_ratio": 0.25}}}
            policies = experiment.audit_policies()
        self.assertEqual(policies["dkv_un"], DKVDecodeRefreshPolicy(name="dkv_un", cache_reloading_step=4, shift="un"))
        self.assertEqual(policies["dllm_cache"], dllm.DLLMCacheControl(name="dllm_cache"))
        with self.assertRaises(ValueError):
            dllm.DLLMCacheControl.from_dict("x", {"kind": "dllm_cache", "ratio": 0.25})


if __name__ == "__main__":
    unittest.main()
