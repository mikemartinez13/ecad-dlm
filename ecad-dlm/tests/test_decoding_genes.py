"""The Fast-dLLM decoding genes: old genomes are unchanged, and the genes stay in their ranges."""
import random
import unittest
from dataclasses import replace

from dlm_kv_policy.kv_policy_experiment_config import KVPolicyNSGA2SearchConfig
from evolution.nsga2_kv_policy_search import KVRefreshPolicyGenome, _mutate, _random_genome

# A genome as the finished Dream and DiffuCoder runs saved it, before the decoding genes existed.
OLD = {"delay": 3, "refresh_interval": 32, "refresh_depth": 1, "terminal_refresh": 0, "masked_window": 16,
       "protected_size": 8, "protected_rule": "split+recent", "prompt_refresh_interval": 0,
       "local_refresh_radius": 2, "padding_window": 32, "entropy_threshold": 1.0, "entropy_scope": "local"}


class DecodingGenes(unittest.TestCase):
    def test_old_genomes_keep_their_decoding_and_names(self):
        genome = KVRefreshPolicyGenome.from_dict(OLD)
        self.assertFalse(genome.blocks)
        self.assertEqual((genome.block_length, genome.alg, genome.threshold), (0, "entropy", 0.9))
        self.assertEqual(genome.name, "ga_d3_r32_l1_t0_n2_w16_m8_split+recent_pad32_h1local")
        self.assertEqual(genome, genome.canonical())
        self.assertEqual(KVRefreshPolicyGenome.from_dict(genome.to_dict()), genome)

    def test_names_and_canonical_forms(self):
        base = KVRefreshPolicyGenome.from_dict(OLD)
        parallel = replace(base, block_length=32, alg="confidence_threshold", threshold=0.8)
        self.assertEqual(parallel.name, base.name + "_b32_ct0.8")
        self.assertEqual(replace(base, block_length=32).name, base.name + "_b32")
        # No threshold without blocks, and the threshold means nothing under entropy.
        self.assertEqual(replace(base, alg="confidence_threshold", threshold=0.7).canonical(), base)
        self.assertEqual(replace(base, block_length=16, threshold=0.7).canonical(), replace(base, block_length=16))

    def test_teacher_forced_search_refuses_decoding_genes(self):
        for opened in ({"block_lengths": [0, 32]}, {"algs": ["entropy", "confidence_threshold"]}):
            with self.subTest(opened=opened), self.assertRaises(ValueError):
                KVPolicyNSGA2SearchConfig(quality_objective="constrained_ear_flops", **opened).validate()
        KVPolicyNSGA2SearchConfig(quality_objective="constrained_ear_flops").validate()

    def test_random_and_mutated_genomes_stay_in_range(self):
        config = KVPolicyNSGA2SearchConfig(block_lengths=[0, 16, 32, 64], algs=["entropy", "confidence_threshold"],
                                           thresholds=[0.7, 0.8, 0.9, 0.95])
        rng = random.Random(0)
        seen = set()
        for _ in range(400):
            genome = _random_genome(config, rng)
            for child in (genome, _mutate(genome, config, rng)):
                self.assertIn(child.block_length, config.block_lengths)
                self.assertIn(child.alg, config.algs)
                self.assertIn(child.threshold, config.thresholds)
                self.assertEqual(child, child.canonical())
                if not child.blocks:
                    self.assertEqual(child.alg, "entropy")
                seen.add((child.block_length, child.alg, child.threshold))
        # Every reachable combination turns up: off, entropy per block length, and each threshold per length.
        self.assertEqual(len(seen), 1 + 3 + 3 * 4)
