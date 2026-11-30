"""CPU checks of the qaccuracy search's bookkeeping (experiments/dream_qaccuracy_search.py)."""
import unittest

from experiments.dream_qaccuracy_search import (accumulate, draw, paired_counts, padded_flops,
                                                shard_candidates, violation)
from utils.compute_cost import ModelShape


class QAccuracyTests(unittest.TestCase):
    def test_noninferiority_rejects_large_losses_only(self):
        lossless = {"zero_shot": {"lost": 6, "gained": 6, "n": 96}}
        self.assertEqual(violation(lossless, 0.01, 1.645), 0.0)
        # Searched #3's 8-shot rate over 192 questions: about 34 lost, 10 gained.
        broken = {"zero_shot": {"lost": 6, "gained": 6, "n": 96}, "eight_shot": {"lost": 34, "gained": 10, "n": 192}}
        self.assertGreater(violation(broken, 0.01, 1.645), 0.0)

    def test_parent_counts_accumulate(self):
        first = {"formats": {"a": paired_counts([1, 1, 0, 0], [1, 0, 1, 0])}, "policy_flops": 1.0,
                 "dense_flops": 4.0, "generations_tested": 1}
        second = {"formats": {"a": paired_counts([1, 0], [0, 0])}, "policy_flops": 2.0, "dense_flops": 4.0,
                  "generations_tested": 1}
        total = accumulate(first, second)
        self.assertEqual(total["formats"]["a"], {"lost": 2, "gained": 1, "n": 6, "correct": 2, "dense_correct": 3})
        self.assertEqual((total["policy_flops"], total["dense_flops"], total["generations_tested"]), (3.0, 8.0, 2))
        self.assertIs(accumulate(None, first)["formats"]["a"]["n"], 4)

    def test_draws_rotate_without_overlap_then_wrap(self):
        pool = [str(i) for i in range(10)]
        self.assertEqual(draw(pool, 0, 4), ["0", "1", "2", "3"])
        self.assertEqual(draw(pool, 1, 4), ["4", "5", "6", "7"])
        self.assertEqual(draw(pool, 2, 4), ["8", "9", "0", "1"])

    def test_dense_has_its_own_shard_and_every_candidate_runs_once(self):
        names = ["dense"] + [f"c{i}" for i in range(32)]
        shards = [shard_candidates(names, s, 17) for s in range(17)]
        self.assertEqual(shards[0], ["dense"])
        self.assertEqual(sorted(sum(shards[1:], [])), sorted(names[1:]))
        self.assertTrue(all(len(s) == 2 for s in shards[1:]))

    def test_padded_flops_equal_dense_when_every_row_is_recomputed(self):
        shape = ModelShape(hidden_size=64, intermediate_size=128, num_heads=4, num_kv_heads=2, num_layers=6, vocab_size=100)
        width, masked = 20, [8, 4]
        full = [{"padded_rows": {"1": width}}] * 2
        policy, dense = padded_flops(shape, full, 1, 4, width, masked)
        self.assertEqual(policy, dense)
        # Depth 3: two layers compute 5 full-depth rows, the other four compute 10 active rows.
        deep = [{"padded_rows": {"1": 5, "3": 10}}] * 2
        policy, dense = padded_flops(shape, deep, 3, 4, width, masked)
        self.assertLess(policy, dense)


class QAccuracyOptimizationTests(unittest.TestCase):
    def test_early_stop_waits_for_half_and_needs_a_clear_failure(self):
        from experiments.dream_qaccuracy_search import should_stop
        dense = [1] * 96
        self.assertFalse(should_stop(dense, [0] * 40, 0.01))        # before half: never
        self.assertTrue(should_stop(dense, [0] * 20 + [1] * 28, 0.01))  # 20 lost of 48
        self.assertFalse(should_stop(dense, [0] * 3 + [1] * 45, 0.01))  # 3 lost of 48

    def test_options_are_fixed_for_a_run(self):
        import tempfile
        from argparse import Namespace
        from pathlib import Path
        from experiments.dream_qaccuracy_search import resolve_options
        config = {"qaccuracy": {"batch_size": 4}}
        args = Namespace(batch_size=None, cap_parent_tests=3, dense_ahead=True, early_stop=True)
        with tempfile.TemporaryDirectory() as out:
            self.assertEqual(resolve_options(args, config, Path(out))["batch_size"], 4)
            with self.assertRaises(ValueError):
                resolve_options(Namespace(batch_size=8, cap_parent_tests=3, dense_ahead=True, early_stop=True), config, Path(out))
            with self.assertRaises(ValueError):
                resolve_options(Namespace(batch_size=None, cap_parent_tests=None, dense_ahead=False, early_stop=True),
                                config, Path(out) / "other")

    def test_capped_parents_are_carried_with_their_totals(self):
        import json
        import tempfile
        from pathlib import Path
        import yaml
        from experiments import dream_qaccuracy_search as q
        config = yaml.safe_load(Path(__file__).parents[1].joinpath(
            "experiments/configs/dream7b_gsm8k_qaccuracy_cs.yaml").read_text())
        config["search"].update(generations=3, population_size=4)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for fmt in config["qaccuracy"]["formats"]:
                (root / fmt["pool"]).write_text("".join(json.dumps({"task_id": f"{fmt['name']}/{i}"}) + "\n" for i in range(40)))
            config["qaccuracy"].update(data_root=str(root), questions_per_format=4)
            out = root / "run"
            options = {"batch_size": 4, "cap_parent_tests": 1, "dense_ahead": False, "early_stop": False}
            q.plan_first(out, config)

            def fake_records(generation):
                plan = json.loads((q.generation_dir(out, generation) / "plan.json").read_text())
                for k, c in enumerate(plan["candidates"]):
                    correct = [1, 1, 1, 1] if c["name"] == q.DENSE or k % 2 else [0, 0, 1, 1]
                    q.save(q.generation_dir(out, generation) / "candidates" / f"{c['name']}.json",
                           {"formats": {f: {"task_ids": ids, "correct": correct} for f, ids in plan["draws"].items()},
                            "policy_flops": 1.0 + k, "dense_flops": 10.0})
                return plan

            fake_records(0)
            q.select(out, config, options, 0)
            plan1 = json.loads((q.generation_dir(out, 1) / "plan.json").read_text())
            population0 = json.loads((q.generation_dir(out, 0) / "summary.json").read_text())["population"]
            # Cap 1: every parent has been tested once, so all are carried and only children run.
            self.assertEqual(sorted(plan1["carried"]), sorted(p["policy_name"] for p in population0))
            self.assertTrue(set(c["name"] for c in plan1["candidates"][1:]).isdisjoint(plan1["carried"]))
            fake_records(1)
            q.select(out, config, options, 1)
            summary1 = json.loads((q.generation_dir(out, 1) / "summary.json").read_text())
            totals = {p["policy_name"]: p["constraints"]["qaccuracy"]["generations_tested"] for p in summary1["population"]}
            self.assertTrue(all(v == 1 for v in totals.values()))
            self.assertEqual(sorted(summary1["carried"]), sorted(plan1["carried"]))


if __name__ == "__main__":
    unittest.main()


class DecodingGeneTests(unittest.TestCase):
    def setUp(self):
        from pathlib import Path
        import yaml
        self.config = yaml.safe_load(Path(__file__).parents[1].joinpath(
            "experiments/configs/dream7b_gsm8k_qaccuracy_cs.yaml").read_text())

    def test_the_dream_config_keeps_decoding_genes_off(self):
        from experiments.dream_qaccuracy_search import settings_of
        settings = settings_of(self.config)
        self.assertEqual((settings.block_lengths, settings.algs), ([0], ["entropy"]))

    def test_open_decoding_genes_wait_for_the_cost_objective(self):
        from experiments.dream_qaccuracy_search import settings_of
        self.config["search"].update(block_lengths=[0, 32], algs=["entropy", "confidence_threshold"],
                                     thresholds=[0.8, 0.9])
        with self.assertRaises(NotImplementedError):
            settings_of(self.config)
