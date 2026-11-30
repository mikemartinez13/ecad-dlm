"""Free-running accuracy search for Dream (--optimize_qaccuracy). Design: QACCURACY_SEARCH.md.

Every candidate generates free-running on a fresh draw of questions per prompt format, paired
with dense on the same draw. A candidate is infeasible on a format if it is worse than dense by
more than a margin, by a one-sided non-inferiority test on its paired counts. The objective is
padded FLOPs, from the free run's own row counts. NSGA-II constrained domination is unchanged.
Parents are re-tested on every new draw and their counts accumulate.

One generation is three kinds of job (scripts/slurm/submit_dream_qaccuracy_cs.sh):
  --plan     (CPU) write the generation's candidates and question draw; for generation 0 only
  --shard i  (GPU array) free-run the candidates assigned to shard i; shard 0 is dense
  --select   (CPU) accumulate counts, select the population, and plan the next generation
All three read and write under <output>/qsearch/generation_NNN/ and are safe to rerun.

Engineering optimizations (opt-in; fixed for a run, recorded in qsearch/options.json):
  --batch_size N        requests per batch for dense and candidates alike (default: the config's)
  --cap_parent_tests N  test a policy in at most N generations, counting its first (1 = never
                        re-test parents); after that it keeps its totals
  --dense_ahead         dense runs for every generation's draw before the search (its own array),
                        so each generation waits only for the candidates
  --early_stop          stop a candidate once its partial counts already fail the non-inferiority
                        test at a stricter level (needs --dense_ahead)
"""
from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any

from dlm_kv_policy.kv_policy_experiment_config import KVPolicyNSGA2SearchConfig
from evolution.nsga2_kv_policy_search import (EvaluatedKVPolicy, KVRefreshPolicyGenome as Genome,
                                              _random_genome, environmental_selection, offspring_population)
from utils.results_io import save

DENSE = "dense"
# Early stopping uses a stricter one-sided level than the feasibility test (1% vs 5%), because
# checking after every batch inflates false stops; and it waits for half of a format's questions.
EARLY_STOP_Z, EARLY_STOP_FRACTION = 2.326, 0.5


# ---------------------------------------------------------------- statistics (CPU, tested)

def violation(counts: dict[str, dict[str, int]], margin: float, z: float) -> float:
    """Non-inferiority shortfall summed over formats; 0 means feasible on every format.

    counts[format] has lost (dense right, policy wrong), gained (the reverse) and n. A format is
    infeasible when net loss exceeds margin*n by more than z*sqrt(lost + gained).
    """
    total = 0.0
    for c in counts.values():
        if c["n"]:
            excess = c["lost"] - c["gained"] - margin * c["n"] - z * math.sqrt(c["lost"] + c["gained"])
            total += max(0.0, excess) / c["n"]
    return total


def accumulate(previous: dict[str, Any] | None, current: dict[str, Any]) -> dict[str, Any]:
    """Add this generation's paired counts and FLOPs to a parent's earlier totals."""
    if previous is None:
        return json.loads(json.dumps(current))
    out = {"formats": {}, "policy_flops": previous["policy_flops"] + current["policy_flops"],
           "dense_flops": previous["dense_flops"] + current["dense_flops"],
           "generations_tested": previous["generations_tested"] + current["generations_tested"]}
    for name in set(previous["formats"]) | set(current["formats"]):
        a, b = previous["formats"].get(name, {}), current["formats"].get(name, {})
        out["formats"][name] = {k: a.get(k, 0) + b.get(k, 0) for k in ("lost", "gained", "n", "correct", "dense_correct")}
    return out


def paired_counts(dense: list[int], policy: list[int]) -> dict[str, int]:
    if len(dense) != len(policy):
        raise ValueError("Paired counts need the same questions")
    return {"lost": sum(d and not p for d, p in zip(dense, policy)), "gained": sum(p and not d for d, p in zip(dense, policy)),
            "n": len(dense), "correct": sum(policy), "dense_correct": sum(dense)}


def should_stop(dense: list[int], partial: list[int], margin: float) -> bool:
    """Early stopping: after half the format's questions, partial counts fail at the stricter level."""
    if len(partial) < EARLY_STOP_FRACTION * len(dense):
        return False
    counts = paired_counts(dense[:len(partial)], partial)
    return violation({"f": counts}, margin, EARLY_STOP_Z) > 0


def draw(pool_ids: list[str], generation: int, size: int) -> list[str]:
    """Positions [size*g, size*g + size) of the frozen, pre-shuffled pool, wrapping if exhausted."""
    start = (generation * size) % len(pool_ids)
    return [pool_ids[(start + k) % len(pool_ids)] for k in range(size)]


def shard_candidates(names: list[str], shard: int, shards: int) -> list[str]:
    """Shard 0 runs dense alone; the other candidates go round-robin over shards 1..shards-1."""
    if shards < 2:
        raise ValueError("Need at least two shards: dense, and the candidates")
    if shard == 0:
        return [DENSE]
    others = [n for n in names if n != DENSE]
    return others[shard - 1::shards - 1]


def padded_flops(shape, rows: list[dict], depth: int, batch: int, width: int, masked: list[int]) -> tuple[float, float]:
    """Policy and dense FLOPs of one padded batch, from the batched backend's per-step row record.

    As the proxy search's padded_cost: every request pays the batch's largest row count per layer.
    Layers below the depth boundary compute the full-depth rows; layers from it compute every
    active row. Both sides pay the LM head for the step's masked rows.
    """
    from utils.compute_cost import layer_flops, lm_head_flops
    one = layer_flops(shape, 1, width)
    policy = dense = 0.0
    for row, masked_rows in zip(rows, masked, strict=True):
        full = row["padded_rows"].get("1", 0)
        active = row["padded_rows"].get(str(depth), full) if depth > 1 else full
        head = lm_head_flops(shape, masked_rows)
        policy += batch * (((depth - 1) * full + (shape.num_layers - depth + 1) * active) * one + head)
        dense += batch * (shape.num_layers * width * one + head)
    return policy, dense


# ---------------------------------------------------------------- files and options

def generation_dir(output: Path, generation: int) -> Path:
    return output / "qsearch" / f"generation_{generation:03d}"


def settings_of(config: dict) -> KVPolicyNSGA2SearchConfig:
    settings = KVPolicyNSGA2SearchConfig(**{**config["search"], "quality_objective": "constrained_qaccuracy_flops"})
    settings.validate()
    if set(settings.block_lengths) != {0}:
        # padded_flops charges dense's fixed 256-step schedule; a block policy that finishes in fewer
        # forwards must be charged for the forwards it ran (deferred, 2026-11-30).
        raise NotImplementedError("Decoding genes (block_lengths) are open, but the cost objective does not "
                                  "yet count forwards; keep block_lengths at [0] until it does")
    return settings


def resolve_options(args, config: dict, output: Path) -> dict[str, Any]:
    """This run's engineering optimizations: the same for every job of a run, or an error."""
    options = {"batch_size": int(args.batch_size or config["qaccuracy"]["batch_size"]),
               "cap_parent_tests": args.cap_parent_tests, "dense_ahead": bool(args.dense_ahead),
               "early_stop": bool(args.early_stop)}
    if options["early_stop"] and not options["dense_ahead"]:
        raise ValueError("--early_stop compares candidates with dense as they run; it needs --dense_ahead")
    if options["cap_parent_tests"] is not None and options["cap_parent_tests"] < 1:
        raise ValueError("--cap_parent_tests must be positive")
    path = output / "qsearch" / "options.json"
    if path.exists():
        recorded = json.loads(path.read_text())
        if recorded != options:
            raise ValueError(f"This run uses {recorded}; got {options}. Pass the same options to every job.")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(options, indent=2))
        temporary.replace(path)
    return options


def pools(config: dict) -> dict[str, list[dict]]:
    root = Path(config["qaccuracy"]["data_root"])
    out = {}
    for fmt in config["qaccuracy"]["formats"]:
        out[fmt["name"]] = [json.loads(line) for line in (root / fmt["pool"]).read_text().splitlines() if line.strip()]
    return out


def generation_draws(config: dict, generation: int) -> dict[str, list[str]]:
    size = int(config["qaccuracy"]["questions_per_format"])
    return {name: draw([t["task_id"] for t in tasks], generation, size) for name, tasks in pools(config).items()}


def write_plan(output: Path, config: dict, generation: int, genomes: list[Genome], parents: list[str],
               carried: list[str]) -> None:
    plan = {"generation": generation, "parents": parents, "carried": carried,
            "candidates": [{"name": DENSE, "genome": None}] + [{"name": g.name, "genome": g.to_dict()} for g in genomes],
            "draws": generation_draws(config, generation)}
    save(generation_dir(output, generation) / "plan.json", plan)


def initial_genomes(config: dict, settings: KVPolicyNSGA2SearchConfig) -> list[Genome]:
    from experiments.dream_reasoning import PANEL
    genomes = [PANEL[k] for k in ("dkv8", "depth22", "combined", "aggressive")]
    for item in config.get("initial_genomes", []):
        genome = Genome.from_dict(item)
        if genome not in genomes:
            genomes.append(genome)
    rng = random.Random(settings.seed)
    while len(genomes) < settings.population_size:
        item = _random_genome(settings, rng)
        if item not in genomes:
            genomes.append(item)
    return genomes


def plan_first(output: Path, config: dict) -> None:
    mode = output / "search_mode.json"
    if mode.exists() and json.loads(mode.read_text())["mode"] != "qaccuracy":
        raise ValueError(f"{output} holds a {json.loads(mode.read_text())['mode']} search")
    save(mode, {"mode": "qaccuracy"})
    if not (generation_dir(output, 0) / "plan.json").exists():
        write_plan(output, config, 0, initial_genomes(config, settings_of(config)), parents=[], carried=[])


# ---------------------------------------------------------------- GPU shard

def evaluate_shard(output: Path, config: dict, options: dict, generation: int, shard: int, shards: int) -> None:
    import torch
    from dlm_kv_policy.block_decoding import generate_blocks
    from dlm_kv_policy.diffucoder_denoising_sampler import DiffuCoderDenoisingSampler, commit_schedule
    from language_models.dream_adapter import DreamAdapter
    from language_models.reasoning_tasks import score_response
    from utils.compute_cost import ModelShape

    directory = generation_dir(output, generation)
    draws = generation_draws(config, generation)
    if shard == 0:  # dense needs only the draw, so with --dense_ahead it runs before the plan exists
        genomes = {DENSE: None}
    else:
        plan = json.loads((directory / "plan.json").read_text())
        if plan["draws"] != draws:
            raise ValueError("The plan's draw differs from the pools' draw for this generation")
        genomes = {c["name"]: (Genome.from_dict(c["genome"]) if c["genome"] else None) for c in plan["candidates"]}
    mine = [n for n in shard_candidates(list(genomes), shard, shards)
            if not (directory / "candidates" / f"{n}.json").exists()]
    if not mine:
        print(f"shard {shard}: nothing to do", flush=True)
        return
    dense_record = None
    if options["early_stop"] and shard:
        path = directory / "candidates" / f"{DENSE}.json"
        if not path.exists():
            raise RuntimeError("--early_stop needs dense's record first (--dense_ahead)")
        dense_record = json.loads(path.read_text())["formats"]
    q = config["qaccuracy"]
    margin = float(q.get("margin", 0.01))
    batch = options["batch_size"]
    by_id = {name: {t["task_id"]: t for t in tasks} for name, tasks in pools(config).items()}
    adapter = DreamAdapter(config["model_path"])
    shape = ModelShape.from_model(adapter.model)
    for name in mine:
        genome, started, record = genomes[name], perf_counter(), {"name": name, "formats": {}}
        policy_total = dense_total = 0.0
        stopped = None
        for index, fmt in enumerate(q["formats"]):
            if stopped:
                record["formats"][fmt["name"]] = {"task_ids": [], "correct": []}
                continue
            adapter.prompt_format = fmt["prompt_format"]
            tasks = [by_id[fmt["name"]][i] for i in draws[fmt["name"]]]
            # The same order and grouping for every candidate, so every batch is paired with dense's.
            tasks.sort(key=lambda t: (len(adapter.tokenizer.encode(t["prompt"])), t["task_id"]))
            length = tasks[0]["gen_length"]
            generation_settings = SimpleNamespace(steps=length, gen_length=length, temperature=fmt["temperature"],
                                                  top_p=fmt["top_p"], top_k=None, algorithm="entropy",
                                                  algorithm_temperature=0.0, ear_top_k=None, eps=1e-3)
            schedule = commit_schedule(torch.linspace(1, generation_settings.eps, length + 1), length)
            masked = [length - sum(schedule[:s]) for s in range(length)]
            ids_out, correct = [], []
            for b in range(0, len(tasks), batch):
                real = tasks[b:b + batch]
                group = real + [real[-1]] * (batch - len(real))
                ids, mask = adapter.prepare([t["prompt"] for t in group])
                seed = int(config["seed"]) + 100_000 * generation + 1_000 * index + b // batch
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                if genome is None:
                    result = adapter.generate(ids, mask, generation_settings)
                else:
                    backend = adapter.backend(genome, generation_settings)
                    if genome.blocks:
                        # Fast-dLLM block decoding with the format's own proposals (dlm_kv_policy/block_decoding.py).
                        result = generate_blocks(backend, ids, mask, length, block_length=genome.block_length,
                                                 alg=genome.alg, threshold=genome.threshold,
                                                 temperature=fmt["temperature"], top_p=fmt["top_p"],
                                                 collect_diagnostics=True)
                    else:
                        result = DiffuCoderDenoisingSampler(backend).generate(
                            ids, attention_mask=mask, collect_diagnostics=True, **adapter.settings(generation_settings))
                    policy, dense = padded_flops(shape, result.diagnostics["rows"], genome.refresh_depth, batch,
                                                 ids.shape[1] + length, masked)
                    policy_total, dense_total = policy_total + policy, dense_total + dense
                tokens = result.sequences[:, ids.shape[1]:].tolist()
                for k, task in enumerate(real):
                    ids_out.append(task["task_id"])
                    correct.append(score_response(task, adapter.response(tokens[k], task["until"]))["flexible_extract"])
                del result
                if dense_record is not None:
                    reference = dense_record[fmt["name"]]
                    if reference["task_ids"][:len(ids_out)] != ids_out:
                        raise ValueError("Dense ran these questions in a different order")
                    if should_stop(reference["correct"], correct, margin):
                        stopped = {"format": fmt["name"], "after_questions": len(correct)}
                        break
            record["formats"][fmt["name"]] = {"task_ids": ids_out, "correct": correct}
        record.update(policy_flops=policy_total, dense_flops=dense_total, seconds=perf_counter() - started,
                      gpu=torch.cuda.get_device_name(), shard=shard, batch_size=batch, stopped_early=stopped)
        save(directory / "candidates" / f"{name}.json", record)
        summary = {f: f"{sum(v['correct'])}/{len(v['correct'])}" for f, v in record["formats"].items()}
        note = f", stopped early on {stopped['format']}" if stopped else ""
        print(f"shard {shard}: {name} correct {summary} in {record['seconds'] / 60:.1f} min{note}", flush=True)
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- CPU selection

def select(output: Path, config: dict, options: dict, generation: int) -> None:
    settings = settings_of(config)
    q = config["qaccuracy"]
    margin, z = float(q.get("margin", 0.01)), float(q.get("z", 1.645))
    directory = generation_dir(output, generation)
    plan = json.loads((directory / "plan.json").read_text())
    missing = [c["name"] for c in plan["candidates"] if not (directory / "candidates" / f"{c['name']}.json").exists()]
    if missing:
        raise RuntimeError(f"Generation {generation}: {len(missing)} candidates not evaluated: {missing[:5]}")
    records = {c["name"]: json.loads((directory / "candidates" / f"{c['name']}.json").read_text()) for c in plan["candidates"]}
    dense = records[DENSE]["formats"]
    previous_population, seen = [], set()
    if generation:
        old = json.loads((generation_dir(output, generation - 1) / "summary.json").read_text())
        previous_population = [EvaluatedKVPolicy.from_dict(r) for r in old["population"]]
        seen = {Genome.from_dict(r) for r in old["seen"]}
    earlier = {p.genome.name: p.constraints["qaccuracy"] for p in previous_population}
    evaluated = []
    for candidate in plan["candidates"][1:]:
        rec = records[candidate["name"]]
        formats = {}
        for name, values in rec["formats"].items():
            # An early-stopped candidate ran a prefix of dense's questions, in dense's order.
            reference = dense[name]["task_ids"][:len(values["task_ids"])]
            if values["task_ids"] != reference:
                raise ValueError(f"{candidate['name']} and dense ran different questions on {name}")
            formats[name] = paired_counts(dense[name]["correct"][:len(values["correct"])], values["correct"])
        current = {"formats": formats, "policy_flops": rec["policy_flops"], "dense_flops": rec["dense_flops"],
                   "generations_tested": 1, "stopped_early": rec.get("stopped_early")}
        totals = accumulate(earlier.get(candidate["name"]), current)
        cost = totals["policy_flops"] / totals["dense_flops"] if totals["dense_flops"] else 1.0
        n = sum(c["n"] for c in totals["formats"].values())
        net = sum(c["lost"] - c["gained"] for c in totals["formats"].values()) / n if n else 0.0
        evaluated.append(EvaluatedKVPolicy(Genome.from_dict(candidate["genome"]), net, cost, cost=cost,
                                           violation=violation(totals["formats"], margin, z),
                                           constraints={"qaccuracy": totals, "this_generation": current}))
    # Parents past --cap_parent_tests were not re-run; they keep their totals.
    carried = [p for p in previous_population if p.genome.name in set(plan.get("carried", []))]
    population = environmental_selection(evaluated + carried, settings.population_size)
    seen.update(Genome.from_dict(c["genome"]) for c in plan["candidates"][1:])
    save(directory / "summary.json", {"generation": generation, "evaluated": [e.to_dict() for e in evaluated],
         "carried": [p.genome.name for p in carried], "population": [p.to_dict() for p in population],
         "seen": [g.to_dict() for g in sorted(seen, key=lambda g: g.name)], "options": options,
         "dense_correct": {f: sum(v["correct"]) for f, v in dense.items()}, "margin": margin, "z": z})
    ranked = sorted(population, key=lambda p: (p.violation, p.cost))
    feasible = [p for p in ranked if p.violation <= 0]
    save(directory / "feasible_survivors.json", [p.to_dict() for p in feasible])
    stopped = sum(1 for e in evaluated if e.constraints["this_generation"]["stopped_early"])
    print(f"generation {generation}: {len(feasible)}/{len(population)} feasible survivors; "
          f"{len(evaluated)} evaluated ({stopped} stopped early), {len(carried)} carried", flush=True)
    for p in ranked[:5]:
        f = p.constraints["qaccuracy"]["formats"]
        counts = ", ".join(f"{k} −{c['lost']}/+{c['gained']} of {c['n']}" for k, c in f.items())
        print(f"  {1 / p.cost:.2f}x predicted, violation {p.violation:.4f}: {counts}  {p.genome.name}", flush=True)
    save(output / "qsearch" / "best_so_far.json", [p.to_dict() for p in ranked[:config.get("audit_top", 3)]])
    if generation + 1 < settings.generations:
        cap = options["cap_parent_tests"]
        retest = [p for p in population if cap is None or p.constraints["qaccuracy"]["generations_tested"] < cap]
        keep = [p for p in population if p not in retest]
        children = offspring_population(population, settings, generation + 1, forbidden=seen)
        write_plan(output, config, generation + 1, [p.genome for p in retest] + children,
                   parents=[p.genome.name for p in population], carried=[p.genome.name for p in keep])
    else:
        save(output / "qsearch" / "finalists.json", [p.to_dict() for p in ranked[:config.get("audit_top", 3)]])


def run(args, config: dict) -> None:
    if "qaccuracy" not in config:
        raise ValueError("This config has no qaccuracy section; pass --optimize_proxy for the teacher-forced search")
    if sum(map(bool, (args.plan, args.select, args.shard is not None))) != 1:
        raise ValueError("--optimize_qaccuracy needs exactly one of --plan, --shard, --select")
    options = resolve_options(args, config, args.output)
    if args.plan:
        plan_first(args.output, config)
    elif args.select:
        select(args.output, config, options, args.generation)
    else:
        evaluate_shard(args.output, config, options, args.generation, args.shard, args.shards)
