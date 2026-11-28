"""Combine completed Slurm pilot outputs and check that every reference arm used identical prompts."""
import argparse
import json
from pathlib import Path


def summarize(directories):
    checks = None
    reference = {}
    prompt_ids = {}
    missing = []
    for directory in directories:
        if (directory / "checks.json").is_file():
            checks = json.loads((directory / "checks.json").read_text())
        elif (directory / "reference.json").is_file():
            row = json.loads((directory / "reference.json").read_text())
            samples, = (directory / "eval").rglob("samples_gsm8k_*.jsonl")
            documents = [json.loads(line) for line in samples.read_text().splitlines()]
            prompt_ids[row["arm"]] = [(r["doc_id"], r["prompt_hash"]) for r in documents]
            reference[row["arm"]] = row
        else:
            missing.append(str(directory))
    complete = checks is not None and set(reference) == {"dense", "parallel", "prefix_parallel", "dual_parallel"}
    if reference and "dense" in reference:
        dense = reference["dense"]
        for arm, row in reference.items():
            if prompt_ids[arm] != prompt_ids["dense"]:
                raise ValueError(f"{arm} used different prompts from dense")
            row["wall_time_speedup"] = dense["seconds"] / row["seconds"]
            row["token_throughput_ratio"] = row["tokens_per_second"] / dense["tokens_per_second"]
    return dict(passed=complete and not missing, instruct_checks=checks, reference=reference,
                missing_results=missing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args()
    report = summarize(args.directories)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)
