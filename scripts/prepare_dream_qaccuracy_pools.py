"""Freeze the GSM8K question pools for the free-running accuracy search (--optimize_qaccuracy).

Source: GSM8K's train split as released in openai/grade-school-math
(grade_school_math/data/train.jsonl), the file Hugging Face's openai/gsm8k is built from. Task
IDs gsm8k/train/<line> match the earlier manifests, which were built from openai/gsm8k.

The pools exclude every train question used in the earlier Dream data (data_v3_96: search,
calibration and holdout slices) and any question identical to a gsm8k_cot few-shot exemplar.
The rest are shuffled once and split in half: one pool per prompt format, so the two formats
never share a question. Generation g of the search draws positions [96g, 96g + 96) of each pool.

  zero_shot:  "Q: <question>\\nA:" (Dream's official protocol; the chat template is applied at run time)
  eight_shot: the 8 gsm8k_cot exemplars, then "Q: <question>\\nA:" (dLLM-Cache's protocol; BOS at run time)

See ecad-dlm/experiments/QACCURACY_SEARCH.md.
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import yaml  # noqa: E402
from prepare_dream_gsm8k_cot_8shot import TASK, context  # noqa: E402

UNTIL = ["Q:", "</s>", "<|im_end|>"]
SEED = 20261129


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", type=Path, default=Path("/bigtemp/gqs7zr/ecad-dlm/dream_reasoning/raw_gsm8k_openai/train.jsonl"))
    p.add_argument("--used", type=Path, default=Path("/bigtemp/gqs7zr/ecad-dlm/dream_reasoning/data_v3_96"))
    p.add_argument("--output", type=Path, default=Path("/bigtemp/gqs7zr/ecad-dlm/dream_reasoning/data_qaccuracy_v1"))
    a = p.parse_args()
    if a.output.exists():
        raise ValueError("Refusing to overwrite frozen pools")
    rows = [json.loads(line) for line in a.train.read_text().splitlines() if line.strip()]
    if len(rows) != 7473:
        raise ValueError(f"Expected GSM8K's 7,473 train questions, found {len(rows)}")
    task = yaml.safe_load(TASK.read_text())
    prefix = context(task)
    exemplars = {s["question"].strip() for s in task["fewshot_config"]["samples"]}
    used = set()
    for path in sorted(a.used.glob("gsm8k_*.jsonl")):
        used |= {json.loads(line)["task_id"] for line in path.read_text().splitlines() if line.strip()}
    candidates = [i for i, r in enumerate(rows)
                  if f"gsm8k/train/{i}" not in used and r["question"].strip() not in exemplars]
    random.Random(SEED).shuffle(candidates)
    half = len(candidates) // 2
    pools = {"zero_shot": candidates[:half], "eight_shot": candidates[half:2 * half]}
    a.output.mkdir(parents=True)
    hashes = {}
    for name, indices in pools.items():
        out = []
        for i in indices:
            question = rows[i]["question"]
            prompt = f"Q: {question}\nA:"
            out.append({"task_id": f"gsm8k/train/{i}", "dataset": "gsm8k", "source_split": "train",
                        "prompt": prefix + prompt if name == "eight_shot" else prompt, "question": question,
                        "answer": rows[i]["answer"].split("####")[-1].strip(), "until": UNTIL, "gen_length": 256,
                        "num_fewshot": 8 if name == "eight_shot" else 0})
        path = a.output / f"{name}_pool.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in out))
        hashes[name] = sha(path)
    manifest = {"seed": SEED, "counts": {k: len(v) for k, v in pools.items()}, "sha256": hashes,
                "source": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl",
                "source_sha256": sha(a.train), "excluded_used_train_ids": len(used),
                "fewshot_task": str(TASK.relative_to(ROOT)), "fewshot_task_sha256": sha(TASK)}
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest["counts"]), "excluded", len(used))


if __name__ == "__main__":
    main()
