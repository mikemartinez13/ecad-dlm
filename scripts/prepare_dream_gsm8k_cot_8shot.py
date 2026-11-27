"""Freeze 8-shot gsm8k_cot copies of the GSM8K audit splits (the dLLM-Cache protocol).

Each prompt is lm-eval's gsm8k_cot context: the task's eight fixed chain-of-thought
exemplars (sampler first_n) as "Q: <question>\\nA: <target>\\n\\n", then the test
question's unchanged zero-shot prompt "Q: <question>\\nA:". The exemplars are read from
Dream's copy of the task, Dream/eval_instruct/lm_eval/tasks/gsm8k/gsm8k-cot.yaml. Task
IDs, answers, stop strings and lengths are the parent's, so results pair by question with
the zero-shot audit. See DREAM_REASONING.md, "8-shot literature protocol".
"""
import argparse
import hashlib
import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / 'Dream/eval_instruct/lm_eval/tasks/gsm8k/gsm8k-cot.yaml'
SPLITS = ('gsm8k_test', 'gsm8k_timing')


def context(task):
    """The few-shot prefix built by lm-eval's ContextSampler.get_context for this task."""
    fewshot = task['fewshot_config']
    if fewshot['sampler'] != 'first_n' or task['num_fewshot'] != 8 or len(fewshot['samples']) != 8:
        raise ValueError('Unexpected gsm8k_cot few-shot configuration')
    # Task defaults (lm_eval/api/task.py TaskConfig); gsm8k-cot.yaml sets neither.
    target_delimiter = task.get('target_delimiter', ' ')
    fewshot_delimiter = task.get('fewshot_delimiter', '\n\n')
    if task['doc_to_text'] != 'Q: {{question}}\nA:':
        raise ValueError('Unexpected gsm8k_cot doc_to_text')
    return ''.join(f"Q: {s['question']}\nA:{target_delimiter}{s['target']}{fewshot_delimiter}"
                   for s in fewshot['samples'])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source', type=Path, default=Path('/bigtemp/gqs7zr/ecad-dlm/dream_reasoning/data_v3_96'))
    p.add_argument('--output', type=Path, default=Path('/bigtemp/gqs7zr/ecad-dlm/dream_reasoning/data_v3_gsm8k_cot_8shot'))
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('Refusing to overwrite frozen manifests')
    task = yaml.safe_load(TASK.read_text())
    prefix = context(task)
    parent = json.loads((a.source / 'manifest.json').read_text())
    sets = {}
    for name in SPLITS:
        path = a.source / f'{name}.jsonl'
        if hashlib.sha256(path.read_bytes()).hexdigest() != parent['sha256'][name]:
            raise ValueError(f'{path} does not match its manifest')
        rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        for row in rows:
            if row['dataset'] != 'gsm8k' or row['prompt'] != f"Q: {row['question']}\nA:":
                raise ValueError(f"Unexpected zero-shot prompt: {row['task_id']}")
            if row['until'] != task['generation_kwargs']['until']:
                raise ValueError(f"Stop strings differ from gsm8k_cot: {row['task_id']}")
        sets[name] = [{**row, 'prompt': prefix + row['prompt'], 'num_fewshot': 8} for row in rows]
    a.output.mkdir(parents=True)
    hashes = {}
    for name, rows in sets.items():
        path = a.output / f'{name}.jsonl'
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    meta = {key: parent[key] for key in ('seed', 'dataset_revisions', 'dream_commit')}
    meta.update({'sha256': hashes, 'counts': {k: len(v) for k, v in sets.items()},
        'parent_manifest_sha256': hashlib.sha256((a.source / 'manifest.json').read_bytes()).hexdigest(),
        'fewshot_task': str(TASK.relative_to(ROOT)),
        'fewshot_task_sha256': hashlib.sha256(TASK.read_bytes()).hexdigest(),
        'protocol': "dLLM-Cache scripts/run_Dream_gsm8k_Instruct.sh: lm-eval gsm8k_cot, 8-shot "
                    "(first_n), no chat template; the adapter adds BOS (prompt_format: bos)"})
    (a.output / 'manifest.json').write_text(json.dumps(meta, indent=2))
    print(json.dumps({'counts': meta['counts'], 'prefix_characters': len(prefix)}, indent=2))


if __name__ == '__main__':
    main()
