# Dream commit-rule pilot

The pilot uses the existing ECAD environment and checkpoint code for Dream-Instruct. The decoder in `decoder.py` accepts a `DecodePolicy` and a batched backend that returns shifted mask logits. Its default, `fixed_count`, delegates to the production entropy sampler. The full-canvas `probability_cutoff` branch commits all eligible proposals at or above the cutoff with one best-eligible fallback per unfinished request. A finished request becomes a no-op until its batch completes. Both rules support greedy proposals or the existing temperature 0.1, top-p 0.9 sampled proposals. Score comparisons use the checkpoint's probability of the proposed token. This pilot selects settings explicitly and evaluates completed canvases.

## Instruct verification

From the repository root, run the CPU regression checks and submit the real checkpoint checks.

```bash
PYTHONPATH=ecad-dlm /u/gqs7zr/.conda/envs/ecad-dlm/bin/python -m unittest -v experiments.dream_commit_pilot.test_decoder
bash scripts/slurm/submit_dream_commit_pilot.sh verify
```

The GPU job checks an inclusive cutoff, fallback, empty eligibility, a left-padded two-request batch, monotonic commits, termination, and fixed-count trajectory equality against the ECAD adapter under both proposal modes. The resulting `checks.json` records per-request commits by forward. These checks exercise behavior on short prompts. Their timings and generated texts are unsuitable for estimating benchmark accuracy or speedup.

## Dream-Base reference

Fast-dLLM v1 is pinned at `a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b` under the root `Fast-dLLM/` gitlink. The launcher freezes the upstream Dream source, license, and pilot scripts with each job. It runs the authors' actual evaluator and samplers on one A100 80GB with greedy proposals, the GSM8K five-shot task, a 256-token canvas, and batch size one. The parallel arms use a cutoff of 0.9. Its uncached candidate budget and its cached block decoding are preserved.

The evaluator uses a virtual environment inheriting ECAD's installed PyTorch. To prepare a fresh pilot environment on the CS cluster, run from the repository root:

```bash
envdir="$PWD/results/job-outputs/dream-pilot-env"
mkdir -p "$envdir/gsm8k"
/u/gqs7zr/.conda/envs/ecad-dlm/bin/python -m venv --system-site-packages "$envdir/.venv"
"$envdir/.venv/bin/python" -m pip install lm_eval==0.4.8 transformers==4.49.0 accelerate==0.34.2 datasets==3.6.0
for split in train test; do
    curl -fLsS --retry 3 "https://huggingface.co/datasets/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/${split}-00000-of-00001.parquet" -o "$envdir/gsm8k/$split.parquet"
done
```

Use the same question limit for all arms. Each job writes its actual task YAML, upstream log, model and source revisions, per-question samples, and a summary under `results/job-outputs/`. The YAML points the stock harness task at local copies of its train and test splits. Timing uses upstream's generation-loop seconds and generated non-EOS tokens per second. Any speed ratio should use the dense arm with the same question limit. The smoke run uses eight questions. A full reference accepts `full` in place of `8`.

```bash
for arm in dense parallel prefix_parallel dual_parallel; do
    bash scripts/slurm/submit_dream_commit_pilot.sh "$arm" 8
done
```
