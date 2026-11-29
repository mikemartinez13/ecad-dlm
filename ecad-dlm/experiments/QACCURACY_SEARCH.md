# Free-running accuracy search (`--optimize_qaccuracy`): design

Status: implemented for Dream, 2026-11-29 (`experiments/dream_qaccuracy_search.py`); DiffuCoder and
BigCodeBench follow after the first Dream run.

## Running it

    python scripts/prepare_dream_qaccuracy_pools.py      # once: frozen GSM8K train pools, 3,625 per format
    scripts/slurm/submit_dream_qaccuracy_cs.sh ecad-dlm/experiments/configs/dream7b_gsm8k_qaccuracy_cs.yaml RUN \
        [--batch_size N] [--cap_parent_tests N] [--dense_ahead] [--early_stop]

`--optimize_qaccuracy` is the default search mode of `experiments.dream_reasoning`; `--optimize_proxy`
runs the teacher-forced search, and the earlier launchers now pass it. Each run is a Slurm chain: a
CPU plan, then per generation a GPU shard array (shard 0 is dense) and a CPU selection. The
engineering optimizations are opt-in and fixed for a run (`qsearch/options.json`):

| Option | Effect |
| --- | --- |
| `--batch_size N` | Requests per batch for dense and candidates alike (config default 4, for 20 GB GPUs) |
| `--cap_parent_tests N` | A policy is tested in at most N generations, counting its first (1 = parents are never re-tested), then keeps its accumulated counts |
| `--dense_ahead` | Dense runs for every generation's draw first, in its own array; generations wait only for candidates |
| `--early_stop` | After half of a format's questions, a candidate whose counts already fail the test at the 1% level stops and is infeasible (needs `--dense_ahead`) |

Measured cost for comparison: the proxy search (`dream_gsm8k_shared_96_v4`) took 93 minutes per
generation on one A100 80GB for 16 candidates on 96 zero-shot questions, about 3.6 A100-seconds per
candidate-question; free-running a cached candidate costs about 4 (zero-shot) to 6 (8-shot).

## Why

The searches so far judged quality by teacher-forced EAR. On Dream's GSM8K search, the selected
policy (searched #3) passed both EAR floors on 8-shot prompts but lost 12.7 points of accuracy there
(5.79x faster). dkv8, which holds its accuracy on 8-shot (−2.5, CI ±5), had *lower* 8-shot EAR
than searched #3. Teacher-forced EAR measures whether next-token distributions match at the
positions dense commits. It cannot see a policy that commits other positions, or that reaches the
right answer by a different path. Answer coverage did see the shift (0.993 → 0.970) and is now a
floor in the proxy search (commit 1b20fdc). Still, no teacher-forced signal has been shown to track
accuracy.

ECAD (Aggarwal et al., arXiv 2506.15682) avoids teacher forcing altogether. Every candidate
generates 1,000 images (100 prompts × 10 seeds), which ImageReward scores. ECAD needs a learned
judge because images have no correct answer. Our tasks do: GSM8K answers and unit tests are exact
and cheap to check. As in ECAD, the cost is generation, which this design parallelizes.

## Two modes

| Flag | Quality signal | Status |
| --- | --- | --- |
| `--optimize_qaccuracy` (default) | Free-running accuracy, paired against dense on the same questions | New |
| `--optimize_proxy` | Teacher-forced floors: EAR lower 95% bound, tail EAR, answer coverage ≥ 0.99 | Existing (coverage added in 1b20fdc), kept for reproducibility |

The flags are mutually exclusive. In both modes NSGA-II's constrained domination is unchanged: cost
is the objective, quality is the constraint. Only the constraint's measurement differs. There is no
teacher-forced screen in `--optimize_qaccuracy`; every candidate free-runs. Parallel decoding genes,
when added, are available only in `--optimize_qaccuracy` (EAR cannot score commit counts).

## Prompt formats: why two, and which

A "shot" is a worked example placed in the prompt before the real question. The model does not
learn from it; it imitates its format and reasoning. Shot counts in the literature differ because
of base vs. instruct models (base models need examples to know the answer format) and because each
benchmark kept the convention of the paper that popularized it. What changes for caching is prompt
length, and that is where the failure appeared.

Evaluation protocols in the work we compare against (read from the upstream scripts and papers):

| Source | Model | GSM8K | MATH | HumanEval | MBPP | Cache setting |
| --- | --- | --- | --- | --- | --- | --- |
| Dream official eval (`Dream/eval_instruct/eval.sh`) | Dream-Instruct | 0-shot `gsm8k_cot`, chat, 256 tok, T 0.1 | 0-shot, 512 | 0-shot, 768 | 0-shot, 1024 | — |
| dLLM-Cache (`dLLM-cache/scripts/run_Dream_*_Instruct.sh`) | Dream-Instruct | 8-shot `gsm8k_cot`, no chat, 256 | 4-shot | 0-shot | 3-shot | Tuned per task (prompt/gen interval: GSM8K 25/2, MATH 50/1, HumanEval 50/1, MBPP 10/8) |
| dKV-Cache (arXiv 2505.15781, Table 2) | Dream-Base | 8-shot | — | 0-shot | 3-shot | Refresh 4 for all Dream tasks |
| Fast-dLLM (arXiv 2505.22618, Table 2; `Fast-dLLM/v1/dream/`) | Dream-Base | 5-shot | 4-shot | 0-shot | 3-shot | Threshold 0.9 for all tasks |

The search uses two formats per model: the model's own zero-shot protocol (short prompts), and the
caching literature's few-shot protocol (long prompts). Intermediate shot counts are held out and
used to test generalization.

| | Dream-v0-Instruct-7B | DiffuCoder-7B-cpGRPO |
| --- | --- | --- |
| Short format | GSM8K 0-shot, chat template, T 0.1, top-p 0.9 (Dream's official protocol) | 0-shot, chat template with system prompt, greedy (our DiffuCoder protocol so far; check against the DiffuCoder paper before writing it up) |
| Long format | GSM8K 8-shot `gsm8k_cot`, BOS, no chat, T 0.2, top-p 0.95 (dLLM-Cache) | MBPP 3-shot (dLLM-Cache, dKV-Cache, Fast-dLLM) |
| Prompt length | about 60 vs about 770 tokens | about 100–250 vs about 450–600 tokens (to measure) |
| Generation length | 256 | 256 |

Each format keeps its own protocol's sampling settings, so a search result maps directly onto how
that protocol is audited.

## Question pools and rotation

Every generation draws a fresh set of 96 questions per format (192 per generation). All candidates
in that generation, parents and offspring, run on the same draw, so every comparison with dense is
paired. Dense runs once over the whole pool before the search, on the search's GPU type, with a
fixed seed per question. Candidates use the same per-question seeds.

| | Dream | DiffuCoder |
| --- | --- | --- |
| Pool source | GSM8K train (7,473); test set untouched | Original MBPP tasks not in EvalPlus MBPP+ (596; three `assert` tests each), excluding the few-shot exemplar tasks |
| Pool size | About 1,000 per format, different questions per format | About 296 per format if split; repeats every about 3 generations (see open questions) |
| Audit sets (never drawn) | GSM8K test (1,319) | HumanEval+ (164), MBPP+ (378), EvalPlus base and plus tests |

Within a generation, questions are drawn without replacement. Across generations, questions may
recur, which is harmless because nothing trains on them. The audit sets are used only for finalists.

## Feasibility: a non-inferiority test per format

For each format f, a candidate accumulates paired counts against dense: `lost_f` (dense right, policy
wrong), `gained_f` (the reverse) and `n_f`. With net loss `L_f = lost_f − gained_f` and discordant
count `D_f = lost_f + gained_f`, the policy is infeasible on f if

    L_f − δ·n_f > z·sqrt(D_f),   with δ = 0.01 (a 1-point margin) and z = 1.645 (one-sided 5%).

This is a non-inferiority version of McNemar's test: "is the policy worse than dense by more than 1
point, at 5% significance?" The constraint violation passed to NSGA-II is the excess,
`max(0, L_f − δ·n_f − z·sqrt(D_f)) / n_f`, summed over both formats. A policy must hold on each
format separately, so a short-prompt success cannot hide a long-prompt failure (searched #3's −12.7
on 8-shot would be −3 averaged with four formats).

The rule is calibrated by sample size. Near-lossless policies differ from dense on about 12% of
questions (dKV-Cache: 153 of 1,319; dLLM-Cache: 194 of 1,319). At n = 96 a lossless policy (about
11 discordant questions) is falsely rejected about 3% of the time per format. A policy like searched
#3 (about 17 lost and 5 gained per 96) is rejected about 75% of the time in a single generation. If
it survives, it becomes a parent and is re-tested, and with 192 accumulated questions it is rejected
about 95% of the time. As a parent's n grows, the test tightens toward the 1-point margin.

**Parents are re-tested every generation.** Each generation evaluates the 16 parents and 16
offspring on the new draw. Parents' counts and costs accumulate, so a long-lived elite has been
tested on hundreds of questions per format. This counters the winner's curse: the search otherwise
keeps the fastest policies that passed by luck.

## Cost objective

Padded FLOPs fraction, as before (each request in a batch is charged the batch's largest row count
per layer and step). It is computed from the free run itself: the batched backend records row
counts per step (`collect_diagnostics`), so no teacher forcing is needed. Cost is averaged over
both formats, weighted by question count, and accumulated like the accuracy counts. When parallel
decoding genes arrive, the same record gives the actual number of forwards per batch, including
batches that wait for their slowest request.

## Running it

- **One GPU type per search.** On the CS cluster, RTX 4000 Ada (20 GB), which is mostly idle. Batch
  4 fits Dream's 8-shot prompts (job 7016665 ran 240 such questions at batch 4). Dense pool
  generation and the search use the same type, because bf16 numerics differ across GPU types and
  would add noise to the paired comparison. On Rivanna the GPU type is a config value; results from
  different types are not mixed.
- **One generation = one Slurm job array.** Each task loads the model once and free-runs one or more
  candidates on the generation's draw, writing per-candidate records. A CPU job then aggregates
  counts, applies NSGA-II selection and writes the next generation's genomes and draw.
  `--generation N` resumes from checkpoints as the current Dream search does.
- **Rough cost** (from the 8-shot audit and job 7016665; to be measured before launch): a candidate
  costs about 40 minutes on an Ada for 96 + 96 Dream questions. 32 candidates on 16 GPUs is about
  1.3 hours per generation, so 40 generations is about 2–3 days. DiffuCoder prompts are shorter;
  test execution adds a few minutes per generation (EvalPlus sandbox, 8 workers).

## Finalists and audit

Finalists come from the feasible frontier at the end of the search. They run on audit sets never
drawn during the search, alongside the controls, with each format's protocol:

| | Searched formats (test set) | Held-out tests of generalization |
| --- | --- | --- |
| Dream | GSM8K test 0-shot and 8-shot, 1,319 each | GSM8K 5-shot (Fast-dLLM); MATH 4-shot (dLLM-Cache, Fast-dLLM); GSM8K at 512 tokens |
| DiffuCoder | HumanEval+ 0-shot; MBPP+ 0-shot and 3-shot (base and plus tests) | 512 tokens; other code sets later if needed |

Controls are dense, dKV-Cache with its paper's setting, dLLM-Cache with its per-task Dream-Instruct
settings, and later Fast-dLLM's parallel decoding (threshold 0.9). Audits are split across GPUs by
question; measured speed comes from one timing job per model on the A100 80GB, all policies in the
same job, reported as tokens/s to EOS and speedup over dense.

## First run: Dream, two GSM8K strata

Staged before DiffuCoder and BigCodeBench: a Dream search over GSM8K 0-shot and 8-shot, 96
questions each per generation (192), for about 10–15 generations (about a day). There is no pass/fail
criterion. We run it and read the results.

The audit of its 2–3 fastest feasible policies:

| Audit | Role |
| --- | --- |
| GSM8K test 0-shot and 8-shot, all 1,319 questions each | The searched formats, on questions the search never drew |
| GSM8K test 5-shot (Fast-dLLM's protocol) | Held out: same task, prompt length between the two searched formats |
| MATH 4-shot, about 500 problems (MATH-500) | Held out: a harder task the search never saw |

Controls: dense, dKV-Cache refresh 4, and dLLM-Cache with its GSM8K setting on every audit; on MATH,
also dLLM-Cache with its own MATH setting (prompt/gen interval 50/1), since its authors tuned per
task. Audits are split across GPUs by question. Timing is one A100 80GB job with all policies.

## Decisions (2026-11-29)

- **DiffuCoder controls:** dKV-Cache at both refresh 4 (the paper's Dream-architecture value) and
  refresh 8 (the value our earlier DiffuCoder comparisons used).
- **dLLM-Cache runs on DiffuCoder** with its Dream-Instruct HumanEval and MBPP settings. Its hook
  targets Dream's layers, which DiffuCoder shares.
- **Parallel decoding genes wait for the crossed pilot** (job 7014577). They will add a commit rule
  and a confidence threshold, as in Fast-dLLM (0.9; explored 0.5–1.0), possibly with a block size.

## Open questions

1. **DiffuCoder's pool must be wider than short MBPP functions**, so the policy does not specialize
   to one task style. Candidate sources are under discussion: BigCodeBench, APPS, LiveCodeBench.
2. **Margin δ and level z.** δ = 1 point matches what the literature treats as no loss (dKV-Cache on
   Dream GSM8K: −1.0). The final audit reports intervals rather than a margin claim.
