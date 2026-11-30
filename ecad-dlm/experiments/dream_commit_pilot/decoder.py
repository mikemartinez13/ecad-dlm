"""Full-canvas Dream commit-rule pilot. The production sampler is the fixed-count control."""
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import torch
import torch.nn.functional as F

from dlm_kv_policy.block_decoding import generate_blocks as shared_generate_blocks, plain_probability
from dlm_kv_policy.denoising_token_state import DenoisingTokenState
from dlm_kv_policy.diffucoder_denoising_sampler import DiffuCoderDenoisingSampler, DenoisingGenerationResult


@dataclass(frozen=True)
class DecodePolicy:
    commit_rule: Literal["fixed_count", "probability_cutoff"] = "fixed_count"
    proposal_mode: Literal["greedy", "sampled"] = "greedy"
    cutoff: float | None = None
    # None: the full canvas is open at once. A length: Fast-dLLM's block decoding (generate_blocks).
    block_length: int | None = None

    def __post_init__(self):
        if self.commit_rule not in ("fixed_count", "probability_cutoff"):
            raise ValueError("Unknown commit rule")
        if self.block_length is not None and (not isinstance(self.block_length, int) or self.block_length < 1):
            raise ValueError("block_length must be a positive integer or None")
        if self.proposal_mode not in ("greedy", "sampled"):
            raise ValueError("Unknown proposal mode")
        if self.commit_rule == "probability_cutoff":
            if self.cutoff is None or not 0 <= self.cutoff <= 1:
                raise ValueError("probability_cutoff requires a cutoff in [0, 1]")
        elif self.cutoff is not None:
            raise ValueError("fixed_count takes no cutoff")

    @property
    def sampling(self):
        return (0., 1.) if self.proposal_mode == "greedy" else (0.1, 0.9)


def cutoff_positions(scores, eligible, cutoff):
    """One row per request. Empty eligibility returns no commits for that row."""
    allowed = scores.float().masked_fill(~eligible, -torch.inf)
    best = allowed.argmax(dim=1, keepdim=True)
    selected = torch.zeros_like(eligible) if cutoff is None else allowed.ge(cutoff)
    return eligible & selected.scatter(1, best, True)


@torch.inference_mode()
def generate(backend, prompt, attention_mask, length, policy, *, history=False, one_per_step=False):
    """Use the checkpoint's proposal distribution and the backend's shifted mask logits."""
    if policy.block_length is not None:
        raise ValueError("block policies decode through generate_blocks")
    sampler = DiffuCoderDenoisingSampler(backend)
    temperature, top_p = policy.sampling
    if one_per_step and policy.commit_rule != "fixed_count":
        raise ValueError("one_per_step requires fixed_count")
    if policy.commit_rule == "fixed_count" and not one_per_step:
        return sampler.generate(prompt, attention_mask=attention_mask, gen_length=length, steps=length,
                                temperature=temperature, top_p=top_p, top_k=None, algorithm="entropy",
                                algorithm_temperature=0., eps=1e-3, collect_history=history)
    if length < 1 or prompt.ndim != 2 or min(prompt.shape) == 0:
        raise ValueError("Expected nonempty prompts and positive generation length")
    _, attn, pos = sampler._attention_inputs(prompt, attention_mask, length)
    mask_id = int(backend.model.config.mask_token_id)
    x = F.pad(prompt, (0, length), value=mask_id)
    state = DenoisingTokenState.create(prompt.shape[1], x.shape[1], attention_mask, mask_id,
                                       batch_size=len(x), device=x.device)
    backend.start_generation(x.shape[1], batch_size=len(x), collect_diagnostics=False)
    snapshots = []
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    start = perf_counter()
    masked = x.eq(mask_id) & state.generated_mask
    # Forwards each request needed to finish; a finished request idles until its batch is done.
    finished = torch.where(masked.any(1), 0, -1)
    for step in range(length):
        result = backend.forward_mask_logits(input_ids=x, attention_mask=attn, position_ids=pos,
                                             state=state, step=step, total_steps=length)
        ranking = {"neg_entropy": True} if one_per_step else {}
        confidence, tokens = sampler.sample_tokens(result.mask_logits, temperature=temperature,
                                                   top_p=top_p, top_k=None, **ranking)
        valid = tokens.ne(mask_id) & torch.isfinite(confidence)
        candidates = getattr(result, "candidates", None)
        if candidates is not None:
            valid &= candidates
        eligible = torch.zeros_like(masked)
        eligible[masked] = valid
        if (masked.any(1) & ~eligible.any(1)).any():
            raise RuntimeError("Unfinished request has no eligible finite non-MASK proposal")
        if policy.commit_rule == "probability_cutoff":
            # Threshold the proposal's probability under the plain softmax. After temperature 0.1 and
            # top-p renormalization nearly every proposal scores 1.0, and the canvas commits at once.
            confidence = torch.where(valid, plain_probability(result.mask_logits, tokens), confidence)
        scores = torch.full(x.shape, -torch.inf, dtype=confidence.dtype, device=x.device)
        scores[masked] = confidence
        commit = cutoff_positions(scores, eligible, policy.cutoff)
        proposed = x.clone()
        proposed[masked] = tokens
        updated = torch.where(commit, proposed, x)
        state.update_after_sampling(x, updated, step)
        x = updated
        masked &= ~commit
        finished = torch.where(finished.eq(0) & ~masked.any(1), step + 1, finished)
        if history:
            snapshots.append(x.detach().cpu().clone())
        if not masked.any():
            break
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    return DenoisingGenerationResult(x, perf_counter() - start, snapshots,
                                     {"forwards": step + 1, "request_forwards": finished.tolist()})


# Fast-dLLM v1 block decoding lives in dlm_kv_policy/block_decoding.py, shared with the search; this
# wrapper maps a DecodePolicy onto it (probability_cutoff is upstream's alg="confidence_threshold").
def generate_blocks(backend, prompt, attention_mask, length, policy, *, history=False, max_forwards=None):
    if policy.block_length is None:
        raise ValueError("generate_blocks needs a block_length")
    temperature, top_p = policy.sampling
    alg = "entropy" if policy.commit_rule == "fixed_count" else "confidence_threshold"
    return shared_generate_blocks(backend, prompt, attention_mask, length, block_length=policy.block_length, alg=alg,
                                  threshold=policy.cutoff if policy.cutoff is not None else 0.9,
                                  temperature=temperature, top_p=top_p, history=history, max_forwards=max_forwards)
