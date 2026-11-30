"""Full-canvas Dream commit-rule pilot. The production sampler is the fixed-count control."""
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import torch
import torch.nn.functional as F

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


def plain_probability(logits, tokens, chunk=256):
    """Softmax probability (temperature 1, no top-p) of each row's token, in row chunks."""
    clipped = tokens.clamp(0, logits.shape[-1] - 1)
    parts = [torch.softmax(rows.float(), dim=-1).gather(-1, ids[:, None]).squeeze(-1)
             for rows, ids in zip(logits.split(chunk), clipped.split(chunk))]
    return torch.cat(parts) if parts else logits.new_zeros(0, dtype=torch.float32)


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


# Fast-dLLM v1 block decoding, ported from Fast-dLLM/v1/dream/model/generation_utils_block.py
# (DreamGenerationMixin._sample, pinned a9b81e4). Only the commit logic is ported; the forward is the
# backend's full-canvas forward (dense, or one of our cache policies) instead of upstream's prefix or
# dual cache. Per block, as upstream:
#   * The block's first forward commits its leftmost position, whatever its confidence.
#   * probability_cutoff (upstream alg="confidence_threshold"): each later forward commits the block's
#     most confident masked position and every other one at or above the cutoff, until the block is full.
#     The comparison is made in the confidence's dtype, as upstream's.
#   * fixed_count (upstream alg="entropy" with steps = canvas length): later forwards follow upstream's
#     schedule, int(masks_left * (1 - s/t)) over linspace(1, eps, block_length + 1), ranked by negative
#     entropy; the block's last scheduled forward commits whatever is left.
# Rows are independent, as upstream's batch of one: each row moves to its next block when its own block
# is full. Differences, all of which reduce to upstream on a dense backend with greedy proposals:
#   * A backend's `candidates` (positions with fresh logits) bound what may commit. A row whose block has
#     no candidate waits that forward, and a schedule that ran out keeps committing what is left.
#   * Sampled proposals threshold the plain softmax probability (upstream thresholds the sampled
#     token's probability after temperature and top-p, which is about 1.0 at temperature 0.1).
BLOCK_EPS = 1e-3


def block_cutoff_commits(scores, eligible, cutoff):
    """Upstream's confidence_threshold rule on rows already limited to the current block."""
    allowed = scores.masked_fill(~eligible, -torch.inf)
    best = allowed.argmax(dim=1, keepdim=True)
    selected = allowed.ge(torch.tensor(cutoff, dtype=allowed.dtype, device=allowed.device))
    selected.scatter_(1, best, True)
    return eligible & selected


@torch.inference_mode()
def generate_blocks(backend, prompt, attention_mask, length, policy, *, history=False, max_forwards=None):
    block = policy.block_length
    if block is None:
        raise ValueError("generate_blocks needs a block_length")
    if length < 1 or length % block:
        raise ValueError(f"Canvas length {length} must be a positive multiple of block_length {block}")
    if prompt.ndim != 2 or min(prompt.shape) == 0:
        raise ValueError("Expected nonempty prompts")
    sampler = DiffuCoderDenoisingSampler(backend)
    temperature, top_p = policy.sampling
    entropy = policy.commit_rule == "fixed_count"
    _, attn, pos = sampler._attention_inputs(prompt, attention_mask, length)
    mask_id = int(backend.model.config.mask_token_id)
    rows, width = prompt.shape[0], prompt.shape[1]
    x = F.pad(prompt, (0, length), value=mask_id)
    state = DenoisingTokenState.create(width, x.shape[1], attention_mask, mask_id, batch_size=rows, device=x.device)
    backend.start_generation(x.shape[1], batch_size=rows, collect_diagnostics=False)
    device = x.device
    blocks = length // block
    timesteps = torch.linspace(1, BLOCK_EPS, block + 1, device=device)
    index = torch.arange(x.shape[1], device=device)
    current = torch.zeros(rows, dtype=torch.long, device=device)      # each row's block
    fresh = torch.ones(rows, dtype=torch.bool, device=device)         # the block's first forward is next
    inner = torch.zeros(rows, dtype=torch.long, device=device)        # upstream's i within the block
    finished = torch.full((rows,), -1, dtype=torch.long, device=device)
    stalls = torch.zeros(rows, dtype=torch.long, device=device)
    masked = x.eq(mask_id) & state.generated_mask
    max_forwards = max_forwards or 2 * length
    snapshots = []
    if x.is_cuda:
        torch.cuda.synchronize(device)
    start = perf_counter()
    step = -1
    for step in range(max_forwards):
        active = finished.lt(0)
        starts = width + current * block
        in_block = (index[None] >= starts[:, None]) & (index[None] < (starts + block)[:, None]) & active[:, None]
        result = backend.forward_mask_logits(input_ids=x, attention_mask=attn, position_ids=pos,
                                             state=state, step=step, total_steps=length)
        ranking = {"neg_entropy": True} if entropy else {}
        confidence, tokens = sampler.sample_tokens(result.mask_logits, temperature=temperature,
                                                   top_p=top_p, top_k=None, **ranking)
        if not entropy and policy.proposal_mode == "sampled":
            confidence = plain_probability(result.mask_logits, tokens)
        valid = tokens.ne(mask_id)
        candidates = getattr(result, "candidates", None)
        if candidates is not None:
            valid &= candidates
        eligible = torch.zeros_like(masked)
        eligible[masked] = valid
        eligible &= in_block
        scores = torch.full(x.shape, -torch.inf, dtype=confidence.dtype, device=device)
        scores[masked] = confidence
        # The block's first forward: its leftmost position.
        first = eligible & index[None].eq(starts[:, None]) & fresh[:, None]
        later = eligible & ~fresh[:, None]
        if entropy:
            # Upstream's schedule: masks_left * (1 - s/t), in float32 on the decoding device.
            left = (masked & in_block).sum(1).float()
            i = inner.clamp(max=block - 1)
            t, s = timesteps[i], timesteps[i + 1]
            scheduled = torch.where(i.lt(block - 1), (left * (1 - s / t)).long(), left.long())
            ranked = scores.masked_fill(~later, -torch.inf)
            order = torch.sort(ranked, dim=1, descending=True, stable=True).indices
            rank = torch.empty_like(order)
            rank.scatter_(1, order, index[None].expand_as(order))
            commit_later = later & rank.lt(scheduled[:, None])
        else:
            commit_later = block_cutoff_commits(scores, later, policy.cutoff) & later.any(1, keepdim=True)
        commit = first | commit_later
        if (commit & ~(masked & in_block)).any():
            raise RuntimeError("Commit outside the current block or onto a committed position")
        proposed = x.clone()
        proposed[masked] = tokens
        updated = torch.where(commit, proposed, x)
        state.update_after_sampling(x, updated, step)
        # A stall (only with `candidates`): the block's first forward found its leftmost position stale,
        # or a later forward found no fresh position in the block. Upstream's planned 0 is not a stall.
        stalls += (active & torch.where(fresh, ~first.any(1), (masked & in_block).any(1) & ~later.any(1))).long()
        x = updated
        masked &= ~commit
        # Upstream's i: 1 after the block's first forward, then one more per forward in the block.
        # Upstream checks for a full block only after a later forward, never right after the first.
        was_fresh = fresh
        inner = torch.where(was_fresh, torch.where(first.any(1), 1, inner), inner + active.long())
        fresh = was_fresh & ~first.any(1)
        done = active & ~was_fresh & ~(masked & in_block).any(1)
        current = current + done.long()
        fresh = fresh | done
        inner = torch.where(done, torch.zeros_like(inner), inner)
        finished = torch.where(done & current.eq(blocks), step + 1, finished)
        if history:
            snapshots.append(x.detach().cpu().clone())
        if bool(finished.ge(0).all()):
            break
    else:
        raise RuntimeError(f"Block decoding did not finish within {max_forwards} forwards")
    if x.is_cuda:
        torch.cuda.synchronize(device)
    return DenoisingGenerationResult(x, perf_counter() - start, snapshots,
                                     {"forwards": step + 1, "request_forwards": finished.tolist(),
                                      "stalls": stalls.tolist()})
