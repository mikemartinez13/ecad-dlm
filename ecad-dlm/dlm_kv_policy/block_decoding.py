"""Fast-dLLM v1 block decoding for Dream-architecture models (Dream, DiffuCoder).

Ported from Fast-dLLM/v1/dream/model/generation_utils_block.py (DreamGenerationMixin._sample,
pinned a9b81e4); names follow upstream's arguments: ``block_length``, ``alg`` ("entropy" or
"confidence_threshold") and ``threshold``. Only the commit logic is ported; each forward is the
backend's full-canvas forward (dense, or one of our cache policies) instead of upstream's prefix or
dual cache. Per block of ``block_length`` positions, left to right, as upstream:

* The block's first forward commits its leftmost position, whatever its confidence.
* ``alg="confidence_threshold"``: each later forward commits the block's most confident masked
  position and every other one at or above ``threshold``, until the block is full. The comparison
  is made in the confidence's dtype, as upstream's.
* ``alg="entropy"``: later forwards follow upstream's schedule, int(masks_left * (1 - s/t)) over
  linspace(1, eps, block_length + 1), ranked by negative entropy; the block's last scheduled
  forward commits whatever is left. Over the canvas this is one position per forward.

Rows are independent, as upstream's batch of one: a row moves to its next block when its own block
is full. Differences, all of which reduce to upstream on a dense backend with greedy proposals
(experiments/dream_commit_pilot/test_block_decoder.py checks this against upstream's own code):

* A backend's ``candidates`` (positions with fresh logits) bound what may commit. A row whose block
  has no candidate waits that forward (a stall), and a schedule that ran out keeps committing what
  is left.
* With sampled proposals (temperature > 0 or top-p < 1) the threshold applies to the proposal's
  plain softmax probability. Upstream thresholds the sampled token's probability after temperature
  and top-p, which is about 1.0 at temperature 0.1 and commits the whole canvas at once.
"""
from __future__ import annotations

from time import perf_counter

import torch
import torch.nn.functional as F

from .denoising_token_state import DenoisingTokenState
from .diffucoder_denoising_sampler import DenoisingGenerationResult, DiffuCoderDenoisingSampler

ALGS = ("entropy", "confidence_threshold")
EPS = 1e-3


def plain_probability(logits, tokens, chunk=256):
    """Softmax probability (temperature 1, no top-p) of each row's token, in row chunks."""
    clipped = tokens.clamp(0, logits.shape[-1] - 1)
    parts = [torch.softmax(rows.float(), dim=-1).gather(-1, ids[:, None]).squeeze(-1)
             for rows, ids in zip(logits.split(chunk), clipped.split(chunk))]
    return torch.cat(parts) if parts else logits.new_zeros(0, dtype=torch.float32)


def threshold_commits(scores, eligible, threshold):
    """Upstream's confidence_threshold rule on rows already limited to the current block."""
    allowed = scores.masked_fill(~eligible, -torch.inf)
    best = allowed.argmax(dim=1, keepdim=True)
    selected = allowed.ge(torch.tensor(threshold, dtype=allowed.dtype, device=allowed.device))
    selected.scatter_(1, best, True)
    return eligible & selected


@torch.inference_mode()
def generate_blocks(backend, prompt, attention_mask, length, *, block_length, alg, threshold=0.9,
                    temperature=0.0, top_p=1.0, history=False, collect_diagnostics=False, max_forwards=None):
    """Decode ``length`` positions after left-padded ``prompt`` in blocks; see the module docstring.

    Diagnostics: ``forwards`` (batch forwards), ``request_forwards`` (forwards until each row was
    done), ``stalls`` per row, ``masked_per_forward`` (masked positions in the batch before each
    forward), and with ``collect_diagnostics`` the backend's own record (e.g. ``rows``).
    """
    block = block_length
    if alg not in ALGS:
        raise ValueError(f"alg must be one of {ALGS}")
    if not isinstance(block, int) or block < 1 or length < 1 or length % block:
        raise ValueError(f"Canvas length {length} must be a positive multiple of block_length {block}")
    if alg == "confidence_threshold" and not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    if prompt.ndim != 2 or min(prompt.shape) == 0:
        raise ValueError("Expected nonempty prompts")
    sampler = DiffuCoderDenoisingSampler(backend)
    entropy = alg == "entropy"
    greedy = temperature == 0 and top_p >= 1
    _, attn, pos = sampler._attention_inputs(prompt, attention_mask, length)
    mask_id = int(backend.model.config.mask_token_id)
    rows, width = prompt.shape[0], prompt.shape[1]
    x = F.pad(prompt, (0, length), value=mask_id)
    state = DenoisingTokenState.create(width, x.shape[1], attention_mask, mask_id, batch_size=rows, device=x.device)
    backend.start_generation(x.shape[1], batch_size=rows, collect_diagnostics=collect_diagnostics)
    device = x.device
    blocks = length // block
    timesteps = torch.linspace(1, EPS, block + 1, device=device)
    index = torch.arange(x.shape[1], device=device)
    current = torch.zeros(rows, dtype=torch.long, device=device)      # each row's block
    fresh = torch.ones(rows, dtype=torch.bool, device=device)         # the block's first forward is next
    inner = torch.zeros(rows, dtype=torch.long, device=device)        # upstream's i within the block
    finished = torch.full((rows,), -1, dtype=torch.long, device=device)
    stalls = torch.zeros(rows, dtype=torch.long, device=device)
    masked = x.eq(mask_id) & state.generated_mask
    masked_per_forward = []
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
        masked_per_forward.append(masked.sum())
        result = backend.forward_mask_logits(input_ids=x, attention_mask=attn, position_ids=pos,
                                             state=state, step=step, total_steps=length)
        ranking = {"neg_entropy": True} if entropy else {}
        confidence, tokens = sampler.sample_tokens(result.mask_logits, temperature=temperature,
                                                   top_p=top_p, top_k=None, **ranking)
        if not entropy and not greedy:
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
            commit_later = threshold_commits(scores, later, threshold)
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
    elapsed = perf_counter() - start
    diagnostics = dict(backend.diagnostics_dict()) if collect_diagnostics and hasattr(backend, "diagnostics_dict") else {}
    diagnostics.update(forwards=step + 1, request_forwards=finished.tolist(), stalls=stalls.tolist(),
                       masked_per_forward=torch.stack(masked_per_forward).tolist())
    return DenoisingGenerationResult(x, elapsed, snapshots, diagnostics)
