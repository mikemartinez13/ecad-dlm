"""dLLM-Cache (Liu et al., arXiv 2506.06295) on Dream, run with the authors' own code.

The authors' Dream hook (``dllm_cache/hooks/cache_hook_Dream.py``) and cache
(``dllm_cache/cache/Cache.py``) are imported from the pinned checkout at the repository
root, ``dLLM-cache/`` (commit and settings in ``assets/docs/dllm_cache_sources.json``).
The hook replaces each Dream decoder layer's forward, so the control runs on the same
Hugging Face forward as ``BatchedDenseDiffuCoderBaseline`` and is timed against it.

One change, ``masked_attention``: the hook's ``attention`` calls SDPA with
``attn_mask=None``, so in left-padded batches every query also attends padding keys.
``masked_attention`` is that function (Apache-2.0, Copyright the dLLM-Cache authors)
with the layer's attention mask applied to the query rows it computes. Without padding
the mask is None and the computation is the authors' unchanged.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import sys
import types
from typing import Any

import torch
import torch.nn.functional as F

from .dense_diffucoder_baseline import BatchedDenseDiffuCoderBaseline

SOURCE = Path(__file__).resolve().parents[2] / "dLLM-cache"
LAYERS = "model.layers"


def upstream() -> tuple[Any, Any]:
    """The authors' cache class and Dream hook module."""

    if not (SOURCE / "dllm_cache").is_dir():
        raise FileNotFoundError(f"dLLM-Cache checkout missing: {SOURCE} (see assets/docs/dllm_cache_sources.json)")
    if str(SOURCE) not in sys.path:
        sys.path.insert(0, str(SOURCE))
    from dllm_cache.cache import dLLMCache
    from dllm_cache.hooks import cache_hook_Dream

    return dLLMCache, cache_hook_Dream


def masked_attention(self, query_states, key_states, value_states, attention_mask=None,
                     position_embeddings=None, q_index=None):
    """cache_hook_Dream.attention, plus the attention mask for the computed query rows."""

    hook = upstream()[1]
    bsz, q_len, _ = query_states.size()
    bsz, k_len, _ = key_states.size()
    query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    key_states = key_states.view(bsz, k_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    value_states = value_states.view(bsz, k_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = hook.apply_rotary_pos_emb(query_states, key_states, cos, sin, q_index)

    key_states = hook.repeat_kv(key_states, self.num_key_value_groups)
    value_states = hook.repeat_kv(value_states, self.num_key_value_groups)
    if query_states.device.type == "cuda" and attention_mask is not None:
        query_states = query_states.contiguous()
        key_states = key_states.contiguous()
        value_states = value_states.contiguous()
    # The change: the layer's [batch, 1, query, key] mask, restricted to the query rows
    # computed here (q_index holds their sequence positions), as Dream's own attention uses it.
    mask = attention_mask if isinstance(attention_mask, torch.Tensor) else None
    if mask is not None and q_index is not None:
        rows = q_index.to(mask.device)[:, None, :, None].expand(-1, mask.shape[1], -1, mask.shape[-1])
        mask = mask.gather(2, rows)
    attn_output = F.scaled_dot_product_attention(
        query_states,
        key_states,
        value_states,
        attn_mask=mask,
        dropout_p=self.attention_dropout if self.training else 0.0,
        is_causal=False,
    )

    attn_output = attn_output.transpose(1, 2).contiguous()
    attn_output = attn_output.view(bsz, q_len, self.hidden_size)

    attn_output = self.o_proj(attn_output)

    return attn_output


@dataclass(frozen=True)
class DLLMCacheControl:
    """dLLM-Cache's settings; defaults are its Dream-Instruct GSM8K run script's."""

    name: str = "dllm_cache"
    prompt_interval_steps: int = 25
    gen_interval_steps: int = 2
    transfer_ratio: float = 0.25

    @classmethod
    def from_dict(cls, name: str, raw: dict[str, Any]) -> "DLLMCacheControl":
        known = {"kind", "prompt_interval_steps", "gen_interval_steps", "transfer_ratio"}
        if set(raw) - known:
            raise ValueError(f"Unknown dLLM-Cache settings for {name!r}: {sorted(set(raw) - known)}")
        control = cls(name=name, **{key: value for key, value in raw.items() if key != "kind"})
        control.validate()
        return control

    def validate(self) -> None:
        if self.prompt_interval_steps < 1 or self.gen_interval_steps < 1 or not 0 <= self.transfer_ratio <= 1:
            raise ValueError("dLLM-Cache intervals must be positive and transfer_ratio within [0, 1]")

    def policy(self, stop_ids: set[int] | None = None) -> "DLLMCacheControl":
        """Lets the control stand where a search genome is expected."""

        del stop_ids
        return self

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "dllm_cache", **asdict(self)}


class DLLMCacheDreamBackend(BatchedDenseDiffuCoderBaseline):
    """The dense Hugging Face forward with the authors' hook registered for one generation.

    The hook is global to the model, which dense and the other policies share, so
    ``close`` must run after every generation (DreamAdapter.generate does).
    """

    def __init__(self, model: torch.nn.Module, control: DLLMCacheControl) -> None:
        super().__init__(model)
        control.validate()
        self.control = control
        self.feature_cache = None

    def start_generation(self, sequence_length, *, batch_size=1, collect_diagnostics=False):
        dLLMCache, hook = upstream()
        self.close()
        self.feature_cache = dLLMCache.new_instance(
            prompt_interval_steps=self.control.prompt_interval_steps,
            gen_interval_steps=self.control.gen_interval_steps,
            cfg_interval_steps=1,
            transfer_ratio=self.control.transfer_ratio,
        )
        hook.register_cache_Dream(self.model, LAYERS)
        # register_cache_Dream saved each attention's original forward; logout restores it.
        for layer in self.model.model.layers:
            layer.self_attn.forward = types.MethodType(masked_attention, layer.self_attn)

    @torch.no_grad()
    def forward_mask_logits(self, *, input_ids, attention_mask, position_ids, state, step, total_steps):
        if step == 0:
            # The authors' reset_cache(prompt_length) before each batch, without its
            # torch.cuda.empty_cache(), which would otherwise run inside the timed loop.
            widths = (~state.generated_mask).sum(-1)
            if not bool(widths.eq(widths[0]).all()):
                raise ValueError("dLLM-Cache needs one prompt width for the whole batch")
            self.feature_cache.init()
            self.feature_cache.prompt_length = int(widths[0])
            self.feature_cache.cache_type = "no_cfg"
        return super().forward_mask_logits(input_ids=input_ids, attention_mask=attention_mask,
                                           position_ids=position_ids, state=state, step=step,
                                           total_steps=total_steps)

    def close(self) -> None:
        upstream()[1].logout_cache_Dream(self.model, LAYERS)

    def diagnostics_dict(self):
        return {"backend": "dllm_cache_dream_hook", "control": self.control.to_dict()}
