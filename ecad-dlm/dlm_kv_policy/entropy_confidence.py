"""DiffuCoder entropy confidence shared by teacher forcing and decoding."""
import torch

# Rows per chunk. Top-p sorts the full vocabulary per row, so at batch 4 with 8-shot prompts one
# call over every masked row needs several GB; every row is independent, so chunking is exact.
CHUNK_ROWS = 256


def entropy_confidence(logits: torch.Tensor, temperature: float, top_p: float, top_p_logits) -> torch.Tensor:
    """DiffuCoder's 'entropy' confidence (negative entropy), without sampling a token."""

    flat = logits.reshape(-1, logits.shape[-1])
    out = []
    for rows in flat.split(CHUNK_ROWS):
        if temperature > 0:
            rows = rows / temperature
        if top_p < 1:
            rows = top_p_logits(rows, top_p)
        probs = torch.softmax(rows, dim=-1)
        out.append(torch.sum(probs * torch.log(probs + 1e-10), dim=-1))
    return (torch.cat(out) if out else flat.new_zeros(0)).reshape(logits.shape[:-1])
