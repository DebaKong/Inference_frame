from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from ..core import Batch


@dataclass
class BatchSamplingArgs:
    """Batched, device-resident sampling parameters (one entry per request)."""

    temperatures: torch.Tensor | None  # (B,) float32, None means all-greedy
    top_k: torch.Tensor | None = None  # (B,) int32, None means disabled
    top_p: torch.Tensor | None = None  # (B,) float32, None means disabled


def make_device_tensor(
        data: List, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Build a pinned host tensor and copy to device (one async H2D transfer)."""
    return torch.tensor(data, dtype=dtype, pin_memory=True).to(device, non_blocking=True)


def sample_impl(
    logits: torch.Tensor,  # (B, vocab) already scaled to float
    temperatures: torch.Tensor,  # (B,)
    top_k: torch.Tensor | None,  # (B,) int
    top_p: torch.Tensor | None,  # (B,) float
) -> torch.Tensor:
    """Vectorized batched sampling (pure PyTorch, no external kernel).

    Applies temperature scaling, then optional top-k / top-p filtering, then
    multinomial sampling — all batched over the leading dimension.

    Returns: (B,) tensor of sampled token ids.
    """
    B, vocab = logits.shape

    # 1) temperature scaling
    logits = logits / temperatures[:, None]

    # 2) top-k filtering: mask everything below the k-th largest logit.
    if top_k is not None:
        k = int(top_k.max().item()) # use the largest k so one call covers all rows
        if k > 0 and k < vocab:
            topk_vals = torch.topk(logits, k, dim=-1).values # (B, k)
            threshold = topk_vals[:, -1:] # (B, 1) the k-th largest
            logits = logits.masked_fill(logits < threshold, float("-inf"))

    # 3) top-p (nucleus) filtering: keep the smallest set of most-probable tokens
    #    whose cumulative probability first exceeds p.
    if top_p is not None:
        probs = F.softmax(logits, dim=-1) # (B, vocab)
        sorted_probs, sorted_indices = probs.sort(dim=-1, descending=True) # (B, vocab)
        cumsum = sorted_probs.cumsum(dim=-1)
        # A token is kept if the cumulative sum *before* it is still below p.
        # We zero out tokens whose cumulative sum (including themselves) exceeds p,
        # but always keep the highest-probability token.
        keep = (cumsum - sorted_probs) < top_p[:, None] # (B, vocab)
        keep[:, 0] = True # always keep the argmax token
        # Scatter the keep mask back to original vocab order.
        filtered_probs = torch.zeros_like(probs)
        filtered_probs.scatter_(1, sorted_indices, sorted_probs * keep.to(sorted_probs.dtype))
        # Re-normalize and sample from the filtered distribution.
        return torch.multinomial(filtered_probs, num_samples=1).squeeze(-1)

    # 4) no top-p: sample directly from the (top-k filtered) softmax distribution.
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


@dataclass
class Sampler:
    """Stateless, reusable vectorized batch sampler."""

    device: torch.device
    vocab_size: int

    def prepare(self, batch: Batch) -> BatchSamplingArgs:
        """Pack every request's sampling params into device tensors.

        Returns a fast-path ``BatchSamplingArgs`` with ``temperatures=None`` when
        the whole batch is greedy, so ``sample`` can skip straight to ``argmax``.
        """
        params = [req.sampling_params for req in batch.reqs]
        if all(param.is_greedy for param in params):
            return BatchSamplingArgs(temperatures=None)

        min_temperature = min_probability = 1e-6
        temperatures = [
            max(0.0 if param.is_greedy else param.temperature, min_temperature)
            for param in params
        ]
        top_ks = [
            param.top_k if param.top_k >= 1 else self.vocab_size
            for param in params
        ]
        top_ps = [
            min(max(param.top_p, min_probability), 1.0) for param in params
        ]

        temperatures_tensor = make_device_tensor(temperatures, torch.float32, self.device)
        top_k_tensor = None
        top_p_tensor = None
        if any(top_k != self.vocab_size for top_k in top_ks):
            top_k_tensor = make_device_tensor(top_ks, torch.int32, self.device)
        if any(top_p < 1.0 for top_p in top_ps):
            top_p_tensor = make_device_tensor(top_ps, torch.float32, self.device)
        return BatchSamplingArgs(
            temperatures_tensor,
            top_k=top_k_tensor,
            top_p=top_p_tensor,
        )

    def sample(self, logits: torch.Tensor, args: BatchSamplingArgs) -> torch.Tensor:
        """Sample next tokens for the whole batch in one vectorized pass.

        logits: (B, vocab). Returns: (B,) tensor of token ids.
        """
        if args.temperatures is None:
            # Fast path: the entire batch is greedy.
            return torch.argmax(logits, dim=-1)
        return sample_impl(
            logits.float(), args.temperatures, args.top_k, args.top_p
        )
    