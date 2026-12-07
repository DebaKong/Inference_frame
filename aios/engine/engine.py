from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ..engine.sample import Sampler

if TYPE_CHECKING:
    from ..kvcache import MHAKVCache
    from ..core import Batch
    from .graph import CUDAGraphRunner


class Engine:
    """Execution layer: batched forward + per-request sampling."""

    def __init__(
        self,
        model,
        mha_kv_cache: MHAKVCache,
        vocab_size: int,
        device: torch.device,
        graph_runner: CUDAGraphRunner | None = None
    ) -> None:
        self.model = model
        self.mha_kv_cache = mha_kv_cache
        self.graph_runner = graph_runner
        # Stateless, reusable vectorized sampler.
        self.sampler = Sampler(device=device, vocab_size=vocab_size)

    def run_batch(self, batch: Batch) -> torch.Tensor:
        """Run model forward on a batch, sample next tokens.

        Returns: (B,) tensor of next token ids.
        """
        if (
            self.graph_runner is not None
            and self.graph_runner.can_use_cuda_graph(batch)
        ):
            with torch.cuda.nvtx.range("graph_replay"):
                logits = self.graph_runner.replay(batch)
        else:
            with torch.cuda.nvtx.range("model_forward"):
                logits = self.model.forward(
                    batch.input_ids,
                    paged_kv_cache=self.mha_kv_cache,
                    batch=batch,
                )

        # logits: (B, seq_len, vocab) -> take last position per request.
        last_indices = batch.attn_metadata.get_last_indices(batch.size)
        last_logits = logits[last_indices, :]  # (B, vocab)

        # Vectorized batch sampling (one pass over the whole batch).
        args = self.sampler.prepare(batch)
        with torch.cuda.nvtx.range("sample"):
            return self.sampler.sample(last_logits, args)  # (B,)
