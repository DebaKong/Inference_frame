from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..core import Batch
    from ..kvcache import MHAKVCache


class BaseAttentionMetadata(ABC):
    """Abstract per-batch attention metadata (e.g. cu_seqlens, indices)."""

    @abstractmethod
    def get_last_indices(self, bs: int) -> torch.Tensor:
        """Return the last-token index for each of ``bs`` sequences."""
        ...


class BaseAttentionBackend(ABC):
    """Abstract attention backend.

    Decouples "how attention is computed" from the model layer. A backend is
    responsible for both writing the current KV into the paged cache and running
    the attention kernel (pure-PyTorch, FlashInfer, etc.).
    """

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        paged_kv_cache: "MHAKVCache",
        layer_id: int,
        batch: "Batch",
    ) -> torch.Tensor:
        """Write KV and compute attention output."""
        ...

    @abstractmethod
    def prepare_metadata(self, batch: "Batch") -> BaseAttentionMetadata:
        """Build the per-batch attention metadata before forward."""
        ...

    # ---- CUDA graph capture hooks (optional, default no-op) ----

    def init_capture_graph(self, max_seq_len: int, bs_list: list[int]) -> None:
        """Pre-allocate capture buffers for decode CUDA graphs."""

    def prepare_for_capture(self, batch: Batch) -> None:
        """Set up a batch for CUDA graph capture (decode only)."""

    def prepare_for_replay(self, batch: Batch) -> None:
        """Rebind a batch's metadata to the captured graph wrapper."""
