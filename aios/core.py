from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Literal

import torch


@dataclass
class SamplingParams:
    temperature: float = 0.0
    top_k: int = -1
    top_p: float = 1.0
    max_tokens: int = 1024
    ignore_eos: bool = False

    @property
    def is_greedy(self) -> bool:
        return (self.temperature <= 0.0 or self.top_k == 1) and self.top_p == 1.0


@dataclass(eq=False)
class Req:
    """Per-request runtime state (mini-sglang style)."""

    input_ids: torch.Tensor
    cached_len: int
    output_len: int
    uid: int
    sampling_params: SamplingParams
    table_idx: int | None = None  # TableManager row index (batched path)
    # Output tokens accumulated on-the-fly; survives immediate page free on completion.
    generated: List[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.input_len = len(self.input_ids)
        self.device_len = self.input_len
        self.max_device_len = self.input_len + self.output_len
        assert 0 <= self.cached_len <= self.device_len <= self.max_device_len

    @property
    def remain_len(self) -> int:
        return self.max_device_len - self.device_len

    @property
    def extend_len(self) -> int:
        return self.device_len - self.cached_len

    def complete_one(self) -> None:
        self.cached_len = self.device_len
        self.device_len += 1

    def can_decode(self) -> bool:
        return self.remain_len > 0


@dataclass
class Batch:
    """A group of requests for one forward pass (aligned with mini-sglang).

    ``input_ids`` / ``positions`` / ``out_loc`` are filled lazily (init=False) by the
    scheduler in flat (varlen) layout; ``attn_metadata`` is filled by the attention
    backend's ``prepare_metadata``.
    """

    reqs: List[Req]
    phase: Literal["prefill", "decode"]
    input_ids: torch.Tensor = field(init=False)  # (total_tokens,) flat
    positions: torch.Tensor = field(init=False)  # (total_tokens,) flat
    out_loc: torch.Tensor = field(init=False)  # (total_tokens,) flat KV write locations
    page_table: torch.Tensor = field(init=False)  # (max_reqs, max_seq_len) full page table ref
    padded_reqs: List[Req] = field(init=False) # reqs + dummy reqs padded to graph bucket
    attn_metadata: Any = field(init=False)  # filled by attention backend

    @property
    def is_prefill(self) -> bool:
        return self.phase == "prefill"

    @property
    def is_decode(self) -> bool:
        return self.phase == "decode"

    @property
    def size(self) -> int:
        return len(self.reqs)

    @property
    def padded_size(self) -> int:
        return len(self.padded_reqs)
    