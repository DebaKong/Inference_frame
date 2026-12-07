from __future__ import annotations

import torch
from ..core import Req


class CacheManager:
    def __init__(self, device: torch.device, num_pages: int):
        self._free_slots = torch.arange(num_pages, dtype=torch.int32, device=device)
        self.device = device
        self.num_pages = num_pages

    def _free(self, indices: torch.Tensor) -> None:
        if len(indices) > 0:
            self._free_slots = torch.cat([self._free_slots, indices])

    @property
    def available_size(self) -> int:
        return len(self._free_slots)

    def allocate(self, needed_len: int) -> torch.Tensor:
        if needed_len <= (free_len := len(self._free_slots)):
            allocated = self._free_slots[:needed_len]
            self._free_slots = self._free_slots[needed_len:]
            return allocated
        raise NotImplementedError("CacheManager eviction is not implemented.")

    def allocate_paged(self, reqs: list[Req], page_table: torch.Tensor) -> None:
        """Allocate pages for each req's extend range and write them into page_table."""
        for req in reqs:
            assert req.table_idx is not None
            extend_len = req.extend_len
            if extend_len == 0:
                continue
            indices = self.allocate(extend_len)
            page_table[req.table_idx, req.cached_len : req.device_len] = indices
