from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List

from ..core import Batch, Req

if TYPE_CHECKING:
    from .table import TableManager


@dataclass
class DecodeManager:
    """Holds the running set; builds one decode batch per step over all live reqs."""

    page_size: int
    running_reqs: List[Req] = field(default_factory=list)

    def add_req(self, req: Req) -> None:
        self.running_reqs.append(req)

    def remove_req(self, req: Req) -> None:
        self.running_reqs = [r for r in self.running_reqs if r is not req]

    def filter_reqs(self, unfinished: List[Req] | None = None) -> List[Req]:
        """Remove finished reqs from the running set, return them.

        If ``unfinished`` is provided, it is treated as the new running set.
        """
        if unfinished is not None:
            finished = [r for r in self.running_reqs if r not in unfinished]
            self.running_reqs = unfinished
            return finished
        finished = [r for r in self.running_reqs if not r.can_decode()]
        self.running_reqs = [r for r in self.running_reqs if r.can_decode()]
        return finished

    @property
    def inflight_tokens(self) -> int:
        return sum(r.remain_len for r in self.running_reqs)

    @property
    def runnable(self) -> bool:
        return bool(self.running_reqs)

    def schedule_next_batch(self) -> Batch | None:
        if not self.running_reqs:
            return None
        return Batch(reqs=list(self.running_reqs), phase="decode")
