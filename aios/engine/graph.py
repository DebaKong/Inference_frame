from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from ..core import Batch, Req

if TYPE_CHECKING:
    from ..attention import BaseAttentionBackend
    from ..kvcache import MHAKVCache
    from ..models import BaseLLMModel


@dataclass
class GraphCaptureBuffer:
    """Static device buffers reused across CUDA-graph replays."""

    input_ids: torch.Tensor # (max_bs, )
    positions: torch.Tensor # (max_bs, )
    out_loc: torch.Tensor # (max_bs, )
    logits: torch.Tensor # (max_bs, vocab)

    @classmethod
    def init(cls, max_bs: int, vocab_size: int, device: torch.device) -> GraphCaptureBuffer:
        return cls(
            input_ids=torch.zeros(max_bs, dtype=torch.int32, device=device),
            positions=torch.zeros(max_bs, dtype=torch.int32, device=device),
            out_loc=torch.zeros(max_bs, dtype=torch.int32, device=device),
            logits=torch.empty(max_bs, vocab_size, dtype=torch.float32, device=device),
        )

    def copy_from(self, batch: Batch, padded_size: int) -> None:
        sl = slice(padded_size)
        self.input_ids[sl].copy_(batch.input_ids)
        self.positions[sl].copy_(batch.positions)
        self.out_loc[sl].copy_(batch.out_loc)


def determine_cuda_graph_bs(
        cuda_graph_bs: list[int] | None,
        cuda_graph_max_bs: int | None,
) -> list[int]:
    if cuda_graph_bs is not None:
        return sorted(b for b in cuda_graph_bs if b >= 1)
    if cuda_graph_max_bs is None or cuda_graph_max_bs < 1:
        return []
    max_bs = min(cuda_graph_max_bs, 256)
    return [1, 2, 4] + list(range(8, max_bs + 1, 8))


class CUDAGraphRunner:
    """Capture/replay decode CUDA graphs for the batched forward path.

    The model forward stays parameterized; only the batch's ``input_ids`` /
    ``positions`` / ``out_loc`` are rebound to static buffers during capture so
    the captured graph can be replayed with fixed tensor addresses.
    """

    def __init__(
            self,
            *,
            model: BaseLLMModel,
            mha_kv_cache: MHAKVCache,
            attn_backend: BaseAttentionBackend,
            device: torch.device,
            vocab_size: int,
            max_seq_len: int,
            dummy_req: Req,
            cuda_graph_bs: list[int] | None = None,
            cuda_graph_max_bs: int | None = None,
    ) -> None:
        self.model = model
        self.mha_kv_cache = mha_kv_cache
        self.attn_backend = attn_backend
        self.device = device
        self.dummy_req = dummy_req

        self.graph_bs_list = determine_cuda_graph_bs(cuda_graph_bs, cuda_graph_max_bs)
        self.max_graph_bs = max(self.graph_bs_list) if self.graph_bs_list else 0
        self.graph_map: dict[int, torch.cuda.CUDAGraph] = {}
        self.buffer: GraphCaptureBuffer | None = None

        if self.max_graph_bs > 0:
            self._capture_graphs(vocab_size, max_seq_len)

    def _capture_graphs(self, vocab_size: int, max_seq_len: int) -> None:
        with torch.cuda.nvtx.range("cuda_graph_capture"):
            self.attn_backend.init_capture_graph(max_seq_len, self.graph_bs_list, device=self.device)
            torch.cuda.synchronize(self.device)
            self.buffer = GraphCaptureBuffer.init(self.max_graph_bs, vocab_size, self.device)

            pool = None
            for bs in sorted(self.graph_bs_list, reverse=True):
                graph = torch.cuda.CUDAGraph()
                batch = Batch(reqs=[self.dummy_req] * bs, phase="decode")
                batch.padded_reqs = batch.reqs
                batch.positions = self.buffer.positions[:bs]
                batch.out_loc = self.buffer.out_loc[:bs]
                self.attn_backend.prepare_for_capture(batch)

                # Warm-up (eager) then capture.
                self.buffer.logits[:bs] = self.model.forward(
                    self.buffer.input_ids[:bs],
                    paged_kv_cache=self.mha_kv_cache,
                    batch=batch,
                )
                with torch.cuda.graph(graph, pool=pool, stream=torch.cuda.current_stream()):
                    self.buffer.logits[:bs] = self.model.forward(
                        self.buffer.input_ids[:bs],
                        paged_kv_cache=self.mha_kv_cache,
                        batch=batch,
                    )
                if pool is None:
                    pool = graph.pool()
                self.graph_map[bs] = graph

    def can_use_cuda_graph(self, batch: Batch) -> bool:
        return batch.is_decode and 0 < batch.size <= self.max_graph_bs

    def pad_batch(self, batch: Batch) -> None:
        if self.can_use_cuda_graph(batch):
            padded_size = next(bs for bs in self.graph_bs_list if bs >= batch.size)
            batch.padded_reqs = batch.reqs + [self.dummy_req] * (padded_size - batch.size)
        else:
            batch.padded_reqs = batch.reqs

    def replay(self, batch: Batch) -> torch.Tensor:
        assert self.can_use_cuda_graph(batch)
        assert self.buffer is not None
        padded_size = batch.padded_size
        self.buffer.copy_from(batch, padded_size)
        batch.input_ids = self.buffer.input_ids[:padded_size]
        batch.positions = self.buffer.positions[:padded_size]
        batch.out_loc = self.buffer.out_loc[:padded_size]
        self.attn_backend.prepare_for_replay(batch)
        self.graph_map[padded_size].replay()
        return self.buffer.logits[:batch.size]

    def destroy(self) -> None:
        self.graph_map.clear()
        self.buffer = None
        gc.collect()
