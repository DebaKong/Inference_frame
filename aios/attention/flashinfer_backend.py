from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from .base import BaseAttentionBackend, BaseAttentionMetadata

if TYPE_CHECKING:
    from ..core import Batch
    from ..kvcache import MHAKVCache
    from ..models import ModelConfig


@dataclass
class FlashInferAttentionMetadata(BaseAttentionMetadata):
    cu_seqlens_q_cpu: torch.Tensor
    cu_seqlens_k_cpu: torch.Tensor
    cu_seqlens_q_gpu: torch.Tensor
    indices: torch.Tensor
    last_page_len_cpu: torch.Tensor
    num_qo_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    pos_encoding_mode: str
    seq_lens_cpu: torch.Tensor
    dtype: torch.dtype
    wrapper: Any
    initialized: bool = False

    def get_last_indices(self, bs: int) -> torch.Tensor:
        return self.cu_seqlens_q_gpu[1 : 1 + bs].to(torch.long) - 1


class FlashInferAttentionBackend(BaseAttentionBackend):
    """FlashInfer paged attention backend.

    Both prefill and decode use flat q/k/v tensors: (total_tokens, heads, head_dim).
    """

    def __init__(
        self,
        config: "ModelConfig",
        kv_dtype: torch.dtype,
        workspace_size: int = 128 * 1024 * 1024,
    ) -> None:
        self.num_heads = config.num_qo_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.kv_dtype = kv_dtype
        self.workspace_size = workspace_size

        self._workspace: torch.Tensor | None = None
        self._prefill_wrapper: Any | None = None
        self._decode_wrapper: Any | None = None
        self._cached_ones_cpu: torch.Tensor = torch.tensor([], dtype=torch.int32)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        paged_kv_cache: "MHAKVCache",
        layer_id: int,
        batch: "Batch",
    ) -> torch.Tensor:
        if batch.is_prefill:
            return self._prefill(q, k, v, paged_kv_cache, layer_id, batch)
        return self._decode(q, k, v, paged_kv_cache, layer_id, batch)

    def _require_flashinfer(self):
        try:
            import flashinfer
        except ImportError as e:
            raise ImportError(
                "FlashInfer attention backend requires a torch/CUDA-compatible "
                "FlashInfer build. Install it with `pip install flashinfer-python`."
            ) from e
        return flashinfer

    def _check_page_size(self, paged_kv_cache: "MHAKVCache") -> None:
        if paged_kv_cache.page_size != 1:
            raise NotImplementedError("FlashInfer backend currently expects page_size=1.")

    def _get_prefill_wrapper(self, device: torch.device):
        if self._prefill_wrapper is None:
            flashinfer = self._require_flashinfer()
            if self._workspace is None:
                self._workspace = torch.empty(self.workspace_size, dtype=torch.uint8, device=device)
            self._prefill_wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                self._workspace, kv_layout="NHD", backend="fa2"
            )
        return self._prefill_wrapper

    def _get_decode_wrapper(self, device: torch.device):
        if self._decode_wrapper is None:
            flashinfer = self._require_flashinfer()
            if self._workspace is None:
                self._workspace = torch.empty(self.workspace_size, dtype=torch.uint8, device=device)
            use_tensor_cores = self.num_heads // self.num_kv_heads >= 4
            self._decode_wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                self._workspace, use_tensor_cores=use_tensor_cores, kv_layout="NHD", backend="fa2"
            )
        return self._decode_wrapper

    def _get_ones_cpu(self, bs: int) -> torch.Tensor:
        if bs <= len(self._cached_ones_cpu):
            return self._cached_ones_cpu[:bs]
        next_len = 1 << (bs - 1).bit_length()
        self._cached_ones_cpu = torch.ones(next_len, dtype=torch.int32, pin_memory=True)
        return self._cached_ones_cpu[:bs]

    def prepare_metadata(self, batch: "Batch") -> FlashInferAttentionMetadata:
        page_table = batch.page_table
        reqs = batch.padded_reqs
        batch_size = len(reqs)

        seqlens_q = [req.extend_len for req in reqs]
        seqlens_k = [req.device_len for req in reqs]
        cpu_kwargs = {"device": "cpu", "dtype": torch.int32, "pin_memory": True}
        device = page_table.device

        seq_lens_cpu = torch.tensor(seqlens_k, **cpu_kwargs)
        cu_seqlens_k_cpu = torch.tensor([0] + seqlens_k, **cpu_kwargs).cumsum_(dim=0)
        cu_seqlens_q_cpu = torch.tensor([0] + seqlens_q, **cpu_kwargs).cumsum_(dim=0)

        metadata = FlashInferAttentionMetadata(
            cu_seqlens_q_cpu=cu_seqlens_q_cpu,
            cu_seqlens_k_cpu=cu_seqlens_k_cpu,
            cu_seqlens_q_gpu=cu_seqlens_q_cpu.to(device, non_blocking=True),
            indices=torch.cat([page_table[req.table_idx, : req.device_len] for req in reqs]),
            last_page_len_cpu=self._get_ones_cpu(batch_size),
            num_qo_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            page_size=1,
            pos_encoding_mode="NONE",
            seq_lens_cpu=seq_lens_cpu,
            dtype=self.kv_dtype,
            wrapper=self._get_decode_wrapper(device) if batch.is_decode else self._get_prefill_wrapper(device),
        )
        batch.attn_metadata = metadata
        return metadata

    def _initialize_metadata_once(self, metadata: FlashInferAttentionMetadata) -> None:
        if metadata.initialized:
            return
        metadata.initialized = True

        # NOTE: graph wrappers are neither the prefill nor the decode wrapper, so
        # the dispatch must be "is prefill -> prefill plan, else -> decode plan"
        # (matching mini-sglang), NOT "is decode -> decode plan".
        if metadata.wrapper is self._prefill_wrapper:
            metadata.wrapper.plan(
                qo_indptr=metadata.cu_seqlens_q_cpu,
                paged_kv_indptr=metadata.cu_seqlens_k_cpu,
                paged_kv_indices=metadata.indices,
                paged_kv_last_page_len=metadata.last_page_len_cpu,
                num_qo_heads=metadata.num_qo_heads,
                num_kv_heads=metadata.num_kv_heads,
                head_dim_qk=metadata.head_dim,
                page_size=metadata.page_size,
                pos_encoding_mode=metadata.pos_encoding_mode,
                seq_lens=metadata.seq_lens_cpu,
                q_data_type=metadata.dtype,
                kv_data_type=metadata.dtype,
                non_blocking=True,
                causal=True,
            )
        else:
            metadata.wrapper.plan(
                indptr=metadata.cu_seqlens_k_cpu,
                indices=metadata.indices,
                last_page_len=metadata.last_page_len_cpu,
                num_qo_heads=metadata.num_qo_heads,
                num_kv_heads=metadata.num_kv_heads,
                head_dim=metadata.head_dim,
                page_size=metadata.page_size,
                pos_encoding_mode=metadata.pos_encoding_mode,
                seq_lens=metadata.seq_lens_cpu,
                data_type=metadata.dtype,
                q_data_type=metadata.dtype,
                kv_data_type=metadata.dtype,
                non_blocking=True,
            )

    def _kv_cache_for_flashinfer(
        self, paged_kv_cache: "MHAKVCache", layer_id: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k_cache = paged_kv_cache.k_cache(layer_id)
        v_cache = paged_kv_cache.v_cache(layer_id)
        k_cache = k_cache.view(-1, 1, k_cache.shape[1], k_cache.shape[3])
        v_cache = v_cache.view(-1, 1, v_cache.shape[1], v_cache.shape[3])
        # k_cache shape: (num_pages, page_size, num_kv_heads, head_dim)
        # FlashInfer NHD layout expects (num_pages, page_size, num_kv_heads, head_dim).
        return k_cache, v_cache

    def _prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        paged_kv_cache: "MHAKVCache",
        layer_id: int,
        batch: "Batch",
    ) -> torch.Tensor:
        assert batch.is_prefill, "prefill backend expects a prefill batch"
        self._check_page_size(paged_kv_cache)
        metadata = batch.attn_metadata
        assert isinstance(metadata, FlashInferAttentionMetadata)
        self._initialize_metadata_once(metadata)

        paged_kv_cache.store_kv(k, v, batch.out_loc.view(-1), layer_id)
        attn_output = metadata.wrapper.run(q, self._kv_cache_for_flashinfer(paged_kv_cache, layer_id))
        return attn_output.reshape(q.size(0), -1)

    def _decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        paged_kv_cache: "MHAKVCache",
        layer_id: int,
        batch: "Batch",
    ) -> torch.Tensor:
        assert batch.is_decode, "decode backend expects a decode batch"
        self._check_page_size(paged_kv_cache)
        bsz = batch.size
        assert q.size(0) == bsz, "decode batch must contain one flat token per request"
        metadata = batch.attn_metadata
        assert isinstance(metadata, FlashInferAttentionMetadata)
        self._initialize_metadata_once(metadata)

        paged_kv_cache.store_kv(k, v, batch.out_loc.view(-1), layer_id)
        attn_output = metadata.wrapper.run(q, self._kv_cache_for_flashinfer(paged_kv_cache, layer_id))
        return attn_output.reshape(bsz, -1)

    # ---- CUDA graph capture ----

    def init_capture_graph(self, max_seq_len: int, bs_list: list[int], device: torch.device | None = None) -> None:
        """Pre-allocate capture buffers for decode CUDA graphs."""
        self.capture_bs = sorted(bs_list)
        self.max_graph_bs = max(bs_list) if bs_list else 0
        self.graph_wrappers: dict[int, Any] = {}
        # Ensure the workspace exists before capture (FlashInfer needs it eagerly).
        if self._workspace is None:
            if device is None:
                device = torch.device("cuda")
            self._workspace = torch.empty(self.workspace_size, dtype=torch.uint8, device=device)
        dev = device if device is not None else self._workspace.device
        # Static capture buffers: cu_seqlens_k, indices, last_page_len, seq_lens.
        max_bs = self.max_graph_bs
        self._capture_cu_seqlens_k = torch.arange(max_bs + 1, dtype=torch.int32, device=dev)
        self._capture_indices = torch.zeros(max_bs * max_seq_len, dtype=torch.int32, device=dev)
        self._capture_last_page_len = torch.ones(max_bs, dtype=torch.int32, device=dev)
        self._capture_seq_lens = torch.ones(max_bs, dtype=torch.int32, device=dev)

    def prepare_for_capture(self, batch: Batch) -> None:
        from flashinfer import CUDAGraphBatchDecodeWithPagedKVCacheWrapper

        bs = batch.padded_size
        assert bs in self.capture_bs, f"batch size {bs} not in capture list"
        if bs in self.graph_wrappers:
            return
        flashinfer = self._require_flashinfer()
        if self._workspace is None:
            self._workspace = torch.empty(self.workspace_size, dtype=torch.uint8, device=batch.input_ids.device)
        use_tensor_cores = self.num_heads // self.num_kv_heads >= 4
        wrapper = CUDAGraphBatchDecodeWithPagedKVCacheWrapper(
            self._workspace,
            kv_layout="NHD",
            use_tensor_cores=use_tensor_cores,
            indptr_buffer=self._capture_cu_seqlens_k[: bs + 1],
            indices_buffer=self._capture_indices,
            last_page_len_buffer=self._capture_last_page_len[:bs],
        )
        wrapper._backend = "fa2"
        self.graph_wrappers[bs] = wrapper
        # Bind the metadata to this graph wrapper and plan it once.
        self.prepare_metadata(batch)
        metadata = batch.attn_metadata
        metadata.wrapper = wrapper
        self._initialize_metadata_once(metadata)

    def prepare_for_replay(self, batch: Batch) -> None:
        metadata = batch.attn_metadata
        bs = batch.padded_size
        assert bs in self.graph_wrappers, f"no captured graph for bs={bs}"
        metadata.wrapper = self.graph_wrappers[bs]
        metadata.initialized = True
        
        