from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from aios.layers import(
    BaseOP,
    Embedding,
    Linear,
    LinearColParallelMerged,
    LinearQKVMerged,
    LMHead,
    OPList,
    RMSNorm,
    RMSNormFused,
    RotaryEmbedding,
    apply_rotary_pos_emb,
    silu_and_mul,
)

from .base import BaseLLMModel

if TYPE_CHECKING:
    from .config import ModelConfig
    from aios.kvcache import MHAKVCache
    from aios.core import Batch, Req
    from aios.attention import BaseAttentionBackend


class Qwen3Attention(BaseOP):
    def __init__(self, config: ModelConfig, layer_idx: int, attn_backend: BaseAttentionBackend | None = None):
        self.num_heads = config.num_qo_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self._scale = config.head_dim ** -0.5
        self._layer_idx = layer_idx

        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        # attn_backend is optional: only the batched (varlen) path uses it. The
        # single-request (dynamic / paged bsz=1) path computes attention inline.
        self._attn_backend = attn_backend

        # Fused QKV projection: one GEMM computes [Q | K | V].
        self.qkv_proj = LinearQKVMerged(config.hidden_size, self.q_size, self.kv_size)
        self.o_proj = Linear(self.num_heads * self.head_dim, config.hidden_size)

        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        paged_kv_cache: MHAKVCache | None = None,
        batch: Batch | None = None,
    ) -> torch.Tensor:
        # ---- Batched (varlen) path: hidden_states is flat (total_tokens, hidden). ----
        if batch is not None and paged_kv_cache is not None:
            return self._forward_batched(hidden_states, position_embeddings, paged_kv_cache, batch)

        # # ---- Single-request path (dynamic / paged bsz=1): keep (B, S, H, D) layout. ----
        # B, S, _ = hidden_states.shape

        # qkv = self.qkv_proj.forward(hidden_states)
        # q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        # q = q.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        # k = k.view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        # v = v.view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # q = self.q_norm.forward(q)
        # k = self.k_norm.forward(k)

        # cos, sin = position_embeddings
        # q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # if paged_kv_cache is not None:
        #     assert req is not None and req.block_table is not None, "req.block_table is required with paged_kv_cache"
        #     assert B == 1, "Paged KV path only supports bsz=1 in current path this way"

        #     block_table = req.block_table
        #     out_loc = block_table[req.cached_len : req.cached_len + S]

        #     k_to_store = k[0].transpose(0, 1)
        #     v_to_store = v[0].transpose(0, 1)
        #     paged_kv_cache.store_kv(k_to_store, v_to_store, out_loc, self._layer_idx)

        #     all_locs = block_table[: req.cached_len + S]
        #     k = paged_kv_cache.k_cache(self._layer_idx)[all_locs, :, 0, :].transpose(0, 1).unsqueeze(0)
        #     v = paged_kv_cache.v_cache(self._layer_idx)[all_locs, :, 0, :].transpose(0, 1).unsqueeze(0)

        # elif kv_cache is not None:
        #     k, v = kv_cache.update(self._layer_idx, k, v)

        # k = repeat_kv(k, self.num_kv_groups)
        # v = repeat_kv(v, self.num_kv_groups)

        # attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self._scale + attention_mask
        # attn_probs = F.softmax(attn_weights, dim = -1, dtype = torch.float32).to(v.dtype)
        # attn_output = torch.matmul(attn_probs, v)
        # attn_output = attn_output.transpose(1, 2).reshape(B, S, -1)

        # return self.o_proj.forward(attn_output)

    def _forward_batched(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        paged_kv_cache: MHAKVCache,
        batch: Batch,
    ) -> torch.Tensor:
        """Varlen batched path: flat (total_tokens, heads, head_dim) tensors."""
        assert self._attn_backend is not None, "attn_backend is required for batched path"
        total_tokens = hidden_states.shape[0]

        qkv = self.qkv_proj.forward(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.view(total_tokens, self.num_heads, self.head_dim)
        k = k.view(total_tokens, self.num_kv_heads, self.head_dim)
        v = v.view(total_tokens, self.num_kv_heads, self.head_dim)

        q = self.q_norm.forward(q)
        k = self.k_norm.forward(k)

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        attn_output = self._attn_backend.forward(q, k, v, paged_kv_cache, self._layer_idx, batch)
        return self.o_proj.forward(attn_output)


class Qwen3MLP(BaseOP):
    def __init__(self, config: ModelConfig):
        # Fused gate/up projection: one GEMM computes [gate | up].
        self.gate_up_proj = LinearColParallelMerged(
            config.hidden_size, [config.intermediate_size, config.intermediate_size]
        )
        self.down_proj = Linear(config.intermediate_size, config.hidden_size)
        # Dispatch activation by config (like mini-sglang GatedMLP)
        match config.hidden_act:
            case "silu":
                self._act_fn = silu_and_mul
            case act_fn:
                raise ValueError(f"Unsupported activation: {act_fn}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_up_proj.forward(x)
        return self.down_proj.forward(self._act_fn(gate_up))


class Qwen3DecoderLayer(BaseOP):
    def __init__(self, config: ModelConfig, layer_idx: int, attn_backend: BaseAttentionBackend | None = None):
        self._layer_idx = layer_idx
        self.self_attn = Qwen3Attention(config, layer_idx, attn_backend=attn_backend)
        self.mlp = Qwen3MLP(config)
        # RMSNormFused fuses residual-add into the norm kernel (fused_add_rmsnorm).
        self.input_layernorm = RMSNormFused(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNormFused(config.hidden_size, config.rms_norm_eps)

    def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            paged_kv_cache: MHAKVCache | None = None,
            batch: Batch | None = None,
            residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Fused: input_layernorm(x, residual) == rmsnorm(x + residual)
        hidden_states, residual = self.input_layernorm.forward(hidden_states, residual)
        with torch.cuda.nvtx.range("attention"):
            hidden_states = self.self_attn.forward(hidden_states, position_embeddings, paged_kv_cache=paged_kv_cache, batch=batch)

        # Fused: post_attention_layernorm(x, residual) == rmsnorm(x + residual)
        hidden_states, residual = self.post_attention_layernorm.forward(hidden_states, residual)
        with torch.cuda.nvtx.range("mlp"):
            hidden_states = self.mlp.forward(hidden_states)

        return hidden_states, residual


class Qwen3Model(BaseOP):
    def __init__(self, config: ModelConfig, attn_backend: BaseAttentionBackend | None = None):
        self.embed_tokens = Embedding(config.vocab_size, config.hidden_size)
        self.layers = OPList([Qwen3DecoderLayer(config, i, attn_backend=attn_backend) for i in range(config.num_layers)])
        self.norm = RMSNormFused(config.hidden_size, config.rms_norm_eps)
        self._rotary_emb = RotaryEmbedding(config.head_dim, config.max_position_embeddings, config.rope_theta)

    def forward(self, input_ids: torch.Tensor, paged_kv_cache: MHAKVCache | None = None, batch: Batch | None = None) -> torch.Tensor:
        with torch.cuda.nvtx.range("embedding"):
            hidden_states = self.embed_tokens.forward(input_ids)

        if batch is not None:
            # Batched varlen path: input_ids is flat (total_tokens,), positions come from batch.
            position_ids = batch.positions
            position_embeddings = self._rotary_emb.forward(position_ids)

            residual: torch.Tensor | None = None
            for layer in self.layers.op_list:
                with torch.cuda.nvtx.range(f"layer_{layer._layer_idx}"):
                    hidden_states, residual = layer.forward(hidden_states, position_embeddings, paged_kv_cache=paged_kv_cache, batch=batch, residual=residual)

            with torch.cuda.nvtx.range("final_norm"):
                return self.norm.forward(hidden_states, residual)[0]

        # # ---- Single-request path (dynamic / paged bsz=1) ----
        # bsz, seq_len = input_ids.shape

        # if paged_kv_cache is not None:
        #     assert req is not None, "req is required with paged_kv_cache"
        #     past_len = req.cached_len
        # else:
        #     past_len = kv_cache.get_seq_len() if kv_cache is not None else 0

        # position_ids = torch.arange(past_len, past_len + seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        # position_embeddings = self._rotary_emb.forward(position_ids)

        # total_kv_len = past_len + seq_len
        # q_positions = torch.arange(past_len, past_len + seq_len, device=input_ids.device).unsqueeze(1)
        # k_positions = torch.arange(total_kv_len, device=input_ids.device).unsqueeze(0)
        # causal_mask = torch.where(
        #     k_positions > q_positions,
        #     torch.tensor(float("-inf"), device=input_ids.device, dtype=hidden_states.dtype),
        #     torch.tensor(0.0, device=input_ids.device, dtype=hidden_states.dtype),
        # ).unsqueeze(0).unsqueeze(0)

        # residual: torch.Tensor | None = None
        # for layer in self.layers.op_list:
        #     hidden_states, residual = layer.forward(hidden_states, causal_mask, position_embeddings, kv_cache = kv_cache, paged_kv_cache=paged_kv_cache, req=req, batch=None, residual=residual)

        # return self.norm.forward(hidden_states, residual)[0]



class Qwen3ForCausalLM(BaseLLMModel):
    def __init__(self, config: ModelConfig, attn_backend: BaseAttentionBackend | None = None):
        self.model = Qwen3Model(config, attn_backend=attn_backend)
        self.lm_head = LMHead(
            config.vocab_size,
            config.hidden_size,
            tie_word_embeddings = config.tie_word_embeddings,
            tied_embedding = self.model.embed_tokens if config.tie_word_embeddings else None,
        )

    def forward(self, input_ids: torch.Tensor, paged_kv_cache: MHAKVCache | None = None, batch: Batch | None = None) -> torch.Tensor:
        hidden_states = self.model.forward(input_ids, paged_kv_cache=paged_kv_cache, batch=batch)
        return self.lm_head.forward(hidden_states)