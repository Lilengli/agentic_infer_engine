"""Static contiguous KV cache for Scenario 1 (B=1..4): zero PagedAttention overhead & ACLGraph-safe."""

from __future__ import annotations

import torch


class StaticKVCache:
    """Pre-allocated contiguous KV cache: [num_layers, max_batch, local_kv_heads, max_seq_len, head_dim].

    Why static contiguous instead of PagedAttention for Scenario 1 (B=1..4)?
    - Eliminates block-table indirection, slot-mapping kernels, and block-manager CPU overhead.
    - Guarantees fixed device memory addresses across all decode steps for ACLGraph capture/replay.
    - For Qwen3-30B-A3B with TP=4 (local_kv_heads=1, head_dim=128, 48 layers, BF16):
      max_batch=4, max_seq_len=8192 uses only 48 * 2 * 4 * 1 * 8192 * 128 * 2 B = ~768 MB per NPU!
    """

    def __init__(
        self,
        num_layers: int,
        max_batch: int,
        local_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.num_layers = num_layers
        self.max_batch = max_batch
        self.local_kv_heads = local_kv_heads
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = device

        # Layout: BNSD -> [B, N_kv, S, D] per layer for direct CANN FIA/PFA consumption
        self.k_cache = torch.zeros(
            (num_layers, max_batch, local_kv_heads, max_seq_len, head_dim),
            dtype=dtype,
            device=device,
        )
        self.v_cache = torch.zeros(
            (num_layers, max_batch, local_kv_heads, max_seq_len, head_dim),
            dtype=dtype,
            device=device,
        )

    def reset(self) -> None:
        # No need to zero entire buffer between requests; decode masks strictly by seq_len.
        pass

    def update_prefill(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write prefill K/V [B, N_kv, S, D] into contiguous slice [start_pos : start_pos + S]."""
        bsz, _, seq_len, _ = k.shape
        end_pos = start_pos + seq_len
        if end_pos > self.max_seq_len:
            raise ValueError(f"Sequence length {end_pos} exceeds max_seq_len={self.max_seq_len}")
        self.k_cache[layer_idx, :bsz, :, start_pos:end_pos, :].copy_(k)
        self.v_cache[layer_idx, :bsz, :, start_pos:end_pos, :].copy_(v)
        return (
            self.k_cache[layer_idx, :bsz, :, :end_pos, :],
            self.v_cache[layer_idx, :bsz, :, :end_pos, :],
        )

    def update_decode_static(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        pos_index: torch.Tensor,
        bsz: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """ACLGraph-safe single-token KV update using index_copy_ with a static device pos_index [1].

        Args:
            k, v: [B, N_kv, 1, D]
            pos_index: int64 tensor of shape [1] on device holding the current decode position.
        Returns:
            Full static view [B, N_kv, max_seq_len, D] so tensor shapes remain invariant in ACLGraph.
        """
        k_layer = self.k_cache[layer_idx, :bsz]
        v_layer = self.v_cache[layer_idx, :bsz]
        k_layer.index_copy_(2, pos_index, k)
        v_layer.index_copy_(2, pos_index, v)
        return k_layer, v_layer
