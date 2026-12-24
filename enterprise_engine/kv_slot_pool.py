"""Continuous-Batching Per-Request KV Slot Pool (Variable Sequence Lengths, ACLGraph-Safe).

Unlike Scenario 1's shared-position static KV cache, Regime II serves asynchronous requests
that arrive and finish at different steps with heterogeneous prompt and generation lengths.

Design:
- Pre-allocates contiguous BNSD pool [num_layers, max_slots, local_kv_heads, max_seq_len, head_dim].
- Tracks per-slot occupancy & independent `seq_len[slot]`.
- Reuses freed slots immediately so the active prefix `[0 : active_span]` stays compact,
  enabling zero-copy `k_cache[layer, :B_bkt]` slicing and single-op `scatter_` updates in ACLGraph!
"""

from __future__ import annotations

from typing import List, Optional

import torch


class ContinuousKVSlotPool:
    def __init__(
        self,
        num_layers: int,
        max_slots: int,
        local_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.num_layers = num_layers
        self.max_slots = max_slots
        self.local_kv_heads = local_kv_heads
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = device

        # Contiguous BNSD pool: for Qwen3-30B-A3B TP=1, max_slots=24, max_seq=2048 -> ~4.5 GB!
        self.k_cache = torch.zeros(
            (num_layers, max_slots, local_kv_heads, max_seq_len, head_dim),
            dtype=dtype,
            device=device,
        )
        self.v_cache = torch.zeros(
            (num_layers, max_slots, local_kv_heads, max_seq_len, head_dim),
            dtype=dtype,
            device=device,
        )

        # Host slot allocator state
        self.occupied: List[bool] = [False] * max_slots
        self.seq_lens: List[int] = [0] * max_slots

    def allocate_slot(self) -> Optional[int]:
        """Allocate lowest-index free slot to keep active_span = max_occupied_slot + 1 minimal!"""
        for s in range(self.max_slots):
            if not self.occupied[s]:
                self.occupied[s] = True
                self.seq_lens[s] = 0
                return s
        return None

    def free_slot(self, slot_id: int) -> None:
        self.occupied[slot_id] = False
        self.seq_lens[slot_id] = 0

    def active_span(self) -> int:
        """Smallest prefix length covering all currently occupied slots."""
        for s in range(self.max_slots - 1, -1, -1):
            if self.occupied[s]:
                return s + 1
        return 0

    def num_active(self) -> int:
        return sum(1 for x in self.occupied if x)

    def num_free(self) -> int:
        return self.max_slots - self.num_active()

    def clone_prefix_slots(
        self,
        src_slot: int,
        dst_slots: List[int],
        seq_len: int,
    ) -> None:
        """GRPO Shared-Prefix KV Clone: copy [0:seq_len] KV prefix across all layers in O(1) ops!

        Avoids recomputing identical prompt prefill G-1 times across a GRPO rollout group.
        """
        if not dst_slots or seq_len <= 0:
            return
        if seq_len > self.max_seq_len:
            raise ValueError(f"Clone seq_len={seq_len} exceeds max_seq_len={self.max_seq_len}")
        src_k = self.k_cache[:, src_slot, :, :seq_len, :]
        src_v = self.v_cache[:, src_slot, :, :seq_len, :]
        for dst in dst_slots:
            self.k_cache[:, dst, :, :seq_len, :].copy_(src_k)
            self.v_cache[:, dst, :, :seq_len, :].copy_(src_v)
            self.seq_lens[dst] = seq_len

    def move_slot(self, src_slot: int, dst_slot: int, seq_len: int) -> None:
        """O(1) KV Slot Compaction: relocate an active straggler slot from high index to low free slot."""
        if src_slot == dst_slot:
            return
        if seq_len > self.max_seq_len:
            raise ValueError(f"Move seq_len={seq_len} exceeds max_seq_len={self.max_seq_len}")
        if seq_len > 0:
            self.k_cache[:, dst_slot, :, :seq_len, :].copy_(self.k_cache[:, src_slot, :, :seq_len, :])
            self.v_cache[:, dst_slot, :, :seq_len, :].copy_(self.v_cache[:, src_slot, :, :seq_len, :])
        self.occupied[dst_slot] = True
        self.seq_lens[dst_slot] = seq_len
        self.occupied[src_slot] = False
        self.seq_lens[src_slot] = 0

    def write_chunk_prefill(
        self,
        layer_idx: int,
        slot_id: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write a prefill chunk k/v [1, N_kv, S_chunk, D] into slot `slot_id` at [start_pos : start_pos + S_chunk].

        Returns the valid prefix KV [1, N_kv, end_pos, D] for causal chunked-prefill attention!
        """
        s_chunk = k.shape[2]
        end_pos = start_pos + s_chunk
        if end_pos > self.max_seq_len:
            raise ValueError(f"Chunk end_pos={end_pos} exceeds max_seq_len={self.max_seq_len}")
        self.k_cache[layer_idx, slot_id : slot_id + 1, :, start_pos:end_pos, :].copy_(k)
        self.v_cache[layer_idx, slot_id : slot_id + 1, :, start_pos:end_pos, :].copy_(v)
        return (
            self.k_cache[layer_idx, slot_id : slot_id + 1, :, :end_pos, :],
            self.v_cache[layer_idx, slot_id : slot_id + 1, :, :end_pos, :],
        )

    def scatter_decode_varpos(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        positions: torch.Tensor,
        b_bkt: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """ACLGraph-safe variable-position KV update for B_bkt heterogeneous requests!

        Args:
            k, v: [B_bkt, N_kv, 1, D]
            positions: [B_bkt] int64 device tensor (each request's independent position!)
        Returns:
            Contiguous static slice [B_bkt, N_kv, max_seq_len, D] for FIA!
        """
        k_slice = self.k_cache[layer_idx, :b_bkt]
        v_slice = self.v_cache[layer_idx, :b_bkt]
        idx_4d = positions.view(b_bkt, 1, 1, 1).expand(b_bkt, self.local_kv_heads, 1, self.head_dim)
        k_slice.scatter_(2, idx_4d, k)
        v_slice.scatter_(2, idx_4d, v)
        return k_slice, v_slice
