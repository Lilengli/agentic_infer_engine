"""Qwen3-30B-A3B configuration loader (reads HuggingFace config.json directly)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class Qwen3MoEConfig:
    hidden_size: int = 2048
    intermediate_size: int = 6144
    moe_intermediate_size: int = 768
    num_hidden_layers: int = 48
    num_attention_heads: int = 32
    num_key_value_heads: int = 4
    head_dim: int = 128
    num_experts: int = 128
    num_experts_per_tok: int = 8
    decoder_sparse_step: int = 1
    mlp_only_layers: List[int] = field(default_factory=list)
    norm_topk_prob: bool = True
    vocab_size: int = 151936
    max_position_embeddings: int = 40960
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    bos_token_id: int = 151643
    eos_token_id: int = 151645

    @classmethod
    def from_pretrained(cls, model_dir: str | Path) -> "Qwen3MoEConfig":
        cfg_path = Path(model_dir) / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"config.json not found in {model_dir}")
        with open(cfg_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        eos = raw.get("eos_token_id", 151645)
        if isinstance(eos, list):
            eos = int(eos[0])

        head_dim = raw.get(
            "head_dim",
            raw["hidden_size"] // raw["num_attention_heads"],
        )

        return cls(
            hidden_size=int(raw["hidden_size"]),
            intermediate_size=int(raw.get("intermediate_size", 6144)),
            moe_intermediate_size=int(raw.get("moe_intermediate_size", 768)),
            num_hidden_layers=int(raw["num_hidden_layers"]),
            num_attention_heads=int(raw["num_attention_heads"]),
            num_key_value_heads=int(raw["num_key_value_heads"]),
            head_dim=int(head_dim),
            num_experts=int(raw.get("num_experts", 128)),
            num_experts_per_tok=int(raw.get("num_experts_per_tok", 8)),
            decoder_sparse_step=int(raw.get("decoder_sparse_step", 1)),
            mlp_only_layers=list(raw.get("mlp_only_layers", [])),
            norm_topk_prob=bool(raw.get("norm_topk_prob", True)),
            vocab_size=int(raw["vocab_size"]),
            max_position_embeddings=int(raw.get("max_position_embeddings", 40960)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float(raw.get("rope_theta", 1000000.0)),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
            attention_bias=bool(raw.get("attention_bias", False)),
            bos_token_id=int(raw.get("bos_token_id", 151643)),
            eos_token_id=int(eos),
        )

    def is_moe_layer(self, layer_idx: int) -> bool:
        if layer_idx in self.mlp_only_layers:
            return False
        return (self.num_experts > 0) and ((layer_idx + 1) % self.decoder_sparse_step == 0)
