"""µSmith-Ascend: Scenario-1 Specialized LLM Serving Engine for Qwen3-30B-A3B on 4× Ascend 910B2C."""

from .config import Qwen3MoEConfig
from .engine import SpecializedEngine, EngineConfig

__all__ = ["Qwen3MoEConfig", "SpecializedEngine", "EngineConfig"]
