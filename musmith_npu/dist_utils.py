"""Distributed runtime & NPU device helpers (4-card Ascend 910B2C HCCL + CPU mock fallback)."""

from __future__ import annotations

import os
from dataclasses import dataclass
import torch
import torch.distributed as dist

try:
    import torch_npu  # noqa: F401
    HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()
except Exception:
    HAS_NPU = False


@dataclass
class DistContext:
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    device: torch.device = torch.device("cpu")
    is_npu: bool = False

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def init_distributed(force_cpu: bool = False) -> DistContext:
    """Initialize HCCL (on NPU) or Gloo (on CPU) process group cleanly."""
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    use_npu = HAS_NPU and not force_cpu
    if use_npu:
        # Ensure cross-plane HCCL works on 4× Ascend 910B2C
        os.environ.setdefault("HCCL_INTRA_ROCE_ENABLE", "1")
        torch.npu.set_device(local_rank)
        device = torch.device(f"npu:{local_rank}")
        backend = "hccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"

    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

    return DistContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
        is_npu=use_npu,
    )


def synchronize(ctx: DistContext) -> None:
    if ctx.is_npu:
        torch.npu.synchronize(ctx.device)


def all_reduce_sum(x: torch.Tensor, ctx: DistContext) -> torch.Tensor:
    if ctx.world_size > 1:
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
    return x


def all_gather_concat(x: torch.Tensor, ctx: DistContext, dim: int = -1) -> torch.Tensor:
    if ctx.world_size == 1:
        return x
    outs = [torch.empty_like(x) for _ in range(ctx.world_size)]
    dist.all_gather(outs, x.contiguous())
    return torch.cat(outs, dim=dim)


def barrier(ctx: DistContext) -> None:
    if ctx.world_size > 1:
        dist.barrier()


def destroy_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()
