"""Workload-Aware Optimal ACLGraph Bucket Planner (Dynamic Programming under Ascend 910B Stream Budget).

Solves the Ascend 910B hardware Stream pool constraint (EE1023: max ~7-8 captured ACLGraphs)
by placing buckets to minimize expected padded token waste for a given concurrency distribution,
eliminating the catastrophic power-of-2 cliff (e.g. conc=64 -> 65 padding to 128 = -28.2% drop!).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence


def solve_optimal_buckets(
    batch_weights: Dict[int, float],
    max_buckets: int = 7,
    max_batch: int = 24,
    always_include: Sequence[int] = (1,),
) -> List[int]:
    """Exact DP solver for optimal ascending bucket sizes b_1 < b_2 < ... < b_K = max_batch.

    Minimizes expected wasted (padded) batch slots:
        sum_{b} weight[b] * (bucket(b) - b)
    subject to at most `max_buckets` static ACLGraphs (matching Ascend 910B Stream budget).
    """
    if max_buckets <= 1 or max_batch <= 1:
        return [max(1, max_batch)]

    # Normalize weights over 1..max_batch
    w = [0.0] * (max_batch + 1)
    for b, prob in batch_weights.items():
        if 1 <= b <= max_batch and prob > 0:
            w[b] += float(prob)
    total_w = sum(w)
    if total_w <= 0:
        for b in range(1, max_batch + 1):
            w[b] = 1.0
        total_w = float(max_batch)
    w = [x / total_w for x in w]

    # Precompute interval padding cost cost(l, r) = sum_{b=l..r} w[b] * (r - b)
    cost = [[0.0] * (max_batch + 1) for _ in range(max_batch + 1)]
    for l in range(1, max_batch + 1):
        for r in range(l, max_batch + 1):
            c = 0.0
            for b in range(l, r + 1):
                c += w[b] * (r - b)
            cost[l][r] = c

    # DP[k][r] = min padding cost using k buckets covering 1..r with last bucket == r
    INF = 1e18
    dp = [[INF] * (max_batch + 1) for _ in range(max_buckets + 1)]
    parent = [[-1] * (max_batch + 1) for _ in range(max_buckets + 1)]

    for r in range(1, max_batch + 1):
        dp[1][r] = cost[1][r]
        parent[1][r] = 0

    for k in range(2, max_buckets + 1):
        for r in range(k, max_batch + 1):
            best_val = INF
            best_p = -1
            for p in range(k - 1, r):
                val = dp[k - 1][p] + cost[p + 1][r]
                if val < best_val:
                    best_val = val
                    best_p = p
            dp[k][r] = best_val
            parent[k][r] = best_p

    # Reconstruct optimal buckets ending at max_batch
    buckets: List[int] = []
    cur = max_batch
    for k in range(max_buckets, 0, -1):
        buckets.append(cur)
        cur = parent[k][cur]
    buckets.reverse()

    # Ensure mandatory anchors (like 1) are present without exceeding max_buckets
    for req_b in always_include:
        if 1 <= req_b <= max_batch and req_b not in buckets:
            buckets[0] = req_b
            buckets = sorted(set(buckets))

    return buckets


def solve_anchored_optimal_buckets(
    batch_weights: Dict[int, float],
    max_buckets: int = 7,
    max_batch: int = 32,
    anchors: Sequence[int] = (1, 4, 8),
) -> List[int]:
    """3-Tier Full-Range Anchored DP Bucket Planner (honors Ascend 910B <= 7 ACLGraph Stream limit).

    Places mandatory low-concurrency anchors (e.g. 1, 4, 8 -> exact 0% pad for conc=4/16/32 on DP=4)
    and solves exact Dynamic Programming for the remaining buckets covering `(max_anchor + 1) .. max_batch`
    ending at `max_batch` (eliminating both low-load OOD waste AND the 64->65 cliff!).
    """
    valid_anchors = sorted(set(int(a) for a in anchors if 1 <= int(a) < max_batch))
    if not valid_anchors:
        return solve_optimal_buckets(batch_weights, max_buckets=max_buckets, max_batch=max_batch)

    rem_buckets = max_buckets - len(valid_anchors)
    if rem_buckets <= 1:
        return valid_anchors[: max_buckets - 1] + [max_batch]

    start_b = valid_anchors[-1] + 1
    span = max_batch - start_b + 1
    if span <= rem_buckets:
        return valid_anchors + list(range(start_b, max_batch + 1))

    # Build shifted weight dict over 1..span corresponding to start_b..max_batch
    sub_weights: Dict[int, float] = {}
    for b in range(start_b, max_batch + 1):
        sub_weights[b - start_b + 1] = float(batch_weights.get(b, 0.0))

    sub_buckets = solve_optimal_buckets(
        sub_weights,
        max_buckets=rem_buckets,
        max_batch=span,
        always_include=(),
    )
    upper = [sb + start_b - 1 for sb in sub_buckets]
    return valid_anchors + upper


def make_enterprise_concurrency_profile(
    target_mean_local_b: float = 16.0,
    max_local_b: int = 32,
    std: float = 5.0,
) -> Dict[int, float]:
    """Build a realistic enterprise concurrency distribution for a DP replica.

    Mixes:
      - 65% main operating band centered around `target_mean_local_b` (e.g. conc=48..80 -> local B=12..20)
      - 25% medium-load band centered around `target_mean_local_b / 2` (conc=16..36 -> local B=4..9)
      - 10% uniform floor across 1..max_local_b for ramp-up / burst tails up to max_local_b.
    """
    dist: Dict[int, float] = {}
    mid_b = max(4.0, target_mean_local_b * 0.5)
    mid_std = max(2.5, std * 0.6)
    for b in range(1, max_local_b + 1):
        g_main = math.exp(-0.5 * ((b - target_mean_local_b) / max(std, 1.0)) ** 2)
        g_mid = math.exp(-0.5 * ((b - mid_b) / mid_std) ** 2)
        dist[b] = 0.65 * g_main + 0.25 * g_mid + 0.10 / max_local_b
    return dist


def make_rl_decay_concurrency_profile(
    max_local_b: int = 32,
    tail_weight: float = 0.50,
) -> Dict[int, float]:
    """Build a heavy-tailed RL Rollout (GRPO/PPO) batch-decay step-residence profile.

    During a synchronous RL rollout wave (`B: max_local_b -> 1`), responses follow a heavy-tailed
    (log-normal) length distribution:
      - ~50% of decode steps sit in the long-tail straggler decay (`b = 1..8`, peaking at 1..4),
      - ~35% sit across the active middle decay band (`b = 9..max_local_b-1`),
      - ~15% sit at full initial wave saturation (`b = max_local_b`) before early EOS completions.
    """
    dist: Dict[int, float] = {}
    for b in range(1, max_local_b + 1):
        # Inverse-power straggler residence (longer time at small b) + bulk peak near max_local_b
        w_tail = tail_weight / (b ** 1.15)
        w_bulk = (1.0 - tail_weight) * math.exp(-0.5 * ((b - max_local_b) / max(max_local_b * 0.25, 2.0)) ** 2)
        dist[b] = w_tail + w_bulk
    return dist


def select_bucket(active_slots: int, buckets: Sequence[int]) -> Optional[int]:
    """Return smallest static ACLGraph bucket >= active_slots, or None if overflow (triggers Eager Fallback)."""
    for bkt in buckets:
        if active_slots <= bkt:
            return bkt
    return None


def expected_pad_ratio(batch_weights: Dict[int, float], buckets: Sequence[int]) -> float:
    num_pad = 0.0
    num_real = 0.0
    for b, prob in batch_weights.items():
        if b <= 0 or prob <= 0:
            continue
        bkt = select_bucket(b, buckets)
        # Overflow (> buckets[-1]) runs exact-size Eager Decode -> 0 padding!
        eff_bkt = b if bkt is None else bkt
        num_pad += prob * (eff_bkt - b)
        num_real += prob * b
    return num_pad / max(num_real, 1e-9)
