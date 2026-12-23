"""Workload-Aware Optimal ACLGraph Bucket Planner (Dynamic Programming under Ascend 910B Stream Budget).

Solves the Ascend 910B hardware Stream pool constraint (EE1023: max ~7-8 captured ACLGraphs)
by placing buckets to minimize expected padded token waste for a given concurrency distribution,
eliminating the catastrophic power-of-2 cliff (e.g. conc=64 -> 65 padding to 128 = -28.2% drop!).
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence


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


def make_enterprise_concurrency_profile(
    target_mean_local_b: float = 16.0,
    max_local_b: int = 24,
    std: float = 5.0,
) -> Dict[int, float]:
    """Build a realistic enterprise concurrency distribution for a DP replica.

    Mixes:
      - 65% main operating band centered around `target_mean_local_b` (e.g. conc=48..72 -> local B=12..18)
      - 25% medium-load band centered around `target_mean_local_b / 2` (conc=16..36 -> local B=4..9)
      - 10% uniform floor across 1..max_local_b for ramp-up / cool-down tails.
    """
    dist: Dict[int, float] = {}
    mid_b = max(4.0, target_mean_local_b * 0.5)
    mid_std = max(2.5, std * 0.6)
    for b in range(1, max_local_b + 1):
        g_main = math.exp(-0.5 * ((b - target_mean_local_b) / max(std, 1.0)) ** 2)
        g_mid = math.exp(-0.5 * ((b - mid_b) / mid_std) ** 2)
        dist[b] = 0.65 * g_main + 0.25 * g_mid + 0.10 / max_local_b
    return dist


def select_bucket(active_slots: int, buckets: Sequence[int]) -> int:
    for bkt in buckets:
        if active_slots <= bkt:
            return bkt
    return buckets[-1]


def expected_pad_ratio(batch_weights: Dict[int, float], buckets: Sequence[int]) -> float:
    num_pad = 0.0
    num_real = 0.0
    for b, prob in batch_weights.items():
        if b <= 0 or prob <= 0:
            continue
        bkt = select_bucket(b, buckets)
        num_pad += prob * (bkt - b)
        num_real += prob * b
    return num_pad / max(num_real, 1e-9)
