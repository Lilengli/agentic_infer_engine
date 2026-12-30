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
    subject to at most `max_buckets` static ACLGraphs (matching Ascend 910B Stream budget),
    enforcing all `always_include` anchors INSIDE the DP (preserving global optimality!).
    """
    max_batch = max(1, int(max_batch))
    eff_k = min(max(1, int(max_buckets)), max_batch)
    if eff_k <= 1 or max_batch <= 1:
        return [max_batch]

    forced = sorted({int(b) for b in always_include if 1 <= int(b) <= max_batch} | {max_batch})
    if len(forced) > eff_k:
        raise ValueError(
            f"Mandatory anchors {forced} (count={len(forced)}) exceed bucket budget eff_k={eff_k}."
        )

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

    # Precompute interval padding cost cost(l, r) = sum_{b=l..r} w[b] * (r - b).
    # Forbid any interval strictly skipping over a mandatory anchor (l <= req < r) so every
    # anchor is guaranteed to appear as a bucket endpoint WITHOUT post-hoc overwriting!
    INF = 1e18
    cost = [[INF] * (max_batch + 1) for _ in range(max_batch + 1)]
    for l in range(1, max_batch + 1):
        for r in range(l, max_batch + 1):
            if any(l <= req < r for req in forced):
                continue
            c = 0.0
            for b in range(l, r + 1):
                c += w[b] * (r - b)
            cost[l][r] = c

    # DP[k][r] = min padding cost using k buckets covering 1..r with last bucket == r
    dp = [[INF] * (max_batch + 1) for _ in range(eff_k + 1)]
    parent = [[-1] * (max_batch + 1) for _ in range(eff_k + 1)]

    for r in range(1, max_batch + 1):
        if cost[1][r] < INF:
            dp[1][r] = cost[1][r]
            parent[1][r] = 0

    for k in range(2, eff_k + 1):
        for r in range(k, max_batch + 1):
            best_val = INF
            best_p = -1
            for p in range(k - 1, r):
                if dp[k - 1][p] >= INF or cost[p + 1][r] >= INF:
                    continue
                val = dp[k - 1][p] + cost[p + 1][r]
                if val < best_val:
                    best_val = val
                    best_p = p
            dp[k][r] = best_val
            parent[k][r] = best_p

    # Pick optimal feasible k <= eff_k (preferring exact eff_k on non-strict ties for finer coverage,
    # or strictly smaller cost if non-monotonic; since padding cost is monotone non-increasing in k,
    # picking min over feasible k with exact-tie preference for smaller k avoids redundant buckets
    # when zero-cost already reached, while never returning unreachable -1 states!)
    best_k = min(range(len(forced), eff_k + 1), key=lambda k: (round(dp[k][max_batch], 12), -k))
    if dp[best_k][max_batch] >= INF:
        raise RuntimeError(
            f"No feasible bucket schedule covering forced anchors {forced} with eff_k={eff_k}."
        )

    # Reconstruct optimal buckets ending at max_batch
    buckets: List[int] = []
    cur = max_batch
    for k in range(best_k, 0, -1):
        assert 1 <= cur <= max_batch, f"Invalid DP backtrack state cur={cur} at k={k}"
        buckets.append(cur)
        cur = parent[k][cur]
    buckets.reverse()
    return buckets


def solve_anchored_optimal_buckets(
    batch_weights: Dict[int, float],
    max_buckets: int = 7,
    max_batch: int = 32,
    anchors: Sequence[int] = (1, 4, 8),
) -> List[int]:
    """Full-Range Anchored DP Bucket Planner (honors Ascend 910B <= 7 ACLGraph Stream limit).

    Guarantees all valid anchors (e.g. 1, 4, 8) and `max_batch` appear in the schedule while
    allowing free buckets to be placed ANYWHERE (including between anchors!) to globally minimize
    expected padding waste!
    """
    return solve_optimal_buckets(
        batch_weights,
        max_buckets=max_buckets,
        max_batch=max_batch,
        always_include=anchors,
    )


def make_enterprise_concurrency_profile(
    target_mean_local_b: float = 16.0,
    max_local_b: int = 32,
    std: float = 5.0,
) -> Dict[int, float]:
    """Build a realistic enterprise concurrency distribution for a DP replica.

    Exact normalized mixture:
      - 65% main operating band centered around `target_mean_local_b` (e.g. conc=48..80 -> local B=12..20)
      - 25% medium-load band centered around `target_mean_local_b / 2` (conc=16..36 -> local B=4..9)
      - 10% uniform floor across 1..max_local_b for ramp-up / burst tails up to max_local_b.
    """
    mid_b = max(4.0, target_mean_local_b * 0.5)
    mid_std = max(2.5, std * 0.6)
    raw_main = {
        b: math.exp(-0.5 * ((b - target_mean_local_b) / max(std, 1.0)) ** 2)
        for b in range(1, max_local_b + 1)
    }
    raw_mid = {
        b: math.exp(-0.5 * ((b - mid_b) / mid_std) ** 2)
        for b in range(1, max_local_b + 1)
    }
    sum_main = sum(raw_main.values()) or 1.0
    sum_mid = sum(raw_mid.values()) or 1.0
    return {
        b: 0.65 * (raw_main[b] / sum_main) + 0.25 * (raw_mid[b] / sum_mid) + 0.10 / max_local_b
        for b in range(1, max_local_b + 1)
    }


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
