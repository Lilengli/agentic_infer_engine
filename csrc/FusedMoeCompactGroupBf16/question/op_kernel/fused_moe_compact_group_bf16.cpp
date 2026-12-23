#include "kernel_operator.h"

using namespace AscendC;

/*
 * Stage-5 BF16 Regime-II Kernel 1: FusedMoeCompactGroupBf16 (AIV, 48 cores, 100% ACLGraph-safe!)
 *
 * Replaces 6+ PyTorch/CANN glue ops (sort + div + index_select + zeros + scatter_add_) for BF16 MoE:
 *   1. Every core reads tiny topk_idx[0..P-1] (<= 4 KB, L2-hot) and computes exact deterministic
 *      O(P + E) counting sort in UB (zero atomics, zero cross-core barriers).
 *   2. Strips ALL empty experts -> writes compact active_experts, active_starts, active_counts,
 *      num_active[1], and inv_perm[B, K].
 *   3. All 48 AIV cores burst-gather x[tok, :] -> x_grouped[gRow, :] in parallel (4 KB burst DataCopy).
 */
extern "C" __global__ __aicore__ void fused_moe_compact_group_bf16(
    GM_ADDR x,
    GM_ADDR topk_idx,
    GM_ADDR x_grouped,
    GM_ADDR inv_perm,
    GM_ADDR active_experts,
    GM_ADDR active_starts,
    GM_ADDR active_counts,
    GM_ADDR num_active,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(t, tiling);

    uint32_t coreIdx = GetBlockIdx();
    if (coreIdx >= t.usedCores) {
        return;
    }

    uint32_t B = t.batchSize;
    uint32_t K = t.topK;
    uint32_t P = t.numPairs;
    uint32_t H = t.hiddenSize;
    uint32_t E = t.numExperts;
    uint32_t usedCores = t.usedCores;

    GlobalTensor<bfloat16_t> xGm, xGrpGm;
    GlobalTensor<int64_t> idxGm;
    GlobalTensor<int32_t> invPermGm, actExpGm, actStartGm, actCntGm, numActGm;

    xGm.SetGlobalBuffer((__gm__ bfloat16_t *)x, static_cast<uint64_t>(B) * H);
    idxGm.SetGlobalBuffer((__gm__ int64_t *)topk_idx, P);

    xGrpGm.SetGlobalBuffer((__gm__ bfloat16_t *)x_grouped, static_cast<uint64_t>(P) * H);
    invPermGm.SetGlobalBuffer((__gm__ int32_t *)inv_perm, P);
    actExpGm.SetGlobalBuffer((__gm__ int32_t *)active_experts, E);
    actStartGm.SetGlobalBuffer((__gm__ int32_t *)active_starts, E);
    actCntGm.SetGlobalBuffer((__gm__ int32_t *)active_counts, E);
    numActGm.SetGlobalBuffer((__gm__ int32_t *)num_active, 1);

    TPipe pipe;
    uint32_t alignH = ((H + 15U) / 16U) * 16U;

    // UB layout (~13.5 KB total out of 192 KB)
    TBuf<TPosition::VECCALC> idxBuf, xRowBuf, invPermBuf;
    TBuf<TPosition::VECCALC> actExpBuf, actStartBuf, actCntBuf, numActBuf;

    pipe.InitBuffer(idxBuf, 512 * sizeof(int64_t));       // 4096 B
    pipe.InitBuffer(xRowBuf, alignH * sizeof(bfloat16_t)); // 4096 B
    pipe.InitBuffer(invPermBuf, 512 * sizeof(int32_t));   // 2048 B
    pipe.InitBuffer(actExpBuf, 256 * sizeof(int32_t));    // 1024 B
    pipe.InitBuffer(actStartBuf, 256 * sizeof(int32_t));  // 1024 B
    pipe.InitBuffer(actCntBuf, 256 * sizeof(int32_t));    // 1024 B
    pipe.InitBuffer(numActBuf, 64);                       // 64 B

    LocalTensor<int64_t> idxUb = idxBuf.Get<int64_t>();
    LocalTensor<bfloat16_t> xRowUb = xRowBuf.Get<bfloat16_t>();
    LocalTensor<int32_t> invPermUb = invPermBuf.Get<int32_t>();
    LocalTensor<int32_t> actExpUb = actExpBuf.Get<int32_t>();
    LocalTensor<int32_t> actStartUb = actStartBuf.Get<int32_t>();
    LocalTensor<int32_t> actCntUb = actCntBuf.Get<int32_t>();
    LocalTensor<int32_t> numActUb = numActBuf.Get<int32_t>();

    event_t evMte2S = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
    event_t evSMte2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE2));
    event_t evSMte3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE3));
    event_t evMte3S = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_S));
    event_t evMte2Mte3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_MTE3));
    event_t evMte3Mte2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_MTE2));

    DataCopyExtParams idxCp{1, static_cast<uint32_t>(P * sizeof(int64_t)), 0, 0, 0};
    DataCopyPadExtParams<int64_t> idxPp{false, 0, 0, 0};
    DataCopyPad(idxUb, idxGm, idxCp, idxPp);

    SetFlag<HardEvent::MTE2_S>(evMte2S);
    WaitFlag<HardEvent::MTE2_S>(evMte2S);

    uint16_t counts[256];
    uint16_t cursor[256];
    uint16_t groupedTok[512];
    for (uint32_t e = 0; e < E; ++e) {
        counts[e] = 0U;
    }
    for (uint32_t p = 0; p < P; ++p) {
        int64_t eRaw = idxUb.GetValue(p);
        uint32_t e = (eRaw < 0) ? 0U : (static_cast<uint32_t>(eRaw) >= E ? (E - 1U) : static_cast<uint32_t>(eRaw));
        counts[e]++;
    }

    uint32_t numAct = 0U;
    uint32_t runningOff = 0U;
    for (uint32_t e = 0; e < E; ++e) {
        uint16_t c = counts[e];
        if (c > 0U) {
            cursor[e] = static_cast<uint16_t>(runningOff);
            if (coreIdx == 0U) {
                actExpUb.SetValue(numAct, static_cast<int32_t>(e));
                actStartUb.SetValue(numAct, static_cast<int32_t>(runningOff));
                actCntUb.SetValue(numAct, static_cast<int32_t>(c));
            }
            runningOff += static_cast<uint32_t>(c);
            numAct++;
        }
    }

    for (uint32_t p = 0; p < P; ++p) {
        int64_t eRaw = idxUb.GetValue(p);
        uint32_t e = (eRaw < 0) ? 0U : (static_cast<uint32_t>(eRaw) >= E ? (E - 1U) : static_cast<uint32_t>(eRaw));
        uint32_t gRow = static_cast<uint32_t>(cursor[e]++);
        uint32_t tok = p / K;
        groupedTok[gRow] = static_cast<uint16_t>(tok);
        if (coreIdx == 0U) {
            invPermUb.SetValue(p, static_cast<int32_t>(gRow));
        }
    }

    if (coreIdx == 0U) {
        for (uint32_t g = numAct; g < E; ++g) {
            actExpUb.SetValue(g, 0);
            actStartUb.SetValue(g, 0);
            actCntUb.SetValue(g, 0);
        }
        numActUb.SetValue(0, static_cast<int32_t>(numAct));

        SetFlag<HardEvent::S_MTE3>(evSMte3);
        WaitFlag<HardEvent::S_MTE3>(evSMte3);

        DataCopyExtParams eCp{1, static_cast<uint32_t>(E * sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(actExpGm, actExpUb, eCp);
        DataCopyPad(actStartGm, actStartUb, eCp);
        DataCopyPad(actCntGm, actCntUb, eCp);

        DataCopyExtParams nCp{1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(numActGm, numActUb, nCp);

        DataCopyExtParams ipCp{1, static_cast<uint32_t>(P * sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(invPermGm, invPermUb, ipCp);

        SetFlag<HardEvent::MTE3_S>(evMte3S);
        WaitFlag<HardEvent::MTE3_S>(evMte3S);
    }

    SetFlag<HardEvent::S_MTE2>(evSMte2);
    WaitFlag<HardEvent::S_MTE2>(evSMte2);

    // All 48 AIV cores burst-gather BF16 rows in parallel
    for (uint32_t gRow = coreIdx; gRow < P; gRow += usedCores) {
        uint32_t tok = static_cast<uint32_t>(groupedTok[gRow]);
        DataCopy(xRowUb, xGm[static_cast<uint64_t>(tok) * H], H);
        SetFlag<HardEvent::MTE2_MTE3>(evMte2Mte3);
        WaitFlag<HardEvent::MTE2_MTE3>(evMte2Mte3);
        DataCopy(xGrpGm[static_cast<uint64_t>(gRow) * H], xRowUb, H);
        SetFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
        WaitFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
    }
}
