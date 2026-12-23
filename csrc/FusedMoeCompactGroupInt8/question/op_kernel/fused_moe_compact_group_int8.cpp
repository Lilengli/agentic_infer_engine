#include "kernel_operator.h"

using namespace AscendC;

/*
 * Stage-4B Regime-II Kernel 1: FusedMoeCompactGroupInt8 (AIV, 48 cores, 100% ACLGraph-safe!)
 *
 * Replaces 6+ PyTorch/CANN glue ops (sort + div + index_select(x) + index_select(scale) +
 * zeros + scatter_add_) with ONE ultra-fast AIV kernel:
 *   1. Every core reads the tiny topk_idx[0..P-1] (<= 4 KB, L2-hot) and computes the exact
 *      deterministic O(P + E) counting sort in UB -> zero atomics, zero cross-core barriers!
 *   2. Compactly strips ALL empty experts -> writes active_experts[0..numActive-1],
 *      active_starts, active_counts, num_active[1], exp_grouped[P], x_sc_grouped[P], inv_perm[B, K].
 *   3. All 48 AIV cores gather x_q[tok, :] -> x_grouped[gRow, :] in parallel (2 KB burst DataCopy).
 */
extern "C" __global__ __aicore__ void fused_moe_compact_group_int8(
    GM_ADDR x_q,
    GM_ADDR x_sc,
    GM_ADDR topk_idx,
    GM_ADDR x_grouped,
    GM_ADDR x_sc_grouped,
    GM_ADDR exp_grouped,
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

    GlobalTensor<int8_t> xqGm, xGrpGm;
    GlobalTensor<float> xscGm, xscGrpGm;
    GlobalTensor<int64_t> idxGm, expGrpGm;
    GlobalTensor<int32_t> invPermGm, actExpGm, actStartGm, actCntGm, numActGm;

    xqGm.SetGlobalBuffer((__gm__ int8_t *)x_q, static_cast<uint64_t>(B) * H);
    xscGm.SetGlobalBuffer((__gm__ float *)x_sc, B);
    idxGm.SetGlobalBuffer((__gm__ int64_t *)topk_idx, P);

    xGrpGm.SetGlobalBuffer((__gm__ int8_t *)x_grouped, static_cast<uint64_t>(P) * H);
    xscGrpGm.SetGlobalBuffer((__gm__ float *)x_sc_grouped, P);
    expGrpGm.SetGlobalBuffer((__gm__ int64_t *)exp_grouped, P);
    invPermGm.SetGlobalBuffer((__gm__ int32_t *)inv_perm, P);
    actExpGm.SetGlobalBuffer((__gm__ int32_t *)active_experts, E);
    actStartGm.SetGlobalBuffer((__gm__ int32_t *)active_starts, E);
    actCntGm.SetGlobalBuffer((__gm__ int32_t *)active_counts, E);
    numActGm.SetGlobalBuffer((__gm__ int32_t *)num_active, 1);

    TPipe pipe;
    uint32_t alignH = ((H + 31U) / 32U) * 32U;

    // UB layout (~22 KB total out of 192 KB UB)
    TBuf<TPosition::VECCALC> idxBuf, xscBuf, xRowBuf;
    TBuf<TPosition::VECCALC> xscGrpBuf, expGrpBuf, invPermBuf;
    TBuf<TPosition::VECCALC> actExpBuf, actStartBuf, actCntBuf, numActBuf;

    pipe.InitBuffer(idxBuf, 512 * sizeof(int64_t));       // 4096 B
    pipe.InitBuffer(xscBuf, 64 * sizeof(float));          // 256 B
    pipe.InitBuffer(xRowBuf, alignH * sizeof(int8_t));    // 2048 B
    pipe.InitBuffer(xscGrpBuf, 512 * sizeof(float));      // 2048 B
    pipe.InitBuffer(expGrpBuf, 512 * sizeof(int64_t));    // 4096 B
    pipe.InitBuffer(invPermBuf, 512 * sizeof(int32_t));   // 2048 B
    pipe.InitBuffer(actExpBuf, 256 * sizeof(int32_t));    // 1024 B
    pipe.InitBuffer(actStartBuf, 256 * sizeof(int32_t));  // 1024 B
    pipe.InitBuffer(actCntBuf, 256 * sizeof(int32_t));    // 1024 B
    pipe.InitBuffer(numActBuf, 64);                       // 64 B

    LocalTensor<int64_t> idxUb = idxBuf.Get<int64_t>();
    LocalTensor<float> xscUb = xscBuf.Get<float>();
    LocalTensor<int8_t> xRowUb = xRowBuf.Get<int8_t>();
    LocalTensor<float> xscGrpUb = xscGrpBuf.Get<float>();
    LocalTensor<int64_t> expGrpUb = expGrpBuf.Get<int64_t>();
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

    // 1. Load tiny topk_idx[0..P-1] (and x_sc[0..B-1] on core 0) into UB
    DataCopyExtParams idxCp{1, static_cast<uint32_t>(P * sizeof(int64_t)), 0, 0, 0};
    DataCopyPadExtParams<int64_t> idxPp{false, 0, 0, 0};
    DataCopyPad(idxUb, idxGm, idxCp, idxPp);
    if (coreIdx == 0U) {
        DataCopyExtParams xscCp{1, static_cast<uint32_t>(B * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> xscPp{false, 0, 0, 0.0f};
        DataCopyPad(xscUb, xscGm, xscCp, xscPp);
    }

    SetFlag<HardEvent::MTE2_S>(evMte2S);
    WaitFlag<HardEvent::MTE2_S>(evMte2S);

    // 2. Deterministic O(P + E) counting sort in scalar pipe (~0.5-1.0 us, zero cross-core sync!)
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
            expGrpUb.SetValue(gRow, static_cast<int64_t>(e));
            xscGrpUb.SetValue(gRow, xscUb.GetValue(tok));
        }
    }

    // 3. Core 0 flushes compact active-expert metadata to GM (<= 10 KB total, L2-hot)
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

        DataCopyExtParams egCp{1, static_cast<uint32_t>(P * sizeof(int64_t)), 0, 0, 0};
        DataCopyPad(expGrpGm, expGrpUb, egCp);

        DataCopyExtParams xsCp{1, static_cast<uint32_t>(P * sizeof(float)), 0, 0, 0};
        DataCopyPad(xscGrpGm, xscGrpUb, xsCp);

        SetFlag<HardEvent::MTE3_S>(evMte3S);
        WaitFlag<HardEvent::MTE3_S>(evMte3S);
    }

    SetFlag<HardEvent::S_MTE2>(evSMte2);
    WaitFlag<HardEvent::S_MTE2>(evSMte2);

    // 4. All 48 AIV cores gather x_q[tok, 0:H] -> x_grouped[gRow, 0:H] in parallel (256B-aligned burst!)
    for (uint32_t gRow = coreIdx; gRow < P; gRow += usedCores) {
        uint32_t tok = static_cast<uint32_t>(groupedTok[gRow]);
        DataCopy(xRowUb, xqGm[static_cast<uint64_t>(tok) * H], H);
        SetFlag<HardEvent::MTE2_MTE3>(evMte2Mte3);
        WaitFlag<HardEvent::MTE2_MTE3>(evMte2Mte3);
        DataCopy(xGrpGm[static_cast<uint64_t>(gRow) * H], xRowUb, H);
        SetFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
        WaitFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
    }
}
