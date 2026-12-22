#include "kernel_operator.h"

using namespace AscendC;

/*
 * Stage-2 Kernel 2A (v2): FusedZeroCopyMoeGateUp (BF16, Scenario-1 B=1..4 Specialized)
 *
 * Microarchitecture optimizations over v1:
 *   1. 4-row contiguous HBM bursts (16 KB/burst) with Ping-Pong Double Buffering (100% MTE2/V overlap)
 *   2. Zero V_S stalls inside the 32-row inner loop (64 V_S stalls -> 1 V_S stall per task!)
 *   3. 48-core saturation even at B=1 (8 experts * 6 N-tiles = 48 tasks), zero atomics
 */
extern "C" __global__ __aicore__ void fused_zero_copy_moe_gate_up(
    GM_ADDR x,
    GM_ADDR w_gate_up,
    GM_ADDR topk_indices,
    GM_ADDR act,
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
    uint32_t E = t.numExperts;
    uint32_t I = t.interSize;
    uint32_t H = t.hiddenSize;
    uint32_t tileN = t.tileN;
    uint32_t numNTiles = t.numNTiles;
    uint32_t totalTasks = t.totalTasks;
    uint32_t usedCores = t.usedCores;

    constexpr uint32_t BLK = 4U;

    GlobalTensor<bfloat16_t> xGm, wGm, actGm;
    GlobalTensor<int64_t> idxGm;

    xGm.SetGlobalBuffer((__gm__ bfloat16_t *)x, static_cast<uint64_t>(B) * H);
    wGm.SetGlobalBuffer((__gm__ bfloat16_t *)w_gate_up, static_cast<uint64_t>(E) * 2U * I * H);
    idxGm.SetGlobalBuffer((__gm__ int64_t *)topk_indices, static_cast<uint64_t>(B) * K);
    actGm.SetGlobalBuffer((__gm__ bfloat16_t *)act, static_cast<uint64_t>(B) * K * I);

    // Total UB: ~128 KB << 192 KB
    TPipe pipe;
    uint32_t alignH = ((H + 15U) / 16U) * 16U;
    uint32_t alignN = ((tileN + 15U) / 16U) * 16U;
    uint32_t blkElems = BLK * alignH;

    TBuf<TPosition::VECCALC> idxBuf, xBfBuf, xF32Buf;
    TBuf<TPosition::VECCALC> wgBf0Buf, wgBf1Buf, wuBf0Buf, wuBf1Buf;
    TBuf<TPosition::VECCALC> wF32Buf, tmpBuf, workBuf;
    TBuf<TPosition::VECCALC> gSlotsBuf, uSlotsBuf, gOutF32Buf, uOutF32Buf, negBuf, expBuf, actBfBuf;

    pipe.InitBuffer(idxBuf, 64);
    pipe.InitBuffer(xBfBuf, alignH * sizeof(bfloat16_t));
    pipe.InitBuffer(xF32Buf, alignH * sizeof(float));

    // Ping-pong 4-row buffers (4 * 16 KB = 64 KB)
    pipe.InitBuffer(wgBf0Buf, blkElems * sizeof(bfloat16_t));
    pipe.InitBuffer(wgBf1Buf, blkElems * sizeof(bfloat16_t));
    pipe.InitBuffer(wuBf0Buf, blkElems * sizeof(bfloat16_t));
    pipe.InitBuffer(wuBf1Buf, blkElems * sizeof(bfloat16_t));

    // Shared FP32 compute buffers (32 KB + 8 KB + 8 KB = 48 KB)
    pipe.InitBuffer(wF32Buf, blkElems * sizeof(float));
    pipe.InitBuffer(tmpBuf, alignH * sizeof(float));
    pipe.InitBuffer(workBuf, alignH * sizeof(float));

    // 32B-aligned per-row reduction slots (32 * 8 floats = 1 KB each -> ZERO V_S inside loop!)
    pipe.InitBuffer(gSlotsBuf, alignN * 8U * sizeof(float));
    pipe.InitBuffer(uSlotsBuf, alignN * 8U * sizeof(float));
    pipe.InitBuffer(gOutF32Buf, alignN * sizeof(float));
    pipe.InitBuffer(uOutF32Buf, alignN * sizeof(float));
    pipe.InitBuffer(negBuf, alignN * sizeof(float));
    pipe.InitBuffer(expBuf, alignN * sizeof(float));
    pipe.InitBuffer(actBfBuf, alignN * sizeof(bfloat16_t));

    LocalTensor<int64_t> idxUb = idxBuf.Get<int64_t>();
    LocalTensor<bfloat16_t> xBf = xBfBuf.Get<bfloat16_t>();
    LocalTensor<float> xF32 = xF32Buf.Get<float>();
    LocalTensor<bfloat16_t> wgBf[2] = {wgBf0Buf.Get<bfloat16_t>(), wgBf1Buf.Get<bfloat16_t>()};
    LocalTensor<bfloat16_t> wuBf[2] = {wuBf0Buf.Get<bfloat16_t>(), wuBf1Buf.Get<bfloat16_t>()};
    LocalTensor<float> wF32 = wF32Buf.Get<float>();
    LocalTensor<float> tmpF32 = tmpBuf.Get<float>();
    LocalTensor<float> workF32 = workBuf.Get<float>();

    LocalTensor<float> gSlots = gSlotsBuf.Get<float>();
    LocalTensor<float> uSlots = uSlotsBuf.Get<float>();
    LocalTensor<float> gOutF32 = gOutF32Buf.Get<float>();
    LocalTensor<float> uOutF32 = uOutF32Buf.Get<float>();
    LocalTensor<float> negF32 = negBuf.Get<float>();
    LocalTensor<float> expF32 = expBuf.Get<float>();
    LocalTensor<bfloat16_t> actBf = actBfBuf.Get<bfloat16_t>();

    event_t evMte2S = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
    event_t evSMte2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE2));
    event_t evMte2V0 = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    event_t evMte2V1 = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    event_t evVMte2_0 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE2));
    event_t evVMte2_1 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE2));
    event_t evVMte3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
    event_t evMte3V = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_V));
    event_t evVS = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
    event_t evSV = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_V));

    event_t evMte2V[2] = {evMte2V0, evMte2V1};
    event_t evVMte2[2] = {evVMte2_0, evVMte2_1};

    uint32_t cachedB = 0xFFFFFFFFU;

    for (uint32_t taskId = coreIdx; taskId < totalTasks; taskId += usedCores) {
        uint32_t nTile = taskId % numNTiles;
        uint32_t slotGlobal = taskId / numNTiles;
        uint32_t b = slotGlobal / K;
        uint32_t slot = slotGlobal % K;
        uint32_t nBase = nTile * tileN;
        uint32_t curN = I - nBase;
        if (curN > tileN) {
            curN = tileN;
        }

        // 1. Load x[b, 0:H] once whenever batch index changes
        if (b != cachedB) {
            DataCopy(xBf, xGm[static_cast<uint64_t>(b) * H], H);
            SetFlag<HardEvent::MTE2_V>(evMte2V[0]);
            WaitFlag<HardEvent::MTE2_V>(evMte2V[0]);
            Cast(xF32, xBf, RoundMode::CAST_NONE, H);
            PipeBarrier<PIPE_V>();
            cachedB = b;
        }

        // 2. Read expert_id = topk_indices[b, slot] on-device (zero D2H sync)
        DataCopyExtParams idxCp{1, static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0};
        DataCopyPadExtParams<int64_t> idxPp{false, 0, 0, 0};
        DataCopyPad(idxUb, idxGm[static_cast<uint64_t>(b) * K + slot], idxCp, idxPp);
        SetFlag<HardEvent::MTE2_S>(evMte2S);
        WaitFlag<HardEvent::MTE2_S>(evMte2S);
        uint32_t expId = static_cast<uint32_t>(idxUb.GetValue(0));
        SetFlag<HardEvent::S_MTE2>(evSMte2);
        WaitFlag<HardEvent::S_MTE2>(evSMte2);

        uint64_t expBase = static_cast<uint64_t>(expId) * 2U * I * H;
        uint32_t numBlks = (curN + BLK - 1U) / BLK;

        // 3. Ping-pong double-buffered 4-row HBM bursts overlapped with Vector dot products!
        // Prefetch block 0 into slot 0
        {
            uint32_t rows0 = curN < BLK ? curN : BLK;
            DataCopy(wgBf[0], wGm[expBase + static_cast<uint64_t>(nBase) * H], rows0 * H);
            DataCopy(wuBf[0], wGm[expBase + static_cast<uint64_t>(I + nBase) * H], rows0 * H);
            SetFlag<HardEvent::MTE2_V>(evMte2V[0]);
        }

        for (uint32_t blkIdx = 0; blkIdx < numBlks; ++blkIdx) {
            uint32_t curSlot = blkIdx & 1U;
            uint32_t nxtSlot = curSlot ^ 1U;
            uint32_t rowStart = blkIdx * BLK;
            uint32_t rows = curN - rowStart;
            if (rows > BLK) {
                rows = BLK;
            }

            // Issue async prefetch for next block BEFORE waiting/computing current block!
            if (blkIdx + 1U < numBlks) {
                if (blkIdx >= 1U) {
                    WaitFlag<HardEvent::V_MTE2>(evVMte2[nxtSlot]);
                }
                uint32_t nxtStart = (blkIdx + 1U) * BLK;
                uint32_t nxtRows = curN - nxtStart;
                if (nxtRows > BLK) {
                    nxtRows = BLK;
                }
                DataCopy(wgBf[nxtSlot], wGm[expBase + static_cast<uint64_t>(nBase + nxtStart) * H], nxtRows * H);
                DataCopy(wuBf[nxtSlot], wGm[expBase + static_cast<uint64_t>(I + nBase + nxtStart) * H], nxtRows * H);
                SetFlag<HardEvent::MTE2_V>(evMte2V[nxtSlot]);
            }

            WaitFlag<HardEvent::MTE2_V>(evMte2V[curSlot]);

            // Gate rows: bulk Cast -> per-row Mul + ReduceSum into 32B-aligned gSlots (ZERO V_S!)
            Cast(wF32, wgBf[curSlot], RoundMode::CAST_NONE, rows * H);
            PipeBarrier<PIPE_V>();
            for (uint32_t r = 0; r < rows; ++r) {
                Mul(tmpF32, wF32[r * H], xF32, H);
                PipeBarrier<PIPE_V>();
                ReduceSum(gSlots[(rowStart + r) * 8U], tmpF32, workF32, H);
                PipeBarrier<PIPE_V>();
            }

            // Up rows: bulk Cast -> per-row Mul + ReduceSum into 32B-aligned uSlots (ZERO V_S!)
            Cast(wF32, wuBf[curSlot], RoundMode::CAST_NONE, rows * H);
            SetFlag<HardEvent::V_MTE2>(evVMte2[curSlot]);
            PipeBarrier<PIPE_V>();
            for (uint32_t r = 0; r < rows; ++r) {
                Mul(tmpF32, wF32[r * H], xF32, H);
                PipeBarrier<PIPE_V>();
                ReduceSum(uSlots[(rowStart + r) * 8U], tmpF32, workF32, H);
                PipeBarrier<PIPE_V>();
            }
        }
        // Drain both ping-pong V_MTE2 flags cleanly before next task (exact 1:1 Set/Wait balance)
        if (numBlks >= 1U) {
            WaitFlag<HardEvent::V_MTE2>(evVMte2[(numBlks - 1U) & 1U]);
        }
        if (numBlks >= 2U) {
            WaitFlag<HardEvent::V_MTE2>(evVMte2[(numBlks - 2U) & 1U]);
        }

        // 4. Single V_S gather of 32 scalars -> vectorized SwiGLU -> burst store 64B!
        SetFlag<HardEvent::V_S>(evVS);
        WaitFlag<HardEvent::V_S>(evVS);
        for (uint32_t j = 0; j < curN; ++j) {
            gOutF32.SetValue(j, gSlots.GetValue(j * 8U));
            uOutF32.SetValue(j, uSlots.GetValue(j * 8U));
        }
        SetFlag<HardEvent::S_V>(evSV);
        WaitFlag<HardEvent::S_V>(evSV);

        Muls(negF32, gOutF32, -1.0f, alignN);
        PipeBarrier<PIPE_V>();
        Exp(expF32, negF32, alignN);
        PipeBarrier<PIPE_V>();
        Adds(expF32, expF32, 1.0f, alignN);
        PipeBarrier<PIPE_V>();
        Div(negF32, gOutF32, expF32, alignN);
        PipeBarrier<PIPE_V>();
        Mul(gOutF32, negF32, uOutF32, alignN);
        PipeBarrier<PIPE_V>();

        Cast(actBf, gOutF32, RoundMode::CAST_ROUND, alignN);
        SetFlag<HardEvent::V_MTE3>(evVMte3);
        WaitFlag<HardEvent::V_MTE3>(evVMte3);

        uint64_t outOff = (static_cast<uint64_t>(b) * K + slot) * I + nBase;
        DataCopy(actGm[outOff], actBf, curN);
        SetFlag<HardEvent::MTE3_V>(evMte3V);
        WaitFlag<HardEvent::MTE3_V>(evMte3V);
    }
}
