#include "kernel_operator.h"

using namespace AscendC;

/*
 * Stage-2 Kernel 2B (v2): FusedZeroCopyMoeDown (BF16, Scenario-1 B=1..4 Specialized)
 *
 * Microarchitecture optimizations over v1:
 *   1. Deadlock-free TQue<VECIN, 2> Double Buffering across all K=8 active experts
 *   2. Zero V_S stalls inside the K * 32 loop (256 V_S stalls -> 1 V_S stall per task!)
 *      Uses 32B-aligned vector accumulator slots + single vector Add per expert!
 *   3. 48-core saturation even at B=1 (64 H-tiles), zero atomic adds
 */
extern "C" __global__ __aicore__ void fused_zero_copy_moe_down(
    GM_ADDR act,
    GM_ADDR w_down,
    GM_ADDR topk_indices,
    GM_ADDR topk_weights,
    GM_ADDR out,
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
    uint32_t H = t.hiddenSize;
    uint32_t I = t.interSize;
    uint32_t tileH = t.tileH;
    uint32_t numHTiles = t.numHTiles;
    uint32_t totalTasks = t.totalTasks;
    uint32_t usedCores = t.usedCores;

    GlobalTensor<bfloat16_t> actGm, wGm, twGm, outGm;
    GlobalTensor<int64_t> idxGm;

    actGm.SetGlobalBuffer((__gm__ bfloat16_t *)act, static_cast<uint64_t>(B) * K * I);
    wGm.SetGlobalBuffer((__gm__ bfloat16_t *)w_down, static_cast<uint64_t>(E) * H * I);
    idxGm.SetGlobalBuffer((__gm__ int64_t *)topk_indices, static_cast<uint64_t>(B) * K);
    twGm.SetGlobalBuffer((__gm__ bfloat16_t *)topk_weights, static_cast<uint64_t>(B) * K);
    outGm.SetGlobalBuffer((__gm__ bfloat16_t *)out, static_cast<uint64_t>(B) * H);

    // Total UB: ~65 KB << 192 KB
    TPipe pipe;
    uint32_t alignI = ((I + 15U) / 16U) * 16U;
    uint32_t alignH = ((tileH + 15U) / 16U) * 16U;
    uint32_t wTileElems = tileH * I;
    uint32_t slotElems = alignH * 8U;

    TQue<QuePosition::VECIN, 2> wQueue;
    TQue<QuePosition::VECOUT, 1> outQueue;
    TBuf<TPosition::VECCALC> idxBuf, twBfBuf, twF32Buf, actBfBuf, actF32Buf;
    TBuf<TPosition::VECCALC> wTileF32Buf, tmpBuf, redWorkBuf, dotSlotsBuf, accSlotsBuf, outF32Buf;

    pipe.InitBuffer(wQueue, 2, wTileElems * sizeof(bfloat16_t));
    pipe.InitBuffer(outQueue, 1, alignH * sizeof(bfloat16_t));
    pipe.InitBuffer(idxBuf, 128);
    pipe.InitBuffer(twBfBuf, 64);
    pipe.InitBuffer(twF32Buf, 128);
    pipe.InitBuffer(actBfBuf, K * alignI * sizeof(bfloat16_t));
    pipe.InitBuffer(actF32Buf, K * alignI * sizeof(float));
    pipe.InitBuffer(wTileF32Buf, wTileElems * sizeof(float));
    pipe.InitBuffer(tmpBuf, alignI * sizeof(float));
    pipe.InitBuffer(redWorkBuf, alignI * sizeof(float));
    pipe.InitBuffer(dotSlotsBuf, slotElems * sizeof(float));
    pipe.InitBuffer(accSlotsBuf, slotElems * sizeof(float));
    pipe.InitBuffer(outF32Buf, alignH * sizeof(float));

    LocalTensor<int64_t> idxUb = idxBuf.Get<int64_t>();
    LocalTensor<bfloat16_t> twBf = twBfBuf.Get<bfloat16_t>();
    LocalTensor<float> twF32 = twF32Buf.Get<float>();
    LocalTensor<bfloat16_t> actBf = actBfBuf.Get<bfloat16_t>();
    LocalTensor<float> actF32 = actF32Buf.Get<float>();
    LocalTensor<float> wTileF32 = wTileF32Buf.Get<float>();
    LocalTensor<float> tmpF32 = tmpBuf.Get<float>();
    LocalTensor<float> redWork = redWorkBuf.Get<float>();
    LocalTensor<float> dotSlots = dotSlotsBuf.Get<float>();
    LocalTensor<float> accSlots = accSlotsBuf.Get<float>();
    LocalTensor<float> outF32 = outF32Buf.Get<float>();

    event_t evMte2S = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
    event_t evSMte2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE2));
    event_t evMte2V = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    event_t evVS = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
    event_t evSV = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_V));

    uint32_t cachedB = 0xFFFFFFFFU;
    uint32_t expCache[16];

    for (uint32_t taskId = coreIdx; taskId < totalTasks; taskId += usedCores) {
        uint32_t hTile = taskId % numHTiles;
        uint32_t b = taskId / numHTiles;
        uint32_t hBase = hTile * tileH;
        uint32_t curH = H - hBase;
        if (curH > tileH) {
            curH = tileH;
        }

        // 1. Load topk_indices, topk_weights, and pre-scaled act[b, 0:K, 0:I] ONCE per batch item
        if (b != cachedB) {
            DataCopyExtParams idxCp{1, static_cast<uint32_t>(K * sizeof(int64_t)), 0, 0, 0};
            DataCopyPadExtParams<int64_t> idxPp{false, 0, 0, 0};
            DataCopyPad(idxUb, idxGm[static_cast<uint64_t>(b) * K], idxCp, idxPp);

            DataCopyExtParams twCp{1, static_cast<uint32_t>(K * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPadExtParams<bfloat16_t> twPp{false, 0, 0, static_cast<bfloat16_t>(0.0f)};
            DataCopyPad(twBf, twGm[static_cast<uint64_t>(b) * K], twCp, twPp);

            DataCopy(actBf, actGm[static_cast<uint64_t>(b) * K * I], K * I);

            SetFlag<HardEvent::MTE2_S>(evMte2S);
            WaitFlag<HardEvent::MTE2_S>(evMte2S);
            for (uint32_t k = 0; k < K; ++k) {
                expCache[k] = static_cast<uint32_t>(idxUb.GetValue(k));
            }
            SetFlag<HardEvent::S_MTE2>(evSMte2);
            WaitFlag<HardEvent::S_MTE2>(evSMte2);

            SetFlag<HardEvent::MTE2_V>(evMte2V);
            WaitFlag<HardEvent::MTE2_V>(evMte2V);
            Cast(twF32, twBf, RoundMode::CAST_NONE, 16);
            Cast(actF32, actBf, RoundMode::CAST_NONE, K * I);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(evVS);
            WaitFlag<HardEvent::V_S>(evVS);

            for (uint32_t k = 0; k < K; ++k) {
                float wScale = twF32.GetValue(k);
                Muls(actF32[k * I], actF32[k * I], wScale, I);
            }
            PipeBarrier<PIPE_V>();
            cachedB = b;
        }

        Duplicate(accSlots, 0.0f, slotElems);
        PipeBarrier<PIPE_V>();

        // 2. Deadlock-free TQue<VECIN, 2> double-buffered expert weight fetch!
        {
            LocalTensor<bfloat16_t> w0 = wQueue.AllocTensor<bfloat16_t>();
            uint64_t wOff0 = (static_cast<uint64_t>(expCache[0]) * H + hBase) * I;
            DataCopy(w0, wGm[wOff0], curH * I);
            wQueue.EnQue(w0);
        }

        for (uint32_t k = 0; k < K; ++k) {
            if (k + 1U < K) {
                LocalTensor<bfloat16_t> wNxt = wQueue.AllocTensor<bfloat16_t>();
                uint64_t wOffNxt = (static_cast<uint64_t>(expCache[k + 1U]) * H + hBase) * I;
                DataCopy(wNxt, wGm[wOffNxt], curH * I);
                wQueue.EnQue(wNxt);
            }

            LocalTensor<bfloat16_t> wCur = wQueue.DeQue<bfloat16_t>();
            Cast(wTileF32, wCur, RoundMode::CAST_NONE, curH * I);
            wQueue.FreeTensor(wCur);
            PipeBarrier<PIPE_V>();

            LocalTensor<float> actK = actF32[k * I];
            // 32 back-to-back vector dot products into 32B-aligned dotSlots (ZERO V_S stalls!)
            for (uint32_t j = 0; j < curH; ++j) {
                Mul(tmpF32, wTileF32[j * I], actK, I);
                PipeBarrier<PIPE_V>();
                ReduceSum(dotSlots[j * 8U], tmpF32, redWork, I);
                PipeBarrier<PIPE_V>();
            }
            Add(accSlots, accSlots, dotSlots, slotElems);
            PipeBarrier<PIPE_V>();
        }

        // 3. Single V_S gather -> Cast BF16 -> burst store out[b, hBase : hBase + curH]
        SetFlag<HardEvent::V_S>(evVS);
        WaitFlag<HardEvent::V_S>(evVS);
        for (uint32_t j = 0; j < curH; ++j) {
            outF32.SetValue(j, accSlots.GetValue(j * 8U));
        }
        SetFlag<HardEvent::S_V>(evSV);
        WaitFlag<HardEvent::S_V>(evSV);

        LocalTensor<bfloat16_t> outBf = outQueue.AllocTensor<bfloat16_t>();
        Cast(outBf, outF32, RoundMode::CAST_ROUND, alignH);
        outQueue.EnQue(outBf);
        LocalTensor<bfloat16_t> outReady = outQueue.DeQue<bfloat16_t>();
        DataCopy(outGm[static_cast<uint64_t>(b) * H + hBase], outReady, curH);
        outQueue.FreeTensor(outReady);
    }
}
