#include "kernel_operator.h"

using namespace AscendC;

/*
 * Stage-2 Kernel 2B: FusedZeroCopyMoEDown (BF16, Scenario-1 B=1..4 Specialized)
 *
 * Eliminates index_select weight copying AND fuses Down GEMV + TopK Weighted Sum:
 *   - Loads act[b, 0:K, 0:I] (3 KB) + topk_weights[b, 0:K] once into UB and pre-scales act!
 *   - For each active expert k=0..K-1, bursts ONE contiguous 12 KB tile w_down[e, h0:h0+32, 0:I]
 *   - Accumulates weighted sum across all K experts directly in FP32 -> stores out[b, h0:h0+32]
 *   - Saturates all 48 AIV cores even at B=1 (64 H-tiles) with ZERO atomic adds!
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

    // UB footprint: ~50 KB total << 192 KB
    TPipe pipe;
    uint32_t alignI = ((I + 15U) / 16U) * 16U;
    uint32_t alignH = ((tileH + 15U) / 16U) * 16U;
    uint32_t wTileElems = tileH * I;

    TBuf<TPosition::VECCALC> idxBuf, twBfBuf, twF32Buf, actBfBuf, actF32Buf;
    TBuf<TPosition::VECCALC> wTileBfBuf, wTileF32Buf, tmpBuf, redWorkBuf, workBuf, outF32Buf, outBfBuf;

    pipe.InitBuffer(idxBuf, 128);
    pipe.InitBuffer(twBfBuf, 64);
    pipe.InitBuffer(twF32Buf, 128);
    pipe.InitBuffer(actBfBuf, K * alignI * sizeof(bfloat16_t));
    pipe.InitBuffer(actF32Buf, K * alignI * sizeof(float));
    pipe.InitBuffer(wTileBfBuf, wTileElems * sizeof(bfloat16_t));
    pipe.InitBuffer(wTileF32Buf, wTileElems * sizeof(float));
    pipe.InitBuffer(tmpBuf, alignI * sizeof(float));
    pipe.InitBuffer(redWorkBuf, alignI * sizeof(float));
    pipe.InitBuffer(workBuf, 256);
    pipe.InitBuffer(outF32Buf, alignH * sizeof(float));
    pipe.InitBuffer(outBfBuf, alignH * sizeof(bfloat16_t));

    LocalTensor<int64_t> idxUb = idxBuf.Get<int64_t>();
    LocalTensor<bfloat16_t> twBf = twBfBuf.Get<bfloat16_t>();
    LocalTensor<float> twF32 = twF32Buf.Get<float>();
    LocalTensor<bfloat16_t> actBf = actBfBuf.Get<bfloat16_t>();
    LocalTensor<float> actF32 = actF32Buf.Get<float>();
    LocalTensor<bfloat16_t> wTileBf = wTileBfBuf.Get<bfloat16_t>();
    LocalTensor<float> wTileF32 = wTileF32Buf.Get<float>();
    LocalTensor<float> tmpF32 = tmpBuf.Get<float>();
    LocalTensor<float> redWork = redWorkBuf.Get<float>();
    LocalTensor<float> work = workBuf.Get<float>();
    LocalTensor<float> outF32 = outF32Buf.Get<float>();
    LocalTensor<bfloat16_t> outBf = outBfBuf.Get<bfloat16_t>();

    event_t evMte2S = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
    event_t evSMte2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE2));
    event_t evMte2V = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    event_t evVMte2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE2));
    event_t evVMte3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
    event_t evMte3V = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_V));
    event_t evVS = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
    event_t evSV = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_V));

    uint32_t cachedB = 0xFFFFFFFFU;
    uint32_t expCache[16];
    float acc[32];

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

            // Pre-scale act[b, k, :] *= topk_weights[b, k] in UB!
            for (uint32_t k = 0; k < K; ++k) {
                float wScale = twF32.GetValue(k);
                Muls(actF32[k * I], actF32[k * I], wScale, I);
            }
            PipeBarrier<PIPE_V>();
            cachedB = b;
        }

        for (uint32_t j = 0; j < curH; ++j) {
            acc[j] = 0.0f;
        }

        // 2. Accumulate across all K active experts with ONE contiguous 12 KB burst per expert!
        for (uint32_t k = 0; k < K; ++k) {
            uint64_t wOff = (static_cast<uint64_t>(expCache[k]) * H + hBase) * I;
            DataCopy(wTileBf, wGm[wOff], curH * I);
            SetFlag<HardEvent::MTE2_V>(evMte2V);
            WaitFlag<HardEvent::MTE2_V>(evMte2V);

            Cast(wTileF32, wTileBf, RoundMode::CAST_NONE, curH * I);
            SetFlag<HardEvent::V_MTE2>(evVMte2);
            PipeBarrier<PIPE_V>();

            LocalTensor<float> actK = actF32[k * I];
            for (uint32_t j = 0; j < curH; ++j) {
                Mul(tmpF32, wTileF32[j * I], actK, I);
                PipeBarrier<PIPE_V>();
                ReduceSum(work, tmpF32, redWork, I);
                SetFlag<HardEvent::V_S>(evVS);
                WaitFlag<HardEvent::V_S>(evVS);
                acc[j] += work.GetValue(0);
            }
            WaitFlag<HardEvent::V_MTE2>(evVMte2);
        }

        // 3. Store fused weighted sum out[b, hBase : hBase + curH]
        for (uint32_t j = 0; j < curH; ++j) {
            outF32.SetValue(j, acc[j]);
        }
        SetFlag<HardEvent::S_V>(evSV);
        WaitFlag<HardEvent::S_V>(evSV);
        Cast(outBf, outF32, RoundMode::CAST_ROUND, alignH);
        SetFlag<HardEvent::V_MTE3>(evVMte3);
        WaitFlag<HardEvent::V_MTE3>(evVMte3);

        DataCopy(outGm[static_cast<uint64_t>(b) * H + hBase], outBf, curH);
        SetFlag<HardEvent::MTE3_V>(evMte3V);
        WaitFlag<HardEvent::MTE3_V>(evMte3V);
    }
}
