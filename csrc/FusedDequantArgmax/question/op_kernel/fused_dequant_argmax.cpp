#include "kernel_operator.h"

using namespace AscendC;

/*
 * Scenario-1 V2 Round-5 Kernel #24: FusedDequantArgmax (48-Core Parallel AIV + Hardware SyncAll!)
 *
 * Consumes INT32 LM Head output of DenseCubeGemvInt8 directly from L2/HBM without ever writing
 * a 600 KB BF16 [B, 151936] logit tensor:
 *   argmax_v (logits_i32[b, v] * w_scale[v])   (positive per-token x_scale cancels out of argmax!)
 *
 * Phase 1: 48 AIV cores scan V=151,936 in parallel (3,168 elems/core, 1024-elem UB stripes) ->
 *          each core writes 32B-aligned (maxVal, globalIdx) per token into L2 workspace.
 * SyncAll<true>() -> Phase 2: cores 0..B-1 reduce 48 partial winners (<0.2 us) -> next_token [B]!
 */
extern "C" __global__ __aicore__ void fused_dequant_argmax(
    GM_ADDR logits_i32,
    GM_ADDR w_scale,
    GM_ADDR next_token,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    // KERNEL_TYPE_MIX_AIV_1_0 launches pure AIV cores (SetBlockDim=usedCores) WITH FFTS+ hardware SyncAll enabled!
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    GET_TILING_DATA(t, tiling);

    uint32_t coreIdx = GetBlockIdx();
    uint32_t usedCores = t.usedCores;
    if (coreIdx >= usedCores) {
        return;
    }

    uint32_t B = t.numTokens;
    uint32_t V = t.vocabSize;
    uint32_t chunkElems = t.chunkElems;
    uint32_t stripeElems = t.stripeElems;

    __gm__ uint8_t *userWs = GetUserWorkspace(workspace);
    uint64_t valSlots = static_cast<uint64_t>(B) * usedCores * 8U; // 8 floats = 32B per (b, core)

    GlobalTensor<int32_t> logitsGm;
    GlobalTensor<float> wsGm, partValGm;
    GlobalTensor<uint32_t> partIdxGm;
    GlobalTensor<int64_t> outTokGm;

    logitsGm.SetGlobalBuffer((__gm__ int32_t *)logits_i32, static_cast<uint64_t>(B) * V);
    wsGm.SetGlobalBuffer((__gm__ float *)w_scale, V);
    partValGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(userWs), valSlots);
    partIdxGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(userWs + valSlots * sizeof(float)), valSlots);
    outTokGm.SetGlobalBuffer((__gm__ int64_t *)next_token, B);

    TPipe pipe;
    TBuf<TPosition::VECCALC> i32Buf, wsBuf, valF32Buf, workBuf, maxBuf;
    TBuf<TPosition::VECCALC> slotValBuf, slotIdxBuf, allValBuf, allIdxBuf, outTokBuf;

    pipe.InitBuffer(i32Buf, stripeElems * sizeof(int32_t));
    pipe.InitBuffer(wsBuf, stripeElems * sizeof(float));
    pipe.InitBuffer(valF32Buf, stripeElems * sizeof(float));
    pipe.InitBuffer(workBuf, stripeElems * sizeof(float));
    pipe.InitBuffer(maxBuf, 64);
    pipe.InitBuffer(slotValBuf, 32);
    pipe.InitBuffer(slotIdxBuf, 32);
    pipe.InitBuffer(allValBuf, usedCores * 8U * sizeof(float));
    pipe.InitBuffer(allIdxBuf, usedCores * 8U * sizeof(uint32_t));
    pipe.InitBuffer(outTokBuf, 32);

    LocalTensor<int32_t> i32Ub = i32Buf.Get<int32_t>();
    LocalTensor<float> wsUb = wsBuf.Get<float>();
    LocalTensor<float> valF32 = valF32Buf.Get<float>();
    LocalTensor<float> workUb = workBuf.Get<float>();
    LocalTensor<float> maxF32 = maxBuf.Get<float>();
    LocalTensor<uint32_t> maxU32 = maxBuf.Get<uint32_t>();
    LocalTensor<float> slotVal = slotValBuf.Get<float>();
    LocalTensor<uint32_t> slotIdx = slotIdxBuf.Get<uint32_t>();
    LocalTensor<float> allVal = allValBuf.Get<float>();
    LocalTensor<uint32_t> allIdx = allIdxBuf.Get<uint32_t>();
    LocalTensor<int64_t> outTok = outTokBuf.Get<int64_t>();

    event_t evMte2V = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    event_t evVMte2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE2));
    event_t evVS = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
    event_t evMte2S = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
    event_t evSMte3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE3));
    event_t evMte3S = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_S));

    uint32_t startV = coreIdx * chunkElems;
    uint32_t endV = startV + chunkElems;
    if (endV > V) {
        endV = V;
    }

    // ---------------- Phase 1: 48-Core Parallel Chunked Dequant + ReduceMax(calIndex=true) ----------------
    for (uint32_t b = 0U; b < B; ++b) {
        float bestVal = -3.4e38f;
        uint32_t bestIdx = 0U;
        uint64_t rowBase = static_cast<uint64_t>(b) * V;

        for (uint32_t off = startV; off < endV; off += stripeElems) {
            uint32_t curLen = endV - off;
            if (curLen > stripeElems) {
                curLen = stripeElems;
            }
            DataCopy(i32Ub, logitsGm[rowBase + off], curLen);
            DataCopy(wsUb, wsGm[off], curLen);
            SetFlag<HardEvent::MTE2_V>(evMte2V);
            WaitFlag<HardEvent::MTE2_V>(evMte2V);

            Cast(valF32, i32Ub, RoundMode::CAST_NONE, curLen);
            PipeBarrier<PIPE_V>();
            Mul(valF32, valF32, wsUb, curLen);
            SetFlag<HardEvent::V_MTE2>(evVMte2);
            WaitFlag<HardEvent::V_MTE2>(evVMte2);
            PipeBarrier<PIPE_V>();

            ReduceMax(maxF32, valF32, workUb, curLen, true);
            SetFlag<HardEvent::V_S>(evVS);
            WaitFlag<HardEvent::V_S>(evVS);

            float candVal = maxF32.GetValue(0);
            uint32_t candIdx = off + maxU32.GetValue(1);
            if (candVal > bestVal) {
                bestVal = candVal;
                bestIdx = candIdx;
            }
        }

        slotVal.SetValue(0, bestVal);
        slotIdx.SetValue(0, bestIdx);
        SetFlag<HardEvent::S_MTE3>(evSMte3);
        WaitFlag<HardEvent::S_MTE3>(evSMte3);

        uint64_t slotOff = (static_cast<uint64_t>(b) * usedCores + coreIdx) * 8U;
        DataCopy(partValGm[slotOff], slotVal, 8U);
        DataCopy(partIdxGm[slotOff], slotIdx, 8U);

        SetFlag<HardEvent::MTE3_S>(evMte3S);
        WaitFlag<HardEvent::MTE3_S>(evMte3S);
    }

    PipeBarrier<PIPE_ALL>();
    SyncAll<true>();
    PipeBarrier<PIPE_ALL>();

    // ---------------- Phase 2: Reduce 48 Partial Winners per Token ----------------
    if (coreIdx < B) {
        uint32_t tok = coreIdx;
        uint64_t baseOff = static_cast<uint64_t>(tok) * usedCores * 8U;
        DataCopy(allVal, partValGm[baseOff], usedCores * 8U);
        DataCopy(allIdx, partIdxGm[baseOff], usedCores * 8U);
        SetFlag<HardEvent::MTE2_S>(evMte2S);
        WaitFlag<HardEvent::MTE2_S>(evMte2S);

        float globalVal = -3.4e38f;
        uint32_t globalIdx = 0U;
        for (uint32_t c = 0U; c < usedCores; ++c) {
            float cv = allVal.GetValue(c * 8U);
            uint32_t ci = allIdx.GetValue(c * 8U);
            if (cv > globalVal) {
                globalVal = cv;
                globalIdx = ci;
            }
        }
        outTok.SetValue(0, static_cast<int64_t>(globalIdx));
        SetFlag<HardEvent::S_MTE3>(evSMte3);
        WaitFlag<HardEvent::S_MTE3>(evSMte3);
        DataCopyExtParams tokCp{1, static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0};
        DataCopyPad(outTokGm[tok], outTok, tokCp);
        SetFlag<HardEvent::MTE3_S>(evMte3S);
        WaitFlag<HardEvent::MTE3_S>(evMte3S);
    }

    PipeBarrier<PIPE_ALL>();
    SyncAll<true>();
}
