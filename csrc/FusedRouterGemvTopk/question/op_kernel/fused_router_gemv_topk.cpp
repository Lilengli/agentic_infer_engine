#include "kernel_operator.h"

using namespace AscendC;

/*
 * Scenario-1 V2 Round-5 Kernel #23: FusedRouterGemvTopk (16-Core AIV + Hardware SyncAll!)
 *
 * Replaces BOTH Router kernels across ALL 48 layers (1-Card W8A8 AND 2-Card Pure-HCCS BF16!):
 *   1. F.linear(x [B, 2048], gate_weight [128, 2048])  (~10 us)
 *   2. FusedTopkSoftmaxRenorm(logits [B, 128], K=8)    (~7 us)
 *
 * Phase 1: 16 AIV cores in parallel compute 8 experts/core (double-buffered MTE2<->Vector,
 *          exact 32B-aligned per-core stores into L2-resident user workspace -> zero false sharing!).
 * SyncAll<true>(): hardware cross-core barrier (~0.8 us).
 * Phase 2: Cores 0..B-1 read [E] logits directly from L2, run exact FP32 Softmax + Top-K + Renorm!
 */
extern "C" __global__ __aicore__ void fused_router_gemv_topk(
    GM_ADDR x,
    GM_ADDR gate_weight,
    GM_ADDR topk_weights,
    GM_ADDR topk_indices,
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
    uint32_t H = t.hiddenSize;
    uint32_t E = t.numExperts;
    uint32_t K = t.topK;
    uint32_t expertsPerCore = t.expertsPerCore;

    __gm__ uint8_t *userWs = GetUserWorkspace(workspace);
    GlobalTensor<bfloat16_t> xGm, wGm, weightsGm;
    GlobalTensor<int64_t> indicesGm;
    GlobalTensor<float> logitsWsGm;

    xGm.SetGlobalBuffer((__gm__ bfloat16_t *)x, static_cast<uint64_t>(B) * H);
    wGm.SetGlobalBuffer((__gm__ bfloat16_t *)gate_weight, static_cast<uint64_t>(E) * H);
    weightsGm.SetGlobalBuffer((__gm__ bfloat16_t *)topk_weights, static_cast<uint64_t>(B) * K);
    indicesGm.SetGlobalBuffer((__gm__ int64_t *)topk_indices, static_cast<uint64_t>(B) * K);
    logitsWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(userWs), static_cast<uint64_t>(B) * E);

    TPipe pipe;
    uint32_t alignH = ((H + 31U) / 32U) * 32U;
    uint32_t alignE = ((E + 15U) / 16U) * 16U;
    uint32_t alignK = ((K + 15U) / 16U) * 16U;
    uint32_t alignEpC = ((expertsPerCore + 7U) / 8U) * 8U;

    // Total UB for B=4, H=2048, E=128: ~70 KB out of 192 KB (36% UB!)
    TQue<QuePosition::VECIN, 2> wQueue;
    TBuf<TPosition::VECCALC> xBfBuf, xF32AllBuf, wF32Buf, tmpF32Buf, workF32Buf, scalarBuf, sliceOutBuf;
    TBuf<TPosition::VECCALC> logitsF32Buf, p2WorkBuf, outWF32Buf, outWBfBuf, outIdxBuf;

    pipe.InitBuffer(wQueue, 2, alignH * sizeof(bfloat16_t));
    pipe.InitBuffer(xBfBuf, alignH * sizeof(bfloat16_t));
    pipe.InitBuffer(xF32AllBuf, B * alignH * sizeof(float));
    pipe.InitBuffer(wF32Buf, alignH * sizeof(float));
    pipe.InitBuffer(tmpF32Buf, alignH * sizeof(float));
    pipe.InitBuffer(workF32Buf, alignH * sizeof(float));
    pipe.InitBuffer(scalarBuf, 64);
    pipe.InitBuffer(sliceOutBuf, B * alignEpC * sizeof(float));

    pipe.InitBuffer(logitsF32Buf, alignE * sizeof(float));
    pipe.InitBuffer(p2WorkBuf, alignE * sizeof(float));
    pipe.InitBuffer(outWF32Buf, alignK * sizeof(float));
    pipe.InitBuffer(outWBfBuf, alignK * sizeof(bfloat16_t));
    pipe.InitBuffer(outIdxBuf, ((K * sizeof(int64_t) + 31U) / 32U) * 32U);

    LocalTensor<bfloat16_t> xBf = xBfBuf.Get<bfloat16_t>();
    LocalTensor<float> xF32All = xF32AllBuf.Get<float>();
    LocalTensor<float> wF32 = wF32Buf.Get<float>();
    LocalTensor<float> tmpF32 = tmpF32Buf.Get<float>();
    LocalTensor<float> workF32 = workF32Buf.Get<float>();
    LocalTensor<float> scalarUb = scalarBuf.Get<float>();
    LocalTensor<float> sliceOut = sliceOutBuf.Get<float>();

    LocalTensor<float> logitsF32 = logitsF32Buf.Get<float>();
    LocalTensor<float> p2Work = p2WorkBuf.Get<float>();
    LocalTensor<float> outWF32 = outWF32Buf.Get<float>();
    LocalTensor<bfloat16_t> outWBf = outWBfBuf.Get<bfloat16_t>();
    LocalTensor<int64_t> outIdx = outIdxBuf.Get<int64_t>();

    event_t evMte2V = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    event_t evVMte2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE2));
    event_t evVS = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
    event_t evSV = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_V));
    event_t evVMte3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
    event_t evSMte3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE3));
    event_t evMte3V = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_V));
    event_t evMte3S = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_S));

    // ---------------- Phase 1: 16-Core Parallel FP32 Router GEMV ----------------
    // 1a. Hoist all B token vectors into FP32 UB ONCE
    for (uint32_t b = 0U; b < B; ++b) {
        DataCopy(xBf, xGm[static_cast<uint64_t>(b) * H], H);
        SetFlag<HardEvent::MTE2_V>(evMte2V);
        WaitFlag<HardEvent::MTE2_V>(evMte2V);
        Cast(xF32All[b * alignH], xBf, RoundMode::CAST_NONE, H);
        SetFlag<HardEvent::V_MTE2>(evVMte2);
        WaitFlag<HardEvent::V_MTE2>(evVMte2);
    }
    PipeBarrier<PIPE_V>();

    // 1b. Double-buffered loop over expertsPerCore (8 experts/core)
    uint32_t eStart = coreIdx * expertsPerCore;
    {
        LocalTensor<bfloat16_t> wIn = wQueue.AllocTensor<bfloat16_t>();
        DataCopy(wIn, wGm[static_cast<uint64_t>(eStart) * H], H);
        wQueue.EnQue(wIn);
    }
    for (uint32_t le = 0U; le < expertsPerCore; ++le) {
        if (le + 1U < expertsPerCore) {
            LocalTensor<bfloat16_t> wIn = wQueue.AllocTensor<bfloat16_t>();
            DataCopy(wIn, wGm[static_cast<uint64_t>(eStart + le + 1U) * H], H);
            wQueue.EnQue(wIn);
        }
        LocalTensor<bfloat16_t> wReady = wQueue.DeQue<bfloat16_t>();
        Cast(wF32, wReady, RoundMode::CAST_NONE, H);
        wQueue.FreeTensor(wReady);
        PipeBarrier<PIPE_V>();

        for (uint32_t b = 0U; b < B; ++b) {
            Mul(tmpF32, xF32All[b * alignH], wF32, H);
            PipeBarrier<PIPE_V>();
            ReduceSum(scalarUb, tmpF32, workF32, H);
            SetFlag<HardEvent::V_S>(evVS);
            WaitFlag<HardEvent::V_S>(evVS);
            sliceOut.SetValue(b * alignEpC + le, scalarUb.GetValue(0));
        }
    }

    // 1c. Commit 32B-aligned expert logit slices to shared L2 workspace
    SetFlag<HardEvent::S_MTE3>(evSMte3);
    WaitFlag<HardEvent::S_MTE3>(evSMte3);
    for (uint32_t b = 0U; b < B; ++b) {
        DataCopy(logitsWsGm[static_cast<uint64_t>(b) * E + eStart], sliceOut[b * alignEpC], expertsPerCore);
    }
    SetFlag<HardEvent::MTE3_S>(evMte3S);
    WaitFlag<HardEvent::MTE3_S>(evMte3S);
    PipeBarrier<PIPE_ALL>();

    // Hardware cross-core barrier across all participating AIV cores
    SyncAll<true>();
    PipeBarrier<PIPE_ALL>();

    // ---------------- Phase 2: Per-Token Exact FP32 Softmax + Top-K + Renorm ----------------
    if (coreIdx < B) {
        uint32_t tok = coreIdx;
        DataCopy(logitsF32, logitsWsGm[static_cast<uint64_t>(tok) * E], E);
        SetFlag<HardEvent::MTE2_V>(evMte2V);
        WaitFlag<HardEvent::MTE2_V>(evMte2V);

        ReduceMax(scalarUb, logitsF32, p2Work, E, false);
        SetFlag<HardEvent::V_S>(evVS);
        WaitFlag<HardEvent::V_S>(evVS);
        float maxVal = scalarUb.GetValue(0);

        Adds(logitsF32, logitsF32, -maxVal, E);
        PipeBarrier<PIPE_V>();
        Exp(logitsF32, logitsF32, E);
        PipeBarrier<PIPE_V>();
        ReduceSum(scalarUb, logitsF32, p2Work, E);
        SetFlag<HardEvent::V_S>(evVS);
        WaitFlag<HardEvent::V_S>(evVS);
        float invSum = 1.0f / (scalarUb.GetValue(0) + 1e-12f);

        Muls(logitsF32, logitsF32, invSum, E);
        SetFlag<HardEvent::V_S>(evVS);
        WaitFlag<HardEvent::V_S>(evVS);

        float probs[256];
        for (uint32_t e = 0U; e < E; ++e) {
            probs[e] = logitsF32.GetValue(e);
        }

        float topVals[16];
        int64_t topIds[16];
        float topSum = 0.0f;
        for (uint32_t k = 0U; k < K; ++k) {
            float bestV = -1.0f;
            int64_t bestI = 0;
            for (uint32_t e = 0U; e < E; ++e) {
                if (probs[e] > bestV) {
                    bestV = probs[e];
                    bestI = static_cast<int64_t>(e);
                }
            }
            topVals[k] = bestV;
            topIds[k] = bestI;
            topSum += bestV;
            probs[bestI] = -2.0f;
        }

        float invTopSum = 1.0f / (topSum + 1e-12f);
        for (uint32_t k = 0U; k < K; ++k) {
            outWF32.SetValue(k, topVals[k] * invTopSum);
            outIdx.SetValue(k, topIds[k]);
        }

        SetFlag<HardEvent::S_V>(evSV);
        WaitFlag<HardEvent::S_V>(evSV);
        Cast(outWBf, outWF32, RoundMode::CAST_ROUND, alignK);

        SetFlag<HardEvent::V_MTE3>(evVMte3);
        WaitFlag<HardEvent::V_MTE3>(evVMte3);
        DataCopyExtParams wCp{1, static_cast<uint32_t>(K * sizeof(bfloat16_t)), 0, 0, 0};
        DataCopyPad(weightsGm[static_cast<uint64_t>(tok) * K], outWBf, wCp);

        SetFlag<HardEvent::S_MTE3>(evSMte3);
        WaitFlag<HardEvent::S_MTE3>(evSMte3);
        DataCopyExtParams iCp{1, static_cast<uint32_t>(K * sizeof(int64_t)), 0, 0, 0};
        DataCopyPad(indicesGm[static_cast<uint64_t>(tok) * K], outIdx, iCp);

        SetFlag<HardEvent::MTE3_V>(evMte3V);
        WaitFlag<HardEvent::MTE3_V>(evMte3V);
        SetFlag<HardEvent::MTE3_S>(evMte3S);
        WaitFlag<HardEvent::MTE3_S>(evMte3S);
    }

    PipeBarrier<PIPE_ALL>();
    SyncAll<true>();
}
