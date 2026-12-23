#include "kernel_operator.h"

using namespace AscendC;

/*
 * Stage-2 Kernel 3: FusedTopkSoftmaxRenorm (BF16 -> TopK BF16 weights + INT64 indices)
 *
 * Replaces 6 unfused router ops on [B, 128] (cast fp32 + softmax + topk + sum + div + cast bf16)
 * with ONE single UB-resident AIV kernel!
 *   - 100% FP32 softmax + exact Top-K selection + weight renormalization in UB
 *   - Zero intermediate GM writes/reads; 100% ACLGraph-capturable
 */
extern "C" __global__ __aicore__ void fused_topk_softmax_renorm(
    GM_ADDR logits,
    GM_ADDR topk_weights,
    GM_ADDR topk_indices,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(t, tiling);

    uint32_t coreIdx = GetBlockIdx();
    if (coreIdx >= t.usedCores) {
        return;
    }

    uint32_t numTokens = t.numTokens;
    uint32_t E = t.numExperts;
    uint32_t K = t.topK;
    uint32_t usedCores = t.usedCores;

    GlobalTensor<bfloat16_t> logitsGm, weightsGm;
    GlobalTensor<int64_t> indicesGm;

    logitsGm.SetGlobalBuffer((__gm__ bfloat16_t *)logits, static_cast<uint64_t>(numTokens) * E);
    weightsGm.SetGlobalBuffer((__gm__ bfloat16_t *)topk_weights, static_cast<uint64_t>(numTokens) * K);
    indicesGm.SetGlobalBuffer((__gm__ int64_t *)topk_indices, static_cast<uint64_t>(numTokens) * K);

    TPipe pipe;
    uint32_t alignE = ((E + 15U) / 16U) * 16U;
    uint32_t alignK = ((K + 15U) / 16U) * 16U;

    TBuf<TPosition::VECCALC> inBfBuf, xF32Buf, workBuf, maxBuf;
    TBuf<TPosition::VECCALC> outWF32Buf, outWBfBuf, outIdxBuf;

    pipe.InitBuffer(inBfBuf, alignE * sizeof(bfloat16_t));
    pipe.InitBuffer(xF32Buf, alignE * sizeof(float));
    pipe.InitBuffer(workBuf, alignE * sizeof(float));
    pipe.InitBuffer(maxBuf, 64);
    pipe.InitBuffer(outWF32Buf, alignK * sizeof(float));
    pipe.InitBuffer(outWBfBuf, alignK * sizeof(bfloat16_t));
    pipe.InitBuffer(outIdxBuf, ((K * sizeof(int64_t) + 31U) / 32U) * 32U);

    LocalTensor<bfloat16_t> inBf = inBfBuf.Get<bfloat16_t>();
    LocalTensor<float> xF32 = xF32Buf.Get<float>();
    LocalTensor<float> work = workBuf.Get<float>();
    LocalTensor<float> maxUb = maxBuf.Get<float>();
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

    for (uint32_t tok = coreIdx; tok < numTokens; tok += usedCores) {
        // 1. Load router_logits[tok, 0:E] (256B aligned for E=128) -> FP32
        DataCopy(inBf, logitsGm[static_cast<uint64_t>(tok) * E], E);
        SetFlag<HardEvent::MTE2_V>(evMte2V);
        WaitFlag<HardEvent::MTE2_V>(evMte2V);

        Cast(xF32, inBf, RoundMode::CAST_NONE, E);
        SetFlag<HardEvent::V_MTE2>(evVMte2);
        WaitFlag<HardEvent::V_MTE2>(evVMte2);
        PipeBarrier<PIPE_V>();

        // 2. Numerically stable Softmax in FP32 UB
        ReduceMax(maxUb, xF32, work, E, false);
        SetFlag<HardEvent::V_S>(evVS);
        WaitFlag<HardEvent::V_S>(evVS);
        float maxVal = maxUb.GetValue(0);

        Adds(xF32, xF32, -maxVal, E);
        PipeBarrier<PIPE_V>();
        Exp(xF32, xF32, E);
        PipeBarrier<PIPE_V>();
        ReduceSum(maxUb, xF32, work, E);
        SetFlag<HardEvent::V_S>(evVS);
        WaitFlag<HardEvent::V_S>(evVS);
        float invSum = 1.0f / (maxUb.GetValue(0) + 1e-12f);

        Muls(xF32, xF32, invSum, E);
        SetFlag<HardEvent::V_S>(evVS);
        WaitFlag<HardEvent::V_S>(evVS);

        // 3. Exact Top-K selection + renormalization in UB (for E=128, K=8 -> tiny ~1024 comparisons)
        float probs[256];
        for (uint32_t e = 0; e < E; ++e) {
            probs[e] = xF32.GetValue(e);
        }

        float topVals[16];
        int64_t topIds[16];
        float topSum = 0.0f;
        for (uint32_t k = 0; k < K; ++k) {
            float bestV = -1.0f;
            int64_t bestI = 0;
            for (uint32_t e = 0; e < E; ++e) {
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
        for (uint32_t k = 0; k < K; ++k) {
            outWF32.SetValue(k, topVals[k] * invTopSum);
            outIdx.SetValue(k, topIds[k]);
        }

        // 4. Cast weights FP32 -> BF16 and store both outputs via DataCopyPad (handles K=8 -> 16B & 64B)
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
}
