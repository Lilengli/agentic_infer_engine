#include "kernel_operator.h"

using namespace AscendC;

/*
 * Scenario-1 V2 Kernel #16 (L3 Cross-Layer Periodic Ring Fusion: Layer[L].Tail -> Layer[L+1].Head):
 *   FusedDequantGatherAddRmsNorm (AIV, double-buffered N_buf=2 MTE2<->Vector overlap!)
 *
 * Replaces THREE separate kernels across ALL 48 layer boundaries (Layers 0..46 + Final Norm!):
 *   1. Layer[L].FusedDequant(Gather)WeightedSum  (handles BOTH Indexed & Grouped via inv_perm!)
 *   2. Layer[L+1].npu_add_rms_norm               (cross-layer ResidualAdd + InputRMSNorm)
 *   3. Layer[L+1].npu_dynamic_quant              (free UB INT8 quant for W8A8 QKV if enabled!)
 *
 * Eliminates 48 kernel launches + 48 [B, H] BF16 GM round-trips (+ 48 dyn_quant launches if attn_quant=w8a8)!
 */
extern "C" __global__ __aicore__ void fused_dequant_gather_add_rms_norm(
    GM_ADDR dn_i32,
    GM_ADDR act_scale,
    GM_ADDR w2_scale,
    GM_ADDR topk_idx,
    GM_ADDR topk_weights,
    GM_ADDR inv_perm,
    GM_ADDR residual,
    GM_ADDR next_norm_weight,
    GM_ADDR normed,
    GM_ADDR new_residual,
    GM_ADDR normed_q,
    GM_ADDR normed_scale,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(t, tiling);

    uint32_t coreIdx = GetBlockIdx();
    if (coreIdx >= t.usedCores) {
        return;
    }

    uint32_t B = t.numTokens;
    uint32_t K = t.topK;
    uint32_t P = t.numPairs;
    uint32_t E = t.numExperts;
    uint32_t H = t.hiddenSize;
    uint32_t usedCores = t.usedCores;
    float invH = t.invHidden;
    float eps = t.epsilon;

    GlobalTensor<int32_t> dnGm, invPermGm;
    GlobalTensor<float> asGm, wsGm, nscGm;
    GlobalTensor<int64_t> idxGm;
    GlobalTensor<bfloat16_t> twGm, resGm, gammaGm, normGm, newResGm;
    GlobalTensor<int8_t> nqGm;

    dnGm.SetGlobalBuffer((__gm__ int32_t *)dn_i32, static_cast<uint64_t>(P) * H);
    asGm.SetGlobalBuffer((__gm__ float *)act_scale, P);
    wsGm.SetGlobalBuffer((__gm__ float *)w2_scale, static_cast<uint64_t>(E) * H);
    idxGm.SetGlobalBuffer((__gm__ int64_t *)topk_idx, static_cast<uint64_t>(B) * K);
    twGm.SetGlobalBuffer((__gm__ bfloat16_t *)topk_weights, static_cast<uint64_t>(B) * K);
    invPermGm.SetGlobalBuffer((__gm__ int32_t *)inv_perm, static_cast<uint64_t>(B) * K);
    resGm.SetGlobalBuffer((__gm__ bfloat16_t *)residual, static_cast<uint64_t>(B) * H);
    gammaGm.SetGlobalBuffer((__gm__ bfloat16_t *)next_norm_weight, H);

    normGm.SetGlobalBuffer((__gm__ bfloat16_t *)normed, static_cast<uint64_t>(B) * H);
    newResGm.SetGlobalBuffer((__gm__ bfloat16_t *)new_residual, static_cast<uint64_t>(B) * H);
    nqGm.SetGlobalBuffer((__gm__ int8_t *)normed_q, static_cast<uint64_t>(B) * H);
    nscGm.SetGlobalBuffer((__gm__ float *)normed_scale, B);

    TPipe pipe;
    uint32_t alignH = ((H + 31U) / 32U) * 32U;

    // Double-buffered VECIN queues (N_buf=2) overlap MTE2 load of expert k+1 with Vector compute of expert k!
    // Total UB for H=2048: ~89 KB out of 192 KB (46% UB)
    TQue<QuePosition::VECIN, 2> dnQueue, wsQueue;
    TBuf<TPosition::VECCALC> asAllBuf, idxBuf, invBuf, twBfBuf, twF32Buf;
    TBuf<TPosition::VECCALC> gammaBfBuf, gammaF32Buf, resBfBuf;
    TBuf<TPosition::VECCALC> accF32Buf, tmpF32Buf, workF32Buf;
    TBuf<TPosition::VECCALC> outNormBfBuf, outResBfBuf, qHalfBuf, qI8Buf, scalarBuf, scaleOutBuf;

    pipe.InitBuffer(dnQueue, 2, alignH * sizeof(int32_t));
    pipe.InitBuffer(wsQueue, 2, alignH * sizeof(float));
    pipe.InitBuffer(asAllBuf, 512 * sizeof(float));
    pipe.InitBuffer(idxBuf, 128);
    pipe.InitBuffer(invBuf, 128);
    pipe.InitBuffer(twBfBuf, 64);
    pipe.InitBuffer(twF32Buf, 128);
    pipe.InitBuffer(gammaBfBuf, alignH * sizeof(bfloat16_t));
    pipe.InitBuffer(gammaF32Buf, alignH * sizeof(float));
    pipe.InitBuffer(resBfBuf, alignH * sizeof(bfloat16_t));
    pipe.InitBuffer(accF32Buf, alignH * sizeof(float));
    pipe.InitBuffer(tmpF32Buf, alignH * sizeof(float));
    pipe.InitBuffer(workF32Buf, alignH * sizeof(float));
    pipe.InitBuffer(outNormBfBuf, alignH * sizeof(bfloat16_t));
    pipe.InitBuffer(outResBfBuf, alignH * sizeof(bfloat16_t));
    pipe.InitBuffer(qHalfBuf, alignH * sizeof(half));
    pipe.InitBuffer(qI8Buf, alignH * sizeof(int8_t));
    pipe.InitBuffer(scalarBuf, 64);
    pipe.InitBuffer(scaleOutBuf, 64);

    LocalTensor<float> asAllUb = asAllBuf.Get<float>();
    LocalTensor<int64_t> idxUb = idxBuf.Get<int64_t>();
    LocalTensor<int32_t> invUb = invBuf.Get<int32_t>();
    LocalTensor<bfloat16_t> twBf = twBfBuf.Get<bfloat16_t>();
    LocalTensor<float> twF32 = twF32Buf.Get<float>();
    LocalTensor<bfloat16_t> gammaBf = gammaBfBuf.Get<bfloat16_t>();
    LocalTensor<float> gammaF32 = gammaF32Buf.Get<float>();
    LocalTensor<bfloat16_t> resBf = resBfBuf.Get<bfloat16_t>();
    LocalTensor<float> accF32 = accF32Buf.Get<float>();
    LocalTensor<float> tmpF32 = tmpF32Buf.Get<float>();
    LocalTensor<float> workF32 = workF32Buf.Get<float>();
    LocalTensor<bfloat16_t> outNormBf = outNormBfBuf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> outResBf = outResBfBuf.Get<bfloat16_t>();
    LocalTensor<half> qHalf = qHalfBuf.Get<half>();
    LocalTensor<int8_t> qI8 = qI8Buf.Get<int8_t>();
    LocalTensor<float> scalarUb = scalarBuf.Get<float>();
    LocalTensor<float> scaleOutUb = scaleOutBuf.Get<float>();

    event_t evMte2S = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
    event_t evSMte2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE2));
    event_t evMte2V = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    event_t evVMte2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE2));
    event_t evVS = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
    event_t evVMte3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
    event_t evSMte3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE3));
    event_t evMte3V = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_V));
    event_t evMte3S = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_S));

    // Hoist act_scale[0..P-1] and next_norm_weight[0..H-1] ONCE per core
    DataCopyExtParams asAllCp{1, static_cast<uint32_t>(P * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> asAllPp{false, 0, 0, 0.0f};
    DataCopyPad(asAllUb, asGm, asAllCp, asAllPp);
    DataCopy(gammaBf, gammaGm, H);

    SetFlag<HardEvent::MTE2_S>(evMte2S);
    WaitFlag<HardEvent::MTE2_S>(evMte2S);
    SetFlag<HardEvent::MTE2_V>(evMte2V);
    WaitFlag<HardEvent::MTE2_V>(evMte2V);
    Cast(gammaF32, gammaBf, RoundMode::CAST_NONE, H);
    PipeBarrier<PIPE_V>();

    uint32_t expCache[16];
    uint32_t gRowCache[16];
    float combScale[16];

    for (uint32_t tok = coreIdx; tok < B; tok += usedCores) {
        uint64_t metaOff = static_cast<uint64_t>(tok) * K;
        uint64_t rowOff = static_cast<uint64_t>(tok) * H;

        // 1. Load per-token routing metadata + residual[tok] in parallel
        DataCopyExtParams idxCp{1, static_cast<uint32_t>(K * sizeof(int64_t)), 0, 0, 0};
        DataCopyPadExtParams<int64_t> idxPp{false, 0, 0, 0};
        DataCopyPad(idxUb, idxGm[metaOff], idxCp, idxPp);

        DataCopyExtParams invCp{1, static_cast<uint32_t>(K * sizeof(int32_t)), 0, 0, 0};
        DataCopyPadExtParams<int32_t> invPp{false, 0, 0, 0};
        DataCopyPad(invUb, invPermGm[metaOff], invCp, invPp);

        DataCopyExtParams twCp{1, static_cast<uint32_t>(K * sizeof(bfloat16_t)), 0, 0, 0};
        DataCopyPadExtParams<bfloat16_t> twPp{false, 0, 0, static_cast<bfloat16_t>(0.0f)};
        DataCopyPad(twBf, twGm[metaOff], twCp, twPp);

        DataCopy(resBf, resGm[rowOff], H);

        SetFlag<HardEvent::MTE2_S>(evMte2S);
        WaitFlag<HardEvent::MTE2_S>(evMte2S);
        for (uint32_t k = 0; k < K; ++k) {
            expCache[k] = static_cast<uint32_t>(idxUb.GetValue(k));
            gRowCache[k] = static_cast<uint32_t>(invUb.GetValue(k));
        }

        SetFlag<HardEvent::MTE2_V>(evMte2V);
        WaitFlag<HardEvent::MTE2_V>(evMte2V);
        Cast(twF32, twBf, RoundMode::CAST_NONE, 16);
        // Initialize accF32 directly with residual[tok] (saves an entire Add pass!)
        Cast(accF32, resBf, RoundMode::CAST_NONE, H);
        SetFlag<HardEvent::V_MTE2>(evVMte2);
        WaitFlag<HardEvent::V_MTE2>(evVMte2);

        SetFlag<HardEvent::V_S>(evVS);
        WaitFlag<HardEvent::V_S>(evVS);
        for (uint32_t k = 0; k < K; ++k) {
            combScale[k] = asAllUb.GetValue(gRowCache[k]) * twF32.GetValue(k);
        }
        SetFlag<HardEvent::S_MTE2>(evSMte2);
        WaitFlag<HardEvent::S_MTE2>(evSMte2);

        // 2. Double-buffered K-expert dequant + weighted accumulate straight onto residual!
        //    Prefetch k=0 before loop, then overlap MTE2(k+1) with Vector(k).
        //    (Inlined directly without C++ lambda because bisheng defaults lambdas to __host__!)
        {
            LocalTensor<int32_t> dnIn = dnQueue.AllocTensor<int32_t>();
            LocalTensor<float> wsIn = wsQueue.AllocTensor<float>();
            DataCopy(dnIn, dnGm[static_cast<uint64_t>(gRowCache[0U]) * H], H);
            DataCopy(wsIn, wsGm[static_cast<uint64_t>(expCache[0U]) * H], H);
            dnQueue.EnQue(dnIn);
            wsQueue.EnQue(wsIn);
        }
        for (uint32_t k = 0; k < K; ++k) {
            if (k + 1U < K) {
                LocalTensor<int32_t> dnIn = dnQueue.AllocTensor<int32_t>();
                LocalTensor<float> wsIn = wsQueue.AllocTensor<float>();
                DataCopy(dnIn, dnGm[static_cast<uint64_t>(gRowCache[k + 1U]) * H], H);
                DataCopy(wsIn, wsGm[static_cast<uint64_t>(expCache[k + 1U]) * H], H);
                dnQueue.EnQue(dnIn);
                wsQueue.EnQue(wsIn);
            }
            LocalTensor<int32_t> dnReady = dnQueue.DeQue<int32_t>();
            LocalTensor<float> wsReady = wsQueue.DeQue<float>();

            Cast(tmpF32, dnReady, RoundMode::CAST_NONE, H);
            dnQueue.FreeTensor(dnReady);
            PipeBarrier<PIPE_V>();
            Mul(tmpF32, tmpF32, wsReady, H);
            wsQueue.FreeTensor(wsReady);
            PipeBarrier<PIPE_V>();
            Axpy(accF32, tmpF32, combScale[k], H);
            PipeBarrier<PIPE_V>();
        }

        // 3. accF32 now holds new_residual = residual + moe_out! Cast & prepare store.
        Cast(outResBf, accF32, RoundMode::CAST_ROUND, H);

        // 4. Cross-Layer Layer[L+1] InputRMSNorm in FP32 UB!
        Mul(tmpF32, accF32, accF32, H);
        PipeBarrier<PIPE_V>();
        ReduceSum(scalarUb, tmpF32, workF32, H);
        SetFlag<HardEvent::V_S>(evVS);
        WaitFlag<HardEvent::V_S>(evVS);
        float invRms = 1.0f / sqrt(scalarUb.GetValue(0) * invH + eps);

        Muls(accF32, accF32, invRms, H);
        PipeBarrier<PIPE_V>();
        Mul(accF32, accF32, gammaF32, H);
        PipeBarrier<PIPE_V>();
        Cast(outNormBf, accF32, RoundMode::CAST_ROUND, H);

        // 5. Free UB Per-Token INT8 Dynamic Quantization (used if attn_quant=w8a8; zero extra GM read!)
        Abs(tmpF32, accF32, H);
        PipeBarrier<PIPE_V>();
        ReduceMax(scalarUb, tmpF32, workF32, H, false);
        SetFlag<HardEvent::V_S>(evVS);
        WaitFlag<HardEvent::V_S>(evVS);
        float outScale = scalarUb.GetValue(0) / 127.0f;
        float invScale = (outScale > 1e-12f) ? (1.0f / outScale) : 0.0f;
        if (outScale < 1e-12f) {
            outScale = 1e-12f;
        }
        scaleOutUb.SetValue(0, outScale);

        Muls(tmpF32, accF32, invScale, H);
        PipeBarrier<PIPE_V>();
        Mins(tmpF32, tmpF32, 127.0f, H);
        PipeBarrier<PIPE_V>();
        Maxs(tmpF32, tmpF32, -127.0f, H);
        PipeBarrier<PIPE_V>();
        Cast(qHalf, tmpF32, RoundMode::CAST_RINT, H);
        PipeBarrier<PIPE_V>();
        Cast(qI8, qHalf, RoundMode::CAST_RINT, H);

        // 6. Store all 4 outputs cleanly with full multi-iteration fences
        SetFlag<HardEvent::V_MTE3>(evVMte3);
        WaitFlag<HardEvent::V_MTE3>(evVMte3);
        DataCopy(newResGm[rowOff], outResBf, H);
        DataCopy(normGm[rowOff], outNormBf, H);
        DataCopy(nqGm[rowOff], qI8, H);

        SetFlag<HardEvent::S_MTE3>(evSMte3);
        WaitFlag<HardEvent::S_MTE3>(evSMte3);
        DataCopyExtParams scCp{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(nscGm[tok], scaleOutUb, scCp);

        SetFlag<HardEvent::MTE3_V>(evMte3V);
        WaitFlag<HardEvent::MTE3_V>(evMte3V);
        SetFlag<HardEvent::MTE3_S>(evMte3S);
        WaitFlag<HardEvent::MTE3_S>(evMte3S);
    }
}
