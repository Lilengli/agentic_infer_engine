#include "kernel_operator.h"

using namespace AscendC;

/*
 * Scenario-1 V2 Round-2 Kernel #19: FusedDequantAddRmsNormDynQuant (AIV, 100% UB-resident!)
 *
 * Consumes INT32 output of DenseCubeGemvInt8(WO) directly from L2 cache and fuses 3 ops into 1:
 *   1. Dequantize WO INT32 -> FP32 in UB: wo_f32 = wo_i32 * w_scale * x_scale[tok]
 *   2. Post-Attention ResidualAdd + RMSNorm -> (normed_bf16 [for Router], new_residual_bf16)
 *   3. Per-token symmetric INT8 Dynamic Quant -> (x_q_i8 [for MoE GateUp], x_scale_out_f32)
 *
 * Eliminates WO dequant launch + npu_add_rms_norm launch + npu_dynamic_quant launch & 2 GM round-trips!
 */
extern "C" __global__ __aicore__ void fused_dequant_add_rms_norm_dyn_quant(
    GM_ADDR wo_i32,
    GM_ADDR x_scale,
    GM_ADDR w_scale,
    GM_ADDR residual,
    GM_ADDR weight,
    GM_ADDR normed,
    GM_ADDR new_residual,
    GM_ADDR x_q,
    GM_ADDR x_scale_out,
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
    uint32_t H = t.hiddenSize;
    uint32_t usedCores = t.usedCores;
    float invH = t.invHidden;
    float eps = t.epsilon;

    GlobalTensor<int32_t> woGm;
    GlobalTensor<float> xsInGm, wsGm, xsOutGm;
    GlobalTensor<bfloat16_t> resGm, wGm, normGm, newResGm;
    GlobalTensor<int8_t> xqGm;

    woGm.SetGlobalBuffer((__gm__ int32_t *)wo_i32, static_cast<uint64_t>(B) * H);
    xsInGm.SetGlobalBuffer((__gm__ float *)x_scale, B);
    wsGm.SetGlobalBuffer((__gm__ float *)w_scale, H);
    resGm.SetGlobalBuffer((__gm__ bfloat16_t *)residual, static_cast<uint64_t>(B) * H);
    wGm.SetGlobalBuffer((__gm__ bfloat16_t *)weight, H);
    normGm.SetGlobalBuffer((__gm__ bfloat16_t *)normed, static_cast<uint64_t>(B) * H);
    newResGm.SetGlobalBuffer((__gm__ bfloat16_t *)new_residual, static_cast<uint64_t>(B) * H);
    xqGm.SetGlobalBuffer((__gm__ int8_t *)x_q, static_cast<uint64_t>(B) * H);
    xsOutGm.SetGlobalBuffer((__gm__ float *)x_scale_out, B);

    TPipe pipe;
    uint32_t alignH = ((H + 31U) / 32U) * 32U;

    // Total UB for H=2048: ~78 KB out of 192 KB (41% UB)
    TBuf<TPosition::VECCALC> xsInBuf, wsF32Buf, wBfBuf, wF32Buf, woI32Buf, resBfBuf;
    TBuf<TPosition::VECCALC> resF32Buf, normF32Buf, tmpF32Buf, workF32Buf;
    TBuf<TPosition::VECCALC> outNormBfBuf, outResBfBuf, qHalfBuf, qI8Buf, scalarBuf, scaleOutBuf;

    pipe.InitBuffer(xsInBuf, 256 * sizeof(float));
    pipe.InitBuffer(wsF32Buf, alignH * sizeof(float));
    pipe.InitBuffer(wBfBuf, alignH * sizeof(bfloat16_t));
    pipe.InitBuffer(wF32Buf, alignH * sizeof(float));
    pipe.InitBuffer(woI32Buf, alignH * sizeof(int32_t));
    pipe.InitBuffer(resBfBuf, alignH * sizeof(bfloat16_t));
    pipe.InitBuffer(resF32Buf, alignH * sizeof(float));
    pipe.InitBuffer(normF32Buf, alignH * sizeof(float));
    pipe.InitBuffer(tmpF32Buf, alignH * sizeof(float));
    pipe.InitBuffer(workF32Buf, alignH * sizeof(float));
    pipe.InitBuffer(outNormBfBuf, alignH * sizeof(bfloat16_t));
    pipe.InitBuffer(outResBfBuf, alignH * sizeof(bfloat16_t));
    pipe.InitBuffer(qHalfBuf, alignH * sizeof(half));
    pipe.InitBuffer(qI8Buf, alignH * sizeof(int8_t));
    pipe.InitBuffer(scalarBuf, 64);
    pipe.InitBuffer(scaleOutBuf, 64);

    LocalTensor<float> xsInUb = xsInBuf.Get<float>();
    LocalTensor<float> wsF32 = wsF32Buf.Get<float>();
    LocalTensor<bfloat16_t> wBf = wBfBuf.Get<bfloat16_t>();
    LocalTensor<float> wF32 = wF32Buf.Get<float>();
    LocalTensor<int32_t> woI32 = woI32Buf.Get<int32_t>();
    LocalTensor<bfloat16_t> resBf = resBfBuf.Get<bfloat16_t>();
    LocalTensor<float> resF32 = resF32Buf.Get<float>();
    LocalTensor<float> normF32 = normF32Buf.Get<float>();
    LocalTensor<float> tmpF32 = tmpF32Buf.Get<float>();
    LocalTensor<float> workF32 = workF32Buf.Get<float>();
    LocalTensor<bfloat16_t> outNormBf = outNormBfBuf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> outResBf = outResBfBuf.Get<bfloat16_t>();
    LocalTensor<half> qHalf = qHalfBuf.Get<half>();
    LocalTensor<int8_t> qI8 = qI8Buf.Get<int8_t>();
    LocalTensor<float> scalarUb = scalarBuf.Get<float>();
    LocalTensor<float> scaleOutUb = scaleOutBuf.Get<float>();

    event_t evMte2S = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
    event_t evMte2V = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    event_t evVMte2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE2));
    event_t evVS = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
    event_t evVMte3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
    event_t evSMte3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE3));
    event_t evMte3V = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_V));
    event_t evMte3S = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_S));

    // Hoist x_scale[0..B-1], w_scale[0..H-1], and norm weight[0..H-1] ONCE per core
    DataCopyExtParams xsCp{1, static_cast<uint32_t>(B * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> xsPp{false, 0, 0, 0.0f};
    DataCopyPad(xsInUb, xsInGm, xsCp, xsPp);
    DataCopy(wsF32, wsGm, H);
    DataCopy(wBf, wGm, H);

    SetFlag<HardEvent::MTE2_S>(evMte2S);
    WaitFlag<HardEvent::MTE2_S>(evMte2S);
    SetFlag<HardEvent::MTE2_V>(evMte2V);
    WaitFlag<HardEvent::MTE2_V>(evMte2V);
    Cast(wF32, wBf, RoundMode::CAST_NONE, H);
    PipeBarrier<PIPE_V>();

    for (uint32_t tok = coreIdx; tok < B; tok += usedCores) {
        uint64_t rowOff = static_cast<uint64_t>(tok) * H;
        float inScale = xsInUb.GetValue(tok);

        // 1. Burst load wo_i32[tok] (from L2) & residual[tok]
        DataCopy(woI32, woGm[rowOff], H);
        DataCopy(resBf, resGm[rowOff], H);
        SetFlag<HardEvent::MTE2_V>(evMte2V);
        WaitFlag<HardEvent::MTE2_V>(evMte2V);

        // 2. Dequantize WO INT32 -> FP32 + Residual Add -> new_residual (BF16)
        Cast(tmpF32, woI32, RoundMode::CAST_NONE, H);
        Cast(resF32, resBf, RoundMode::CAST_NONE, H);
        SetFlag<HardEvent::V_MTE2>(evVMte2);
        WaitFlag<HardEvent::V_MTE2>(evVMte2);
        PipeBarrier<PIPE_V>();

        Mul(tmpF32, tmpF32, wsF32, H);
        PipeBarrier<PIPE_V>();
        Axpy(resF32, tmpF32, inScale, H);
        PipeBarrier<PIPE_V>();
        Cast(outResBf, resF32, RoundMode::CAST_ROUND, H);

        // 3. Post-Attn RMSNorm in FP32 -> normed (BF16)
        Mul(tmpF32, resF32, resF32, H);
        PipeBarrier<PIPE_V>();
        ReduceSum(scalarUb, tmpF32, workF32, H);
        SetFlag<HardEvent::V_S>(evVS);
        WaitFlag<HardEvent::V_S>(evVS);
        float invRms = 1.0f / sqrt(scalarUb.GetValue(0) * invH + eps);

        Muls(normF32, resF32, invRms, H);
        PipeBarrier<PIPE_V>();
        Mul(normF32, normF32, wF32, H);
        PipeBarrier<PIPE_V>();
        Cast(outNormBf, normF32, RoundMode::CAST_ROUND, H);

        // 4. Per-token symmetric INT8 Dynamic Quantization right from UB normF32!
        Abs(tmpF32, normF32, H);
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

        Muls(tmpF32, normF32, invScale, H);
        PipeBarrier<PIPE_V>();
        Mins(tmpF32, tmpF32, 127.0f, H);
        PipeBarrier<PIPE_V>();
        Maxs(tmpF32, tmpF32, -127.0f, H);
        PipeBarrier<PIPE_V>();
        Cast(qHalf, tmpF32, RoundMode::CAST_RINT, H);
        PipeBarrier<PIPE_V>();
        Cast(qI8, qHalf, RoundMode::CAST_RINT, H);

        // 5. Store all 4 outputs cleanly with full multi-iteration MTE3 fences
        SetFlag<HardEvent::V_MTE3>(evVMte3);
        WaitFlag<HardEvent::V_MTE3>(evVMte3);
        DataCopy(newResGm[rowOff], outResBf, H);
        DataCopy(normGm[rowOff], outNormBf, H);
        DataCopy(xqGm[rowOff], qI8, H);

        SetFlag<HardEvent::S_MTE3>(evSMte3);
        WaitFlag<HardEvent::S_MTE3>(evSMte3);
        DataCopyExtParams scCp{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(xsOutGm[tok], scaleOutUb, scCp);

        SetFlag<HardEvent::MTE3_V>(evMte3V);
        WaitFlag<HardEvent::MTE3_V>(evMte3V);
        SetFlag<HardEvent::MTE3_S>(evMte3S);
        WaitFlag<HardEvent::MTE3_S>(evMte3S);
    }
}
