#include "kernel_operator.h"

using namespace AscendC;

/*
 * Stage-3 W8A8 Epilogue Kernel 2: FusedDequantSwigluDynQuant (AIV, 4 ops -> 1 op!)
 *
 * Consumes INT32 output of IndexedCubeGemvInt8(GateUp) directly from L2:
 *   1. Dequantize: g = gu_i32[0..I-1] * x_scale[b] * w_scale[e, 0..I-1]
 *                  u = gu_i32[I..2I-1] * x_scale[b] * w_scale[e, I..2I-1]
 *   2. SwiGLU:     y = (g / (1 + exp(-g))) * u
 *   3. Per-pair symmetric INT8 Dynamic Quantization: scale = max(|y|)/127, act_i8 = round(y / scale)
 *
 * ZERO BF16 intermediate write/read to GM! Fits 100% in UB (<32 KB) for I <= 1024!
 */
extern "C" __global__ __aicore__ void fused_dequant_swiglu_dyn_quant(
    GM_ADDR gu_i32,
    GM_ADDR x_scale,
    GM_ADDR w_scale,
    GM_ADDR expert_idx,
    GM_ADDR act_i8,
    GM_ADDR act_scale,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(t, tiling);

    uint32_t coreIdx = GetBlockIdx();
    if (coreIdx >= t.usedCores) {
        return;
    }

    uint32_t numPairs = t.numPairs;
    uint32_t B = t.batchSize;
    uint32_t K = t.topK;
    uint32_t E = t.numExperts;
    uint32_t I = t.interSize;
    uint32_t usedCores = t.usedCores;

    GlobalTensor<int32_t> guGm;
    GlobalTensor<float> xsGm, wsGm, asGm;
    GlobalTensor<int64_t> idxGm;
    GlobalTensor<int8_t> actGm;

    guGm.SetGlobalBuffer((__gm__ int32_t *)gu_i32, static_cast<uint64_t>(numPairs) * 2U * I);
    xsGm.SetGlobalBuffer((__gm__ float *)x_scale, B);
    wsGm.SetGlobalBuffer((__gm__ float *)w_scale, static_cast<uint64_t>(E) * 2U * I);
    idxGm.SetGlobalBuffer((__gm__ int64_t *)expert_idx, numPairs);
    actGm.SetGlobalBuffer((__gm__ int8_t *)act_i8, static_cast<uint64_t>(numPairs) * I);
    asGm.SetGlobalBuffer((__gm__ float *)act_scale, numPairs);

    TPipe pipe;
    uint32_t alignI = ((I + 31U) / 32U) * 32U;

    TBuf<TPosition::VECCALC> idxBuf, xsBuf, asBuf, maxBuf;
    TBuf<TPosition::VECCALC> gI32Buf, uI32Buf, gScBuf, uScBuf;
    TBuf<TPosition::VECCALC> gF32Buf, uF32Buf, tmpF32Buf, yHalfBuf, yI8Buf;

    pipe.InitBuffer(idxBuf, 64);
    pipe.InitBuffer(xsBuf, 64);
    pipe.InitBuffer(asBuf, 64);
    pipe.InitBuffer(maxBuf, 64);
    pipe.InitBuffer(gI32Buf, alignI * sizeof(int32_t));
    pipe.InitBuffer(uI32Buf, alignI * sizeof(int32_t));
    pipe.InitBuffer(gScBuf, alignI * sizeof(float));
    pipe.InitBuffer(uScBuf, alignI * sizeof(float));
    pipe.InitBuffer(gF32Buf, alignI * sizeof(float));
    pipe.InitBuffer(uF32Buf, alignI * sizeof(float));
    pipe.InitBuffer(tmpF32Buf, alignI * sizeof(float));
    pipe.InitBuffer(yHalfBuf, alignI * sizeof(half));
    pipe.InitBuffer(yI8Buf, alignI * sizeof(int8_t));

    LocalTensor<int64_t> idxUb = idxBuf.Get<int64_t>();
    LocalTensor<float> xsUb = xsBuf.Get<float>();
    LocalTensor<float> asUb = asBuf.Get<float>();
    LocalTensor<float> maxUb = maxBuf.Get<float>();
    LocalTensor<int32_t> gI32 = gI32Buf.Get<int32_t>();
    LocalTensor<int32_t> uI32 = uI32Buf.Get<int32_t>();
    LocalTensor<float> gSc = gScBuf.Get<float>();
    LocalTensor<float> uSc = uScBuf.Get<float>();
    LocalTensor<float> gF32 = gF32Buf.Get<float>();
    LocalTensor<float> uF32 = uF32Buf.Get<float>();
    LocalTensor<float> tmpF32 = tmpF32Buf.Get<float>();
    LocalTensor<half> yHalf = yHalfBuf.Get<half>();
    LocalTensor<int8_t> yI8 = yI8Buf.Get<int8_t>();

    event_t evMte2S = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
    event_t evSMte2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE2));
    event_t evMte2V = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    event_t evVMte2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE2));
    event_t evVS = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
    event_t evVMte3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
    event_t evSMte3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE3));
    event_t evMte3V = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_V));
    event_t evMte3S = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_S));

    for (uint32_t p = coreIdx; p < numPairs; p += usedCores) {
        uint32_t b = p / K;

        // 1. Load expert_idx[p] and x_scale[b] on-device
        DataCopyExtParams idxCp{1, static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0};
        DataCopyPadExtParams<int64_t> idxPp{false, 0, 0, 0};
        DataCopyPad(idxUb, idxGm[p], idxCp, idxPp);

        DataCopyExtParams xsCp{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> xsPp{false, 0, 0, 0.0f};
        DataCopyPad(xsUb, xsGm[b], xsCp, xsPp);

        SetFlag<HardEvent::MTE2_S>(evMte2S);
        WaitFlag<HardEvent::MTE2_S>(evMte2S);
        uint32_t expId = static_cast<uint32_t>(idxUb.GetValue(0));
        float xScVal = xsUb.GetValue(0);
        SetFlag<HardEvent::S_MTE2>(evSMte2);
        WaitFlag<HardEvent::S_MTE2>(evSMte2);

        // 2. Burst load gu_i32[p, 0:2I] and w_scale[expId, 0:2I]
        uint64_t guBase = static_cast<uint64_t>(p) * 2U * I;
        uint64_t wsBase = static_cast<uint64_t>(expId) * 2U * I;
        DataCopy(gI32, guGm[guBase], I);
        DataCopy(uI32, guGm[guBase + I], I);
        DataCopy(gSc, wsGm[wsBase], I);
        DataCopy(uSc, wsGm[wsBase + I], I);
        SetFlag<HardEvent::MTE2_V>(evMte2V);
        WaitFlag<HardEvent::MTE2_V>(evMte2V);

        // 3. Dequantize INT32 -> FP32
        Cast(gF32, gI32, RoundMode::CAST_NONE, I);
        Cast(uF32, uI32, RoundMode::CAST_NONE, I);
        PipeBarrier<PIPE_V>();
        Mul(gF32, gF32, gSc, I);
        Mul(uF32, uF32, uSc, I);
        SetFlag<HardEvent::V_MTE2>(evVMte2);
        WaitFlag<HardEvent::V_MTE2>(evVMte2);
        PipeBarrier<PIPE_V>();
        Muls(gF32, gF32, xScVal, I);
        Muls(uF32, uF32, xScVal, I);
        PipeBarrier<PIPE_V>();

        // 4. SwiGLU: silu(g) * u = (g / (1 + exp(-g))) * u
        Muls(tmpF32, gF32, -1.0f, I);
        PipeBarrier<PIPE_V>();
        Exp(tmpF32, tmpF32, I);
        PipeBarrier<PIPE_V>();
        Adds(tmpF32, tmpF32, 1.0f, I);
        PipeBarrier<PIPE_V>();
        Div(gF32, gF32, tmpF32, I);
        PipeBarrier<PIPE_V>();
        Mul(gF32, gF32, uF32, I);
        PipeBarrier<PIPE_V>();

        // 5. Per-pair symmetric INT8 Dynamic Quantization
        Abs(tmpF32, gF32, I);
        PipeBarrier<PIPE_V>();
        ReduceMax(maxUb, tmpF32, uF32, I, false);
        SetFlag<HardEvent::V_S>(evVS);
        WaitFlag<HardEvent::V_S>(evVS);
        float absMax = maxUb.GetValue(0);
        float outScale = absMax / 127.0f;
        float invOutScale = (outScale > 1e-12f) ? (1.0f / outScale) : 0.0f;
        if (outScale < 1e-12f) {
            outScale = 1e-12f;
        }
        asUb.SetValue(0, outScale);

        Muls(gF32, gF32, invOutScale, I);
        PipeBarrier<PIPE_V>();
        // Clamp to [-127, 127] and Cast FP32 -> FP16 -> INT8 (proven Ascend 910B path)
        Mins(gF32, gF32, 127.0f, I);
        PipeBarrier<PIPE_V>();
        Maxs(gF32, gF32, -127.0f, I);
        PipeBarrier<PIPE_V>();
        Cast(yHalf, gF32, RoundMode::CAST_RINT, I);
        PipeBarrier<PIPE_V>();
        Cast(yI8, yHalf, RoundMode::CAST_RINT, I);

        SetFlag<HardEvent::V_MTE3>(evVMte3);
        WaitFlag<HardEvent::V_MTE3>(evVMte3);
        DataCopy(actGm[static_cast<uint64_t>(p) * I], yI8, I);

        SetFlag<HardEvent::S_MTE3>(evSMte3);
        WaitFlag<HardEvent::S_MTE3>(evSMte3);
        DataCopyExtParams asCp{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(asGm[p], asUb, asCp);

        SetFlag<HardEvent::MTE3_V>(evMte3V);
        WaitFlag<HardEvent::MTE3_V>(evMte3V);
        SetFlag<HardEvent::MTE3_S>(evMte3S);
        WaitFlag<HardEvent::MTE3_S>(evMte3S);
    }
}
