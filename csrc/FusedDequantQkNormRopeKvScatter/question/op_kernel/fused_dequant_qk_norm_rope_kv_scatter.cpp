#include "kernel_operator.h"

using namespace AscendC;

/*
 * Scenario-1 V2 Round-2 Kernel #18: FusedDequantQkNormRopeKvScatter (AIV, 40-48 cores!)
 *
 * Consumes INT32 output of DenseCubeGemvInt8(WQKV) directly from L2 cache:
 *   1. Dequantize INT32 -> FP32 in UB: qkv_f32 = qkv_i32 * w_scale * x_scale[b]
 *   2. Q/K per-head RMSNorm (UB-hoisted qwF32 / kwF32) + NeoX RoPE (UB-hoisted cosF32 / sinF32)
 *   3. Scatter Q -> q_out (BNSD), K -> k_cache[b, kh, pos, :], V -> v_cache[b, vh, pos, :]
 *
 * ZERO intermediate BF16 qkv GM round-trip and ZERO separate dequant kernel launch!
 */
extern "C" __global__ __aicore__ void fused_dequant_qk_norm_rope_kv_scatter(
    GM_ADDR qkv_i32,
    GM_ADDR x_scale,
    GM_ADDR w_scale,
    GM_ADDR q_weight,
    GM_ADDR k_weight,
    GM_ADDR cos_table,
    GM_ADDR sin_table,
    GM_ADDR pos_index,
    GM_ADDR q_out,
    GM_ADDR k_cache,
    GM_ADDR v_cache,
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
    uint32_t qHeads = t.qHeads;
    uint32_t kvHeads = t.kvHeads;
    uint32_t totalHeads = t.totalHeads;
    uint32_t D = t.headDim;
    uint32_t halfD = D >> 1;
    uint32_t maxSeqLen = t.maxSeqLen;
    uint32_t totalTasks = t.totalTasks;
    uint32_t usedCores = t.usedCores;

    GlobalTensor<int32_t> qkvGm;
    GlobalTensor<float> xsGm, wsGm;
    GlobalTensor<bfloat16_t> qwGm, kwGm, cosGm, sinGm, qOutGm, kCacheGm, vCacheGm;
    GlobalTensor<int64_t> posGm;

    qkvGm.SetGlobalBuffer((__gm__ int32_t *)qkv_i32, static_cast<uint64_t>(B) * totalHeads * D);
    xsGm.SetGlobalBuffer((__gm__ float *)x_scale, B);
    wsGm.SetGlobalBuffer((__gm__ float *)w_scale, static_cast<uint64_t>(totalHeads) * D);
    qwGm.SetGlobalBuffer((__gm__ bfloat16_t *)q_weight, D);
    kwGm.SetGlobalBuffer((__gm__ bfloat16_t *)k_weight, D);
    cosGm.SetGlobalBuffer((__gm__ bfloat16_t *)cos_table, static_cast<uint64_t>(maxSeqLen) * D);
    sinGm.SetGlobalBuffer((__gm__ bfloat16_t *)sin_table, static_cast<uint64_t>(maxSeqLen) * D);
    posGm.SetGlobalBuffer((__gm__ int64_t *)pos_index, 1);

    qOutGm.SetGlobalBuffer((__gm__ bfloat16_t *)q_out, static_cast<uint64_t>(B) * qHeads * D);
    kCacheGm.SetGlobalBuffer((__gm__ bfloat16_t *)k_cache, static_cast<uint64_t>(B) * kvHeads * maxSeqLen * D);
    vCacheGm.SetGlobalBuffer((__gm__ bfloat16_t *)v_cache, static_cast<uint64_t>(B) * kvHeads * maxSeqLen * D);

    TPipe pipe;
    uint32_t alignD = ((D + 15U) / 16U) * 16U;

    TBuf<TPosition::VECCALC> posBuf, xsBuf, xI32Buf, wsF32Buf;
    TBuf<TPosition::VECCALC> qwBfBuf, kwBfBuf, cosBfBuf, sinBfBuf, outBfBuf;
    TBuf<TPosition::VECCALC> xF32Buf, qwF32Buf, kwF32Buf, cosF32Buf, sinF32Buf, outF32Buf, tmp1Buf, tmp2Buf, workBuf;

    pipe.InitBuffer(posBuf, 64);
    pipe.InitBuffer(xsBuf, 256); // holds up to 64 FP32 per-token scales
    pipe.InitBuffer(xI32Buf, alignD * sizeof(int32_t));
    pipe.InitBuffer(wsF32Buf, alignD * sizeof(float));
    pipe.InitBuffer(qwBfBuf, alignD * sizeof(bfloat16_t));
    pipe.InitBuffer(kwBfBuf, alignD * sizeof(bfloat16_t));
    pipe.InitBuffer(cosBfBuf, alignD * sizeof(bfloat16_t));
    pipe.InitBuffer(sinBfBuf, alignD * sizeof(bfloat16_t));
    pipe.InitBuffer(outBfBuf, alignD * sizeof(bfloat16_t));

    pipe.InitBuffer(xF32Buf, alignD * sizeof(float));
    pipe.InitBuffer(qwF32Buf, alignD * sizeof(float));
    pipe.InitBuffer(kwF32Buf, alignD * sizeof(float));
    pipe.InitBuffer(cosF32Buf, alignD * sizeof(float));
    pipe.InitBuffer(sinF32Buf, alignD * sizeof(float));
    pipe.InitBuffer(outF32Buf, alignD * sizeof(float));
    pipe.InitBuffer(tmp1Buf, alignD * sizeof(float));
    pipe.InitBuffer(tmp2Buf, alignD * sizeof(float));
    pipe.InitBuffer(workBuf, 256);

    LocalTensor<int64_t> posUb = posBuf.Get<int64_t>();
    LocalTensor<float> xsUb = xsBuf.Get<float>();
    LocalTensor<int32_t> xI32 = xI32Buf.Get<int32_t>();
    LocalTensor<float> wsF32 = wsF32Buf.Get<float>();
    LocalTensor<bfloat16_t> qwBf = qwBfBuf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> kwBf = kwBfBuf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> cosBf = cosBfBuf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> sinBf = sinBfBuf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> outBf = outBfBuf.Get<bfloat16_t>();

    LocalTensor<float> xF32 = xF32Buf.Get<float>();
    LocalTensor<float> qwF32 = qwF32Buf.Get<float>();
    LocalTensor<float> kwF32 = kwF32Buf.Get<float>();
    LocalTensor<float> cosF32 = cosF32Buf.Get<float>();
    LocalTensor<float> sinF32 = sinF32Buf.Get<float>();
    LocalTensor<float> outF32 = outF32Buf.Get<float>();
    LocalTensor<float> tmp1 = tmp1Buf.Get<float>();
    LocalTensor<float> tmp2 = tmp2Buf.Get<float>();
    LocalTensor<float> work = workBuf.Get<float>();

    event_t evMte2S = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
    event_t evSMte2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE2));
    event_t evMte2V = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    event_t evVMte2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE2));
    event_t evVMte3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
    event_t evMte3V = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_V));
    event_t evVS = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));

    // 1. Hoist pos_index[0] and x_scale[0..B-1] ONCE per core
    DataCopyExtParams posCopyParams{1, static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0};
    DataCopyPadExtParams<int64_t> posPadParams{false, 0, 0, 0};
    DataCopyPad(posUb, posGm, posCopyParams, posPadParams);

    DataCopyExtParams xsCopyParams{1, static_cast<uint32_t>(B * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> xsPadParams{false, 0, 0, 0.0f};
    DataCopyPad(xsUb, xsGm, xsCopyParams, xsPadParams);

    SetFlag<HardEvent::MTE2_S>(evMte2S);
    WaitFlag<HardEvent::MTE2_S>(evMte2S);
    int64_t pos = posUb.GetValue(0);
    if (pos < 0) {
        pos = 0;
    } else if (static_cast<uint32_t>(pos) >= maxSeqLen) {
        pos = static_cast<int64_t>(maxSeqLen - 1U);
    }
    SetFlag<HardEvent::S_MTE2>(evSMte2);
    WaitFlag<HardEvent::S_MTE2>(evSMte2);

    // 2. Hoist cos[pos], sin[pos], q_weight, k_weight ONCE per core into FP32 UB
    uint64_t ropeOff = static_cast<uint64_t>(pos) * D;
    DataCopy(cosBf, cosGm[ropeOff], D);
    DataCopy(sinBf, sinGm[ropeOff], D);
    DataCopy(qwBf, qwGm, D);
    DataCopy(kwBf, kwGm, D);
    SetFlag<HardEvent::MTE2_V>(evMte2V);
    WaitFlag<HardEvent::MTE2_V>(evMte2V);
    Cast(cosF32, cosBf, RoundMode::CAST_NONE, D);
    Cast(sinF32, sinBf, RoundMode::CAST_NONE, D);
    Cast(qwF32, qwBf, RoundMode::CAST_NONE, D);
    Cast(kwF32, kwBf, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_V>();

    // 3. Process assigned head tasks across 40-48 AIV cores
    for (uint32_t taskId = coreIdx; taskId < totalTasks; taskId += usedCores) {
        uint32_t b = taskId / totalHeads;
        uint32_t h = taskId % totalHeads;
        uint64_t hOff = static_cast<uint64_t>(h) * D;
        uint64_t qkvOff = (static_cast<uint64_t>(b) * totalHeads + h) * D;
        float xScVal = xsUb.GetValue(b);

        // Load INT32 QKV slice from L2 + FP32 weight scale slice
        DataCopy(xI32, qkvGm[qkvOff], D);
        DataCopy(wsF32, wsGm[hOff], D);
        SetFlag<HardEvent::MTE2_V>(evMte2V);
        WaitFlag<HardEvent::MTE2_V>(evMte2V);

        // Dequantize directly in FP32 UB: xF32 = int32 -> fp32 * w_scale * x_scale[b]
        Cast(xF32, xI32, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Mul(xF32, xF32, wsF32, D);
        SetFlag<HardEvent::V_MTE2>(evVMte2);
        WaitFlag<HardEvent::V_MTE2>(evVMte2);
        PipeBarrier<PIPE_V>();
        Muls(xF32, xF32, xScVal, D);
        PipeBarrier<PIPE_V>();

        if (h < qHeads + kvHeads) {
            bool isQ = (h < qHeads);

            // Per-head QK-RMSNorm in FP32
            Mul(tmp1, xF32, xF32, D);
            PipeBarrier<PIPE_V>();
            ReduceSum(work, tmp1, tmp2, D);
            SetFlag<HardEvent::V_S>(evVS);
            WaitFlag<HardEvent::V_S>(evVS);
            float sumSq = work.GetValue(0);
            float invRms = 1.0f / sqrt(sumSq * t.invHeadDim + t.epsilon);

            Muls(xF32, xF32, invRms, D);
            PipeBarrier<PIPE_V>();
            if (isQ) {
                Mul(xF32, xF32, qwF32, D);
            } else {
                Mul(xF32, xF32, kwF32, D);
            }
            PipeBarrier<PIPE_V>();

            // NeoX RoPE in FP32
            Mul(tmp1, xF32, cosF32, halfD);
            Mul(tmp2, xF32[halfD], sinF32, halfD);
            PipeBarrier<PIPE_V>();
            Sub(outF32, tmp1, tmp2, halfD);

            Mul(tmp1, xF32[halfD], cosF32[halfD], halfD);
            Mul(tmp2, xF32, sinF32[halfD], halfD);
            PipeBarrier<PIPE_V>();
            Add(outF32[halfD], tmp1, tmp2, halfD);
            PipeBarrier<PIPE_V>();

            Cast(outBf, outF32, RoundMode::CAST_ROUND, D);
            SetFlag<HardEvent::V_MTE3>(evVMte3);
            WaitFlag<HardEvent::V_MTE3>(evVMte3);

            if (isQ) {
                uint64_t qOutOff = (static_cast<uint64_t>(b) * qHeads + h) * D;
                DataCopy(qOutGm[qOutOff], outBf, D);
            } else {
                uint32_t kh = h - qHeads;
                uint64_t kOff = ((static_cast<uint64_t>(b) * kvHeads + kh) * maxSeqLen + static_cast<uint64_t>(pos)) * D;
                DataCopy(kCacheGm[kOff], outBf, D);
            }
            SetFlag<HardEvent::MTE3_V>(evMte3V);
            WaitFlag<HardEvent::MTE3_V>(evMte3V);
        } else {
            // V head: cast dequantized FP32 -> BF16 and scatter into v_cache[b, vh, pos, :]
            uint32_t vh = h - qHeads - kvHeads;
            uint64_t vOff = ((static_cast<uint64_t>(b) * kvHeads + vh) * maxSeqLen + static_cast<uint64_t>(pos)) * D;
            Cast(outBf, xF32, RoundMode::CAST_ROUND, D);
            SetFlag<HardEvent::V_MTE3>(evVMte3);
            WaitFlag<HardEvent::V_MTE3>(evVMte3);
            DataCopy(vCacheGm[vOff], outBf, D);
            SetFlag<HardEvent::MTE3_V>(evMte3V);
            WaitFlag<HardEvent::MTE3_V>(evMte3V);
        }
    }
}
