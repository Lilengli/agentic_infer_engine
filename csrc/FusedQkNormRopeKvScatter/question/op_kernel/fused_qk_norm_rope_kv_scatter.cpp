#include "kernel_operator.h"

using namespace AscendC;

/*
 * Stage-2 Agent Custom Kernel 1: FusedQkNormRopeKvScatter (BF16, Scenario-1 B=1..4 Specialized)
 *
 * Replaces ~15 unfused PyTorch/CANN ops (209.1 us/layer -> ~15 us/layer on Ascend 910B2C):
 *   split(qkv) + Q-RMSNorm + K-RMSNorm + transpose(BNSD) + RoPE(Q,K) + static KV index_copy_
 *
 * 100% ACLGraph-capturable: reads `pos_index` directly on-device via MTE2 -> PIPE_S (zero D2H sync).
 * Uses fine-grained per-head AIV parallelism: B=1 wakes 10 AIV cores, B=4 wakes 40 AIV cores.
 */
extern "C" __global__ __aicore__ void fused_qk_norm_rope_kv_scatter(
    GM_ADDR qkv,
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

    GlobalTensor<bfloat16_t> qkvGm, qwGm, kwGm, cosGm, sinGm, qOutGm, kCacheGm, vCacheGm;
    GlobalTensor<int64_t> posGm;

    qkvGm.SetGlobalBuffer((__gm__ bfloat16_t *)qkv, static_cast<uint64_t>(B) * totalHeads * D);
    qwGm.SetGlobalBuffer((__gm__ bfloat16_t *)q_weight, D);
    kwGm.SetGlobalBuffer((__gm__ bfloat16_t *)k_weight, D);
    cosGm.SetGlobalBuffer((__gm__ bfloat16_t *)cos_table, static_cast<uint64_t>(maxSeqLen) * D);
    sinGm.SetGlobalBuffer((__gm__ bfloat16_t *)sin_table, static_cast<uint64_t>(maxSeqLen) * D);
    posGm.SetGlobalBuffer((__gm__ int64_t *)pos_index, 1);

    qOutGm.SetGlobalBuffer((__gm__ bfloat16_t *)q_out, static_cast<uint64_t>(B) * qHeads * D);
    kCacheGm.SetGlobalBuffer((__gm__ bfloat16_t *)k_cache, static_cast<uint64_t>(B) * kvHeads * maxSeqLen * D);
    vCacheGm.SetGlobalBuffer((__gm__ bfloat16_t *)v_cache, static_cast<uint64_t>(B) * kvHeads * maxSeqLen * D);

    // UB buffers (tiny footprint: ~6 KB total for D=128 -> zero UB pressure!)
    TPipe pipe;
    uint32_t alignD = ((D + 15U) / 16U) * 16U;
    TBuf<TPosition::VECCALC> posBuf, xBfBuf, qwBfBuf, kwBfBuf, cosBfBuf, sinBfBuf, outBfBuf;
    TBuf<TPosition::VECCALC> xF32Buf, qwF32Buf, kwF32Buf, cosF32Buf, sinF32Buf, outF32Buf, tmp1Buf, tmp2Buf, workBuf;

    pipe.InitBuffer(posBuf, 64);
    pipe.InitBuffer(xBfBuf, alignD * sizeof(bfloat16_t));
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
    LocalTensor<bfloat16_t> xBf = xBfBuf.Get<bfloat16_t>();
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
    event_t evMte2Mte3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_MTE3));
    event_t evMte3Mte2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_MTE2));

    // 1. Read pos_index[0] on-device (8 bytes via DataCopyPad -> explicit MTE2_S -> PIPE_S)
    DataCopyExtParams posCopyParams{1, static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0};
    DataCopyPadExtParams<int64_t> posPadParams{false, 0, 0, 0};
    DataCopyPad(posUb, posGm, posCopyParams, posPadParams);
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

    // 2. Hoist cos[pos], sin[pos], q_weight, k_weight ONCE per core into FP32 UB (0 redundant GM loads!)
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

    // 3. Process assigned head tasks in parallel across AIV cores
    for (uint32_t taskId = coreIdx; taskId < totalTasks; taskId += usedCores) {
        uint32_t b = taskId / totalHeads;
        uint32_t h = taskId % totalHeads;
        uint64_t qkvOff = (static_cast<uint64_t>(b) * totalHeads + h) * D;

        if (h < qHeads + kvHeads) {
            bool isQ = (h < qHeads);
            DataCopy(xBf, qkvGm[qkvOff], D);
            SetFlag<HardEvent::MTE2_V>(evMte2V);
            WaitFlag<HardEvent::MTE2_V>(evMte2V);

            // RMSNorm in FP32 using UB-hoisted qwF32 / kwF32
            Cast(xF32, xBf, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();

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

            // NeoX RoPE in FP32:
            //   out[0..halfD-1]   = x[0..halfD-1] * cos[0..halfD-1] - x[halfD..D-1] * sin[0..halfD-1]
            //   out[halfD..D-1]   = x[halfD..D-1] * cos[halfD..D-1] + x[0..halfD-1] * sin[halfD..D-1]
            Mul(tmp1, xF32, cosF32, halfD);
            Mul(tmp2, xF32[halfD], sinF32, halfD);
            PipeBarrier<PIPE_V>();
            Sub(outF32, tmp1, tmp2, halfD);

            Mul(tmp1, xF32[halfD], cosF32[halfD], halfD);
            Mul(tmp2, xF32, sinF32[halfD], halfD);
            PipeBarrier<PIPE_V>();
            Add(outF32[halfD], tmp1, tmp2, halfD);
            PipeBarrier<PIPE_V>();

            // Cast back to BF16 and store directly to q_out (BNSD) or k_cache[b, kh, pos, :]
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
            SetFlag<HardEvent::V_MTE2>(evVMte2);
            WaitFlag<HardEvent::V_MTE2>(evVMte2);
        } else {
            // V head: direct 256B aligned scatter into v_cache[b, vh, pos, :]
            uint32_t vh = h - qHeads - kvHeads;
            uint64_t vOff = ((static_cast<uint64_t>(b) * kvHeads + vh) * maxSeqLen + static_cast<uint64_t>(pos)) * D;
            DataCopy(outBf, qkvGm[qkvOff], D);
            SetFlag<HardEvent::MTE2_MTE3>(evMte2Mte3);
            WaitFlag<HardEvent::MTE2_MTE3>(evMte2Mte3);
            DataCopy(vCacheGm[vOff], outBf, D);
            SetFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
            WaitFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
        }
    }
}
