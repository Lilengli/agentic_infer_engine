#include "kernel_operator.h"

using namespace AscendC;

/*
 * Stage-4 Regime-II Continuous-Batching Specialized Kernel: FusedQkNormRopeKvScatterVarPos (BF16)
 *
 * Replaces 10 unfused ops + 2 slow 4D PyTorch `scatter_` calls per layer (96 scatters/step!)
 * for heterogeneous-position Continuous Batching Decode (`B = 1..128`):
 *   split(qkv) + Q-RMSNorm + K-RMSNorm + transpose(BNSD) + per-request RoPE(Q,K) + varpos KV scatter
 *
 * Regime-II Architectural Optimizations for Ascend 910B2C (48 AIV cores):
 *   1. Pin `q_weight` and `k_weight` in FP32 UB ONCE per core (zero GM weight reloads!).
 *   2. Load entire `positions[0..B-1]` vector ONCE into UB via DataCopyPad (zero D2H sync, 100% ACLGraph-safe).
 *   3. Contiguous `(b, h)` task partitioning across 48 AIV cores + per-core `cachedB` RoPE caching:
 *      each core handles consecutive heads of the same request `b`, cutting cos/sin GM reads by ~10-20x!
 */
extern "C" __global__ __aicore__ void fused_qk_norm_rope_kv_scatter_var_pos(
    GM_ADDR qkv,
    GM_ADDR q_weight,
    GM_ADDR k_weight,
    GM_ADDR cos_table,
    GM_ADDR sin_table,
    GM_ADDR positions,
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
    uint32_t cosMaxSeqLen = t.cosMaxSeqLen;
    uint32_t kvMaxSeqLen = t.kvMaxSeqLen;
    uint32_t totalTasks = t.totalTasks;
    uint32_t usedCores = t.usedCores;

    GlobalTensor<bfloat16_t> qkvGm, qwGm, kwGm, cosGm, sinGm, qOutGm, kCacheGm, vCacheGm;
    GlobalTensor<int64_t> posGm;

    qkvGm.SetGlobalBuffer((__gm__ bfloat16_t *)qkv, static_cast<uint64_t>(B) * totalHeads * D);
    qwGm.SetGlobalBuffer((__gm__ bfloat16_t *)q_weight, D);
    kwGm.SetGlobalBuffer((__gm__ bfloat16_t *)k_weight, D);
    cosGm.SetGlobalBuffer((__gm__ bfloat16_t *)cos_table, static_cast<uint64_t>(cosMaxSeqLen) * D);
    sinGm.SetGlobalBuffer((__gm__ bfloat16_t *)sin_table, static_cast<uint64_t>(cosMaxSeqLen) * D);
    posGm.SetGlobalBuffer((__gm__ int64_t *)positions, B);

    qOutGm.SetGlobalBuffer((__gm__ bfloat16_t *)q_out, static_cast<uint64_t>(B) * qHeads * D);
    kCacheGm.SetGlobalBuffer((__gm__ bfloat16_t *)k_cache, static_cast<uint64_t>(B) * kvHeads * kvMaxSeqLen * D);
    vCacheGm.SetGlobalBuffer((__gm__ bfloat16_t *)v_cache, static_cast<uint64_t>(B) * kvHeads * kvMaxSeqLen * D);

    // UB layout (~8 KB total for D=128 -> minimal UB footprint!)
    TPipe pipe;
    uint32_t alignD = ((D + 15U) / 16U) * 16U;
    TBuf<TPosition::VECCALC> posBuf, xBfBuf, qwBfBuf, kwBfBuf, cosBfBuf, sinBfBuf, outBfBuf;
    TBuf<TPosition::VECCALC> xF32Buf, qwF32Buf, kwF32Buf, cosF32Buf, sinF32Buf, outF32Buf, tmp1Buf, tmp2Buf, workBuf;

    // 1024B holds up to 128 int64 positions
    pipe.InitBuffer(posBuf, 1024);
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

    // 1. Load positions[0..B-1], q_weight[0..D-1], k_weight[0..D-1] ONCE per core!
    DataCopyExtParams posCopyParams{1, static_cast<uint32_t>(B * sizeof(int64_t)), 0, 0, 0};
    DataCopyPadExtParams<int64_t> posPadParams{false, 0, 0, 0};
    DataCopyPad(posUb, posGm, posCopyParams, posPadParams);
    DataCopy(qwBf, qwGm, D);
    DataCopy(kwBf, kwGm, D);

    SetFlag<HardEvent::MTE2_V>(evMte2V);
    WaitFlag<HardEvent::MTE2_V>(evMte2V);
    Cast(qwF32, qwBf, RoundMode::CAST_NONE, D);
    Cast(kwF32, kwBf, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_V>();

    SetFlag<HardEvent::MTE2_S>(evMte2S);
    WaitFlag<HardEvent::MTE2_S>(evMte2S);
    for (uint32_t bi = 0; bi < B; ++bi) {
        int64_t p = posUb.GetValue(bi);
        if (p < 0) {
            p = 0;
        } else if (static_cast<uint32_t>(p) >= kvMaxSeqLen) {
            p = static_cast<int64_t>(kvMaxSeqLen - 1U);
        }
        posUb.SetValue(bi, p);
    }
    SetFlag<HardEvent::S_MTE2>(evSMte2);
    WaitFlag<HardEvent::S_MTE2>(evSMte2);

    // 2. Contiguous task block assignment -> each core stays on the same `b` for consecutive heads!
    uint32_t baseTasks = totalTasks / usedCores;
    uint32_t remTasks = totalTasks % usedCores;
    uint32_t startTask = coreIdx * baseTasks + (coreIdx < remTasks ? coreIdx : remTasks);
    uint32_t myTasks = baseTasks + (coreIdx < remTasks ? 1U : 0U);
    uint32_t endTask = startTask + myTasks;

    int32_t cachedRopeB = -1;

    for (uint32_t taskId = startTask; taskId < endTask; ++taskId) {
        uint32_t b = taskId / totalHeads;
        uint32_t h = taskId % totalHeads;
        int64_t pos = posUb.GetValue(b);
        uint64_t qkvOff = (static_cast<uint64_t>(b) * totalHeads + h) * D;

        if (h < qHeads + kvHeads) {
            bool isQ = (h < qHeads);
            bool needRopeReload = (static_cast<int32_t>(b) != cachedRopeB);

            // Fetch x[b, h, :] (and cos/sin[pos] ONLY when moving to a new request b!)
            DataCopy(xBf, qkvGm[qkvOff], D);
            if (needRopeReload) {
                int64_t cosPos = pos;
                if (static_cast<uint32_t>(cosPos) >= cosMaxSeqLen) {
                    cosPos = static_cast<int64_t>(cosMaxSeqLen - 1U);
                }
                uint64_t ropeOff = static_cast<uint64_t>(cosPos) * D;
                DataCopy(cosBf, cosGm[ropeOff], D);
                DataCopy(sinBf, sinGm[ropeOff], D);
                cachedRopeB = static_cast<int32_t>(b);
            }
            SetFlag<HardEvent::MTE2_V>(evMte2V);
            WaitFlag<HardEvent::MTE2_V>(evMte2V);

            Cast(xF32, xBf, RoundMode::CAST_NONE, D);
            if (needRopeReload) {
                Cast(cosF32, cosBf, RoundMode::CAST_NONE, D);
                Cast(sinF32, sinBf, RoundMode::CAST_NONE, D);
            }
            PipeBarrier<PIPE_V>();

            // RMSNorm in FP32 using UB-pinned qwF32 / kwF32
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

            // Cast back to BF16 and store to q_out (BNSD) or k_cache[b, kh, pos[b], :]
            Cast(outBf, outF32, RoundMode::CAST_ROUND, D);
            SetFlag<HardEvent::V_MTE3>(evVMte3);
            WaitFlag<HardEvent::V_MTE3>(evVMte3);

            if (isQ) {
                uint64_t qOutOff = (static_cast<uint64_t>(b) * qHeads + h) * D;
                DataCopy(qOutGm[qOutOff], outBf, D);
            } else {
                uint32_t kh = h - qHeads;
                uint64_t kOff = ((static_cast<uint64_t>(b) * kvHeads + kh) * kvMaxSeqLen + static_cast<uint64_t>(pos)) * D;
                DataCopy(kCacheGm[kOff], outBf, D);
            }

            SetFlag<HardEvent::MTE3_V>(evMte3V);
            WaitFlag<HardEvent::MTE3_V>(evMte3V);
            SetFlag<HardEvent::V_MTE2>(evVMte2);
            WaitFlag<HardEvent::V_MTE2>(evVMte2);
        } else {
            // V head: direct 256B aligned scatter into v_cache[b, vh, pos[b], :]
            uint32_t vh = h - qHeads - kvHeads;
            uint64_t vOff = ((static_cast<uint64_t>(b) * kvHeads + vh) * kvMaxSeqLen + static_cast<uint64_t>(pos)) * D;
            DataCopy(outBf, qkvGm[qkvOff], D);
            SetFlag<HardEvent::MTE2_MTE3>(evMte2Mte3);
            WaitFlag<HardEvent::MTE2_MTE3>(evMte2Mte3);
            DataCopy(vCacheGm[vOff], outBf, D);
            SetFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
            WaitFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
        }
    }
}
