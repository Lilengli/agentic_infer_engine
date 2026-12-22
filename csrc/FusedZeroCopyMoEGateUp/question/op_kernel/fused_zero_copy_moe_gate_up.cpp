#include "kernel_operator.h"

using namespace AscendC;

/*
 * Stage-2 Kernel 2A: FusedZeroCopyMoEGateUp (BF16, Scenario-1 B=1..4 Specialized)
 *
 * Eliminates index_select weight copying (3x HBM reduction!) and fuses GateUp GEMV + SwiGLU:
 *   - Reads w_gate_up[expert_id, n0:n0+tileN, 0:H] directly via topk_indices (ZERO copy!)
 *   - Keeps x[b, 0:H] (4 KB) resident in UB across all 32 neurons
 *   - At B=1 (8 experts * 6 N-tiles = 48 tasks), saturates 100% of 48 AIV cores with zero atomics!
 */
extern "C" __global__ __aicore__ void fused_zero_copy_moe_gate_up(
    GM_ADDR x,
    GM_ADDR w_gate_up,
    GM_ADDR topk_indices,
    GM_ADDR act,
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
    uint32_t I = t.interSize;
    uint32_t H = t.hiddenSize;
    uint32_t tileN = t.tileN;
    uint32_t numNTiles = t.numNTiles;
    uint32_t totalTasks = t.totalTasks;
    uint32_t usedCores = t.usedCores;

    GlobalTensor<bfloat16_t> xGm, wGm, actGm;
    GlobalTensor<int64_t> idxGm;

    xGm.SetGlobalBuffer((__gm__ bfloat16_t *)x, static_cast<uint64_t>(B) * H);
    wGm.SetGlobalBuffer((__gm__ bfloat16_t *)w_gate_up, static_cast<uint64_t>(E) * 2U * I * H);
    idxGm.SetGlobalBuffer((__gm__ int64_t *)topk_indices, static_cast<uint64_t>(B) * K);
    actGm.SetGlobalBuffer((__gm__ bfloat16_t *)act, static_cast<uint64_t>(B) * K * I);

    // Double-buffered weight rows + resident xF32 in UB (~80 KB total << 192 KB)
    TPipe pipe;
    uint32_t alignH = ((H + 15U) / 16U) * 16U;
    uint32_t alignN = ((tileN + 15U) / 16U) * 16U;

    TBuf<TPosition::VECCALC> idxBuf, xBfBuf, xF32Buf;
    TBuf<TPosition::VECCALC> wgBfBuf, wuBfBuf, wgF32Buf, wuF32Buf, tmp1Buf, tmp2Buf, workBuf;
    TBuf<TPosition::VECCALC> gOutF32Buf, uOutF32Buf, negBuf, expBuf, actBfBuf;

    pipe.InitBuffer(idxBuf, 64);
    pipe.InitBuffer(xBfBuf, alignH * sizeof(bfloat16_t));
    pipe.InitBuffer(xF32Buf, alignH * sizeof(float));
    pipe.InitBuffer(wgBfBuf, alignH * sizeof(bfloat16_t));
    pipe.InitBuffer(wuBfBuf, alignH * sizeof(bfloat16_t));
    pipe.InitBuffer(wgF32Buf, alignH * sizeof(float));
    pipe.InitBuffer(wuF32Buf, alignH * sizeof(float));
    pipe.InitBuffer(tmp1Buf, alignH * sizeof(float));
    pipe.InitBuffer(tmp2Buf, alignH * sizeof(float));
    pipe.InitBuffer(workBuf, 1024);

    pipe.InitBuffer(gOutF32Buf, alignN * sizeof(float));
    pipe.InitBuffer(uOutF32Buf, alignN * sizeof(float));
    pipe.InitBuffer(negBuf, alignN * sizeof(float));
    pipe.InitBuffer(expBuf, alignN * sizeof(float));
    pipe.InitBuffer(actBfBuf, alignN * sizeof(bfloat16_t));

    LocalTensor<int64_t> idxUb = idxBuf.Get<int64_t>();
    LocalTensor<bfloat16_t> xBf = xBfBuf.Get<bfloat16_t>();
    LocalTensor<float> xF32 = xF32Buf.Get<float>();
    LocalTensor<bfloat16_t> wgBf = wgBfBuf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> wuBf = wuBfBuf.Get<bfloat16_t>();
    LocalTensor<float> wgF32 = wgF32Buf.Get<float>();
    LocalTensor<float> wuF32 = wuF32Buf.Get<float>();
    LocalTensor<float> tmp1 = tmp1Buf.Get<float>();
    LocalTensor<float> tmp2 = tmp2Buf.Get<float>();
    LocalTensor<float> work = workBuf.Get<float>();

    LocalTensor<float> gOutF32 = gOutF32Buf.Get<float>();
    LocalTensor<float> uOutF32 = uOutF32Buf.Get<float>();
    LocalTensor<float> negF32 = negBuf.Get<float>();
    LocalTensor<float> expF32 = expBuf.Get<float>();
    LocalTensor<bfloat16_t> actBf = actBfBuf.Get<bfloat16_t>();

    event_t evMte2S = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
    event_t evSMte2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE2));
    event_t evMte2V = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    event_t evVMte2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE2));
    event_t evVMte3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
    event_t evMte3V = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_V));
    event_t evVS = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
    event_t evSV = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_V));

    uint32_t cachedB = 0xFFFFFFFFU;

    for (uint32_t taskId = coreIdx; taskId < totalTasks; taskId += usedCores) {
        uint32_t nTile = taskId % numNTiles;
        uint32_t slotGlobal = taskId / numNTiles;
        uint32_t b = slotGlobal / K;
        uint32_t slot = slotGlobal % K;
        uint32_t nBase = nTile * tileN;
        uint32_t curN = I - nBase;
        if (curN > tileN) {
            curN = tileN;
        }

        // 1. Load x[b, 0:H] once whenever batch index changes
        if (b != cachedB) {
            DataCopy(xBf, xGm[static_cast<uint64_t>(b) * H], H);
            SetFlag<HardEvent::MTE2_V>(evMte2V);
            WaitFlag<HardEvent::MTE2_V>(evMte2V);
            Cast(xF32, xBf, RoundMode::CAST_NONE, H);
            PipeBarrier<PIPE_V>();
            cachedB = b;
        }

        // 2. Read expert_id = topk_indices[b, slot] on-device (zero D2H sync)
        DataCopyExtParams idxCp{1, static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0};
        DataCopyPadExtParams<int64_t> idxPp{false, 0, 0, 0};
        DataCopyPad(idxUb, idxGm[static_cast<uint64_t>(b) * K + slot], idxCp, idxPp);
        SetFlag<HardEvent::MTE2_S>(evMte2S);
        WaitFlag<HardEvent::MTE2_S>(evMte2S);
        uint32_t expId = static_cast<uint32_t>(idxUb.GetValue(0));
        SetFlag<HardEvent::S_MTE2>(evSMte2);
        WaitFlag<HardEvent::S_MTE2>(evSMte2);

        // 3. Compute curN Gate & Up dot products directly from w_gate_up[expId] (ZERO COPY!)
        uint64_t expBase = static_cast<uint64_t>(expId) * 2U * I * H;
        for (uint32_t j = 0; j < curN; ++j) {
            uint64_t gOff = expBase + static_cast<uint64_t>(nBase + j) * H;
            uint64_t uOff = expBase + static_cast<uint64_t>(I + nBase + j) * H;
            DataCopy(wgBf, wGm[gOff], H);
            DataCopy(wuBf, wGm[uOff], H);
            SetFlag<HardEvent::MTE2_V>(evMte2V);
            WaitFlag<HardEvent::MTE2_V>(evMte2V);

            Cast(wgF32, wgBf, RoundMode::CAST_NONE, H);
            Cast(wuF32, wuBf, RoundMode::CAST_NONE, H);
            SetFlag<HardEvent::V_MTE2>(evVMte2);
            PipeBarrier<PIPE_V>();

            Mul(tmp1, wgF32, xF32, H);
            Mul(tmp2, wuF32, xF32, H);
            PipeBarrier<PIPE_V>();

            ReduceSum(work, tmp1, wgF32, H);
            SetFlag<HardEvent::V_S>(evVS);
            WaitFlag<HardEvent::V_S>(evVS);
            float gVal = work.GetValue(0);

            ReduceSum(work, tmp2, wuF32, H);
            SetFlag<HardEvent::V_S>(evVS);
            WaitFlag<HardEvent::V_S>(evVS);
            float uVal = work.GetValue(0);

            gOutF32.SetValue(j, gVal);
            uOutF32.SetValue(j, uVal);
            WaitFlag<HardEvent::V_MTE2>(evVMte2);
        }

        // 4. Vectorized SwiGLU: silu(g) * u = (g / (1 + exp(-g))) * u
        SetFlag<HardEvent::S_V>(evSV);
        WaitFlag<HardEvent::S_V>(evSV);
        Muls(negF32, gOutF32, -1.0f, alignN);
        PipeBarrier<PIPE_V>();
        Exp(expF32, negF32, alignN);
        PipeBarrier<PIPE_V>();
        Adds(expF32, expF32, 1.0f, alignN);
        PipeBarrier<PIPE_V>();
        Div(negF32, gOutF32, expF32, alignN);
        PipeBarrier<PIPE_V>();
        Mul(gOutF32, negF32, uOutF32, alignN);
        PipeBarrier<PIPE_V>();

        Cast(actBf, gOutF32, RoundMode::CAST_ROUND, alignN);
        SetFlag<HardEvent::V_MTE3>(evVMte3);
        WaitFlag<HardEvent::V_MTE3>(evVMte3);

        uint64_t outOff = (static_cast<uint64_t>(b) * K + slot) * I + nBase;
        DataCopy(actGm[outOff], actBf, curN);
        SetFlag<HardEvent::MTE3_V>(evMte3V);
        WaitFlag<HardEvent::MTE3_V>(evMte3V);
    }
}
