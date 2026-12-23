#include "kernel_operator.h"

using namespace AscendC;

/*
 * Stage-4B Regime-II Kernel 3: FusedDequantGatherWeightedSum (AIV, 48 cores, zero atomics!)
 *
 * Consumes expert-grouped INT32 Down-projection output directly from L2 via `inv_perm[tok, k]`:
 *   gRow = inv_perm[tok, k]
 *   y[tok, h] = sum_{k=0..K-1} (dn_grouped_i32[gRow, h] * w2_scale[exp[tok,k], h])
 *                               * (act_scale_grouped[gRow] * topk_weights[tok, k])
 *
 * Eliminates index_select + mul + zeros_like + index_add_ AND all intermediate BF16 GM traffic!
 */
extern "C" __global__ __aicore__ void fused_dequant_gather_weighted_sum(
    GM_ADDR dn_grouped_i32,
    GM_ADDR act_scale_grouped,
    GM_ADDR w2_scale,
    GM_ADDR topk_idx,
    GM_ADDR topk_weights,
    GM_ADDR inv_perm,
    GM_ADDR y,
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
    uint32_t K = t.topK;
    uint32_t P = t.numPairs;
    uint32_t E = t.numExperts;
    uint32_t H = t.hiddenSize;
    uint32_t tileCols = t.tileCols;
    uint32_t numColTiles = t.numColTiles;
    uint32_t totalTasks = t.totalTasks;
    uint32_t usedCores = t.usedCores;

    GlobalTensor<int32_t> dnGm, invPermGm;
    GlobalTensor<float> asGm, wsGm;
    GlobalTensor<int64_t> idxGm;
    GlobalTensor<bfloat16_t> twGm, yGm;

    dnGm.SetGlobalBuffer((__gm__ int32_t *)dn_grouped_i32, static_cast<uint64_t>(P) * H);
    asGm.SetGlobalBuffer((__gm__ float *)act_scale_grouped, P);
    wsGm.SetGlobalBuffer((__gm__ float *)w2_scale, static_cast<uint64_t>(E) * H);
    idxGm.SetGlobalBuffer((__gm__ int64_t *)topk_idx, static_cast<uint64_t>(numTokens) * K);
    twGm.SetGlobalBuffer((__gm__ bfloat16_t *)topk_weights, static_cast<uint64_t>(numTokens) * K);
    invPermGm.SetGlobalBuffer((__gm__ int32_t *)inv_perm, static_cast<uint64_t>(numTokens) * K);
    yGm.SetGlobalBuffer((__gm__ bfloat16_t *)y, static_cast<uint64_t>(numTokens) * H);

    TPipe pipe;
    uint32_t alignCols = ((tileCols + 15U) / 16U) * 16U;

    TQue<QuePosition::VECOUT, 2> yQueue;
    TBuf<TPosition::VECCALC> idxBuf, invBuf, asAllBuf, twBfBuf, twF32Buf;
    TBuf<TPosition::VECCALC> dnI32Buf, wsF32Buf, tmpF32Buf, accF32Buf;

    pipe.InitBuffer(yQueue, 2, alignCols * sizeof(bfloat16_t));
    pipe.InitBuffer(idxBuf, 128);
    pipe.InitBuffer(invBuf, 128);
    pipe.InitBuffer(asAllBuf, 512 * sizeof(float)); // 2 KB: holds ALL P <= 512 act_scales in UB ONCE!
    pipe.InitBuffer(twBfBuf, 64);
    pipe.InitBuffer(twF32Buf, 128);
    pipe.InitBuffer(dnI32Buf, alignCols * sizeof(int32_t));
    pipe.InitBuffer(wsF32Buf, alignCols * sizeof(float));
    pipe.InitBuffer(tmpF32Buf, alignCols * sizeof(float));
    pipe.InitBuffer(accF32Buf, alignCols * sizeof(float));

    LocalTensor<int64_t> idxUb = idxBuf.Get<int64_t>();
    LocalTensor<int32_t> invUb = invBuf.Get<int32_t>();
    LocalTensor<float> asAllUb = asAllBuf.Get<float>();
    LocalTensor<bfloat16_t> twBf = twBfBuf.Get<bfloat16_t>();
    LocalTensor<float> twF32 = twF32Buf.Get<float>();
    LocalTensor<int32_t> dnI32 = dnI32Buf.Get<int32_t>();
    LocalTensor<float> wsF32 = wsF32Buf.Get<float>();
    LocalTensor<float> tmpF32 = tmpF32Buf.Get<float>();
    LocalTensor<float> accF32 = accF32Buf.Get<float>();

    event_t evMte2S = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
    event_t evSMte2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE2));
    event_t evMte2V = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    event_t evVMte2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE2));
    event_t evVS = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));

    // Load ALL P <= 512 act_scale_grouped values ONCE into UB (zero per-token scale loads!)
    DataCopyExtParams asAllCp{1, static_cast<uint32_t>(P * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> asAllPp{false, 0, 0, 0.0f};
    DataCopyPad(asAllUb, asGm, asAllCp, asAllPp);
    SetFlag<HardEvent::MTE2_S>(evMte2S);
    WaitFlag<HardEvent::MTE2_S>(evMte2S);
    SetFlag<HardEvent::S_MTE2>(evSMte2);
    WaitFlag<HardEvent::S_MTE2>(evSMte2);

    // Contiguous task assignment -> each core stays on the same `tok` across col tiles!
    uint32_t baseTasks = totalTasks / usedCores;
    uint32_t remTasks = totalTasks % usedCores;
    uint32_t startTask = coreIdx * baseTasks + (coreIdx < remTasks ? coreIdx : remTasks);
    uint32_t endTask = startTask + baseTasks + (coreIdx < remTasks ? 1U : 0U);

    uint32_t prevTok = 0xFFFFFFFFU;
    uint32_t expCache[16];
    uint32_t gRowCache[16];
    float combScale[16];

    for (uint32_t taskId = startTask; taskId < endTask; ++taskId) {
        uint32_t tok = taskId / numColTiles;
        uint32_t colTile = taskId % numColTiles;
        uint32_t colOff = colTile * tileCols;
        uint32_t curCols = H - colOff;
        if (curCols > tileCols) {
            curCols = tileCols;
        }

        if (tok != prevTok) {
            uint64_t metaOff = static_cast<uint64_t>(tok) * K;
            DataCopyExtParams idxCp{1, static_cast<uint32_t>(K * sizeof(int64_t)), 0, 0, 0};
            DataCopyPadExtParams<int64_t> idxPp{false, 0, 0, 0};
            DataCopyPad(idxUb, idxGm[metaOff], idxCp, idxPp);

            DataCopyExtParams invCp{1, static_cast<uint32_t>(K * sizeof(int32_t)), 0, 0, 0};
            DataCopyPadExtParams<int32_t> invPp{false, 0, 0, 0};
            DataCopyPad(invUb, invPermGm[metaOff], invCp, invPp);

            DataCopyExtParams twCp{1, static_cast<uint32_t>(K * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPadExtParams<bfloat16_t> twPp{false, 0, 0, static_cast<bfloat16_t>(0.0f)};
            DataCopyPad(twBf, twGm[metaOff], twCp, twPp);

            SetFlag<HardEvent::MTE2_S>(evMte2S);
            WaitFlag<HardEvent::MTE2_S>(evMte2S);
            for (uint32_t k = 0; k < K; ++k) {
                expCache[k] = static_cast<uint32_t>(idxUb.GetValue(k));
                gRowCache[k] = static_cast<uint32_t>(invUb.GetValue(k));
            }
            SetFlag<HardEvent::S_MTE2>(evSMte2);
            WaitFlag<HardEvent::S_MTE2>(evSMte2);

            SetFlag<HardEvent::MTE2_V>(evMte2V);
            WaitFlag<HardEvent::MTE2_V>(evMte2V);
            Cast(twF32, twBf, RoundMode::CAST_NONE, 16);
            SetFlag<HardEvent::V_S>(evVS);
            WaitFlag<HardEvent::V_S>(evVS);
            for (uint32_t k = 0; k < K; ++k) {
                combScale[k] = asAllUb.GetValue(gRowCache[k]) * twF32.GetValue(k);
            }
            prevTok = tok;
        }

        Duplicate(accF32, 0.0f, alignCols);
        PipeBarrier<PIPE_V>();

        for (uint32_t k = 0; k < K; ++k) {
            uint64_t dnOff = static_cast<uint64_t>(gRowCache[k]) * H + colOff;
            uint64_t wsOff = static_cast<uint64_t>(expCache[k]) * H + colOff;
            DataCopy(dnI32, dnGm[dnOff], curCols);
            DataCopy(wsF32, wsGm[wsOff], curCols);
            SetFlag<HardEvent::MTE2_V>(evMte2V);
            WaitFlag<HardEvent::MTE2_V>(evMte2V);

            Cast(tmpF32, dnI32, RoundMode::CAST_NONE, alignCols);
            PipeBarrier<PIPE_V>();
            Mul(tmpF32, tmpF32, wsF32, alignCols);
            SetFlag<HardEvent::V_MTE2>(evVMte2);
            PipeBarrier<PIPE_V>();
            Axpy(accF32, tmpF32, combScale[k], alignCols);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::V_MTE2>(evVMte2);
        }

        LocalTensor<bfloat16_t> yOut = yQueue.AllocTensor<bfloat16_t>();
        Cast(yOut, accF32, RoundMode::CAST_ROUND, alignCols);
        yQueue.EnQue(yOut);

        LocalTensor<bfloat16_t> yReady = yQueue.DeQue<bfloat16_t>();
        DataCopy(yGm[static_cast<uint64_t>(tok) * H + colOff], yReady, curCols);
        yQueue.FreeTensor(yReady);
    }
}
