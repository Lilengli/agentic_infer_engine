#include "kernel_operator.h"

using namespace AscendC;

/*
 * Stage-3 W8A8 Epilogue Kernel 3: FusedDequantWeightedSum (AIV, 48-core parallel, 4 ops -> 1 op!)
 *
 * Consumes INT32 output of IndexedCubeGemvInt8(Down) directly from L2:
 *   y[b, h] = sum_{k=0..K-1} (dn_i32[b, k, h] * w2_scale[exp[b,k], h]) * (act_scale[b, k] * topk_w[b, k])
 *
 * Eliminates all intermediate [B, K, H] BF16 GM write/read!
 */
extern "C" __global__ __aicore__ void fused_dequant_weighted_sum(
    GM_ADDR dn_i32,
    GM_ADDR act_scale,
    GM_ADDR w2_scale,
    GM_ADDR expert_idx,
    GM_ADDR topk_weights,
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
    uint32_t E = t.numExperts;
    uint32_t H = t.hiddenSize;
    uint32_t tileCols = t.tileCols;
    uint32_t numColTiles = t.numColTiles;
    uint32_t totalTasks = t.totalTasks;
    uint32_t usedCores = t.usedCores;

    GlobalTensor<int32_t> dnGm;
    GlobalTensor<float> asGm, wsGm;
    GlobalTensor<int64_t> idxGm;
    GlobalTensor<bfloat16_t> twGm, yGm;

    dnGm.SetGlobalBuffer((__gm__ int32_t *)dn_i32, static_cast<uint64_t>(numTokens) * K * H);
    asGm.SetGlobalBuffer((__gm__ float *)act_scale, static_cast<uint64_t>(numTokens) * K);
    wsGm.SetGlobalBuffer((__gm__ float *)w2_scale, static_cast<uint64_t>(E) * H);
    idxGm.SetGlobalBuffer((__gm__ int64_t *)expert_idx, static_cast<uint64_t>(numTokens) * K);
    twGm.SetGlobalBuffer((__gm__ bfloat16_t *)topk_weights, static_cast<uint64_t>(numTokens) * K);
    yGm.SetGlobalBuffer((__gm__ bfloat16_t *)y, static_cast<uint64_t>(numTokens) * H);

    TPipe pipe;
    uint32_t alignCols = ((tileCols + 15U) / 16U) * 16U;

    TQue<QuePosition::VECOUT, 2> yQueue;
    TBuf<TPosition::VECCALC> idxBuf, asBuf, twBfBuf, twF32Buf;
    TBuf<TPosition::VECCALC> dnI32Buf, wsF32Buf, tmpF32Buf, accF32Buf;

    pipe.InitBuffer(yQueue, 2, alignCols * sizeof(bfloat16_t));
    pipe.InitBuffer(idxBuf, 128);
    pipe.InitBuffer(asBuf, 128);
    pipe.InitBuffer(twBfBuf, 64);
    pipe.InitBuffer(twF32Buf, 128);
    pipe.InitBuffer(dnI32Buf, alignCols * sizeof(int32_t));
    pipe.InitBuffer(wsF32Buf, alignCols * sizeof(float));
    pipe.InitBuffer(tmpF32Buf, alignCols * sizeof(float));
    pipe.InitBuffer(accF32Buf, alignCols * sizeof(float));

    LocalTensor<int64_t> idxUb = idxBuf.Get<int64_t>();
    LocalTensor<float> asUb = asBuf.Get<float>();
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

    uint32_t prevTok = 0xFFFFFFFFU;
    uint32_t expCache[16];
    float combScale[16];

    for (uint32_t taskId = coreIdx; taskId < totalTasks; taskId += usedCores) {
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

            DataCopyExtParams asCp{1, static_cast<uint32_t>(K * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> asPp{false, 0, 0, 0.0f};
            DataCopyPad(asUb, asGm[metaOff], asCp, asPp);

            DataCopyExtParams twCp{1, static_cast<uint32_t>(K * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPadExtParams<bfloat16_t> twPp{false, 0, 0, static_cast<bfloat16_t>(0.0f)};
            DataCopyPad(twBf, twGm[metaOff], twCp, twPp);

            SetFlag<HardEvent::MTE2_S>(evMte2S);
            WaitFlag<HardEvent::MTE2_S>(evMte2S);
            for (uint32_t k = 0; k < K; ++k) {
                expCache[k] = static_cast<uint32_t>(idxUb.GetValue(k));
            }
            SetFlag<HardEvent::S_MTE2>(evSMte2);
            WaitFlag<HardEvent::S_MTE2>(evSMte2);

            SetFlag<HardEvent::MTE2_V>(evMte2V);
            WaitFlag<HardEvent::MTE2_V>(evMte2V);
            Cast(twF32, twBf, RoundMode::CAST_NONE, 16);
            SetFlag<HardEvent::V_S>(evVS);
            WaitFlag<HardEvent::V_S>(evVS);
            for (uint32_t k = 0; k < K; ++k) {
                combScale[k] = asUb.GetValue(k) * twF32.GetValue(k);
            }
            prevTok = tok;
        }

        Duplicate(accF32, 0.0f, alignCols);
        PipeBarrier<PIPE_V>();

        uint64_t rowBase = static_cast<uint64_t>(tok) * K * H + colOff;
        for (uint32_t k = 0; k < K; ++k) {
            uint64_t dnOff = rowBase + static_cast<uint64_t>(k) * H;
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
