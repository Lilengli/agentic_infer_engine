#include "kernel_operator.h"

using namespace AscendC;

/*
 * Stage-2 Kernel 4: FusedMoeWeightedSum (BF16, Scenario-1 B=1..4 Specialized)
 *
 * Replaces (out * topk_weights.unsqueeze(-1)).sum(dim=1) (eliminates intermediate [B, K, H] GM write/read!)
 * Uses 2D (token, col_tile=64) AIV parallelism: wakes 32 AIV cores at B=1 and 48 AIV cores at B=2, 4!
 */
extern "C" __global__ __aicore__ void fused_moe_weighted_sum(
    GM_ADDR x,
    GM_ADDR weights,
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
    uint32_t H = t.hiddenSize;
    uint32_t tileCols = t.tileCols;
    uint32_t numColTiles = t.numColTiles;
    uint32_t totalTasks = t.totalTasks;
    uint32_t usedCores = t.usedCores;

    GlobalTensor<bfloat16_t> xGm, wGm, yGm;
    xGm.SetGlobalBuffer((__gm__ bfloat16_t *)x, static_cast<uint64_t>(numTokens) * K * H);
    wGm.SetGlobalBuffer((__gm__ bfloat16_t *)weights, static_cast<uint64_t>(numTokens) * K);
    yGm.SetGlobalBuffer((__gm__ bfloat16_t *)y, static_cast<uint64_t>(numTokens) * H);

    TPipe pipe;
    uint32_t alignCols = ((tileCols + 15U) / 16U) * 16U;

    TQue<QuePosition::VECIN, 2> xQueue;
    TQue<QuePosition::VECOUT, 2> yQueue;
    TBuf<TPosition::VECCALC> wBfBuf, wF32Buf, accF32Buf, tmpF32Buf;

    pipe.InitBuffer(xQueue, 2, alignCols * sizeof(bfloat16_t));
    pipe.InitBuffer(yQueue, 2, alignCols * sizeof(bfloat16_t));
    pipe.InitBuffer(wBfBuf, 64);
    pipe.InitBuffer(wF32Buf, 128);
    pipe.InitBuffer(accF32Buf, alignCols * sizeof(float));
    pipe.InitBuffer(tmpF32Buf, alignCols * sizeof(float));

    LocalTensor<bfloat16_t> wBf = wBfBuf.Get<bfloat16_t>();
    LocalTensor<float> wF32 = wF32Buf.Get<float>();
    LocalTensor<float> accF32 = accF32Buf.Get<float>();
    LocalTensor<float> tmpF32 = tmpF32Buf.Get<float>();

    event_t evMte2V = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    event_t evVS = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));

    uint32_t prevTok = 0xFFFFFFFFU;
    float wCache[16];

    for (uint32_t taskId = coreIdx; taskId < totalTasks; taskId += usedCores) {
        uint32_t tok = taskId / numColTiles;
        uint32_t colTile = taskId % numColTiles;
        uint32_t colOff = colTile * tileCols;
        uint32_t curCols = H - colOff;
        if (curCols > tileCols) {
            curCols = tileCols;
        }

        if (tok != prevTok) {
            DataCopyExtParams wCp{1, static_cast<uint32_t>(K * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPadExtParams<bfloat16_t> wPp{false, 0, 0, static_cast<bfloat16_t>(0.0f)};
            DataCopyPad(wBf, wGm[static_cast<uint64_t>(tok) * K], wCp, wPp);
            SetFlag<HardEvent::MTE2_V>(evMte2V);
            WaitFlag<HardEvent::MTE2_V>(evMte2V);
            Cast(wF32, wBf, RoundMode::CAST_NONE, 16);
            SetFlag<HardEvent::V_S>(evVS);
            WaitFlag<HardEvent::V_S>(evVS);
            for (uint32_t k = 0; k < K; ++k) {
                wCache[k] = wF32.GetValue(k);
            }
            prevTok = tok;
        }

        Duplicate(accF32, 0.0f, alignCols);
        PipeBarrier<PIPE_V>();

        uint64_t rowBase = static_cast<uint64_t>(tok) * K * H + colOff;
        for (uint32_t k = 0; k < K; ++k) {
            LocalTensor<bfloat16_t> xIn = xQueue.AllocTensor<bfloat16_t>();
            DataCopy(xIn, xGm[rowBase + static_cast<uint64_t>(k) * H], curCols);
            xQueue.EnQue(xIn);

            LocalTensor<bfloat16_t> xReady = xQueue.DeQue<bfloat16_t>();
            Cast(tmpF32, xReady, RoundMode::CAST_NONE, alignCols);
            xQueue.FreeTensor(xReady);
            PipeBarrier<PIPE_V>();
            Axpy(accF32, tmpF32, wCache[k], alignCols);
            PipeBarrier<PIPE_V>();
        }

        LocalTensor<bfloat16_t> yOut = yQueue.AllocTensor<bfloat16_t>();
        Cast(yOut, accF32, RoundMode::CAST_ROUND, alignCols);
        yQueue.EnQue(yOut);

        LocalTensor<bfloat16_t> yReady = yQueue.DeQue<bfloat16_t>();
        DataCopy(yGm[static_cast<uint64_t>(tok) * H + colOff], yReady, curCols);
        yQueue.FreeTensor(yReady);
    }
}
