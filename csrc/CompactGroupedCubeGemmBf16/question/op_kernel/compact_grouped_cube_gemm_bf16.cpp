#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using namespace AscendC;

/*
 * Stage-5 BF16 Regime-II Kernel 2: CompactGroupedCubeGemmBf16 (Pure-AIC BF16 Cube, 256 TFLOPS!)
 *
 * Specialized for Lossless BF16 DP=2 x TP=2 (B_local = 8..40, UniqExp = 49..115):
 *   1. Reads `num_active[0]` on-device (100% ACLGraph-safe!) and skips ALL empty experts.
 *   2. Packs all m_g colliding tokens (m_g = 1..16) hitting expert `e` into ONE single 16xN BF16 Cube
 *      pass -> reads each active expert weight W[e] from HBM STRICTLY ONCE!
 */
extern "C" __global__ __aicore__ void compact_grouped_cube_gemm_bf16(
    GM_ADDR a_grouped,
    GM_ADDR b_experts,
    GM_ADDR active_experts,
    GM_ADDR active_starts,
    GM_ADDR active_counts,
    GM_ADDR num_active,
    GM_ADDR c_grouped,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    GET_TILING_DATA(t, tiling);

    TPipe pipe;
    using AType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
    using BType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
    using CType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
    using BiasType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>;
    matmul::Matmul<AType, BType, CType, BiasType, CFG_MDL> mm;
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &t.cubeTilingData);

    uint32_t coreIdx = GetBlockIdx();
    uint32_t usedCores = t.usedCores;
    if (coreIdx < usedCores) {
        GlobalTensor<bfloat16_t> aGm, bGm, cGm;
        GlobalTensor<int32_t> actExpGm, actStartGm, actCntGm, numActGm;

        aGm.SetGlobalBuffer((__gm__ bfloat16_t *)a_grouped, static_cast<uint64_t>(t.numPairs) * t.K);
        bGm.SetGlobalBuffer((__gm__ bfloat16_t *)b_experts, static_cast<uint64_t>(t.numExperts) * t.K * t.N);
        actExpGm.SetGlobalBuffer((__gm__ int32_t *)active_experts, t.numExperts);
        actStartGm.SetGlobalBuffer((__gm__ int32_t *)active_starts, t.numExperts);
        actCntGm.SetGlobalBuffer((__gm__ int32_t *)active_counts, t.numExperts);
        numActGm.SetGlobalBuffer((__gm__ int32_t *)num_active, 1);
        cGm.SetGlobalBuffer((__gm__ bfloat16_t *)c_grouped, static_cast<uint64_t>(t.numPairs) * t.N);

        int32_t rawActive = numActGm.GetValue(0);
        uint32_t numActive = (rawActive <= 0) ? 0U :
            (static_cast<uint32_t>(rawActive) > t.numExperts ? t.numExperts : static_cast<uint32_t>(rawActive));

        uint32_t tileM = t.tileM;
        uint32_t tileN = t.tileN;
        uint32_t nTiles = t.nTiles;
        uint32_t totalTasks = numActive * nTiles;
        uint64_t bGroupStride = static_cast<uint64_t>(t.K) * t.N;

        for (uint32_t taskId = coreIdx; taskId < totalTasks; taskId += usedCores) {
            uint32_t g = taskId / nTiles;
            uint32_t rawN = taskId % nTiles;
            uint32_t nIdx = (rawN + g) % nTiles;
            uint32_t nOff = nIdx * tileN;
            uint32_t curN = (nOff + tileN <= t.N) ? tileN : (t.N - nOff);

            uint64_t expId = static_cast<uint64_t>(actExpGm.GetValue(g));
            uint32_t mStart = static_cast<uint32_t>(actStartGm.GetValue(g));
            uint32_t mCount = static_cast<uint32_t>(actCntGm.GetValue(g));

            for (uint32_t mOff = 0U; mOff < mCount; mOff += tileM) {
                uint32_t curM = (mOff + tileM <= mCount) ? tileM : (mCount - mOff);
                uint64_t rowBase = static_cast<uint64_t>(mStart + mOff);

                mm.SetTail(curM, curN, t.K);
                mm.SetTensorA(aGm[rowBase * t.K]);
                mm.SetTensorB(bGm[expId * bGroupStride + nOff]);
                mm.IterateAll(cGm[rowBase * t.N + nOff]);
            }
        }
    }
    mm.End();
}
