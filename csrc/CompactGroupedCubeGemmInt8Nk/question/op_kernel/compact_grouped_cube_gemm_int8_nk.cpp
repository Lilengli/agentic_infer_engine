#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using namespace AscendC;

/*
 * Scenario-1 V2 Round-4 Kernel #21: CompactGroupedCubeGemmInt8Nk (Pure-AIC INT8, Zero-Stride [E, N, K]!)
 *
 * Combines Zipfian expert collision deduplication (reading each unique active expert ONCE) with
 * zero-stride K-contiguous [E, N, K] HBM bursts (isTrans=true)!
 */
extern "C" __global__ __aicore__ void compact_grouped_cube_gemm_int8_nk(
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
    using AType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t, false>;
    using BType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t, true>;
    using CType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;
    using BiasType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;
    matmul::Matmul<AType, BType, CType, BiasType, CFG_MDL> mm;
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &t.cubeTilingData);

    uint32_t coreIdx = GetBlockIdx();
    uint32_t usedCores = t.usedCores;
    if (coreIdx < usedCores) {
        GlobalTensor<int8_t> aGm, bGm;
        GlobalTensor<int32_t> actExpGm, actStartGm, actCntGm, numActGm, cGm;

        aGm.SetGlobalBuffer((__gm__ int8_t *)a_grouped, static_cast<uint64_t>(t.numPairs) * t.K);
        // bGm is [E, N, K] K-contiguous -> ZERO HBM stride per active expert tile!
        bGm.SetGlobalBuffer((__gm__ int8_t *)b_experts, static_cast<uint64_t>(t.numExperts) * t.N * t.K);
        actExpGm.SetGlobalBuffer((__gm__ int32_t *)active_experts, t.numExperts);
        actStartGm.SetGlobalBuffer((__gm__ int32_t *)active_starts, t.numExperts);
        actCntGm.SetGlobalBuffer((__gm__ int32_t *)active_counts, t.numExperts);
        numActGm.SetGlobalBuffer((__gm__ int32_t *)num_active, 1);
        cGm.SetGlobalBuffer((__gm__ int32_t *)c_grouped, static_cast<uint64_t>(t.numPairs) * t.N);

        int32_t rawActive = numActGm.GetValue(0);
        uint32_t numActive = (rawActive <= 0) ? 0U :
            (static_cast<uint32_t>(rawActive) > t.numExperts ? t.numExperts : static_cast<uint32_t>(rawActive));

        uint32_t tileM = t.tileM;
        uint32_t tileN = t.tileN;
        uint32_t nTiles = t.nTiles;
        uint32_t totalTasks = numActive * nTiles;
        uint64_t bGroupStride = static_cast<uint64_t>(t.N) * t.K;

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
                mm.SetTensorB(bGm[expId * bGroupStride + static_cast<uint64_t>(nOff) * t.K], true);
                mm.IterateAll(cGm[rowBase * t.N + nOff]);
            }
        }
    }
    mm.End();
}
