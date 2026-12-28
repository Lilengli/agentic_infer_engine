#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using namespace AscendC;

/*
 * Scenario-1 V2 Round-4 Kernel #22: IndexedCubeGemvBf16Nk (Pure-AIC BF16, Zero-Stride [E, N, K]!)
 *
 * Eliminates all strided HBM expert weight reads on 2-Card Pure-HCCS BF16 by keeping experts in
 * native K-contiguous [E, N, K] layout (isTrans=true): every [tileN, K] expert tile is 0-stride!
 */
extern "C" __global__ __aicore__ void indexed_cube_gemv_bf16_nk(
    GM_ADDR a,
    GM_ADDR b,
    GM_ADDR expert_idx,
    GM_ADDR c,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    GET_TILING_DATA(t, tiling);

    TPipe pipe;
    using AType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, false>;
    using BType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, true>;
    using CType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
    using BiasType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>;
    matmul::Matmul<AType, BType, CType, BiasType, CFG_MDL> mm;
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &t.cubeTilingData);

    uint32_t coreIdx = GetBlockIdx();
    uint32_t usedCores = t.usedCores;
    if (coreIdx < usedCores) {
        GlobalTensor<bfloat16_t> aGm, bGm, cGm;
        GlobalTensor<int64_t> idxGm;

        aGm.SetGlobalBuffer((__gm__ bfloat16_t *)a, static_cast<uint64_t>(t.aRows) * t.K);
        // bGm is [E, N, K] K-contiguous -> ZERO HBM stride per expert tile!
        bGm.SetGlobalBuffer((__gm__ bfloat16_t *)b, static_cast<uint64_t>(t.numExperts) * t.N * t.K);
        idxGm.SetGlobalBuffer((__gm__ int64_t *)expert_idx, t.numPairs);
        cGm.SetGlobalBuffer((__gm__ bfloat16_t *)c, static_cast<uint64_t>(t.numPairs) * t.N);

        uint32_t tileN = t.tileN;
        uint32_t nTiles = t.nTiles;
        uint32_t totalTasks = t.totalTasks;
        uint64_t bGroupStride = static_cast<uint64_t>(t.N) * t.K;

        for (uint32_t taskId = coreIdx; taskId < totalTasks; taskId += usedCores) {
            uint32_t p = taskId / nTiles;
            uint32_t rawN = taskId % nTiles;
            uint32_t nIdx = (rawN + p) % nTiles;
            uint32_t nOff = nIdx * tileN;
            uint32_t curN = (nOff + tileN <= t.N) ? tileN : (t.N - nOff);

            uint32_t rowA = p / t.pairsPerRow;
            uint64_t expId = static_cast<uint64_t>(idxGm.GetValue(p));

            mm.SetTail(1U, curN, t.K);
            mm.SetTensorA(aGm[static_cast<uint64_t>(rowA) * t.K]);
            mm.SetTensorB(bGm[expId * bGroupStride + static_cast<uint64_t>(nOff) * t.K], true);
            mm.IterateAll(cGm[static_cast<uint64_t>(p) * t.N + nOff]);
        }
    }
    mm.End();
}
