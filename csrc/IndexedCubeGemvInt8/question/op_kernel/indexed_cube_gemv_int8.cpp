#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using namespace AscendC;

/*
 * Stage-3 W8A8 Pure-Cube (AIC-Only) Zero-Copy Zero-Empty-Expert MoE Kernel: IndexedCubeGemvInt8
 *
 * Cuts MoE HBM weight traffic in HALF vs BF16 (1 byte/param!) while running on 24 AIC INT8 Cube cores (512 TOPS)!
 * Outputs compact INT32 [numPairs, N] (24-64 KB -> stays 100% L2-resident for fused AIV dequant epilogues!).
 */
extern "C" __global__ __aicore__ void indexed_cube_gemv_int8(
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
    using AType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t>;
    using BType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t>;
    using CType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;
    using BiasType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;
    matmul::Matmul<AType, BType, CType, BiasType, CFG_MDL> mm;
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &t.cubeTilingData);

    uint32_t coreIdx = GetBlockIdx();
    uint32_t usedCores = t.usedCores;
    if (coreIdx < usedCores) {
        GlobalTensor<int8_t> aGm, bGm;
        GlobalTensor<int64_t> idxGm;
        GlobalTensor<int32_t> cGm;

        aGm.SetGlobalBuffer((__gm__ int8_t *)a, static_cast<uint64_t>(t.aRows) * t.K);
        bGm.SetGlobalBuffer((__gm__ int8_t *)b, static_cast<uint64_t>(t.numExperts) * t.K * t.N);
        idxGm.SetGlobalBuffer((__gm__ int64_t *)expert_idx, t.numPairs);
        cGm.SetGlobalBuffer((__gm__ int32_t *)c, static_cast<uint64_t>(t.numPairs) * t.N);

        uint32_t tileN = t.tileN;
        uint32_t nTiles = t.nTiles;
        uint32_t totalTasks = t.totalTasks;
        uint64_t bGroupStride = static_cast<uint64_t>(t.K) * t.N;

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
            mm.SetTensorB(bGm[expId * bGroupStride + nOff]);
            mm.IterateAll(cGm[static_cast<uint64_t>(p) * t.N + nOff]);
        }
    }
    mm.End();
}
