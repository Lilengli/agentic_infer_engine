#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using namespace AscendC;

/*
 * Scenario-1 V2 Round-2 Kernel #17: DenseCubeGemvInt8 (Pure-AIC INT8 Cube, 512 TOPS!)
 *
 * Solves CANN npu_quant_matmul's M=1..4 GEMV cliff (24.4 us vs 7-8.5 us!) AND halves HBM traffic
 * vs BF16 F.linear on WQKV (2048->5120: 10.5 MB on 20 AIC cores in 1 wave) & WO (4096->2048:
 * 8.4 MB on 16 AIC cores in 1 wave). Emits compact INT32 [M, N] directly into L2 for fused AIV
 * dequant epilogues (FusedDequantQkNormRopeKvScatter & FusedDequantAddRmsNormDynQuant)!
 */
extern "C" __global__ __aicore__ void dense_cube_gemv_int8(
    GM_ADDR a,
    GM_ADDR b,
    GM_ADDR c,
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
        GlobalTensor<int32_t> cGm;

        aGm.SetGlobalBuffer((__gm__ int8_t *)a, static_cast<uint64_t>(t.M) * t.K);
        // bGm is [N, K] row-major (K-contiguous): tile [curN, K] starts at nOff * K with ZERO HBM stride!
        bGm.SetGlobalBuffer((__gm__ int8_t *)b, static_cast<uint64_t>(t.N) * t.K);
        cGm.SetGlobalBuffer((__gm__ int32_t *)c, static_cast<uint64_t>(t.M) * t.N);

        uint32_t tileM = t.tileM;
        uint32_t tileN = t.tileN;
        uint32_t nTiles = t.nTiles;
        uint32_t totalTasks = t.totalTasks;

        for (uint32_t taskId = coreIdx; taskId < totalTasks; taskId += usedCores) {
            uint32_t mIdx = taskId / nTiles;
            uint32_t nIdx = taskId % nTiles;
            uint32_t mOff = mIdx * tileM;
            uint32_t nOff = nIdx * tileN;
            uint32_t curM = (mOff + tileM <= t.M) ? tileM : (t.M - mOff);
            uint32_t curN = (nOff + tileN <= t.N) ? tileN : (t.N - nOff);

            mm.SetTail(curM, curN, t.K);
            mm.SetTensorA(aGm[static_cast<uint64_t>(mOff) * t.K]);
            mm.SetTensorB(bGm[static_cast<uint64_t>(nOff) * t.K], true);
            mm.IterateAll(cGm[static_cast<uint64_t>(mOff) * t.N + nOff]);
        }
    }
    mm.End();
}
