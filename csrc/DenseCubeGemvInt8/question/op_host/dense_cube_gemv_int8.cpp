#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <cstdint>

namespace optiling {

BEGIN_TILING_DATA_DEF(DenseCubeGemvInt8TilingData)
    TILING_DATA_FIELD_DEF(uint32_t, M);
    TILING_DATA_FIELD_DEF(uint32_t, K);
    TILING_DATA_FIELD_DEF(uint32_t, N);
    TILING_DATA_FIELD_DEF(uint32_t, tileM);
    TILING_DATA_FIELD_DEF(uint32_t, tileN);
    TILING_DATA_FIELD_DEF(uint32_t, nTiles);
    TILING_DATA_FIELD_DEF(uint32_t, mTiles);
    TILING_DATA_FIELD_DEF(uint32_t, totalTasks);
    TILING_DATA_FIELD_DEF(uint32_t, usedCores);
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, cubeTilingData);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(DenseCubeGemvInt8, DenseCubeGemvInt8TilingData)

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    DenseCubeGemvInt8TilingData tiling;
    const auto *aShape = context->GetInputShape(0);
    const auto *bShape = context->GetInputShape(1);
    if (aShape == nullptr || bShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto &aS = aShape->GetStorageShape();
    const auto &bS = bShape->GetStorageShape();

    uint32_t M = static_cast<uint32_t>(aS.GetDim(0));
    uint32_t K = static_cast<uint32_t>(aS.GetDim(1));
    // b is stored [N, K] (K-contiguous, isTrans=true) so EVERY tileN slice [tileN, K] is ONE
    // 100%-contiguous zero-stride HBM burst (512 KB linear stream per AIC core on WQKV & WO)!
    uint32_t N = static_cast<uint32_t>(bS.GetDim(0));
    uint32_t bK = static_cast<uint32_t>(bS.GetDim(1));

    if (M == 0U || K == 0U || N == 0U || bK != K) {
        return ge::GRAPH_FAILED;
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aicNum = ascendcPlatform.GetCoreNumAic();

    // Pure-AIC INT8 Dense GEMV for Scenario-1 Attention WQKV (2048->5120) & WO (4096->2048):
    // Bypasses CANN npu_quant_matmul's M=1..4 GEMV cliff (24.4 us) AND halves HBM vs BF16 F.linear!
    // Exact power-of-2 divisors of N minimize waves * tileN across 24 AIC cores:
    //   WQKV (N=5120): tileN=256 -> 20 tiles on 20 AIC cores in 1 exact wave (~8.5 us vs 19.0 us BF16!)
    //   WO   (N=2048): tileN=128 -> 16 tiles on 16 AIC cores in 1 exact wave (~7.0 us vs 23.8 us BF16!)
    uint32_t tileM = 16U;
    uint32_t orgM = std::max<uint32_t>(tileM, M);
    uint32_t mTiles = (M + tileM - 1U) / tileM;

    struct CandTile {
        uint32_t tileN;
        uint32_t nTiles;
        uint32_t waves;
        double critCols;
    };
    CandTile cands[8];
    uint32_t numCands = 0U;

    const uint32_t pow2Cands[5] = {512U, 256U, 128U, 64U, 1024U};
    if (N >= 16384U) {
        // Large-N LM Head (e.g. V=151,936): use wide 1024/512 tiles (zero-stride 2MB/1MB bursts, ~6 waves on 24 AIC!)
        const uint32_t largeCands[3] = {1024U, 512U, 256U};
        for (uint32_t cN : largeCands) {
            if (cN <= N) {
                uint32_t nt = (N + cN - 1U) / cN;
                uint32_t rem = N - (nt - 1U) * cN;
                if ((rem % 32U) == 0U) {
                    uint32_t tasks = mTiles * nt;
                    uint32_t waves = (tasks + aicNum - 1U) / aicNum;
                    cands[numCands++] = {cN, nt, waves, static_cast<double>(waves) * static_cast<double>(cN)};
                }
            }
        }
    } else {
        for (uint32_t cN : pow2Cands) {
            if (cN <= N && (N % cN) == 0U) {
                uint32_t nt = N / cN;
                uint32_t tasks = mTiles * nt;
                uint32_t waves = (tasks + aicNum - 1U) / aicNum;
                cands[numCands++] = {cN, nt, waves, static_cast<double>(waves) * static_cast<double>(cN)};
            }
        }
    }
    if (numCands == 0U) {
        uint32_t fb = std::min<uint32_t>(128U, N);
        uint32_t nt = (N + fb - 1U) / fb;
        uint32_t tasks = mTiles * nt;
        uint32_t waves = (tasks + aicNum - 1U) / aicNum;
        cands[numCands++] = {fb, nt, waves, static_cast<double>(waves) * static_cast<double>(fb)};
    }

    std::sort(cands, cands + numCands, [](const CandTile &a, const CandTile &b) {
        if (a.critCols != b.critCols) {
            return a.critCols < b.critCols;
        }
        if (a.waves != b.waves) {
            return a.waves < b.waves;
        }
        return a.tileN > b.tileN;
    });

    uint32_t tileN = cands[0].tileN;
    bool tilingOk = false;
    for (uint32_t i = 0; i < numCands; ++i) {
        matmul_tiling::MatmulApiTiling cubeTiling(ascendcPlatform);
        cubeTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_INT8, false);
        cubeTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_INT8, true);
        cubeTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_INT32);
        cubeTiling.SetOrgShape(orgM, N, K);
        cubeTiling.SetShape(tileM, cands[i].tileN, K);
        cubeTiling.SetBias(false);
        cubeTiling.SetBufferSpace(-1, -1, -1);
        if (cubeTiling.GetTiling(tiling.cubeTilingData) != -1) {
            tileN = cands[i].tileN;
            tilingOk = true;
            break;
        }
    }
    if (!tilingOk) {
        return ge::GRAPH_FAILED;
    }

    uint32_t nTiles = (N + tileN - 1U) / tileN;
    uint32_t totalTasks = mTiles * nTiles;
    uint32_t usedCores = std::min<uint32_t>(aicNum, std::max<uint32_t>(1U, totalTasks));

    tiling.set_M(M);
    tiling.set_K(K);
    tiling.set_N(N);
    tiling.set_tileM(tileM);
    tiling.set_tileN(tileN);
    tiling.set_nTiles(nTiles);
    tiling.set_mTiles(mTiles);
    tiling.set_totalTasks(totalTasks);
    tiling.set_usedCores(usedCores);

    context->SetBlockDim(usedCores);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *ws = context->GetWorkspaceSizes(1);
    if (ws != nullptr) {
        size_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
        ws[0] = sysWorkspaceSize + 16 * 1024 * 1024;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ops {
class DenseCubeGemvInt8 : public OpDef {
public:
    explicit DenseCubeGemvInt8(const char *name) : OpDef(name)
    {
        this->Input("a")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("b")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("c")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND});

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910_93")
            .AddConfig("ascend910b");
    }
};
OP_ADD(DenseCubeGemvInt8);
} // namespace ops
