#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <cstdint>

namespace optiling {

BEGIN_TILING_DATA_DEF(IndexedCubeGemvInt8TilingData)
    TILING_DATA_FIELD_DEF(uint32_t, aRows);
    TILING_DATA_FIELD_DEF(uint32_t, numPairs);
    TILING_DATA_FIELD_DEF(uint32_t, pairsPerRow);
    TILING_DATA_FIELD_DEF(uint32_t, numExperts);
    TILING_DATA_FIELD_DEF(uint32_t, K);
    TILING_DATA_FIELD_DEF(uint32_t, N);
    TILING_DATA_FIELD_DEF(uint32_t, tileN);
    TILING_DATA_FIELD_DEF(uint32_t, nTiles);
    TILING_DATA_FIELD_DEF(uint32_t, totalTasks);
    TILING_DATA_FIELD_DEF(uint32_t, usedCores);
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, cubeTilingData);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(IndexedCubeGemvInt8, IndexedCubeGemvInt8TilingData)

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    IndexedCubeGemvInt8TilingData tiling;
    const auto *aShape = context->GetInputShape(0);
    const auto *bShape = context->GetInputShape(1);
    const auto *idxShape = context->GetInputShape(2);
    if (aShape == nullptr || bShape == nullptr || idxShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto &aS = aShape->GetStorageShape();
    const auto &bS = bShape->GetStorageShape();
    const auto &idxS = idxShape->GetStorageShape();

    uint32_t aRows = static_cast<uint32_t>(aS.GetDim(0));
    uint32_t K = static_cast<uint32_t>(aS.GetDim(1));
    uint32_t numExperts = static_cast<uint32_t>(bS.GetDim(0));
    uint32_t N = static_cast<uint32_t>(bS.GetDim(2));
    uint32_t numPairs = static_cast<uint32_t>(idxS.GetDim(0));

    if (aRows == 0U || numPairs == 0U || (numPairs % aRows) != 0U) {
        return ge::GRAPH_FAILED;
    }
    uint32_t pairsPerRow = numPairs / aRows;

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aicNum = ascendcPlatform.GetCoreNumAic();

    // Scenario-1 V2 Round-3 (L2.3): Largest Power-of-2 HBM-Burst Tiling!
    // Real 910B2C benchmarks across tileN={1024,704,512,256} proved [K,N] row-major GEMV is strictly
    // dominated by contiguous HBM row burst length (tileN=512/1024 >> 704 >> 256 by +0.88ms@B1, +2.13ms@B4!).
    // Pick the LARGEST exact power-of-2 divisor of N that keeps all 24 AIC cores busy:
    //   TP=1 GateUp (N=1536): tileN=512 -> 3 tiles -> 24/48/96 tasks (exact 24 AIC!)
    //   TP=1 Down   (N=2048): B=1 -> tileN=512 (32 tasks); B=2,4 -> tileN=1024 (32/64 tasks, 1KB bursts!)
    uint32_t orgM = std::max<uint32_t>(16U, aRows);
    uint32_t tileM = 16U;

    uint32_t tileN = std::min<uint32_t>(128U, N);
    const uint32_t candTileN[4] = {1024U, 512U, 256U, 128U};
    for (uint32_t cN : candTileN) {
        if (cN <= N && (N % cN) == 0U) {
            uint32_t nt = N / cN;
            if (numPairs * nt >= aicNum) {
                tileN = cN;
                break;
            }
        }
    }

    matmul_tiling::MatmulApiTiling cubeTiling(ascendcPlatform);
    cubeTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_INT8);
    cubeTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_INT8);
    cubeTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_INT32);
    cubeTiling.SetOrgShape(orgM, N, K);
    cubeTiling.SetShape(tileM, tileN, K);
    cubeTiling.SetBias(false);
    cubeTiling.SetBufferSpace(-1, -1, -1);
    if (cubeTiling.GetTiling(tiling.cubeTilingData) == -1) {
        return ge::GRAPH_FAILED;
    }

    uint32_t nTiles = (N + tileN - 1U) / tileN;
    uint32_t totalTasks = numPairs * nTiles;
    uint32_t usedCores = std::min<uint32_t>(aicNum, std::max<uint32_t>(1U, totalTasks));

    tiling.set_aRows(aRows);
    tiling.set_numPairs(numPairs);
    tiling.set_pairsPerRow(pairsPerRow);
    tiling.set_numExperts(numExperts);
    tiling.set_K(K);
    tiling.set_N(N);
    tiling.set_tileN(tileN);
    tiling.set_nTiles(nTiles);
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
class IndexedCubeGemvInt8 : public OpDef {
public:
    explicit IndexedCubeGemvInt8(const char *name) : OpDef(name)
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
        this->Input("expert_idx")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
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
OP_ADD(IndexedCubeGemvInt8);
} // namespace ops
