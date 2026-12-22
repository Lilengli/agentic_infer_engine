#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <cstdint>

namespace optiling {

BEGIN_TILING_DATA_DEF(IndexedCubeGemvTilingData)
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

REGISTER_TILING_DATA_CLASS(IndexedCubeGemv, IndexedCubeGemvTilingData)

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    IndexedCubeGemvTilingData tiling;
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

    // Choose largest power-of-2 / 128-aligned tileN that keeps all 24 AIC Cube cores saturated!
    // Qwen3-30B-A3B TP=4:
    //   GateUp (N=384,  B=1 -> 8 pairs):  tileN=128 -> 3 * 8 = 24 tasks (exact 100% 24 AIC fit!)
    //   Down   (N=2048, B=1 -> 8 pairs):  tileN=256 -> 8 * 8 = 64 tasks (24 AIC saturated!)
    //   Down   (N=2048, B=4 -> 32 pairs): tileN=512 -> 4 * 32 = 128 tasks (wide Cube L0B reuse!)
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
    uint32_t nTiles = (N + tileN - 1U) / tileN;
    uint32_t totalTasks = numPairs * nTiles;
    uint32_t usedCores = std::min<uint32_t>(aicNum, std::max<uint32_t>(1U, totalTasks));

    uint32_t orgM = std::max<uint32_t>(16U, aRows);
    uint32_t tileM = 16U;

    matmul_tiling::MatmulApiTiling cubeTiling(ascendcPlatform);
    cubeTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16);
    cubeTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16);
    cubeTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16);
    cubeTiling.SetOrgShape(orgM, N, K);
    cubeTiling.SetShape(tileM, tileN, K);
    cubeTiling.SetBias(false);
    cubeTiling.SetBufferSpace(-1, -1, -1);

    if (cubeTiling.GetTiling(tiling.cubeTilingData) == -1) {
        return ge::GRAPH_FAILED;
    }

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
class IndexedCubeGemv : public OpDef {
public:
    explicit IndexedCubeGemv(const char *name) : OpDef(name)
    {
        this->Input("a")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("b")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("expert_idx")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("c")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND});

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910_93")
            .AddConfig("ascend910b");
    }
};
OP_ADD(IndexedCubeGemv);
} // namespace ops
