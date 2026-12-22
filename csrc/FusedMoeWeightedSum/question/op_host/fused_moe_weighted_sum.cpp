#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstdint>

namespace optiling {

BEGIN_TILING_DATA_DEF(FusedMoeWeightedSumTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, numTokens);
    TILING_DATA_FIELD_DEF(uint32_t, topK);
    TILING_DATA_FIELD_DEF(uint32_t, hiddenSize);
    TILING_DATA_FIELD_DEF(uint32_t, tileCols);
    TILING_DATA_FIELD_DEF(uint32_t, numColTiles);
    TILING_DATA_FIELD_DEF(uint32_t, totalTasks);
    TILING_DATA_FIELD_DEF(uint32_t, usedCores);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedMoeWeightedSum, FusedMoeWeightedSumTilingData)

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    FusedMoeWeightedSumTilingData tiling;
    const auto *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto &xs = xShape->GetStorageShape();
    uint32_t numTokens = static_cast<uint32_t>(xs.GetDim(0));
    uint32_t topK = static_cast<uint32_t>(xs.GetDim(1));
    uint32_t hiddenSize = static_cast<uint32_t>(xs.GetDim(2));

    // Scenario-1 B=1..4 specialized 2D (token, col_tile) parallelism:
    // H=2048, tileCols=64 -> 32 AIV cores at B=1, 48 AIV cores at B=2 and B=4!
    uint32_t tileCols = (hiddenSize % 64U == 0U) ? 64U : 32U;
    uint32_t numColTiles = (hiddenSize + tileCols - 1U) / tileCols;
    uint32_t totalTasks = numTokens * numColTiles;

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint32_t usedCores = std::min<uint32_t>(aivNum, std::max<uint32_t>(1U, totalTasks));

    tiling.set_numTokens(numTokens);
    tiling.set_topK(topK);
    tiling.set_hiddenSize(hiddenSize);
    tiling.set_tileCols(tileCols);
    tiling.set_numColTiles(numColTiles);
    tiling.set_totalTasks(totalTasks);
    tiling.set_usedCores(usedCores);

    context->SetBlockDim(usedCores);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *wsOut = context->GetWorkspaceSizes(1);
    if (wsOut != nullptr) {
        wsOut[0] = 0;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ops {
class FusedMoeWeightedSum : public OpDef {
public:
    explicit FusedMoeWeightedSum(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("weights")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND});

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910_93")
            .AddConfig("ascend910b");
    }
};
OP_ADD(FusedMoeWeightedSum);
} // namespace ops
