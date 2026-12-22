#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstdint>

namespace optiling {

BEGIN_TILING_DATA_DEF(FusedDequantWeightedSumTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, numTokens);
    TILING_DATA_FIELD_DEF(uint32_t, topK);
    TILING_DATA_FIELD_DEF(uint32_t, numExperts);
    TILING_DATA_FIELD_DEF(uint32_t, hiddenSize);
    TILING_DATA_FIELD_DEF(uint32_t, tileCols);
    TILING_DATA_FIELD_DEF(uint32_t, numColTiles);
    TILING_DATA_FIELD_DEF(uint32_t, totalTasks);
    TILING_DATA_FIELD_DEF(uint32_t, usedCores);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedDequantWeightedSum, FusedDequantWeightedSumTilingData)

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    FusedDequantWeightedSumTilingData tiling;
    const auto *dnShape = context->GetInputShape(0);
    const auto *wsShape = context->GetInputShape(2);
    if (dnShape == nullptr || wsShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto &ds = dnShape->GetStorageShape();
    const auto &ws = wsShape->GetStorageShape();
    uint32_t numTokens = static_cast<uint32_t>(ds.GetDim(0));
    uint32_t topK = static_cast<uint32_t>(ds.GetDim(1));
    uint32_t hiddenSize = static_cast<uint32_t>(ds.GetDim(2));
    uint32_t numExperts = static_cast<uint32_t>(ws.GetDim(0));

    // 2D (token, col_tile=64) parallelism -> 32 AIV cores at B=1, 48 AIV cores at B=2 and B=4!
    uint32_t tileCols = (hiddenSize % 64U == 0U) ? 64U : 32U;
    uint32_t numColTiles = (hiddenSize + tileCols - 1U) / tileCols;
    uint32_t totalTasks = numTokens * numColTiles;

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint32_t usedCores = std::min<uint32_t>(aivNum, std::max<uint32_t>(1U, totalTasks));

    tiling.set_numTokens(numTokens);
    tiling.set_topK(topK);
    tiling.set_numExperts(numExperts);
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
class FusedDequantWeightedSum : public OpDef {
public:
    explicit FusedDequantWeightedSum(const char *name) : OpDef(name)
    {
        this->Input("dn_i32")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("act_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("w2_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("expert_idx")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("topk_weights")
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
OP_ADD(FusedDequantWeightedSum);
} // namespace ops
