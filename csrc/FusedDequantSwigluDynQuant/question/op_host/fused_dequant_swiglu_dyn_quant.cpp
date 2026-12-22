#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstdint>

namespace optiling {

BEGIN_TILING_DATA_DEF(FusedDequantSwigluDynQuantTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, numPairs);
    TILING_DATA_FIELD_DEF(uint32_t, batchSize);
    TILING_DATA_FIELD_DEF(uint32_t, topK);
    TILING_DATA_FIELD_DEF(uint32_t, numExperts);
    TILING_DATA_FIELD_DEF(uint32_t, interSize);
    TILING_DATA_FIELD_DEF(uint32_t, usedCores);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedDequantSwigluDynQuant, FusedDequantSwigluDynQuantTilingData)

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    FusedDequantSwigluDynQuantTilingData tiling;
    const auto *guShape = context->GetInputShape(0);
    const auto *xsShape = context->GetInputShape(1);
    const auto *wsShape = context->GetInputShape(2);
    if (guShape == nullptr || xsShape == nullptr || wsShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto &gs = guShape->GetStorageShape();
    const auto &xs = xsShape->GetStorageShape();
    const auto &ws = wsShape->GetStorageShape();

    uint32_t numPairs = static_cast<uint32_t>(gs.GetDim(0));
    uint32_t twoInter = static_cast<uint32_t>(gs.GetDim(1));
    uint32_t batchSize = static_cast<uint32_t>(xs.GetDim(0));
    uint32_t numExperts = static_cast<uint32_t>(ws.GetDim(0));
    if (batchSize == 0U || (numPairs % batchSize) != 0U || (twoInter % 2U) != 0U) {
        return ge::GRAPH_FAILED;
    }

    uint32_t topK = numPairs / batchSize;
    uint32_t interSize = twoInter / 2U;

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint32_t usedCores = std::min<uint32_t>(aivNum, std::max<uint32_t>(1U, numPairs));

    tiling.set_numPairs(numPairs);
    tiling.set_batchSize(batchSize);
    tiling.set_topK(topK);
    tiling.set_numExperts(numExperts);
    tiling.set_interSize(interSize);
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
class FusedDequantSwigluDynQuant : public OpDef {
public:
    explicit FusedDequantSwigluDynQuant(const char *name) : OpDef(name)
    {
        this->Input("gu_i32")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("x_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("w_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("expert_idx")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("act_i8")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND});
        this->Output("act_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND});

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910_93")
            .AddConfig("ascend910b");
    }
};
OP_ADD(FusedDequantSwigluDynQuant);
} // namespace ops
