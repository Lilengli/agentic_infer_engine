#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstdint>

namespace optiling {

BEGIN_TILING_DATA_DEF(FusedZeroCopyMoEDownTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, batchSize);
    TILING_DATA_FIELD_DEF(uint32_t, topK);
    TILING_DATA_FIELD_DEF(uint32_t, numExperts);
    TILING_DATA_FIELD_DEF(uint32_t, hiddenSize);
    TILING_DATA_FIELD_DEF(uint32_t, interSize);
    TILING_DATA_FIELD_DEF(uint32_t, tileH);
    TILING_DATA_FIELD_DEF(uint32_t, numHTiles);
    TILING_DATA_FIELD_DEF(uint32_t, totalTasks);
    TILING_DATA_FIELD_DEF(uint32_t, usedCores);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedZeroCopyMoEDown, FusedZeroCopyMoEDownTilingData)

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    FusedZeroCopyMoEDownTilingData tiling;
    const auto *actShape = context->GetInputShape(0);
    const auto *wShape = context->GetInputShape(1);
    if (actShape == nullptr || wShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto &as = actShape->GetStorageShape();
    const auto &ws = wShape->GetStorageShape();

    uint32_t batchSize = static_cast<uint32_t>(as.GetDim(0));
    uint32_t topK = static_cast<uint32_t>(as.GetDim(1));
    uint32_t interSize = static_cast<uint32_t>(as.GetDim(2));
    uint32_t numExperts = static_cast<uint32_t>(ws.GetDim(0));
    uint32_t hiddenSize = static_cast<uint32_t>(ws.GetDim(1));

    // H=2048 -> tileH=32 -> 64 H-tiles -> saturates all 48 AIV cores even at B=1 with zero atomics!
    uint32_t tileH = (hiddenSize % 32U == 0U) ? 32U : 16U;
    uint32_t numHTiles = (hiddenSize + tileH - 1U) / tileH;
    uint32_t totalTasks = batchSize * numHTiles;

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint32_t usedCores = std::min<uint32_t>(aivNum, std::max<uint32_t>(1U, totalTasks));

    tiling.set_batchSize(batchSize);
    tiling.set_topK(topK);
    tiling.set_numExperts(numExperts);
    tiling.set_hiddenSize(hiddenSize);
    tiling.set_interSize(interSize);
    tiling.set_tileH(tileH);
    tiling.set_numHTiles(numHTiles);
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
class FusedZeroCopyMoEDown : public OpDef {
public:
    explicit FusedZeroCopyMoEDown(const char *name) : OpDef(name)
    {
        this->Input("act")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("w_down")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("topk_indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("topk_weights")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND});

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910_93")
            .AddConfig("ascend910b");
    }
};
OP_ADD(FusedZeroCopyMoEDown);
} // namespace ops
