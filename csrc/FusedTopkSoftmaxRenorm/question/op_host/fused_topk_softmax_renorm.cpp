#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstdint>

namespace optiling {

BEGIN_TILING_DATA_DEF(FusedTopkSoftmaxRenormTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, numTokens);
    TILING_DATA_FIELD_DEF(uint32_t, numExperts);
    TILING_DATA_FIELD_DEF(uint32_t, topK);
    TILING_DATA_FIELD_DEF(uint32_t, usedCores);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedTopkSoftmaxRenorm, FusedTopkSoftmaxRenormTilingData)

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    FusedTopkSoftmaxRenormTilingData tiling;
    const auto *logitsShape = context->GetInputShape(0);
    const auto *weightsShape = context->GetOutputShape(0);
    if (logitsShape == nullptr || weightsShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto &ls = logitsShape->GetStorageShape();
    const auto &ws = weightsShape->GetStorageShape();
    uint32_t numTokens = static_cast<uint32_t>(ls.GetDim(0));
    uint32_t numExperts = static_cast<uint32_t>(ls.GetDim(1));
    uint32_t topK = static_cast<uint32_t>(ws.GetDim(1));
    if (numTokens == 0U || numExperts == 0U || numExperts > 256U ||
        topK == 0U || topK > 16U || topK > numExperts) {
        return ge::GRAPH_FAILED;
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint32_t usedCores = std::min<uint32_t>(aivNum, std::max<uint32_t>(1U, numTokens));

    tiling.set_numTokens(numTokens);
    tiling.set_numExperts(numExperts);
    tiling.set_topK(topK);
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
class FusedTopkSoftmaxRenorm : public OpDef {
public:
    explicit FusedTopkSoftmaxRenorm(const char *name) : OpDef(name)
    {
        this->Input("logits")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("topk_weights")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND});
        this->Output("topk_indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND});

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910_93")
            .AddConfig("ascend910b");
    }
};
OP_ADD(FusedTopkSoftmaxRenorm);
} // namespace ops
