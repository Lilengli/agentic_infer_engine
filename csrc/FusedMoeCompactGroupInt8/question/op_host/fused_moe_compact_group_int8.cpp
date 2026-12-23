#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstdint>

namespace optiling {

BEGIN_TILING_DATA_DEF(FusedMoeCompactGroupInt8TilingData)
    TILING_DATA_FIELD_DEF(uint32_t, batchSize);
    TILING_DATA_FIELD_DEF(uint32_t, topK);
    TILING_DATA_FIELD_DEF(uint32_t, numPairs);
    TILING_DATA_FIELD_DEF(uint32_t, hiddenSize);
    TILING_DATA_FIELD_DEF(uint32_t, numExperts);
    TILING_DATA_FIELD_DEF(uint32_t, usedCores);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedMoeCompactGroupInt8, FusedMoeCompactGroupInt8TilingData)

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    FusedMoeCompactGroupInt8TilingData tiling;
    const auto *xqShape = context->GetInputShape(0);
    const auto *idxShape = context->GetInputShape(2);
    const auto *aeShape = context->GetOutputShape(4);
    if (xqShape == nullptr || idxShape == nullptr || aeShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto &xqS = xqShape->GetStorageShape();
    const auto &idxS = idxShape->GetStorageShape();
    const auto &aeS = aeShape->GetStorageShape();

    uint32_t batchSize = static_cast<uint32_t>(xqS.GetDim(0));
    uint32_t hiddenSize = static_cast<uint32_t>(xqS.GetDim(1));
    uint32_t topK = static_cast<uint32_t>(idxS.GetDim(1));
    uint32_t numExperts = static_cast<uint32_t>(aeS.GetDim(0));
    uint32_t numPairs = batchSize * topK;

    if (batchSize == 0U || batchSize > 64U || numPairs == 0U || numPairs > 512U ||
        numExperts == 0U || numExperts > 256U || (hiddenSize % 32U) != 0U) {
        return ge::GRAPH_FAILED;
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint32_t usedCores = std::min<uint32_t>(aivNum, std::max<uint32_t>(1U, numPairs));

    tiling.set_batchSize(batchSize);
    tiling.set_topK(topK);
    tiling.set_numPairs(numPairs);
    tiling.set_hiddenSize(hiddenSize);
    tiling.set_numExperts(numExperts);
    tiling.set_usedCores(usedCores);

    context->SetBlockDim(usedCores);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *ws = context->GetWorkspaceSizes(1);
    if (ws != nullptr) {
        ws[0] = 0;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ops {
class FusedMoeCompactGroupInt8 : public OpDef {
public:
    explicit FusedMoeCompactGroupInt8(const char *name) : OpDef(name)
    {
        this->Input("x_q")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("x_sc")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("topk_idx")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();

        this->Output("x_grouped")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND});
        this->Output("x_sc_grouped")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND});
        this->Output("exp_grouped")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND});
        this->Output("inv_perm")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND});
        this->Output("active_experts")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND});
        this->Output("active_starts")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND});
        this->Output("active_counts")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND});
        this->Output("num_active")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND});

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910_93")
            .AddConfig("ascend910b");
    }
};
OP_ADD(FusedMoeCompactGroupInt8);
} // namespace ops
