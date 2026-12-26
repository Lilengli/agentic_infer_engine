#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstdint>

namespace optiling {

BEGIN_TILING_DATA_DEF(FusedDequantAddRmsNormDynQuantTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, numTokens);
    TILING_DATA_FIELD_DEF(uint32_t, hiddenSize);
    TILING_DATA_FIELD_DEF(uint32_t, usedCores);
    TILING_DATA_FIELD_DEF(float, invHidden);
    TILING_DATA_FIELD_DEF(float, epsilon);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedDequantAddRmsNormDynQuant, FusedDequantAddRmsNormDynQuantTilingData)

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    FusedDequantAddRmsNormDynQuantTilingData tiling;
    const auto *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto &xs = xShape->GetStorageShape();
    uint32_t numTokens = static_cast<uint32_t>(xs.GetDim(0));
    uint32_t hiddenSize = static_cast<uint32_t>(xs.GetDim(1));

    // Fits comfortably in 192 KB UB for hiddenSize <= 3072 (78 KB @ H=2048)
    if (numTokens == 0U || numTokens > 256U || hiddenSize == 0U || hiddenSize > 3072U || (hiddenSize % 32U) != 0U) {
        return ge::GRAPH_FAILED;
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint32_t usedCores = std::min<uint32_t>(aivNum, std::max<uint32_t>(1U, numTokens));

    tiling.set_numTokens(numTokens);
    tiling.set_hiddenSize(hiddenSize);
    tiling.set_usedCores(usedCores);
    tiling.set_invHidden(1.0f / static_cast<float>(hiddenSize));
    tiling.set_epsilon(1e-6f);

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
class FusedDequantAddRmsNormDynQuant : public OpDef {
public:
    explicit FusedDequantAddRmsNormDynQuant(const char *name) : OpDef(name)
    {
        this->Input("wo_i32")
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
        this->Input("residual")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();

        this->Output("normed")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND});
        this->Output("new_residual")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND});
        this->Output("x_q")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND});
        this->Output("x_scale_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND});

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910_93")
            .AddConfig("ascend910b");
    }
};
OP_ADD(FusedDequantAddRmsNormDynQuant);
} // namespace ops
