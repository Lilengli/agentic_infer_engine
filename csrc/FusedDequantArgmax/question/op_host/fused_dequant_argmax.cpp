#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstdint>

namespace optiling {

BEGIN_TILING_DATA_DEF(FusedDequantArgmaxTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, numTokens);
    TILING_DATA_FIELD_DEF(uint32_t, vocabSize);
    TILING_DATA_FIELD_DEF(uint32_t, chunkElems);
    TILING_DATA_FIELD_DEF(uint32_t, stripeElems);
    TILING_DATA_FIELD_DEF(uint32_t, usedCores);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedDequantArgmax, FusedDequantArgmaxTilingData)

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    FusedDequantArgmaxTilingData tiling;
    const auto *lShape = context->GetInputShape(0);
    if (lShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto &ls = lShape->GetStorageShape();
    uint32_t numTokens = static_cast<uint32_t>(ls.GetDim(0));
    uint32_t vocabSize = static_cast<uint32_t>(ls.GetDim(1));

    if (numTokens == 0U || numTokens > 16U || vocabSize == 0U || (vocabSize % 32U) != 0U) {
        return ge::GRAPH_FAILED;
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint32_t usedCores = std::min<uint32_t>(aivNum, 48U);
    if (usedCores < numTokens) {
        return ge::GRAPH_FAILED;
    }

    // 32-aligned contiguous chunk per AIV core (for V=151,936, 48 cores -> 3,168 elems/core!)
    uint32_t chunkElems = (((vocabSize + usedCores - 1U) / usedCores + 31U) / 32U) * 32U;
    uint32_t stripeElems = 1024U;

    tiling.set_numTokens(numTokens);
    tiling.set_vocabSize(vocabSize);
    tiling.set_chunkElems(chunkElems);
    tiling.set_stripeElems(stripeElems);
    tiling.set_usedCores(usedCores);

    context->SetBlockDim(usedCores);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *wsOut = context->GetWorkspaceSizes(1);
    if (wsOut != nullptr) {
        size_t sysWs = ascendcPlatform.GetLibApiWorkSpaceSize();
        // 32B-aligned per-(b, core) val & idx slots -> 2 * 16 * 48 * 32B = 49,152 B (< 64 KB)
        wsOut[0] = sysWs + 65536;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ops {
class FusedDequantArgmax : public OpDef {
public:
    explicit FusedDequantArgmax(const char *name) : OpDef(name)
    {
        this->Input("logits_i32")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("w_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();

        this->Output("next_token")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND});

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910_93")
            .AddConfig("ascend910b");
    }
};
OP_ADD(FusedDequantArgmax);
} // namespace ops
