#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstdint>

namespace optiling {

BEGIN_TILING_DATA_DEF(FusedRouterGemvTopkTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, numTokens);
    TILING_DATA_FIELD_DEF(uint32_t, hiddenSize);
    TILING_DATA_FIELD_DEF(uint32_t, numExperts);
    TILING_DATA_FIELD_DEF(uint32_t, topK);
    TILING_DATA_FIELD_DEF(uint32_t, expertsPerCore);
    TILING_DATA_FIELD_DEF(uint32_t, usedCores);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedRouterGemvTopk, FusedRouterGemvTopkTilingData)

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    FusedRouterGemvTopkTilingData tiling;
    const auto *xShape = context->GetInputShape(0);
    const auto *wShape = context->GetInputShape(1);
    const auto *outWShape = context->GetOutputShape(0);
    if (xShape == nullptr || wShape == nullptr || outWShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto &xs = xShape->GetStorageShape();
    const auto &ws = wShape->GetStorageShape();
    const auto &ows = outWShape->GetStorageShape();

    uint32_t numTokens = static_cast<uint32_t>(xs.GetDim(0));
    uint32_t hiddenSize = static_cast<uint32_t>(xs.GetDim(1));
    uint32_t numExperts = static_cast<uint32_t>(ws.GetDim(0));
    uint32_t wK = static_cast<uint32_t>(ws.GetDim(1));
    uint32_t topK = static_cast<uint32_t>(ows.GetDim(1));

    // Supports B <= 8 (64KB UB for xF32 @ H=2048), E divisible by 8 (32B-aligned per-core logit store!), E <= 256
    if (numTokens == 0U || numTokens > 8U || hiddenSize == 0U || hiddenSize > 3072U || (hiddenSize % 32U) != 0U ||
        wK != hiddenSize || numExperts == 0U || numExperts > 256U || (numExperts % 8U) != 0U ||
        topK == 0U || topK > 16U || topK > numExperts) {
        return ge::GRAPH_FAILED;
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();

    // 8 experts/core => each core writes 8*4B = 32B EXACTLY per token (zero cache-line sharing!)
    // For E=128 -> usedCores = 16 AIV cores in parallel (32 KB weight/core -> full HBM burst!)
    uint32_t maxGroups = numExperts / 8U;
    uint32_t usedCores = std::min<uint32_t>(aivNum, maxGroups);
    while (usedCores > 1U && ((numExperts % (usedCores * 8U)) != 0U)) {
        --usedCores;
    }
    uint32_t expertsPerCore = numExperts / usedCores;
    // Need usedCores >= numTokens so Phase 2 assigns 1 core per token cleanly
    if (usedCores < numTokens) {
        return ge::GRAPH_FAILED;
    }

    tiling.set_numTokens(numTokens);
    tiling.set_hiddenSize(hiddenSize);
    tiling.set_numExperts(numExperts);
    tiling.set_topK(topK);
    tiling.set_expertsPerCore(expertsPerCore);
    tiling.set_usedCores(usedCores);

    context->SetBlockDim(usedCores);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *wsOut = context->GetWorkspaceSizes(1);
    if (wsOut != nullptr) {
        size_t sysWs = ascendcPlatform.GetLibApiWorkSpaceSize();
        wsOut[0] = sysWs + 65536; // 64 KB user workspace for [B, E] FP32 router logits
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ops {
class FusedRouterGemvTopk : public OpDef {
public:
    explicit FusedRouterGemvTopk(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("gate_weight")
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
OP_ADD(FusedRouterGemvTopk);
} // namespace ops
