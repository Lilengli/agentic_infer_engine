#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstdint>

namespace optiling {

BEGIN_TILING_DATA_DEF(FusedZeroCopyMoEGateUpTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, batchSize);
    TILING_DATA_FIELD_DEF(uint32_t, topK);
    TILING_DATA_FIELD_DEF(uint32_t, numExperts);
    TILING_DATA_FIELD_DEF(uint32_t, interSize);
    TILING_DATA_FIELD_DEF(uint32_t, hiddenSize);
    TILING_DATA_FIELD_DEF(uint32_t, tileN);
    TILING_DATA_FIELD_DEF(uint32_t, numNTiles);
    TILING_DATA_FIELD_DEF(uint32_t, totalTasks);
    TILING_DATA_FIELD_DEF(uint32_t, usedCores);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedZeroCopyMoEGateUp, FusedZeroCopyMoEGateUpTilingData)

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    FusedZeroCopyMoEGateUpTilingData tiling;
    const auto *xShape = context->GetInputShape(0);
    const auto *wShape = context->GetInputShape(1);
    const auto *idxShape = context->GetInputShape(2);
    if (xShape == nullptr || wShape == nullptr || idxShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto &xs = xShape->GetStorageShape();
    const auto &ws = wShape->GetStorageShape();
    const auto &is = idxShape->GetStorageShape();

    uint32_t batchSize = static_cast<uint32_t>(xs.GetDim(0));
    uint32_t hiddenSize = static_cast<uint32_t>(xs.GetDim(1));
    uint32_t numExperts = static_cast<uint32_t>(ws.GetDim(0));
    uint32_t twoInter = static_cast<uint32_t>(ws.GetDim(1));
    uint32_t topK = static_cast<uint32_t>(is.GetDim(1));
    if ((twoInter % 2U) != 0U) {
        return ge::GRAPH_FAILED;
    }
    uint32_t interSize = twoInter / 2U;

    // For Qwen3-30B-A3B TP=4: interSize=192, topK=8.
    // tileN=32 -> 6 N-tiles * 8 experts = 48 tasks at B=1 -> 100% saturates all 48 AIV cores!
    uint32_t tileN = (interSize % 32U == 0U) ? 32U : 16U;
    uint32_t numNTiles = (interSize + tileN - 1U) / tileN;
    uint32_t totalTasks = batchSize * topK * numNTiles;

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint32_t usedCores = std::min<uint32_t>(aivNum, std::max<uint32_t>(1U, totalTasks));

    tiling.set_batchSize(batchSize);
    tiling.set_topK(topK);
    tiling.set_numExperts(numExperts);
    tiling.set_interSize(interSize);
    tiling.set_hiddenSize(hiddenSize);
    tiling.set_tileN(tileN);
    tiling.set_numNTiles(numNTiles);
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
class FusedZeroCopyMoEGateUp : public OpDef {
public:
    explicit FusedZeroCopyMoEGateUp(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("w_gate_up")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("topk_indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("act")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND});

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910_93")
            .AddConfig("ascend910b");
    }
};
OP_ADD(FusedZeroCopyMoEGateUp);
} // namespace ops
