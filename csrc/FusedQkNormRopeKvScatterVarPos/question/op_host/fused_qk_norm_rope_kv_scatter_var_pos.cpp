#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstdint>

namespace optiling {

BEGIN_TILING_DATA_DEF(FusedQkNormRopeKvScatterVarPosTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, batchSize);
    TILING_DATA_FIELD_DEF(uint32_t, qHeads);
    TILING_DATA_FIELD_DEF(uint32_t, kvHeads);
    TILING_DATA_FIELD_DEF(uint32_t, totalHeads);
    TILING_DATA_FIELD_DEF(uint32_t, headDim);
    TILING_DATA_FIELD_DEF(uint32_t, cosMaxSeqLen);
    TILING_DATA_FIELD_DEF(uint32_t, kvMaxSeqLen);
    TILING_DATA_FIELD_DEF(uint32_t, totalTasks);
    TILING_DATA_FIELD_DEF(uint32_t, usedCores);
    TILING_DATA_FIELD_DEF(float, invHeadDim);
    TILING_DATA_FIELD_DEF(float, epsilon);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedQkNormRopeKvScatterVarPos, FusedQkNormRopeKvScatterVarPosTilingData)

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    FusedQkNormRopeKvScatterVarPosTilingData tiling;
    const auto *qkvShape = context->GetInputShape(0);
    const auto *qwShape = context->GetInputShape(1);
    const auto *cosShape = context->GetInputShape(3);
    const auto *posShape = context->GetInputShape(5);
    const auto *kCacheShape = context->GetOutputShape(1);
    if (qkvShape == nullptr || qwShape == nullptr || cosShape == nullptr ||
        posShape == nullptr || kCacheShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto &qkvS = qkvShape->GetStorageShape();
    const auto &qwS = qwShape->GetStorageShape();
    const auto &cosS = cosShape->GetStorageShape();
    const auto &posS = posShape->GetStorageShape();
    const auto &kcS = kCacheShape->GetStorageShape();

    uint32_t batchSize = static_cast<uint32_t>(qkvS.GetDim(0));
    uint32_t qkvCols = static_cast<uint32_t>(qkvS.GetDim(1));
    uint32_t headDim = static_cast<uint32_t>(qwS.GetDim(0));
    uint32_t cosMaxSeqLen = static_cast<uint32_t>(cosS.GetDim(0));
    uint32_t posLen = static_cast<uint32_t>(posS.GetDim(0));
    uint32_t kvHeads = static_cast<uint32_t>(kcS.GetDim(1));
    uint32_t kvMaxSeqLen = static_cast<uint32_t>(kcS.GetDim(2));

    if (batchSize == 0U || batchSize > 128U || posLen < batchSize) {
        return ge::GRAPH_FAILED;
    }
    if (headDim == 0U || (qkvCols % headDim) != 0U) {
        return ge::GRAPH_FAILED;
    }
    uint32_t totalHeads = qkvCols / headDim;
    if (totalHeads <= 2U * kvHeads) {
        return ge::GRAPH_FAILED;
    }
    uint32_t qHeads = totalHeads - 2U * kvHeads;

    // Contiguous (batch, head) partitioning across all 48 AIV cores:
    // Each core processes adjacent heads of the SAME request `b`, maximizing UB reuse of
    // cos/sin[pos[b]] (1-2 loads/core instead of 14-27) and keeping q_weight/k_weight pinned in UB!
    uint32_t totalTasks = batchSize * totalHeads;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint32_t usedCores = std::min<uint32_t>(aivNum, std::max<uint32_t>(1U, totalTasks));

    tiling.set_batchSize(batchSize);
    tiling.set_qHeads(qHeads);
    tiling.set_kvHeads(kvHeads);
    tiling.set_totalHeads(totalHeads);
    tiling.set_headDim(headDim);
    tiling.set_cosMaxSeqLen(cosMaxSeqLen);
    tiling.set_kvMaxSeqLen(kvMaxSeqLen);
    tiling.set_totalTasks(totalTasks);
    tiling.set_usedCores(usedCores);
    tiling.set_invHeadDim(1.0f / static_cast<float>(headDim));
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
class FusedQkNormRopeKvScatterVarPos : public OpDef {
public:
    explicit FusedQkNormRopeKvScatterVarPos(const char *name) : OpDef(name)
    {
        this->Input("qkv")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("q_weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("k_weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("cos_table")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("sin_table")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("positions")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();

        this->Output("q_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND});
        this->Output("k_cache")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND});
        this->Output("v_cache")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND});

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910_93")
            .AddConfig("ascend910b");
    }
};
OP_ADD(FusedQkNormRopeKvScatterVarPos);
} // namespace ops
