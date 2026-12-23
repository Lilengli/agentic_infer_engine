#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <cstdint>

namespace optiling {

BEGIN_TILING_DATA_DEF(CompactGroupedCubeGemmBf16TilingData)
    TILING_DATA_FIELD_DEF(uint32_t, numPairs);
    TILING_DATA_FIELD_DEF(uint32_t, numExperts);
    TILING_DATA_FIELD_DEF(uint32_t, K);
    TILING_DATA_FIELD_DEF(uint32_t, N);
    TILING_DATA_FIELD_DEF(uint32_t, tileM);
    TILING_DATA_FIELD_DEF(uint32_t, tileN);
    TILING_DATA_FIELD_DEF(uint32_t, nTiles);
    TILING_DATA_FIELD_DEF(uint32_t, usedCores);
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, cubeTilingData);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(CompactGroupedCubeGemmBf16, CompactGroupedCubeGemmBf16TilingData)

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    CompactGroupedCubeGemmBf16TilingData tiling;
    const auto *aShape = context->GetInputShape(0);
    const auto *bShape = context->GetInputShape(1);
    if (aShape == nullptr || bShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto &aS = aShape->GetStorageShape();
    const auto &bS = bShape->GetStorageShape();

    uint32_t numPairs = static_cast<uint32_t>(aS.GetDim(0));
    uint32_t K = static_cast<uint32_t>(aS.GetDim(1));
    uint32_t numExperts = static_cast<uint32_t>(bS.GetDim(0));
    uint32_t N = static_cast<uint32_t>(bS.GetDim(2));

    if (numPairs == 0U || K == 0U || N == 0U) {
        return ge::GRAPH_FAILED;
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aicNum = ascendcPlatform.GetCoreNumAic();

    // Balanced BF16 Cube tiling for Qwen3-30B-A3B TP=2 (DP=2 x TP=2):
    //   GateUp (N=768,  K=2048): tileN=256 -> 3 tiles/expert (1 MB L1, 330 tasks @ UniqExp=110!)
    //   Down   (N=2048, K=384) : tileN=512 -> 4 tiles/expert (384 KB L1, 440 tasks @ UniqExp=110!)
    //   TP=4 GateUp (N=384):     tileN=128 -> 3 tiles/expert
    uint32_t tileN = std::min<uint32_t>(256U, N);
    const uint32_t candTileN[3] = {512U, 256U, 128U};
    for (uint32_t cN : candTileN) {
        if (cN <= N && (N % cN) == 0U) {
            tileN = cN;
            break;
        }
    }
    uint32_t nTiles = (N + tileN - 1U) / tileN;
    uint32_t usedCores = aicNum;

    uint32_t orgM = std::max<uint32_t>(16U, numPairs);
    uint32_t tileM = 16U;

    matmul_tiling::MatmulApiTiling cubeTiling(ascendcPlatform);
    cubeTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16);
    cubeTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16);
    cubeTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16);
    cubeTiling.SetOrgShape(orgM, N, K);
    cubeTiling.SetShape(tileM, tileN, K);
    cubeTiling.SetBias(false);
    cubeTiling.SetBufferSpace(-1, -1, -1);

    if (cubeTiling.GetTiling(tiling.cubeTilingData) == -1) {
        return ge::GRAPH_FAILED;
    }

    tiling.set_numPairs(numPairs);
    tiling.set_numExperts(numExperts);
    tiling.set_K(K);
    tiling.set_N(N);
    tiling.set_tileM(tileM);
    tiling.set_tileN(tileN);
    tiling.set_nTiles(nTiles);
    tiling.set_usedCores(usedCores);

    context->SetBlockDim(usedCores);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *ws = context->GetWorkspaceSizes(1);
    if (ws != nullptr) {
        size_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
        ws[0] = sysWorkspaceSize + 16 * 1024 * 1024;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ops {
class CompactGroupedCubeGemmBf16 : public OpDef {
public:
    explicit CompactGroupedCubeGemmBf16(const char *name) : OpDef(name)
    {
        this->Input("a_grouped")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("b_experts")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("active_experts")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("active_starts")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("active_counts")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("num_active")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("c_grouped")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND});

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910_93")
            .AddConfig("ascend910b");
    }
};
OP_ADD(CompactGroupedCubeGemmBf16);
} // namespace ops
