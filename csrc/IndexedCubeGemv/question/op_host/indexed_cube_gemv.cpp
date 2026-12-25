#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <cstdint>

namespace optiling {

BEGIN_TILING_DATA_DEF(IndexedCubeGemvTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, aRows);
    TILING_DATA_FIELD_DEF(uint32_t, numPairs);
    TILING_DATA_FIELD_DEF(uint32_t, pairsPerRow);
    TILING_DATA_FIELD_DEF(uint32_t, numExperts);
    TILING_DATA_FIELD_DEF(uint32_t, K);
    TILING_DATA_FIELD_DEF(uint32_t, N);
    TILING_DATA_FIELD_DEF(uint32_t, tileN);
    TILING_DATA_FIELD_DEF(uint32_t, nTiles);
    TILING_DATA_FIELD_DEF(uint32_t, totalTasks);
    TILING_DATA_FIELD_DEF(uint32_t, usedCores);
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, cubeTilingData);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(IndexedCubeGemv, IndexedCubeGemvTilingData)

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    IndexedCubeGemvTilingData tiling;
    const auto *aShape = context->GetInputShape(0);
    const auto *bShape = context->GetInputShape(1);
    const auto *idxShape = context->GetInputShape(2);
    if (aShape == nullptr || bShape == nullptr || idxShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto &aS = aShape->GetStorageShape();
    const auto &bS = bShape->GetStorageShape();
    const auto &idxS = idxShape->GetStorageShape();

    uint32_t aRows = static_cast<uint32_t>(aS.GetDim(0));
    uint32_t K = static_cast<uint32_t>(aS.GetDim(1));
    uint32_t numExperts = static_cast<uint32_t>(bS.GetDim(0));
    uint32_t N = static_cast<uint32_t>(bS.GetDim(2));
    uint32_t numPairs = static_cast<uint32_t>(idxS.GetDim(0));

    if (aRows == 0U || numPairs == 0U || (numPairs % aRows) != 0U) {
        return ge::GRAPH_FAILED;
    }
    uint32_t pairsPerRow = numPairs / aRows;

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aicNum = ascendcPlatform.GetCoreNumAic();

    // Scenario-1 V2 (L2.3): 24-AIC Wave-Balanced Tiling!
    // Eliminates the 67%-idle Wave-2 tail on Down_proj (N=2048) at B=1 (tileN=704 -> 24 tasks = 1 exact wave!)
    // and B=2 (tileN=704 -> 48 tasks = 2 exact waves, 1.45x lower critical-path work vs 1024's 32 tasks!).
    uint32_t orgM = std::max<uint32_t>(16U, aRows);
    uint32_t tileM = 16U;

    struct CandTile {
        uint32_t tileN;
        uint32_t nTiles;
        uint32_t waves;
        double critCols;
        double waveUtil;
    };
    CandTile cands[32];
    uint32_t numCands = 0U;

    auto addCand = [&](uint32_t cN) {
        if (cN < 64U || cN > N || (cN % 64U) != 0U) {
            return;
        }
        uint32_t nt = (N + cN - 1U) / cN;
        uint32_t rem = N - (nt - 1U) * cN;
        if (rem < 64U || (rem % 32U) != 0U) {
            return;
        }
        for (uint32_t i = 0; i < numCands; ++i) {
            if (cands[i].tileN == cN) {
                return;
            }
        }
        if (numCands >= 32U) {
            return;
        }
        uint32_t tasks = numPairs * nt;
        uint32_t waves = (tasks + aicNum - 1U) / aicNum;
        double util = static_cast<double>(tasks) / static_cast<double>(waves * aicNum);
        cands[numCands++] = {cN, nt, waves, static_cast<double>(waves) * static_cast<double>(cN), util};
    };

    for (uint32_t nt = 1U; nt <= 16U; ++nt) {
        uint32_t cN = (((N + nt - 1U) / nt + 63U) / 64U) * 64U;
        addCand(cN);
    }
    addCand(1024U);
    addCand(512U);
    addCand(256U);
    addCand(128U);
    if (numCands == 0U) {
        uint32_t fb = std::min<uint32_t>(128U, N);
        uint32_t nt = (N + fb - 1U) / fb;
        uint32_t tasks = numPairs * nt;
        uint32_t waves = (tasks + aicNum - 1U) / aicNum;
        cands[numCands++] = {fb, nt, waves, static_cast<double>(waves) * static_cast<double>(fb), 1.0};
    }

    std::sort(cands, cands + numCands, [](const CandTile &a, const CandTile &b) {
        if (a.critCols != b.critCols) {
            return a.critCols < b.critCols;
        }
        if (a.waves != b.waves) {
            return a.waves < b.waves;
        }
        return a.tileN > b.tileN;
    });

    uint32_t tileN = cands[0].tileN;
    bool tilingOk = false;
    for (uint32_t i = 0; i < numCands; ++i) {
        matmul_tiling::MatmulApiTiling cubeTiling(ascendcPlatform);
        cubeTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16);
        cubeTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16);
        cubeTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16);
        cubeTiling.SetOrgShape(orgM, N, K);
        cubeTiling.SetShape(tileM, cands[i].tileN, K);
        cubeTiling.SetBias(false);
        cubeTiling.SetBufferSpace(-1, -1, -1);
        if (cubeTiling.GetTiling(tiling.cubeTilingData) != -1) {
            tileN = cands[i].tileN;
            tilingOk = true;
            break;
        }
    }
    if (!tilingOk) {
        return ge::GRAPH_FAILED;
    }

    uint32_t nTiles = (N + tileN - 1U) / tileN;
    uint32_t totalTasks = numPairs * nTiles;
    uint32_t usedCores = std::min<uint32_t>(aicNum, std::max<uint32_t>(1U, totalTasks));

    tiling.set_aRows(aRows);
    tiling.set_numPairs(numPairs);
    tiling.set_pairsPerRow(pairsPerRow);
    tiling.set_numExperts(numExperts);
    tiling.set_K(K);
    tiling.set_N(N);
    tiling.set_tileN(tileN);
    tiling.set_nTiles(nTiles);
    tiling.set_totalTasks(totalTasks);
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
class IndexedCubeGemv : public OpDef {
public:
    explicit IndexedCubeGemv(const char *name) : OpDef(name)
    {
        this->Input("a")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("b")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("expert_idx")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("c")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND});

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910_93")
            .AddConfig("ascend910b");
    }
};
OP_ADD(IndexedCubeGemv);
} // namespace ops
