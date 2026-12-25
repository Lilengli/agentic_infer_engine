#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <cstdint>

namespace optiling {

BEGIN_TILING_DATA_DEF(IndexedCubeGemvInt8TilingData)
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

REGISTER_TILING_DATA_CLASS(IndexedCubeGemvInt8, IndexedCubeGemvInt8TilingData)

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    IndexedCubeGemvInt8TilingData tiling;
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
    // Old power-of-2 search picked tileN=512 (B=1 -> 32 tasks = 24+8) & tileN=1024 (B=2 -> 32 tasks = 24+8),
    // leaving 16/24 AIC cores (67%) IDLE on Wave 2 across all 48 Down_proj layers!
    // Picking 64-aligned wave-optimal tileN (e.g. N=2048 -> tileN=704 => 3 tiles: 704,704,640) yields:
    //   B=1 (8 pairs):  8 * 3 = 24 tasks -> EXACT 1.000 wave on 24 AIC (100% util, -33% Down latency!)
    //   B=2 (16 pairs): 16 * 3 = 48 tasks -> EXACT 2.000 waves on 24 AIC (1.45x faster critical path!)
    //   B=4 (32 pairs): 32 * 3 = 96 tasks -> EXACT 4.000 waves on 24 AIC!
    uint32_t orgM = std::max<uint32_t>(16U, aRows);
    uint32_t tileM = 16U;

    struct CandTile {
        uint32_t tileN;
        uint32_t nTiles;
        uint32_t waves;
        double critCols;   // waves * tileN (critical-path column work per core!)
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

    // Enumerate exact wave-matching nTiles (1..16) + standard power-of-2 fallbacks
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

    // Sort by minimal critical-path column work (waves * tileN), breaking ties by fewer waves (larger tileN)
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
        cubeTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_INT8);
        cubeTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_INT8);
        cubeTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_INT32);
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
class IndexedCubeGemvInt8 : public OpDef {
public:
    explicit IndexedCubeGemvInt8(const char *name) : OpDef(name)
    {
        this->Input("a")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("b")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("expert_idx")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("c")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND});

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910_93")
            .AddConfig("ascend910b");
    }
};
OP_ADD(IndexedCubeGemvInt8);
} // namespace ops
