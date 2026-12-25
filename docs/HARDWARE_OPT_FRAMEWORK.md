# L0–L5 硬件推理优化框架与可执行工具集（`hw_opt_framework`）

本文档定义了面向 AI Agent 的自下而上 **6 层硬件推理优化框架（`L0 → L5`）** 及配套的 **图式构建流程（`S0 → S7`）、硬门禁校验（`G0 → G6`）与可执行求解器**。

完整架构图、数学定义及 Agent 触发技能见：
- Agent Workspace Skill：[`.agents/skills/hw-opt-framework/SKILL.md`](../.agents/skills/hw-opt-framework/SKILL.md)
- 完整图式规范与 Mermaid 总图：[`.agents/skills/hw-opt-framework/references/framework_spec.md`](../.agents/skills/hw-opt-framework/references/framework_spec.md)

---

## 1. 模块组成

| 模块文件 | 对应层级/节点 | 核心功能 |
| :--- | :--- | :--- |
| `hw_opt_framework/schemas.py` | 全流程状态总线 | 7 个标准 JSON 工件（`00_hw_profile.json` ～ `06_e2e_audit_report.json`）数据结构与序列化 |
| `hw_opt_framework/l0_modeler.py` | `S0` (`L0.1–L0.5`) | 零拟合参数 3 段 Tile 流水线模型、2 级内存（`DRAM ↔ SRAM`）、容量边界、`npu-smi info -t topo` 解析与 HCCS 岛提取、$\alpha$-$\beta$ 通信模型、NPU 实测/CPU 离线双模式 |
| `hw_opt_framework/l1_l5_planner.py` | `S1–S2` (`L5.1 + L1 ↔ L0`) | 拓扑岛并行骨架规划（DP 优先 > 岛内 TP > 按需 EP > 跨岛 PP）、`3+1` 非对称拓扑告警、模块混合精度与厂商 Shape 断崖检查、将 `AllReduce` 与 `Quant/Dequant` 节点写回周期环形计算图 |
| `hw_opt_framework/l3_fusion_search.py` | `S3` (`L3.1–L3.4`) | 周期环形 DAG（含 `Layer[L].Tail → Layer[L+1].Head` 跨层回绕边）、硬屏障切分、SRAM 容量与凸性剪枝、动态规划精确求最小 DRAM 流量 + 最小流水耗时 + 峰值激活显存下降 |
| `hw_opt_framework/l4_bucketing.py` | `S4/S6` (`L4.2`) | 变长分布 $P(B, S_q, S_{\text{kv}})$ 下的 Expected Regret 算子变体筛选、受 $G_{\max}$ 与拐点 $B_{\text{cross}}$ 约束的联合 DP 最优静态分桶与变体绑定、投机解码分桶自适应退避 |
| `hw_opt_framework/kv_cache_planner.py` | `S1b/S6` (`L4.3 + L0.3`) | PagedAttention vs Contiguous 自动判定、昇腾 910B2C `block_size (16/32/64/128)` 帕累托寻优、Prefill Radix Tree 命中率与防抖动（Thrashing Guard）评估及 `L0→L5` 级联再优化 |
| `hw_opt_framework/technique_registry.py` | `S1b`（全技术规划中枢） | **架构保真铁律**下的 25 项主流系统/复用技术插件注册表（覆盖 6 条 `L0` 物理轴）、`REQUIRES / CONFLICTS / SYNERGIZES` 关系图求解器与全量 `ADOPTED / REJECTED / BLOCKED` 决策矩阵 `01b_technique_matrix.json` |
| `hw_opt_framework/spec_decode.py` | `S4/S6` (`L4.4 + L0→L5 级联`) | 投机解码开关（`off \| auto \| on`）：基于 `L0.1/L0.2/L0.3` 区分 Dense 与 MoE 活跃专家膨胀计算最优 $K^*$、受益并发上限 $B_{\text{sd\_max}}$，并生成 `L0–L5` 全栈级联再优化方案 |
| `hw_opt_framework/gate_validator.py` | `G0–G6` & 诊断路由 | 全 7 级 Hard Gate 自动检查器 + `msprof`/Wall-Clock 闭环瓶颈诊断路由器（输出精确回退节点与整改动作） |
| `hw_opt_framework/cli.py` | 统一命令行 | `python -m hw_opt_framework {probe-l0, plan-s1-s2, search-l3, plan-l4, validate-gate, diagnose, run-demo}` |

---

## 2. 快速运行示例

### 在本地 CPU（离线规划模式）一键跑通 `S0 → S4` 演示
```bash
# 示例 A：Qwen3-30B-A3B DP=4 x TP=1 W8A8（4卡 2+2 HCCS 岛，企业级并发 B_local=16）
python -m hw_opt_framework run-demo \
  --out-dir /tmp/hw_opt_demo_w8a8 \
  --model-preset qwen3-30b-a3b \
  --topo-preset 910b2c_4card_2x2 \
  --precision w8a8 \
  --batch-local 16 --seq-len 1280 --max-seq-len 4096 \
  --scenario enterprise

# 示例 B：Qwen3-30B-A3B DP=2 x TP=2 BF16（4卡 2+2 HCCS 岛，RL Rollout 场景）
python -m hw_opt_framework run-demo \
  --out-dir /tmp/hw_opt_demo_bf16 \
  --model-preset qwen3-30b-a3b \
  --topo-preset 910b2c_4card_2x2 \
  --precision bf16 \
  --batch-local 16 --seq-len 1024 --max-seq-len 2048 \
  --scenario rl_rollout

# 示例 C：检测 3+1 非对称拓扑对 BF16 DP=2xTP=2 的自动拦截告警
python -m hw_opt_framework run-demo \
  --out-dir /tmp/hw_opt_demo_3x1 \
  --model-preset qwen3-30b-a3b \
  --topo-preset 910b2c_4card_3x1 \
  --precision bf16 \
  --batch-local 16 --seq-len 1024 --max-seq-len 2048 \
  --scenario enterprise
# 示例 D：投机解码开关对比（Dense 低并发自动开启 vs 稀疏 MoE 低接受率自动防负优化关停）
python -m hw_opt_framework run-demo \
  --out-dir /tmp/hw_opt_demo_sd_dense \
  --model-preset llama3-70b-dense --topo-preset 910b2c_8card_full \
  --precision w8a8 --batch-local 2 --seq-len 2048 --scenario low_batch \
  --spec-decode auto --draft-source draft_model --draft-params-b 1.0 --accept-rate 0.75

python -m hw_opt_framework run-demo \
  --out-dir /tmp/hw_opt_demo_sd_moe_chat \
  --model-preset qwen3-30b-a3b --topo-preset 910b2c_4card_2x2 \
  --precision w8a8 --batch-local 1 --seq-len 1024 --scenario low_batch \
  --spec-decode auto --draft-source draft_model --draft-params-b 0.6 --accept-rate 0.55

python -m hw_opt_framework run-demo \
  --out-dir /tmp/hw_opt_demo_sd_moe_code \
  --model-preset qwen3-30b-a3b --topo-preset 910b2c_4card_2x2 \
  --precision w8a8 --batch-local 2 --seq-len 2048 --scenario enterprise \
  --spec-decode auto --draft-source ngram_lookup --accept-rate 0.85
# 示例 E：全 25 项精确架构主流技术扫描（多轮/Agent 高共享前缀 -> 自动激活 Radix Tree + PagedAttention(block_size=64) + Radix-Aware DP 路由）
python -m hw_opt_framework run-demo \
  --out-dir /tmp/hw_opt_demo_radix \
  --model-preset qwen3-30b-a3b --topo-preset 910b2c_4card_2x2 \
  --precision w8a8 --batch-local 16 --seq-len 2048 --max-seq-len 4096 \
  --scenario enterprise --prefix-hit-ratio 0.65
```

### 在远端 Ascend 910B2C NPU 节点上实测运行 `S0`
```bash
# 自动调用 npu-smi info -t topo + torch_npu HBM 带宽实测
python -m hw_opt_framework probe-l0 \
  --out-dir hw_opt_runs/live_910b2c \
  --model-preset qwen3-30b-a3b \
  --live-npu
```

### 逐级 Gate 校验与闭环诊断
```bash
python -m hw_opt_framework validate-gate --run-dir /tmp/hw_opt_demo_w8a8 --gate G0
python -m hw_opt_framework validate-gate --run-dir /tmp/hw_opt_demo_w8a8 --gate G1
python -m hw_opt_framework validate-gate --run-dir /tmp/hw_opt_demo_w8a8 --gate G2
python -m hw_opt_framework diagnose --run-dir /tmp/hw_opt_demo_w8a8
```
