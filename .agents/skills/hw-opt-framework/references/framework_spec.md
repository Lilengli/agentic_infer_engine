# 面向 AI Agent 的自下而上硬件推理优化框架（L0–L5 图式构建与逐级核验规范）

> **核心设计原则：抽象层级（`L0 → L5`）与构建依赖图（`S0 → S7`）分离**
> - **抽象层级 `L0 → L5`** 定义物理世界从底向上的 6 层优化杠杆；
> - **Agent 执行图 `S0 → S7`** 定义构建时的因果依赖顺序与强制门禁（Hard Gate `G0–G6`）——先确定物理拓扑并行骨架（`L5.1`）与精度布局（`L1`），将通信屏障和量化节点写回 `L0` 计算图，再由 `L3` 搜出周期环形图最优融合方案，随后 `L2` 按需写算子、`L4` 装配变长运行时与场景策略、最后 `L5.2–L5.4` 完成多卡通信重叠与负载均衡，并进入 **PMU 实测驱动的闭环回退诊断**。

---

## 一、全局 Agent 构建与闭环核验总图（Master Build & Gate DAG）

```mermaid
flowchart TD
    Start(["输入: 模型结构 + 真实权重 + 变长负载分布 P(B,S) + SLA目标"]) --> S0

    subgraph P0 ["Phase 0: 硬件底座与理论天花板 (L0)"]
        S0["S0: 硬件探测与二层内存/流水线建模\nL0.1 算力流水 + L0.2 DRAM-SRAM + L0.3 容量 + L0.4 拓扑 + L0.5 运行时上限"]
        G0{"G0 核验:\n硬件参数实测校准?\n拓扑岛与显存边界无误?"}
        S0 --> G0
    end

    G0 -- "FAIL: 补测微基准/重扫topo" --> S0
    G0 -- "PASS (00_hw_profile.json)" --> S1

    subgraph P1 ["Phase 1: 并行骨架与精度耦合规划 (L5.1 + L1 <-> L0)"]
        S1["S1: 拓扑岛并行骨架规划 (L5.1 + L0.3/0.4)\nDP优先 > 岛内TP > 按需EP > 跨岛PP\n非对称拓扑告警与规避"]
        S2["S2: 精度方案与离线权重布局 (L1.1-L1.4)\n模块级混合精度 + 厂商Shape断崖扫描 + 权重预排布"]
        S2_FB["S2b: 写回 L0 计算图\n注入 AllReduce屏障 + Quant/Dequant节点\n重算理论 T_SOL 与 Q_DRAM_ref"]
        G1{"G1 核验:\n显存<=安全容量 & 无跨慢链TP/EP?\n量化单层/整网精度预检达标?"}
        S1 --> S2 --> S2_FB --> G1
    end

    G1 -- "FAIL 显存超限或慢链" --> S1
    G1 -- "FAIL 精度超标或Shape断崖" --> S2
    G1 -- "PASS (01_parallel_plan.json + 02_precision_dag.json)" --> S3

    subgraph P2 ["Phase 2: 全局图融合搜索 (L3)"]
        S3["S3: 周期环形图算子融合搜索 (L3.1-L3.4)\n构造 Layer[L].Tail -> Layer[L+1].Head 周期边\n硬屏障切分 + SRAM/凸性剪枝 + DP精确寻优"]
        G2{"G2 核验:\n总DRAM流量 Q_DRAM 严格下降?\n峰值激活显存 <= L0.3 预算?\n子图满足 UB/L1 容量约束?"}
        S3 --> G2
    end

    G2 -- "FAIL 容不下或无收益: 调整量化/粒度" --> S2
    G2 -- "PASS (03_fusion_plan.json)" --> S4

    subgraph P3 ["Phase 3: 变长形态选型与单算子微架构实现 (L4.2a + L2)"]
        S4["S4: 变长分布算子形态筛选 (L4.2 + L2.2)\n基于 P(B,S) 求 Expected Regret 最小的 m 个核心变体\n确定拐点 B_cross 与访问模式特化方案"]
        S5["S5: Ascend C / 算子微架构实现 (L2.1-L2.4)\n1:2 AIC-AIV协同 + N级多缓冲 + 24/48核波次均衡\nTile/跨核/算子级同步卫生 + Zero-D2H-Sync"]
        G3{"G3 核验:\n单算子数值 L2_Rel/CosSim 达标?\n边界压测(多轮迭代/超核数)无竞态?\n实测耗时接近 L0.1 T_op 且击败厂商库?"}
        S4 --> S5 --> G3
    end

    G3 -- "FAIL 精度/竞态/慢于基线: 调Tile/N_buf/同步" --> S5
    G3 -- "PASS (04_kernel_bench.json)" --> S6

    subgraph P4 ["Phase 4: 单副本运行时与场景特异性装配 (L4)"]
        S6["S6: 单副本执行图与场景运行时 (L4.1-L4.4)\nACLGraph捕获(<=G_max) + 变长联合DP分桶/整形\nKV池/前缀克隆/桶边界紧缩 + 四场景专属策略"]
        G4{"G4 核验:\n48层端到端精度(vs Unfused/vLLM)通过?\n零图捕获同步报错 & PadWaste <= 15%?\nHost气泡占比 <= 10%?"}
        S6 --> G4
    end

    G4 -- "FAIL 端到端精度漂移" --> S5
    G4 -- "FAIL PadWaste过高或图溢出" --> S6
    G4 -- "PASS (05_runtime_config.json)" --> S7

    subgraph P5 ["Phase 5: 多卡通信重叠、负载均衡与全链路审计 (L5.2-L5.4)"]
        S7["S7: 多卡系统装配与公平压测 (L5.2-L5.4)\n零跨DP锁步 + 词表切分规约 + 通信重叠\n多维负载路由/热专家均衡 + 端口/NUMA隔离 + PD决策"]
        G5{"G5 核验:\n真实权重公平对比(无Dummy路由偏斜)?\n多卡扩展效率 & 副本负载不均 <= 10%?\n满足目标 TTFT / TPOT / 吞吐 SLA?"}
        S7 --> G5
    end

    G5 -- "FAIL 负载不均/端口/通信税过高" --> S7
    G5 -- "PASS 进诊断收敛门禁" --> G6

    G6{"G6 闭环收敛门禁:\nWall-Clock 达 L0 T_SOL 效率阈值\n或进入边际收益递减?"}
    G6 -- "未收敛: 进入瓶颈诊断路由器" --> Diag["瓶颈根因路由 (msprof + 计时拆解)"]
    Diag -- "访存/量化未吃满" --> S2
    Diag -- "中间激活DRAM过多" --> S3
    Diag -- "单算子离T_op太远" --> S5
    Diag -- "Pad/Host/长尾占比高" --> S6
    Diag -- "通信/副本木桶占比高" --> S7
    G6 -- "收敛达标" --> Done(["输出: 最优引擎 + 06_e2e_audit_report.json"])
```

---

## 二、三大关键子图拆解

### 子图 A：`L0 ↔ L1 ↔ L3 ↔ L2` 内层物理协同闭环

```mermaid
flowchart LR
    L0_Base["L0.1/L0.2 底座\nT_op 3段Tile流水线\n2级内存 DRAM <-> SRAM"]

    L1_Node["L1 精度与布局\n- 模块混合精度\n- 离线权重预排布\n- 注入 Quant/Dequant 节点"]

    L3_Node["L3 周期环形图搜索\n- 硬屏障切分 4~5 短链\n- Layer[L].Tail -> Layer[L+1].Head\n- UB/L1容量 + 凸性剪枝\n- 输出最优划分 P* 与 Q_DRAM_ref"]

    L2_Node["L2 微架构实现\n- L2.1 1:2 AIC-AIV / MIX_AIC_1_2\n- L2.2 场景访存模式特化\n- L2.3 N_buf(2/3/4) 与 Tile 联合寻优\n- L2.4 Tile级与算子间同步信号"]

    PMU_Check["msprof 实测对账\n- sys-hardware-mem 真实DRAM流量\n- L2Cache 命中率\n- PipeUtilization AIC/AIV 占比"]

    L0_Base --> L1_Node
    L1_Node -- "量化+算子联合入图" --> L3_Node
    L0_Base -- "SRAM边界与T_op估价" --> L3_Node
    L3_Node -- "只为入选融合子图写Kernel" --> L2_Node
    L2_Node --> PMU_Check
    PMU_Check -- "实测DRAM > Q_DRAM_ref 反馈重融合" --> L3_Node
    PMU_Check -- "Pipe利用率低 反馈调Tile/N_buf" --> L2_Node
```

### 子图 B：`L4` 变长分布算子选型、主动整形与场景路由子图

```mermaid
flowchart TD
    InDist["输入: 真实变长分布 P(B, S_q, S_kv) + 场景标签"] --> Split

    Split{"按对序列长度 S 的敏感性拆分"}
    Split -- "Token-wise 算子\n(GEMM / Norm / RoPE / MoE)" --> Fold["Ragged / Unpadded 展平为 1D 总Token数 T\n调度侧 Chunked Token-Budget 主动整形为规则形状"]
    Split -- "Sequence-sensitive 算子\n(Prefill FA / Decode PagedAttn)" --> Hide["算子内部消化变长:\n1. cu_seqlens / seq_lens 设备侧指针化\n2. 细粒度 Q-Tile / Split-KV 多核均衡\n3. op_host 轻量动态 Tiling"]

    Fold --> Regret
    Hide --> Regret

    Regret["分布加权 Expected Regret 寻优 (L4.2)\n从候选池选出 m<=4 个最优算子变体 K'\n联合求解静态桶 B*(<=G_max) 与每桶绑定变体 k(b)"]

    Regret --> Scen{"场景路由 (L4.4)"}
    Scen -- "场景一: 低并发/少卡\n(Memory+Launch Bound)" --> S_Low["密小桶[1,2,4,8] + 全图Multi-Step异步\n直通Prefill + L0算力富余触发投机解码/MTP"]
    Scen -- "场景二: 企业级中高并发\n(TTFT + ITL 双SLA)" --> S_Ent["Continuous Batching + Token-Budget Chunked Prefill\n按单副本 B_local DP最优分桶 + Ragged Prefill"]
    Scen -- "场景三: 后训练 RL Rollout\n(共享前缀 + 长尾 + 热更新)" --> S_RL["Shared-Prefix KV Clone + 衰减密小桶\n桶边界 O(1) Slot Compaction\n图内词表采样 + In-Place Weight Refit"]
    Scen -- "场景四: 超长上下文\n(KV 带宽与显存主导)" --> S_Long["Paged KV + KV-C8 量化\nSplit-KV FlashDecoding\n长前缀持久化 + Swap/Recompute 择优"]
```

### 子图 C：闭环瓶颈诊断路由器（`msprof` + 端到端计时 → 精确回退定位）

```mermaid
flowchart TD
    Measure["采集端到端剖析数据\nWall-Clock拆解 + msprof(DRAM/L2/Pipe) + PadWaste + 副本时间线"] --> Q1

    Q1{"1. 跨卡同步 / 通信 / 副本空转\n占比 > 15% ?"}
    Q1 -- "YES: 慢链路TP/EP或DP锁步" --> Fix_L5a["回退 S1/S7 (L5.1-L5.2)\n收缩TP至单HCCS岛 / 去跨DP锁步 / 开Ping-Pong重叠"]
    Q1 -- "YES: 副本忙闲极度不均或热专家倾斜" --> Fix_L5b["回退 S7 (L5.3)\n多维负载路由 / LPT分配 / Prefix亲和 / 热专家均衡"]
    Q1 -- "NO" --> Q2

    Q2{"2. Host Launch 气泡 > 10%\n或 PadWaste > 15%\n或 尾部Straggler > 15% ?"}
    Q2 -- "YES" --> Fix_L4["回退 S6 (L4.1-L4.3)\n补全ACLGraph去D2H同步 / 重跑DP分桶\n启用桶边界Slot Compaction / Prefix Clone"]
    Q2 -- "NO" --> Q3

    Q3{"3. 实测 DRAM 流量 Q_actual\n> 1.15 * Q_DRAM_ref ?"}
    Q3 -- "YES: 存在多余中间激活回写或权重重读" --> Fix_L3["回退 S3 (L3)\n检查未融合边界(含跨层尾头边界)\n修正SRAM溢出导致的二次落盘"]
    Q3 -- "NO" --> Q4

    Q4{"4. DRAM流量已贴近理论值\n但有效带宽利用率 < 75%\n或 Compute-Bound 算力利用率 < 65% ?"}
    Q4 -- "YES: 单算子微架构未打满硬件" --> Fix_L2["回退 S5 (L2)\n优化Tile/N_buf(2/3/4) / 改1:2 CV-Mix流水\n解决24/48核Wave不均 / 修复过紧同步屏障"]
    Q4 -- "NO" --> Q5

    Q5{"5. 已贴近当前精度下的 L0 T_SOL\n(>75%-85% 有效硬件利用率)\n但仍未满足业务 SLA ?"}
    Q5 -- "YES: 必须降低理论 T_SOL 本身" --> Fix_L1["回退 S2/S6 (L1 / 算法层)\n启用更低位宽量化(W8A8/W4A8/KV-C8)\n或低并发开启投机解码(MTP) / 多卡扩带宽(L5)"]
    Q5 -- "NO (已达SLA且贴近SOL)" --> Converged(["G6 PASS: 优化收敛，生成最终审计报告"])
```

### 子图 D：投机解码开关（`off | auto | on`）与开启后的 `L0 → L5` 级联再优化图

投机解码并非无条件正优化：在 **Dense 低并发**下验证几乎免费，但在 **稀疏 MoE 低接受率**（并行验证 $K+1$ 个 Token 导致活跃唯一专家数 $E_{\text{active}}$ 暴涨）或 **高并发 Compute-Bound** 下可能产生负加速。框架将其建模为 **L0 物理准入开关 + 全栈部署级联再优化**：

```mermaid
flowchart TD
    SD_In["投机解码开关 (mode = off | auto | on)\n输入: draft_source(mtp/eagle/draft_model/ngram) + 接受率 alpha + 模型(Dense/MoE) + (B, S_kv)"] --> SD_Check

    SD_Check{"L0.1/L0.2/L0.3 定量收益准入:\nSpeedup_SD(B, K*) >= 1.10\n且 Extra_HBM <= KV_Avail ?"}

    SD_Check -- "NO (MoE专家膨胀 / Compute-Bound / 显存不足)" --> SD_Off["自动置 OFF (若强制 on 则 G4 FAIL)\n保持常规 [B, 1] Decode 部署"]
    SD_Check -- "YES (锁定最优 K* 与受益并发上限 B_sd_max)" --> SD_On["激活投机解码: 单步有效Token跃迁 T_eff = B*(K*+1)"]

    SD_On --> C_L01["L0.3/L1 再优化:\n扣除草稿权重+K*前瞻KV显存\n允许Draft模型激进INT8/INT4量化(Target无损校正)"]
    SD_On --> C_L2["L2 算子再优化:\nDecode Attn -> Multi-Query/Tree-Mask Verify Attn (单次KV扫描)\nMoE按 T_eff 重判拐点(可能由GEMV晋升GroupedGEMM)\n词表切分图内拒绝采样"]
    SD_On --> C_L3["L3 融合重搜:\n以 T_eff=B*(K*+1) 重跑周期环形图融合\n校验UB/L1不溢出, 收获(K*+1)x激活减流"]
    SD_On --> C_L4["L4 执行图与KV治理再优化:\n固定K*捕获Verify静态图 [B, K*+1]\n分桶自适应退避: B<=B_sd_max走投机, B>B_sd_max无缝切回[B,1]\nKV池支持 O(1) 拒绝指针回滚"]
    SD_On --> C_L5["L5 多卡部署再优化:\n小Draft模型在TP>1节点上优先单卡复制(TP_draft=1 零AllReduce)\nTarget AllReduce alpha均摊至tau个Token\nDP改为动态活跃Token均衡路由"]
```

**准入物理公式（含 Dense vs MoE 专家膨胀模型）**：
$$\text{Speedup}_{\text{SD}}(B, K) = \frac{\tau(K)\cdot T_{\text{verify}}(B, 1)}{T_{\text{draft}}(B, K) + T_{\text{verify}}(B, K+1)} \ge 1.10, \quad \tau(K) = \frac{1-\alpha^{K+1}}{1-\alpha}$$

### 子图 E：架构保真主流技术注册表（`S1b` 全量决策矩阵与依赖/互斥求解）

> **模型语义与架构不变铁律（Exact-Architecture Invariant）**：注册表**仅收录不更改原模型架构与计算语义**的系统、硬件、精确复用、分页、融合、精确数学恒等变换、无损拒绝采样投机与门禁量化技术；任何篡改模型架构或近似丢弃注意力的技术（如 Sparse Attention / Token Eviction / Pruning / Layer Skipping）在注册阶段即被硬拦截。

所有 25 项已验证主流技术按 `L0` **6 条物理杠杆轴** 统一声明为 `TechniqueCard` 插件，经由关系图求解器（`REQUIRES / CONFLICTS / SYNERGIZES`）输出 `01b_technique_matrix.json`（每项必须明确标注 `ADOPTED`、`REJECTED` 或 `BLOCKED`，`G1` 核验 100% 覆盖且零冲突）：
- **PagedAttention + 910B2C `block_size` 自动寻优**：平衡外部碎片、内部半块碎片、Radix 前缀对齐损失与昇腾 MTE2 突发搬运效率（`16 → 64/128`）；
- **Prefill Radix Tree 自动决策**：检测 $h_{\text{prefix}} \ge 15\%$ 且热工作集 $\le 60\% M_{\text{KV\_avail}}$（防 LRU 抖动）时自动激活，并自动拉起 `PagedAttention`（`REQUIRES`）、非对称 Paged Prefill Attention（`L2`）、LPM 调度（`L4.2`）与 `Radix-Aware` 多维 DP 亲和路由（`SYNERGIZES`，防止多副本命中率除以 `DP`）；
- **未来新技术热插拔**：新验证的系统优化只需新增一张 `TechniqueCard(..., modifies_model_architecture=False)`，核心图求解与门禁流程零修改。

---

## 三、核心数学公式与约束定义

### `L0.1` 零拟合参数单算子 3 段 Tile 流水线模型
对任意算子（单算子或融合算子）$v$，在 Tile 切分数 $K_{\text{tile}}$ 下的理想下界耗时：
$$T_{\text{op}}(v,\mathbf{t})=\max(T_{\text{mem}},T_{\text{cube}},T_{\text{vec}})+\frac{T_{\text{mem}}+T_{\text{cube}}+T_{\text{vec}}-\max(T_{\text{mem}},T_{\text{cube}},T_{\text{vec}})}{K_{\text{tile}}}$$
- 当 $K_{\text{tile}}=1$ 时退化为三者串行之和；当 $K_{\text{tile}}\to\infty$ 时收敛至纯 $\max(T_{\text{mem}},T_{\text{cube}},T_{\text{vec}})$。
- 算子间理想流水线上界：$T_{\text{SOL}}^{\text{pipe}}=\max\!\left(\sum T_{\text{cube}},\;\sum T_{\text{vec}},\;\sum T_{\text{mem}}\right)$；串行参考界：$T_{\text{SOL}}^{\text{serial}}=\sum_v T_{\text{op}}(v,\mathbf{t}_v)$。

### `L0.2` 两级内存流量模型（`DRAM ↔ 片上 SRAM`）
- 硬件片上 SRAM 容量约束（UB 192KB / L1 512KB）界定合法 Tile $\mathbf{t}$、多缓冲级数 $N_{\text{buf}}\in\{2,3,4\}$ 及合法融合划分 $\mathcal{P}$：
  $$N_{\text{buf}}\cdot\text{SingleTileBytes}(\mathbf{t}) \le \alpha\cdot C_{\text{SRAM}}$$
- 整网参考 DRAM 流量 $Q_{\text{DRAM}}^{\text{ref}}(\mathcal{P}, \mathbf{T})$ 作为 Agent 优化的物理锚点；910B2C 192MB L2 Cache 命中率仅在 `msprof --sys-hardware-mem=on` 实测对账阶段作为经验补偿解释，不引入拟合参数。

### `L0.4` 多卡互联 $\alpha$-$\beta$ 通信模型
$$T_{\text{link}}(M) = \alpha_{\text{link}} + \frac{M}{BW_{\text{link}}}$$
当 `TP = PP = EP = 1` 时通信耗时恒为 `0 ms`；跨 `SYS/PHB/RoCE` 严禁部署 `TP AllReduce` 或 `EP All-to-All`。

### `L3` 周期环形图融合寻优
将 `Layer[L].Tail` 连回绕边至 `Layer[L+1].Head`，按硬屏障（`Attention`、`TP AllReduce`、`MoE Routing`）切分为 3~5 个独立短链；经 SRAM 与凸性剪枝后（通常 ~50–120 个合法子图），以动态规划求全局最优划分 $\mathcal{P}^*$，联合最小化 $Q_{\text{DRAM}}(\mathcal{P})$ 与 $T_{\text{SOL}}(\mathcal{P})$ 并校核峰值激活显存 $M_{\text{peak\_act}}$ 下降。

### `L4.2` 变长分布 Expected Regret 算子筛选与联合分桶
1. 选出至多 $m$ 个核心算子变体 $\mathcal{K}' \subseteq \mathcal{K}$：
   $$\min_{|\mathcal{K}'|\le m}\;\mathbb{E}_{\mathbf{x}\sim P}\!\left[\min_{k\in\mathcal{K}'}T(k,\mathbf{x}) - \min_{k\in\mathcal{K}}T(k,\mathbf{x})\right]$$
2. 受硬件静态图上限 $G_{\max}$（如 7）约束，联合求解最优桶集合 $\mathcal{B}^*$ 与每桶绑定的最优算子变体 $k(b)$（强制包含拐点 $B_{\text{cross}}$）：
   $$\min_{\substack{|\mathcal{B}|\le G_{\max} \\ k:\,\mathcal{B}\to\mathcal{K}'}}\;\mathbb{E}_{(B,\mathbf{S})\sim P}\!\left[T\!\left(k(\lceil B\rceil_{\mathcal{B}}),\;\lceil B\rceil_{\mathcal{B}},\;\mathbf{S}\right)\right]$$

---

## 四、跨节点状态总线与硬门禁速查表

| 阶段 | 状态文件 | 门禁 | 关键硬核验项 | FAIL 回退目标 |
| :---: | :--- | :---: | :--- | :---: |
| `S0` | `00_hw_profile.json` | `G0` | HBM 带宽校准、HCCS 岛拓扑完整、单卡容量边界无误 | `S0` |
| `S1–S2` | `01_parallel_plan.json`, `02_precision_dag.json` | `G1` | 显存 $\le 92\%$、零跨慢链 TP/EP、真实权重/无 Shape 断崖、精度预检通过 | `S1` / `S2` |
| `S3` | `03_fusion_plan.json` | `G2` | $Q_{\text{DRAM}}^{\text{ref}}$ 严格下降、SRAM/无环合规、峰值激活显存受控 | `S2` / `S3` |
| `S4–S5` | `04_kernel_bench.json` | `G3` | 单算子 CosSim/L2 达标、超核数/多轮压测 0 竞态、击败厂商库、Zero-D2H-Sync | `S5` |
| `S6` | `05_runtime_config.json` | `G4` | 48 层 3 级精度校验通过、图数 $\le G_{\max}$、`PadWaste <= 15%`、Host 气泡 $\le 10\%$ | `S5` / `S6` |
| `S7` | `06_e2e_audit_report.json` | `G5` / `G6` | 真实权重公平对比、副本负载不均 $\le 10\%$、SLA 达成且贴近 `L0` SOL 或走诊断路由 | 诊断路由器 |
