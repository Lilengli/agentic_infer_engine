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
        S0["S0: 硬件探测与二层内存/流水线/L0.5资源预算建模\nL0.1 算力流水 + L0.2 DRAM-SRAM + L0.3 容量 + L0.4 拓扑\nL0.5 实测运行时Stream(aclrtGetStreamAvailableNum)与图显存预算"]
        G0{"G0 核验:\n硬件参数实测校准?\n拓扑岛与显存边界无误?"}
        S0 --> G0
    end

    G0 -- "FAIL: 补测微基准/重扫topo" --> S0
    G0 -- "PASS (00_hw_profile.json)" --> S1

    subgraph P1 ["Phase 1: 并行骨架、技术矩阵与精度耦合规划 (L5.1 + S1b + L1 <-> L0)"]
        S1["S1: 拓扑岛并行骨架与容量硬核验 (L5.1 + L0.3/0.4)\n先解析用户硬约束(--lossless-only / target_B@max_S)\n过滤后端不支持拓扑 -> DP优先 > 岛内TP > 按需EP > PP"]
        S1b["S1b: 25项架构保真技术矩阵与后端能力核验 (01b_technique_matrix.json)\n区分 推荐 / 后端支持 / 已启用 / 已实测"]
        S2["S2: 精度方案与离线权重布局 (L1.1-L1.4)\n模块级混合精度 + 厂商Shape断崖扫描 + 权重预排布"]
        S2_FB["S2b: 写回 L0 计算图\n注入 AllReduce屏障 + Quant/Dequant节点\n重算理论 T_SOL 与整数级 Q_DRAM_bytes"]
        G1{"G1 核验:\n显存<=92% & max_B>=target_B & 无跨慢链?\n无损约束一致 & 实测发布模式已过真实权重预检?"}
        S1 --> S1b --> S2 --> S2_FB --> G1
    end

    G1 -- "FAIL 显存超限或慢链" --> S1
    G1 -- "FAIL 精度/约束冲突或Shape断崖" --> S2
    G1 -- "PASS (01_parallel_plan + 01b_matrix + 02_precision_dag)" --> S3

    subgraph P2 ["Phase 2: 全局图融合搜索 (L3)"]
        S3["S3: 多分支周期环形图 Order-Ideal 精确 DP (L3.1-L3.4)\nLayer[L].Tail -> Layer[L+1].Head 周期边(含无屏障循环切点)\n多GEMM/n_split/SRAM/2层凸性剪枝 + 延迟优先字典序DP"]
        G2{"G2 核验:\n总DRAM字节严格下降 & 无环?\n子图满足 UB/L1 容量 & 峰值激活受控?"}
        S3 --> G2
    end

    G2 -- "FAIL 容不下或无收益: 调整量化/粒度" --> S2
    G2 -- "PASS (03_fusion_plan.json)" --> S4

    subgraph P3 ["Phase 3: 变长形态选型、实机微架构实现与标定 (L4.2a + L2)"]
        S4["S4: 变长分布算子形态筛选与可执行计划编译 (L4.2 + plan_dispatch)\n求 Expected Regret 最小变体 + 绑定可执行后端核"]
        S5["S5: Ascend C 微架构实现与实机微基准标定 (L2.1-L2.4)\n纯AIC/纯AIV/1:2 CV-Mix + N级多缓冲 + 24/48核波次均衡\nTile/跨核同步卫生 + Zero-D2H-Sync + 真实910B2C计时/精度"]
        G3{"G3 实机核验收:\n单算子数值(非人为放大)达标?\n多轮超核数压测 0 竞态?\n实机 ACLGraph 耗时入库 04_kernel_bench.json?"}
        S4 --> S5 --> G3
    end

    G3 -- "FAIL 精度/竞态/慢于基线: 调Tile/N_buf/同步" --> S5
    G3 -- "PASS (04_kernel_bench.json)" --> S6

    subgraph P4 ["Phase 4: 计划驱动运行时装配与真机验证 (L4 + plan_dispatch)"]
        S6["S6: 计划驱动执行图与场景运行时 (L4.1-L4.4 + plan.json)\nExecutionPlan 驱动 ACLGraph 捕图(受L0.5 Stream与图显存双约束) & 逐桶变体分派\n两阶段硬件延迟DP分桶(离线L0非线性->实测L_meas) + SLA最小锚点 + KV治理"]
        G4{"G4 核验 (区分离线规划 vs --strict-live 发布):\n上游 G3 已过 & 真实权重全词表/近似平局精度达标?\nDispatchAuditLog 与设备 Trace 对账一致?\n零图捕获同步报错 & LatPadTax<=10% (PadWaste仅诊断) & Host<=10%?"}
        S6 --> G4
    end

    G4 -- "FAIL 端到端精度漂移或核回退" --> S5
    G4 -- "FAIL LatPadTax过高/图溢出/未实测" --> S6
    G4 -- "PASS (05_runtime_config.json + execution_plan.json)" --> S7

    subgraph P5 ["Phase 5: 实机端到端优化、多卡压测与闭环审计 (L5.2-L5.4)"]
        S7["S7: 实机多卡压测、PMU 整数口径对账与公平审计 (L5.2-L5.4)\n同权重/同输入/同口径离线+在线基线对照\n采集 msprof(整数bytes+同统计范围) + 保留形状/独立轨迹回放"]
        G5{"G5 实机门禁:\n06报告非空 & 真实权重同协议公平对比?\n副本不均<=10% & TTFT/TPOT/吞吐SLA全达标?"}
        S7 --> G5
    end

    G5 -- "FAIL 负载不均/端口/通信税/SLA未达" --> S7
    G5 -- "PASS 进诊断收敛门禁" --> G6

    G6{"G6 闭环收敛与发布门禁:\n上游 G5 PASS & 遥测完整非空\n贴近 L0 参照上限或进入边际递减?"}
    G6 -- "未收敛: 进入同口径瓶颈诊断路由" --> Diag["瓶颈根因路由 (整数bytes同范围PMU + 计时拆解)"]
    Diag -- "需降理论下界" --> S2
    Diag -- "实测DRAM同范围>1.15x" --> S3
    Diag -- "单核/局部序列效率低" --> S5
    Diag -- "Pad/Host/长尾/桶偏差高" --> S6
    Diag -- "通信/副本木桶占比高" --> S7
    G6 -- "G0-G6 全项实测 PASS" --> Done(["发布交付: 锁版引擎 + plan.json + 06_e2e_audit_report.json"])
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

    Regret["两阶段分布加权寻优 (L4.2)\n1. Expected Regret 选出 m<=4 个核心算子变体 K'\n2. 硬件延迟DP(离线L0非线性 -> 实测L_meas)在SLA最小锚点下\n最小化 LatPadTax=(E[L(R(B))]-E[L(B)])/E[L(B)] (允许平缓区主动过填充)"]

    Regret --> Scen{"场景路由 (L4.4)"}
    Scen -- "场景一: 低并发/少卡\n(Memory+Launch Bound)" --> S_Low["SLA锚点[1] + 延迟DP自由布桶 + 全图异步\n直通Prefill + L0算力富余触发投机解码/MTP"]
    Scen -- "场景二: 企业级中高并发\n(TTFT + ITL 双SLA)" --> S_Ent["Continuous Batching + Token-Budget Chunked Prefill\n实测延迟DP(跳过平缓区,加密陡坡高并发桶) + Ragged Prefill"]
    Scen -- "场景三: 后训练 RL Rollout\n(共享前缀 + 长尾 + 热更新)" --> S_RL["Shared-Prefix KV Clone + 衰减延迟DP分桶\n桶边界 O(1) Slot Compaction\n图内词表采样 + In-Place Weight Refit"]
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

    Q2{"2. Host Launch 气泡 > 10%\n或 LatPadTax > 10%\n或 尾部Straggler > 15% ?"}
    Q2 -- "YES" --> Fix_L4["回退 S6 (L4.1-L4.3)\n补全ACLGraph去D2H同步 / 用实测L_meas(B)重跑Stage-2延迟DP(SLA最小锚点)\n启用桶边界Slot Compaction / Prefix Clone"]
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

### `L0.1` 零拟合参数单算子 3 段 Tile 流水线模型与 `L1` 布局/分派耦合
对任意算子（单算子或融合算子）$v$，在 Tile 切分数 $K_{\text{tile}}$ 与布局 DMA 突发带宽效率 $\eta_{\text{layout}}$（`[E,N,K]` 突发连续为 $1.0$，`[E,K,N]` 跨步访存为 $\eta_{\text{kn}}\approx 0.90$，**不改变 $Q_{\text{DRAM}}$ 字节数**，仅刻画有效带宽 $BW_{\text{eff}}=\eta_{\text{layout}}\cdot BW_{\text{HBM}}$）下的理想下界耗时：
$$T_{\text{op}}(v,\mathbf{t})=\max(T_{\text{mem}},T_{\text{cube}},T_{\text{vec}})+\frac{T_{\text{mem}}+T_{\text{cube}}+T_{\text{vec}}-\max(T_{\text{mem}},T_{\text{cube}},T_{\text{vec}})}{K_{\text{tile}}}+t_{\text{meta}}$$
- 当 $K_{\text{tile}}=1$ 时退化为三者串行之和；当 $K_{\text{tile}}\to\infty$ 时收敛至纯 $\max(T_{\text{mem}},T_{\text{cube}},T_{\text{vec}})$。
- **MoE 路由分派物理拐点（`Indexed` vs `Compact`）**：`Indexed` 逐 $(B\cdot K)$ 对独立读权重（零分组开销），`Compact` 支付固定分组开销 $t_{\text{group}}$ 将权重读去重为 $\mathbb{E}[\text{UniqE}(B)]$。当去重节省的 HBM 耗时大于 $t_{\text{group}}$ 时自动切换：
  $$\frac{(B\cdot K - \mathbb{E}[\text{UniqE}(B)])\cdot W_{\text{expert}}}{\eta_{\text{layout}}\cdot BW_{\text{HBM}}} > t_{\text{group}}$$
  （910B2C W8A8 `[E,N,K]` 实测与模型一致给出拐点 $B_{\text{cross}}=3$：$B\in\{1,2\}$ 走 `Indexed`， $B\ge 3$ 走 `Compact`。）
- 算子间理想流水线上界：$T_{\text{SOL}}^{\text{pipe}}=\max\!\left(\sum T_{\text{cube}},\;\sum T_{\text{vec}},\;\sum T_{\text{mem}}\right)$；串行参考界：$T_{\text{SOL}}^{\text{serial}}=\sum_v T_{\text{op}}(v,\mathbf{t}_v)$。

### `L0.2` 两级内存流量模型（`DRAM ↔ 片上 SRAM`）
- 硬件片上 SRAM 容量约束（UB 192KB / L1 512KB）界定合法 Tile $\mathbf{t}$、多缓冲级数 $N_{\text{buf}}\in\{2,3,4\}$ 及合法融合划分 $\mathcal{P}$：
  $$N_{\text{buf}}\cdot\text{SingleTileBytes}(\mathbf{t}) \le \alpha\cdot C_{\text{SRAM}}$$
- 整网参考 DRAM 流量 $Q_{\text{DRAM}}^{\text{ref}}(\mathcal{P}, \mathbf{T})$ 作为 Agent 优化的物理锚点；910B2C 192MB L2 Cache 命中率仅在 `msprof --sys-hardware-mem=on` 实测对账阶段作为经验补偿解释，不引入拟合参数。

### `L0.4` 多卡互联 $\alpha$-$\beta$ 通信模型
$$T_{\text{link}}(M) = \alpha_{\text{link}} + \frac{M}{BW_{\text{link}}}$$
当 `TP = PP = EP = 1` 时通信耗时恒为 `0 ms`；跨 `SYS/PHB/RoCE` 严禁部署 `TP AllReduce` 或 `EP All-to-All`。

### `L3` 多分支周期环形图 Order-Ideal 精确融合寻优
将 `Layer[L].Tail` 连回绕边至 `Layer[L+1].Head`，在真实多分支张量超边 DAG 上按硬屏障切段（无屏障周期环枚举全部循环切点），经弱连通、2 层展开凸性、多 GEMM/`n_split` 统一归约规则与 SRAM 容量剪枝后，在 Order-Ideal 格上以精确 DP 求解字典序最小目标 `(sum(T_op + t_launch), sum(Q_DRAM_fused), num_kernels)`；峰值激活显存作为另行核验指标，底层统一存整数字节与统计范围（`transformer_layers_only` vs `full_step`）供 PMU 精确对账。

### `L4.2` 变长分布 Expected Regret 算子筛选与双资源约束两阶段硬件延迟 DP 分桶
1. 选出至多 $m$ 个核心算子变体 $\mathcal{K}' \subseteq \mathcal{K}$：
   $$\min_{|\mathcal{K}'|\le m}\;\mathbb{E}_{\mathbf{x}\sim P}\!\left[\min_{k\in\mathcal{K}'}T(k,\mathbf{x}) - \min_{k\in\mathcal{K}}T(k,\mathbf{x})\right]$$
2. **L0.5 运行时双资源约束 + 两阶段硬件延迟 DP 与 `LatPadTax` 目标**：
   不再将 `7` 写死为昇腾 910B2C 硬件常量，而是由 `L0.5` 运行时动态探测剩余 Stream（`aclrtGetStreamAvailableNum`）与每张静态图的 HBM 显存增量 $M_{\text{graph}}(b)$（未做真机探测前，`7` 仅作为保守实验回退预算 `conservative_unprobed_fallback`）。在 **SLA 最小锚点**（默认 `[1]` 与 $B_{\max}$）约束下，采用 **2D Pareto-Frontier 精确 DP** 联合求解最优桶集合 $\mathcal{B}^*$ 与每桶绑定变体 $k(b)$（Stage-1 离线使用 `L0` 非线性曲线 $\hat{L}(B, S)$，Stage-2 实机标定后代入芯片实测延迟表 $L_{\text{meas}}(B)$）：
   $$\begin{aligned}
   \min_{\mathcal{B}^*}\quad & \mathbb{E}_{B\sim P}\!\left[L(R_{\mathcal{B}^*}(B))\right] \\
   \text{s.t.}\quad & S_{\text{used}}(\mathcal{B}^*) \le S_{\text{available}} \\
                    & M_{\text{graph}}(\mathcal{B}^*) \le M_{\text{available}}
   \end{aligned}, \qquad \text{LatPadTax} = \frac{\mathbb{E}[L(R_{\mathcal{B}^*}(B))] - \mathbb{E}[L(B)]}{\mathbb{E}[L(B)]} \le 10\%$$
   - **实证原理（Ascend 910B2C Exp B）**：MoE 单步延迟 $L(B)$ 在中低并发区呈次线性平缓平台、高并发区呈陡峭上升；最小化 `LatPadTax` 会**主动跨过平缓区过填充**（即使 Token PadWaste 升至 $26.5\%$），将稀缺的静态图名额集中加密到高斜率区间，端到端吞吐反超 Padding-Only DP **`+4.3%`**。因此 `Token PadWaste` 仅作为诊断参考，`LatPadTax` 才是 `G4/G6` 的硬门禁。
   - 求解结果连同每桶绑定变体 $k(b)$ 统一编译为 `ExecutionPlan`，经 `plan_dispatch.py` 驱动实机分派与 `DispatchAuditLog` 核验。

---

## 四、跨节点状态总线与硬门禁速查表（区分离线规划 vs `--strict-live` 发布验收）

> **验收分级铁律**：离线演示（`run-demo`）仅校验结构合法性与离线规划一致性，未实测项必须标为 `PENDING_LIVE_RUN` / `NOT_RUN`；真正发布验收必须通过 **`--strict-live`**（要求 `G0` 实机探测、`G1` 实测质量、`G3` 实机核压测、`G4` 上游 G3+实测端到端精度与 `DispatchAuditLog`、`G5` 非空公平压测含吞吐 SLA、`G6` 上游 G5+同口径整数字节 PMU 收敛全部 PASS）。

| 阶段 | 状态文件 | 门禁 | 关键硬核验项 | FAIL 回退目标 |
| :---: | :--- | :---: | :--- | :---: |
| `S0` | `00_hw_profile.json` | `G0` | HBM 带宽/拓扑解析；`--live-npu` 或 `--strict-live` 下禁止静默回退预设 | `S0` |
| `S1–S2` | `01_parallel_plan`, `01b_matrix`, `02_precision_dag` | `G1` | 显存 $\le 92\%$ & `max_B >= target_batch_local`、零跨慢链、`--lossless-only` 无冲突、无 Shape 断崖 | `S1` / `S2` |
| `S3` | `03_fusion_plan.json` | `G2` | 整数字节 `Q_DRAM` 严格下降、2 层凸性/多 GEMM/`n_split`/SRAM 合规 | `S2` / `S3` |
| `S4–S5` | `04_kernel_bench.json` | `G3` | 未人为放大随机权重的精确核校验、超核数多轮 0 竞态、实机 ACLGraph 耗时入库、Zero-D2H-Sync | `S5` |
| `S6` | `05_runtime_config.json` + `execution_plan.json` | `G4` | 满足 `L0.5` 双资源预算（$S_{\text{used}}\le S_{\text{avail}}$ & $M_{\text{graph}}\le M_{\text{avail}}$）、投机加速 $\ge 1.10\times$、`LatPadTax <= 10%`（`PadWaste` 仅诊断）、`Host <= 10%`；`--strict-live` 要求 G3 PASS + 真实权重全词表/近似平局精度 + `DispatchAuditLog` | `S5` / `S6` |
| `S7` | `06_e2e_audit_report.json` | `G5` / `G6` | 报告非空、真实权重同口径对比、负载不均 $\le 10\%$、TTFT/TPOT/吞吐 SLA 达标、`G5 PASS` + 同范围整数字节 PMU 收敛 | `S7` / 诊断路由器 |
