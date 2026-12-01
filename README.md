# InferEvo

**Agent 驱动的自主演进式 LLM 推理架构仿真与探索系统**
(Agent-driven Self-Evolving LLM Inference Architecture Explorer)

InferEvo 在没有真实 GPU 集群的前提下，完全在仿真环境中对大规模 LLM 推理服务进行端到端建模，并由 Agent 自主完成：瓶颈分析 → 提出新机制 → 受控扩展仿真组件 → 独立验证 → 设计空间搜索 → 保留/淘汰机制，多轮迭代。目标不是给已有系统调参，而是探索尚未实现的推理架构，预测下一阶段 LLM Serving 的演进方向。

完整研究目标与约束见 [`RESEARCH_SPEC.md`](RESEARCH_SPEC.md)。

![architecture](docs/figures/autonomous_inference_architecture_detail.png)

## 核心思路

| 组件 | 职责 |
|---|---|
| [Simthesizer](https://github.com/casys-kaist/Simthesizer) | 系统级动态 DAG 与离散事件仿真：请求生命周期、调度/路由、动态 batch、KV Cache、PD 分离等 —— 决定**执行什么、何时执行** |
| RoofLang | 唯一的底层算子性能后端：计算图、硬件图、Tensor 布局与放置、计算/访存/通信成本、显存可行性 —— 决定**如何映射到硬件、耗时多少** |
| InferEvo（本仓库） | 研究层：控制器、机制管理、冻结评估器、独立验证、稠密反馈、知识库 —— 决定**分析什么、改什么、下一步探索什么** |

三级成本粒度：

| 级别 | 做法 | 精度 / 代价 | 用途 |
|---|---|---|---|
| **Tier-2** | RoofLang 细粒度计算图 + Simthesizer 全局 DES，每轮执行所有算子 | 最细，但很慢：128 GPU 上约 1 天 / 1200 请求，EP64 b512 每轮约 30 s。**已冻结**，不再新跑（D29） | 历史参考基准 |
| **Tier-3** | 系统层同 Tier-1；每种不同的轮次在算子级单独仿真一次，按轮次特征缓存，之后复用（[设计](docs/TIER3_DESIGN.md)） | 与 Tier-2 记录相比，8K/1K 稳态误差 ≤ 1.6 %；128 GPU 一次容量评估冷启动约 12 min，缓存命中约 2.6 min | 详细评估、确认最优解 |
| **Tier-1** | 由 Tier-2 拟合、经过留出集验证的线性 surrogate | 误差通常 1–2 %，单次查询约 3 µs | Agent 大规模搜索 |

每个结果都记录 `source_identity()` 与 `cost_model_version()`，并标注证据等级（见 `docs/DECISIONS.md` D11）。所有性能结论都是仿真预测（SIMULATED），**没有真实硬件验证**。

## 目录结构

| 目录 | 内容 |
|---|---|
| `adapters/` | 引擎接入：引擎位置与源码身份、bridge 导入、成本模型、Tier-1 surrogate、Tier-3 引擎与缓存、拓扑合法性检查、工作负载、稳态容量、全机进程数上限（`cores.py`） |
| `agent/` | 研究控制器（状态机 + ledger）、搜索策略、LLM policy |
| `mechanisms/` | 机制规格（`specs/`）、组件清单与影响分析、候选隔离（worktree）、生命周期记录（`lineage.jsonl`、`receipts/`） |
| `validation/` | 独立验证：带来源的硬件参数、模型一致性、数学参考实现、round bound、容量、校准 |
| `experiments/` | `EXXXX_*/run.py` 及按版本保存的结果（E0001–E0084）；`_optimize/` 存放搜索 ledger，`_tier3_cache/` 存放 Tier-3 轮次缓存 |
| `tools/` | 命令行入口 `optimize.py`、`simulate.py`；`ledger_view.py`（查看搜索 ledger）、`pareto_plot.py`（画 Pareto 前沿） |
| `tests/` | InferEvo 单元测试 |
| `docs/` | 架构、决策记录、进度、各阶段报告、成本模型变更记录（`docs/changes/`） |
| `engines/` | 运行时引擎 worktree（**不在仓库中**，见下文） |
| `references/` | 只读参考仓库克隆与论文笔记（**不在仓库中**） |

## 环境准备

仓库不包含 `engines/` 和 `references/`，它们已写入 `.gitignore`。运行前需要准备：

- `engines/simthesizer`：Simthesizer 的 `inferevo/phase1-base` 分支 worktree，需带 `.venv`（Python 环境）和编译好的 Rust 引擎。
- `engines/rooflang`：RoofLang 的 `inferevo/phase1-base` 分支 worktree。

所有 Python 都通过 `./ie.sh` 运行。它使用 `engines/simthesizer/.venv/bin/python`，可以用环境变量 `INFEREVO_PYTHON` 覆盖，并把仓库根目录加到 `PYTHONPATH`。

```bash
./ie.sh <script.py> [args]
./run_tests.sh            # InferEvo 单元测试
```

## 快速上手

### 自动搜索最优部署（Agent 接口）

给定 GPU 数量、硬件、输入/输出长度和 SLO，Agent 会在已验证的 Tier-1 surrogate 覆盖范围内搜索以下维度：P:D 比例、attention TP、prefill budget、每侧布局（PP1×EP16 / PP2×EP8 / PP4×EP4）、decode 实例宽度和 decode batch。

```bash
./optimize.sh --gpus 128 --isl 8192 --osl 1024               # 约 16 次评估（~5 分钟）
./optimize.sh --gpus 64 --isl 2000 --osl 500 --ttft-slo 2    # 其他负载 / SLO
./optimize.sh --gpus 128 --isl 8192 --osl 1024 --grid        # 穷举，用于核对
./optimize.sh --help
```

输出最优配置、tok/s/GPU 与 tok/s/user 的 Pareto 集合、搜索 ledger（存放在 `experiments/_optimize/`），以及一条可复现的 `./simulate.sh` 命令。

查看 ledger、画 Pareto 前沿：

```bash
./ie.sh tools/ledger_view.py experiments/_optimize/<ledger>.jsonl --sort cap
./ie.sh tools/pareto_plot.py out.png "Tier-3 search=<ledger1>" "Tier-1 search=<ledger2>"   # 输出 .html 则为交互页面
```

### 单次仿真（手动接口）

所有并行参数都要显式给出，并会做合法性检查（launcher/引擎规则、权重 + KV 显存）。每个实例的 GPU 数 = PP ×（attention TP × DP）= PP ×（MoE EP × ETP）。

```bash
./simulate.sh --p 7 --d 1 --tp 4 --ep 16 --p-budget 2048 --rate 2.1     # 112 + 16 = 128 GPUs
./simulate.sh --p 2 --d 2 --p-tp 8 --p-dp 2 --d-tp 8 --d-dp 2 --rate .5  # 64 GPUs, TP8 x DP2
./simulate.sh --p 6 --d 2 --capacity                                     # 128 GPUs：求 SLO 下最大速率
./simulate.sh --p 1 --d 1 --ep 8 --pp 2 --requests 1 --tier 2            # 没有 Tier-1 surrogate 的布局用 Tier-2
./simulate.sh --help
```

`--tp/--ep/--etp/--pp` 同时作用于两侧，`--p-*` / `--d-*` 只作用于其中一侧。还支持：`--workload agent`（闭环 coding session 负载）、`--kv-retention`、`--p-moe-chunks` 等机制开关。

### 机制生命周期

```bash
./ie.sh -m mechanisms.manage plan|new|check|evaluate|replay|promote|reject|status <ID>
./ie.sh -m mechanisms.registry show|impact|stats
```

机制规格放在 `mechanisms/specs/<ID>.toml`，候选在 `mechanisms/candidates/` 下以 worktree 形式隔离开发，每一步的验证凭据写入 `mechanisms/receipts/`。

## 当前进展

研究对象是 Kimi-K3（MoE，MLA + KDA 混合注意力），默认按官方精度建模；硬件为 H200 / B300，所有部署测试都在 128 GPU 上进行。Phase 0–6 已全部完成，总结见 [`docs/FINAL_REPORT.md`](docs/FINAL_REPORT.md)。

| 阶段 | 内容 | 主要结果 |
|---|---|---|
| Phase 0 | 现有系统与参考仓库源码审计 | 完成技术来源映射与可行性分析（[REFERENCE_ANALYSIS](docs/REFERENCE_ANALYSIS.md)） |
| Phase 1 | 可信成本模型与模型基线 | 模型结构与精度对齐官方；硬件参数都有出处（[报告](docs/PHASE1_REPORT.md)） |
| Phase 2 | 通用化联合执行、Tier-1 成本查询、Agent 负载 | Tier-1 与 Tier-2 误差在 1–4 % 以内（[报告](docs/PHASE2_REPORT.md)） |
| Phase 3 | 稠密反馈与自主配置搜索 | 在 5 个场景中，瓶颈诊断都与反事实敏感性一致；做了反馈粒度消融（[报告](docs/PHASE3_REPORT.md)） |
| Phase 4 | 受控机制扩展 | 搭建组件清单、影响闭包和机制生命周期，4 个机制晋升（[报告](docs/PHASE4_REPORT.md)） |
| Phase 5 | 开放式跨层架构探索 | 采纳 wide-EP decode；否决异构 P/D；筛除 AFD（[报告](docs/PHASE5_REPORT.md)） |
| Phase 6 | 跨硬件预测与迁移 | 两种硬件分别得到最优解；做了机制迁移与未来硬件参数化分析（[报告](docs/PHASE6_REPORT.md)） |

### 容量演进

条件：128 GPU，8K/1K，SLO 为 TTFT 5 s / TPOT 50 ms，600 s 探测，Tier-1。

| 阶段 | H200 (req/s) | B300 (req/s) |
|---|---|---|
| Phase 3 结束（无新机制） | 9.9 | — |
| Phase 4 结束（新机制，decode batch 128） | 15.0 | 24.9 |
| + wide-EP decode（EP32） | 16.9 | 28.1 |
| + 每 GPU 16 个 decode 请求 | —（8K 下没有有效模型） | 32.7 |
| + prefill budget 4096 | 17.1 | **36.4** |
| + 一个 EP64 decode 实例（H200） | **19.7** | —（EP64 每卡 8 个请求时 34.1，不如 EP32 每卡 16 个） |

上表是 Tier-1 的结果。H200 用 Tier-3 搜索后找到了更好的部署：**21.2 req/s**（Tier-3，D30 口径），见下文“Tier-3 复核与搜索”。

当前最优结构：
- **prefill**：4 个 16 GPU 实例，PP4×EP4，开启 expert chunking（8）和 rank dispatch。budget：H200 推荐 8192（比 4096 容量高 0.6 %，TTFT p99 从 4.4 s 降到 3.6 s，见 E0082），B300 为 4096。
- **decode**：
  - H200（Tier-3）：2 个 32 GPU 实例，EP32，batch 512。
  - B300（Tier-1）：2 个 32 GPU 实例，EP32，batch 512。
  - H200 原先的 Tier-1 最优解是 1 个 EP64 实例、batch 512，它要求网络带宽不低于标称值的一半，decode 用 CUDA graph。

当前负载：容量是满足 SLO 的最高到达率，下表是按该到达率跑 600 s 探测的实测值（[E0078](experiments/E0078_load_at_capacity/run.py)）。

| | H200 | B300 |
|---|---|---|
| 请求 | 每个固定 8192 输入 / 1024 输出 token，泊松到达 | 同左 |
| 到达率 | 19.66 req/s，600 s 共 11,793 个请求 | 36.44 req/s，共 21,865 个 |
| token 吞吐 | 输入 16.1 万 token/s，输出 1.98 万 token/s | 输入 29.7 万，输出 3.67 万 |
| 系统内并发请求 | 平均 603，最多 713 | 平均 1217，最多 1368 |
| 排队或 prefill 中 | 平均 19，最多 38（4 个 prefill 实例，每轮最多 32 个请求、4096 token） | 平均 17，最多 36 |
| decode batch | 1 个实例，512 / 512 满载 | 2 个实例，各 512 / 512 满载 |
| 等 decode 槽位 | 平均 73 个请求（最多 176），首 token 后平均等 3.8 s（p99 8.5 s） | 平均 176 个（最多 330），平均 4.9 s（p99 9.1 s） |
| TTFT p50 / p99，TPOT p50 | 0.87 / 1.57 s，29.0 ms | 0.43 / 0.73 s，32.6 ms |

注意：这两个到达率都略高于 decode 的服务能力（利用率 1.013 / 1.015），等 decode 槽位的时间在探测中持续增长（H200 从 0.1 s 涨到 7.7 s）。现行稳定性判据（decode 时长中位数增长不超过 1.25 倍）没有拦住；可持续容量按 decode 服务能力约为 19.4 / 35.9 req/s。

如果再开启 FP8 线性层（需显式开启，模型质量未验证），容量还能多约 7–8 %。

### Tier-3 复核与搜索（H200）

先用 Tier-3 复核 Tier-1 找到的 H200 最优解，并逐项关掉单个改动做消融（[E0080](experiments/E0080_tier3_capacity/run.py)、[E0081](experiments/E0081_tier3_confirm/run.py)）。然后用 Tier-3 完整跑了一次 Pareto 搜索：56 次评估，耗时 91 分钟。Tier-3 用 300 s 探测，稳定性直接检查 decode 槽位排队是否增长；所有运行都可复现（37/37 结果一致）。

**容量口径（D30，[E0084](experiments/E0084_prefill_queue_check/run.py)）**：容量取“通过的最高到达率”和“其上第一个失败探测实测到的服务速率”两者中较小的那个。原因是 300 s 探测分不清利用率 0.99 和 1.003：旧口径下 H200 最优解的 21.43 req/s 恰好卡在 prefill 饱和点（实测服务速率 21.26 req/s），排队在缓慢增长却仍判为通过。本节和下一节的 Tier-3 数字都按新口径重算，比旧口径低 0–1.8 %（pp1-ep16 低 4 %），结论不变。

| 部署（prefill 均为 P4 × PP4×EP4，budget 4096） | Tier-3 (req/s) | Tier-1 (req/s) | 结论 |
|---|---|---|---|
| **新最优解：D2 × EP32 b512，expert chunking 8 + rank dispatch** | **21.08** | 无模型 | prefill-bound；162.7 tok/s/GPU，TPOT 35 ms，TTFT p99 4.4 s；比 EP64 方案高 +9.9 %。prefill budget 改为 8192 后为 21.20（见下节） |
| 同上，expert chunking 4 | 20.82 | 无模型 | |
| 原 Tier-1 最优解：D1 × EP64 b512 | 19.18 | 19.66 | decode-bound；TPOT p50 25.7 ms，TTFT p99 1.6 s |
| 换成 D2 × EP32 b256 | 17.64 | 17.07 | EP64 收益在 Tier-3 下为 +8.7 %（Tier-1 估计 +15.1 %） |
| prefill budget 改回 2048 | 18.04 | 18.02 | 变成 prefill-bound；budget 4096 带来 +6.3 % |
| 关掉 rank dispatch | 17.34 | — | 变成 prefill-bound；rank dispatch 带来 +10.6 % |
| 关掉 expert chunking | 19.19 | — | 容量基本不变，但 TTFT p99 从 1.6 s 涨到 3.0 s：它现在改善的是延迟，不是容量 |

Tier-1 与 Tier-3 的差异有正有负（−3..+3 %），并不只是稳定性判据的偏差造成的。

**为什么 Tier-1 没找到 EP32 b512**：H200 上没有经过验证、能覆盖 max batch 512 的 EP32 decode surrogate，所以 Tier-1 根本无法评估这个部署。Tier-1 的最优解受限于 surrogate 的覆盖范围；Tier-3 直接在算子级给轮次定价，没有这个限制。

### Prefill 方向变体（H200，E0082）

新最优解是 prefill-bound，所以在 128 GPU 下逐项只改 prefill 一侧做了对照（[E0082](experiments/E0082_prefill_variants/run.py)，Tier-3）。基准是上表的新最优解：P4 × PP4×EP4，budget 4096，expert chunking 8 + rank dispatch；decode 为 D2 × EP32 b512。

| 变体 | Tier-3 (req/s) | 相对基准 | TTFT p99 | TPOT p50 | 瓶颈 |
|---|---|---|---|---|---|
| 基准 | 21.08 | — | 4.39 s | 35.1 ms | prefill |
| **prefill budget 8192** | **21.20** | **+0.6 %** | **3.58 s** | 35.1 ms | prefill |
| prefill PP8×EP4（2 个 32 GPU 实例） | 20.38 | −3.3 % | 3.50 s | 32.8 ms | prefill |
| expert TP：EP2×ETP2 | 18.07 | −14 % | 4.30 s | 28.3 ms | prefill |
| attention TP2（两侧） | 16.71 | −21 % | 3.76 s | 26.6 ms | prefill |
| attention TP8（两侧，prefill PP2×EP8） | 12.94 | −39 % | 2.65 s | 37.2 ms | decode |
| prefill PP2×EP8 | 11.94 | −43 % | 3.63 s | 19.4 ms | prefill |
| P:D 5:3（D3 × EP16，KV 只能放下 b128） | 11.56 | −45 % | 0.89 s | 30.4 ms | decode |
| prefill PP1×EP16 | 3.97 | −81 % | 7.43 s | 12.5 ms | prefill |

结论：
- 只有 budget 8192 比基准好：容量 +0.6 %，TTFT p99 从 4.4 s 降到 3.6 s，因此推荐使用。Tier-3 搜索（D30 口径）独立找到的最优解也正是它（第 55 次评估）。
- PP4×EP4 是最佳 prefill 布局：每个 stage 的 EP 一旦超过 4 张卡，MoE all-to-all 的代价就让容量大幅下降。
- attention TP4 最佳；expert TP 也不划算。
- P:D 比例无法再向 prefill 倾斜：EP16 decode 实例的 KV 容量限制了 batch，decode 会先成为瓶颈。
- 在现有机制和 128 GPU 下，H200 约 21.2 req/s 已到上限；要继续提升，需要新的 prefill 机制（prefill 一轮的耗时拆解见 [E0083](experiments/E0083_prefill_breakdown/run.py)）。

Tier-3 搜索还修了两处问题：
- 过载探测中出现 decode KV 溢出时，标记为“过载”，不再让搜索失败。
- launcher 拒绝的候选（例如峰值 workspace 超出显存）记为不可行，之后不再提出。

### Pareto 前沿（H200）

![H200 Pareto front](experiments/_optimize/h200-pareto.png)

条件：H200，128 GPU，ISL 8192 / OSL 1024，SLO 为 TTFT ≤ 5 s、TPOT ≤ 50 ms。
- 横轴：每用户 decode 速度（1 / TPOT p50）；纵轴：每 GPU 输出吞吐。每个点都取该部署在 SLO 下的容量点。
两次搜索的条件相同：都用 `--select pareto`，各 56 次评估。

| 曲线 | 数据来源 | 前沿点数 | 吞吐最高的点 |
|---|---|---|---|
| 实线：Tier-3 搜索（D30 口径） | `experiments/_optimize/20261201-112436-h200-...-pareto-t3.jsonl` | 24 | 164.3 tok/s/GPU，28.5 tok/s/user（D2 × EP32 b512，budget 8192） |
| 虚线：Tier-1 搜索（E0077） | `experiments/_optimize/20261130-035129-h200-...-pareto.jsonl` | 21 | 154.2 tok/s/GPU，33.4 tok/s/user（D1 × EP64 b512） |

曲线越靠右上越好。
- **高吞吐端**：Tier-3 前沿更高，因为它能评估 Tier-1 没有 surrogate 的 EP32 b512。
- **中段**（50–80 tok/s/user）：Tier-3 前沿也明显高于 Tier-1。
- **低延迟端**（80–95 tok/s/user）：Tier-1 略高。
- **最右端**（> 100 tok/s/user）：两者基本重合。

可以用 `tools/pareto_plot.py` 从 ledger 重新生成这张图。

### 已晋升（PROMOTED）的机制

| 机制 | 说明 |
|---|---|
| M-MOECHUNK | expert-chunk 流水化的 grouped MoE |
| M-RANKDISPATCH | 从每个 attention TP rank 发起 MoE dispatch/combine |
| M-FP8LINEAR | 非专家线性层 block-FP8（W8A8），需显式开启；模型质量未验证 |
| M-KVRETAIN | 在 prefill 实例上保留 session KV（前缀缓存 + KDA state 快照） |

### 主要发现

- **扩展设计空间的价值**：在相同预算和评估器下，扩展后的设计空间让最优容量提升 +9 % / +14 %，Pareto 前沿 hypervolume ×1.06（E0067）。
- **跨硬件迁移不对称**（E0072）：每个机制在两种 GPU 上都有收益，但幅度差 2–10 倍。把 H200 的最优结构搬到 B300 会损失 22.9 %；B300 的最优结构在 H200 上无法部署。
- **未来硬件**（E0070，ANALYTIC）：HBM 带宽是主要杠杆。带宽 ×2 时容量 ×1.58，算力 ×2 时 ×1.12，网络 ×2 时 ×1.06；最优结构的形态保持不变。
- **评估器的覆盖范围决定了最优解的上限**：Tier-1 只能评估有 surrogate 的部署。换成 Tier-3 后，同样 56 次评估找到的 H200 最优解从 19.2 提高到 21.2 req/s（Tier-3，D30 口径）。
- **H200 prefill 已无配置空间**（E0082）：PP4×EP4、attention TP4、P:D 4:4 仍是最优；只有 budget 8192 略好（+0.6 %，TTFT 更低）。prefill 一轮以计算为主（E0083）：关键路径上 routed-expert GEMM 占 33 %、attention 投影占 27 %。
- **搜索策略**（E0076）：MAP-Elites 选择被 Pareto 选择支配，因此推荐继续使用 Pareto（`--select pareto`）。
- **验证策略**（E0075）：按影响闭包选择回归测试，只需运行 67 个单元中的 20–35 个，就能抓住全量测试能抓到的 7/7 个故障。

### 可信度与待决事项

- 所有结果都是仿真预测，没有真实硬件数据。
- Tier-1 已按布局对 Tier-2 做留出验证：8K/1K 下单实例误差约 1 %，Agent 长上下文场景约偏乐观 8 %。
- Tier-2 已冻结（D29），由 Tier-3 承担详细评估。Tier-3 对照全部 28 个可复现的 Tier-2 记录做过验证（[E0079](experiments/E0079_tier3_validation/run.py)）：8K/1K 稳态下 TTFT / TPOT / 吞吐误差 ≤ 1.6 %；decode TPOT 在所有 burst 中误差 ≤ 2.3 %。Tier-3 不模拟 P/D handoff 争用，所以短 prompt burst 下 TTFT 偏乐观（−3..−42 %）；不过在 8K/1K 下这一影响约 1 %。
- batch 128–512 的 decode surrogate 只在短 prompt 上做过负载校准。H200 最优解已由 Tier-3 复核和搜索覆盖。
- 按用户决定（2026-11-30），后续只测试 H200；B300 结果保留历史记录。
- 待决事项：接入外部 LLM 作为机制提出者（需要批准）、按成本归一化的比较（缺少有来源的 GPU 价格）、batch 相关的 GEMM 效率模型（可能改变 AFD 的结论）。

详细状态见 [`docs/PROGRESS.md`](docs/PROGRESS.md)，路线图见 [`docs/ROADMAP.md`](docs/ROADMAP.md)。

## 文档索引

- [`docs/FINAL_REPORT.md`](docs/FINAL_REPORT.md)：最终报告（交付物、各阶段结果、对照实验、可信度）
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)：分层结构、职责归属、执行契约
- [`docs/TIER3_DESIGN.md`](docs/TIER3_DESIGN.md)：Tier-3 设计（轮次缓存、并行预热与探测、验证与代价）
- [`docs/COMPONENT_DESIGN.md`](docs/COMPONENT_DESIGN.md)：组件设计
- [`docs/DECISIONS.md`](docs/DECISIONS.md)：设计决策及证据（D1…）
- [`docs/MECHANISM_CATALOG.md`](docs/MECHANISM_CATALOG.md)：机制目录
- [`docs/TECH_SOURCE_MAP.md`](docs/TECH_SOURCE_MAP.md)、[`docs/REFERENCE_ANALYSIS.md`](docs/REFERENCE_ANALYSIS.md)：技术来源与参考仓库分析
- [`docs/changes/`](docs/changes/)：成本模型（CM）、模型契约（MC）变更与仿真缺陷（SIM-DEFECT）记录
- [`AGENTS.md`](AGENTS.md)：Agent 工作约定（目录职责、修改规则、文件生命周期）

## 约定

- 不修改用户原始仓库 `../simthesizer`、`../rooflang` 及其运行中的进程；引擎改动只以提交形式进入 `inferevo/*` 分支。
- 成本模型或模型契约的改动按 D6 执行：先在 `docs/changes/` 记录，再重新评估基线。
- 不伪造来源；每个结论都标注证据等级。
