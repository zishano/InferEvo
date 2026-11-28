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

两级成本粒度：

- **Tier-2**：RoofLang 细粒度计算图 + Simthesizer DES，准确但慢（128 GPU 上约 1 天 / 1200 请求）。
- **Tier-1**：由 Tier-2 拟合并经过留出集验证的 surrogate（误差通常 1–2 %，单次查询微秒级），供 Agent 大规模搜索使用。

每个结果都记录 `source_identity()` 与 `cost_model_version()`，并标注证据等级（见 `docs/DECISIONS.md` D11）。所有性能结论都是仿真预测（SIMULATED），**没有真实硬件验证**。

## 目录结构

| 目录 | 内容 |
|---|---|
| `adapters/` | 引擎接入：引擎位置与源码身份、bridge 导入、成本模型、Tier-1 surrogate、拓扑合法性检查、工作负载、稳态容量 |
| `agent/` | 研究控制器（状态机 + ledger）、搜索策略、LLM policy |
| `mechanisms/` | 机制规格（`specs/`）、组件清单与影响分析、候选隔离（worktree）、生命周期记录（`lineage.jsonl`、`receipts/`） |
| `validation/` | 独立验证：带来源的硬件参数、模型一致性、数学参考实现、round bound、容量、校准 |
| `experiments/` | `EXXXX_*/run.py` 及按版本保存的结果（E0001–E0070） |
| `tools/` | 命令行入口 `optimize.py`、`simulate.py` |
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

研究对象是 Kimi 系列 MoE 模型（MLA + KDA 混合注意力），按官方精度建模，硬件为 H200 / B300。

| 阶段 | 内容 | 状态 |
|---|---|---|
| Phase 0 | 现有系统与参考仓库源码审计 | 完成 |
| Phase 1 | 可信成本模型与模型基线 | 完成（[报告](docs/PHASE1_REPORT.md)） |
| Phase 2 | 通用化联合执行、Tier-1 成本查询、Agent 负载 | 完成（[报告](docs/PHASE2_REPORT.md)） |
| Phase 3 | 稠密反馈与自主配置搜索 | 完成（[报告](docs/PHASE3_REPORT.md)） |
| Phase 4 | 受控机制扩展 | 完成（[报告](docs/PHASE4_REPORT.md)） |
| Phase 5 | 开放式跨层架构探索 | 已出报告（[报告](docs/PHASE5_REPORT.md)） |
| Phase 6 | 跨硬件预测 | 计划中 |

已晋升（PROMOTED）的机制：

| 机制 | 说明 |
|---|---|
| M-MOECHUNK | expert-chunk 流水化的 grouped MoE |
| M-RANKDISPATCH | 从每个 attention TP rank 发起 MoE dispatch/combine |
| M-FP8LINEAR | 非专家线性层 block-FP8（W8A8），需显式开启；模型质量未验证 |
| M-KVRETAIN | 在 prefill 实例上保留 session KV（前缀缓存 + KDA state 快照） |

Phase 5 主要结论（128 GPU，8K/1K，SLO 5 s / 50 ms，Tier-1）：

- **采纳 wide-EP decode 实例**：两种硬件的容量都提升约 +12.7 %。
- **否决 H200/B300 异构 P/D**：收益上限不超过 +2.5 %。
- **筛除 AFD**：graph bound 显示 attention 和专家部分都受 HBM 带宽限制。

详细状态与下一步见 [`docs/PROGRESS.md`](docs/PROGRESS.md) 和 [`docs/ROADMAP.md`](docs/ROADMAP.md)。

## 文档索引

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)：分层结构、职责归属、执行契约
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
