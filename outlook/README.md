# Outlook：如果 HBM 不再是问题，未来硬件的下一个硬伤是什么？

本目录是对未来硬件的展望研究，与主线实验（`experiments/`）分开存放。所有结果都是**假设硬件**下的仿真推断（证据等级 ANALYTIC/SIMULATED，D11），不是真实硬件数据。

问题来源：主线 E0070 的结论是"HBM 带宽是主要杠杆"。这里假设 HBM 被解决（容量不受限，或带宽也大幅提升），看最优部署和瓶颈会怎样变化。

**深度分析（产业影响、瓶颈迁移的机制、先行指标）见 [ANALYSIS.md](ANALYSIS.md)。** 本页是实验记录。

条件：Kimi-K3，H200 为基准，128 GPU，ISL 8192 / OSL 1024 泊松到达，SLO TTFT ≤ 5 s、TPOT ≤ 50 ms，Tier-3（D29），容量口径 D30。

## 方法（D31，`adapters/hypothetical.py`）

不改成本模型，也不改引擎：

- **HBM 容量不受限**：调度器显存 ×1000；合法性检查跳过权重 / KV 容量；worker 经 `adapters/hypothetical_worker.py` 启动，不做 HBM 容量检查（轮次时间与原 worker 逐位相同，已验证）。这类运行的 Tier-3 缓存单独存放。
- **资源提速**：引擎只能降速，所以用时间膨胀等价（同 E0070）：其余资源降到 1/D，SLO、探测时长、稳定性阈值 ×D，结果换算回真实时间。已知偏差：轮次图内的固定延迟没有膨胀，换算后的延迟略偏乐观。
- 搜索与主线相同：`tools/optimize.py --tier 3 --select pareto --evals 56 --scenario <名>`；HBM 容量不受限时 decode batch 可到 2048。

方法验证（[O001](O001_method_check/run.py)）：

| 检查 | 期望 | 结果 |
|---|---|---|
| 三种资源都降到一半，一轮 prefill 耗时 | ×2 | ×1.9988 |
| H200 最优解，HBM 容量不受限 | 21.20 req/s（不受显存限制） | 21.20 |
| H200 最优解，纯时间膨胀 ×2 后换算回来 | 21.20 req/s | 21.18（−0.1 %；TPOT 33.5 vs 35.1 ms） |

## 结果

### 1. 只放开 HBM 容量：128 GPU 下几乎没有收益（[O002](O002_hbm_capacity/run.py)）

Tier-3 搜索最优：P4 × PP4×EP4 + D4 × EP16 b256（每个 EP16 实例 256 个请求，H200 放不下），**21.12 req/s，与 H200 的 21.20 相同（−0.4 %，在搜索误差内）**，仍是 prefill-bound。原因：最优解的瓶颈在 prefill，而 prefill 受算力限制，不受显存限制。

### 2. 容量不受限 + HBM 带宽 ×4：+34 %，瓶颈转向 decode（[O003](O003_hbm_capacity_bw4/run.py)）

Tier-3 搜索最优：P5 × PP4×EP4（budget 8192，chunking 4，rank dispatch）+ D3 × EP16 b128，**28.41 req/s（+34 %）**，224.7 tok/s/GPU，80.4 tok/s/user，decode-bound。decode 变快后，GPU 从 decode 挪到 prefill（P:D 从 4:4 变成 5:3）。

### 3. 三个最优解的单轮瓶颈（[O004](O004_bottleneck/run.py)）

弹性 = 某资源降到一半速度时这一轮变慢的比例（引擎实算，含争用）。

| 场景 | prefill 弹性（计算 / HBM / 网络） | decode 弹性（计算 / HBM / 网络） |
|---|---|---|
| H200 | **0.59** / 0.17 / 0.34 | 0.01 / **0.51** / 0.47 |
| HBM 容量不受限 | **0.59** / 0.17 / 0.34 | 0.00 / **0.66** / 0.31 |
| 容量不受限 + 带宽 ×4 | **0.65** / 0.04 / 0.39 | 0.05 / 0.44 / **0.62** |

带宽 ×4 后：prefill 关键路径 83 % 受算力限制（routed-expert GEMM 38 %、attention 投影 28 %）；decode 的主瓶颈变成网络，一轮的实际耗时比关键路径多 71 %，多出的部分来自 MoE 全对全通信的争用。

### 4. 系统级确认：HBM 之后先缺网络，再缺算力（[O005](O005_next_limit/run.py)）

在 O003 最优解及其 P:D 相邻配置上，再把某种资源提速 ×2：

| 场景 | 最佳容量 | 相对 HBM ×4 | 最佳结构 | 瓶颈 |
|---|---|---|---|---|
| 容量不受限 + HBM 带宽 ×4 | 28.41 req/s | — | P5:D3 | decode |
| 同上 + 算力 ×2 | 32.91 req/s | **+15.9 %** | P4:D4 | prefill |
| 同上 + 网络 ×2 | 34.75 req/s | **+22.3 %** | P5:D3 | prefill |

只在 3 个 P:D 配比上评估，没有对每个场景重新搜索，所以这些收益是下限。

## 结论

1. **只放开 HBM 容量不解决问题**：在 128 GPU、8K/1K 下，最优解受 prefill 算力限制，容量不受限时 +0 %。
2. **HBM 带宽仍有价值，但不再是全部**：带宽 ×4 只带来 +34 %，远低于 E0070 在 decode-bound 结构上外推的幅度（带宽 ×2 时 ×1.58）。原因是当前最优解已经是 prefill-bound，prefill 不吃 HBM 带宽。
3. **HBM 解决之后的下一个硬伤是互联网络**：网络 ×2 带来 +22 %。E0070 中 HBM 仍是瓶颈时，网络 ×2 只带来 +6 %。HBM 解决以后，网络的价值约是原来的 3.7 倍。它同时卡住 decode（MoE all-to-all 和争用）和 prefill（每个 stage 的 EP 一旦超出 4 张卡，容量就大跌，E0082）。
4. **紧随其后的是算力**：算力 ×2 带来 +16 %，主要作用在 prefill（routed-expert GEMM 和 attention 投影）。
5. **含义**：未来硬件在解决 HBM 之后，应优先扩大 scale-up 互联（更高带宽、更大的 NVLink 域，让 MoE 的 EP 组留在一个高速域内），其次是算力。软件上，计算与通信的重叠（H200 上 prefill 约 4 成计算单元空闲，E0083）也是同一方向的杠杆。

## 局限

- 时间膨胀下轮次图内的固定延迟偏轻，延迟数字略偏乐观；容量基本不受影响（O001：−0.1 %）。
- O005 没有对每个场景重新搜索，收益是下限；P:D 粒度是 16 GPU，配比无法精细平衡。
- Tier-2 launcher 按 H200 显存拒绝的部署仍被排除。
- Tier-3 不模拟 P/D 交接争用（8K/1K 下约 1 %，E0079）。
- 结构变化（如每个节点 16 或 32 张 GPU 的 scale-up 域）需要新的硬件拓扑，尚未模拟，是下一步可做的展望。

## 文件

| 研究 | 内容 | 结果 |
|---|---|---|
| [O001](O001_method_check/run.py) | 方法验证 | `O001_method_check/result-*.json` |
| [O002](O002_hbm_capacity/run.py) | HBM 容量不受限，Tier-3 搜索 | `O002_hbm_capacity/{ledger.jsonl,summary.json}` |
| [O003](O003_hbm_capacity_bw4/run.py) | 容量不受限 + 带宽 ×4，Tier-3 搜索 | `O003_hbm_capacity_bw4/{ledger.jsonl,summary.json}` |
| [O004](O004_bottleneck/run.py) | 三个最优解的单轮瓶颈 | `O004_bottleneck/result-*.json` |
| [O005](O005_next_limit/run.py) | 算力 ×2 / 网络 ×2 的系统级确认 | `O005_next_limit/result-*.json` |
| [O008](O008_explorer/explorer.html) | **交互探索器**（单文件，离线打开）：调 算 / 读 / 存 / 域内（scale-up）/ 域间（scale-out）/ NVLink 域大小 / 重叠度 / 负载 / EP，看瓶颈、优化价值、迁移路径、相图 | 模型 `O008_explorer/model.json`：`fit.py` 拟合 `generate.py` 与 `generate_fabric.py` 的引擎单轮（decode 664 轮、prefill 39 轮）；系统容量与 16 个 Tier-3 结果相差 −0.5..+4.0 % |
| [O009](O009_single_lever/run.py) | H200 上单项资源 ×2 的 Tier-3 核实 | 算力 +20.3 %、互联 +15.8 %、HBM 带宽 +8.1 %（`O009_single_lever/result-*.json`） |
| [O010](O010_interconnect_split/run.py) | 互联拆成 scale-up 带宽 / scale-out 带宽 / NVLink 域大小，H200 上 Tier-3（P:D 固定 64:64） | scale-up ×2 +14.2 %；scale-out ×2、域 16/32/64 均 +0.5 %（decode 变快，系统仍卡在 prefill） |
| [O011](O011_domain_rebalance/run.py) | NVLink 域 32 卡 + 把 GPU 挪给 prefill（P6:D1×EP32） | 25.97 req/s（+22.5 %）；H200 同配比 12.44；b1280 在 H200 显存上溢出（工作区） |
| [O007](O007_resource_map/run.py) | 总图：每 token 的 算 / 读 / 运 / 存，分别调 batch、上下文、EP 宽度 | `O007_resource_map/result-*.json`，图 `resource_map.png` |
| [O006](O006_decode_economics/run.py) | decode 经济学：batch（8–8192）× 上下文（8K/32K/128K）下的吞吐、H200 容量上限、各资源弹性 | `O006_decode_economics/result-*.json`，图 `decode_economics.png` |

运行：`./ie.sh outlook/<研究>/run.py`。共享的搜索驱动在 `outlook/search.py`。
