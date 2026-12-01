# 大模型推理的瓶颈迁移：从 HBM 到互联

本文的问题：HBM 之后，推理硬件的下一个硬伤在哪里？产业界能不能像回头看 2025–2026 年的内存涨价那样，提前认识到它？

证据等级（D11）：
- **SIM**：本项目仿真，Kimi-K3，H200 拓扑，Tier-3。成本模型是 roofline 上界，没有用真实 kernel 效率校准（CM-4）。
- **EXT**：外部报道，来源列在文末。
- **INF**：推断。

以下结论都只针对一个模型、一种硬件基准；方向比绝对数字可靠。

---

## 1. 一句话结论

推理的瓶颈不是固定的。它由三件事的比例决定：
- **负载形态**：上下文长度、输入:输出比例、交互 SLO；
- **模型结构**：MoE 稀疏度、权重精度、注意力类型；
- **硬件的资源配比**：算力 : HBM 带宽 : HBM 容量 : 互联带宽。

哪种资源的需求增长快于供给，哪种就是下一个瓶颈。按这个框架：
- 内存紧缺是长上下文和 MoE 权重流式读取共同造成的**结构性**需求，不是周期性波动（SIM + EXT）。
- 瓶颈的先后取决于负载：在 H200、8K/1K 的今天，单项升级最值钱的是**算力**（prefill 受算力限制，Tier-3：+20 %），其次是互联（+16 %）、HBM 带宽（+8 %），HBM 容量为 0（O009）。长上下文（agent）下则是 HBM 带宽和容量最值钱（O006、探索器）。
- **在 HGX H200 上，对 MoE 推理最值钱的单项升级是把 NVLink（scale-up）域扩到能装下 EP 组**：不加带宽、只改拓扑，Tier-3 实测 +22.5 %，与算力翻倍（+20 %）相当；scale-out 带宽翻倍几乎无用（+0.5 %）（O010、O011）。
- **无论先升级算力还是 HBM，下一个瓶颈都是 scale-up 互联**：带宽，以及高速域的规模。算力翻倍后，互联翻倍再带来约 +37 %；HBM 带宽 ×4 后，互联翻倍带来 +22 %，高于算力翻倍的 +16 %（SIM：O005、O009 与探索器）。互联是两条升级路线共同的"下一个"。
- 这条约束的供应链（交换芯片、铜缆、光模块、激光器、CPO）已经出现与当年 HBM 类似的早期信号（EXT）。

---

## 2. 第一性原理：MoE 推理每消耗 1 字节、1 FLOP、1 次通信，各换来多少 token

Kimi-K3 的结构参数（SIM，来自模型定义）：
- 896 个路由专家，每个 token 激活 16 个（激活率 1/56）；
- 专家权重 FP4，单个专家 3584 × 3072 × 3；
- 93 层，其中 24 层是 MLA 全注意力，其余是 KDA 线性注意力。

由此推出三个比值：

| 比值 | 数值 | 含义 |
|---|---|---|
| 专家 GEMM 的算术强度 | 每个 token 约 4 FLOP / 每字节权重 | 每读 1 字节专家权重，每个 token 只带来约 4 FLOP 的计算 |
| H200 的屋脊点（FP8 算力 / HBM 带宽） | 约 400 FLOP / 字节 | 要让专家 GEMM 由算力而非带宽决定，每个专家每轮需要约 100 个 token |
| 每个专家每轮的 token 数 | batch × 16 / 896 = batch / 56 | 要达到 100，一个 EP 组需要约 5,600 个并发请求 |

当前 H200 最优解每个 EP32 实例只有 512 个请求（每个专家约 9 个 token），离屋脊点差约 10 倍。所以 decode 天然受 HBM 带宽限制。

**MoE 越稀疏（专家越多、激活越少），这个差距越大。** 产业的模型趋势正是专家越来越多，每个 token 平均分摊到的权重读取越来越多。这是内存压力的第一个来源。

要缩小这个差距只有两条路，各自消耗一种稀缺资源：
- **把 batch 做大**：要放下更多请求的 KV，消耗 **HBM 容量**；
- **把 EP 做宽**：每张卡上的专家更少，聚合的 HBM 带宽更大，但每个 token 都要跨卡分发和收回，消耗**互联带宽**。

这一取舍是理解后续所有瓶颈的钥匙。

---

## 3. 仿真证据：三种状态

### 3.0 总图：每生成 1 个 token 的 算 / 读 / 运 / 存（[O007](O007_resource_map/run.py)，SIM）

![resource map](O007_resource_map/resource_map.png)

- **怎么读这张图**：
  - 上排是每生成 1 个 token 在各资源上的耗时（GPU·微秒，按该资源单独计时），最高的那条就是瓶颈。
  - 下排是每卡 HBM 占用，以及 H200 的上限。
  - 三列各调一个旋钮，其余不变。
- **算、读、运、存是此消彼长的**：
  - 调 batch：读 ↓、存 ↑，运和算不变。
  - 调上下文：读 ↑、算 ↑、存 ↑↑，运不变。
  - 调 EP 宽度：读 ↓、存 ↓、运 ↑，用通信换带宽和显存。
  - 没有一个旋钮能同时降低四样。
- **约束的先后顺序**：
  - 8K 下加大 batch，先撞上交互 SLO（约 600），再撞上显存（1384），最后才轮到网络（约 2048）成为瓶颈。
  - 32K 起，显存先于 SLO 撞上。
- **三者是串行的，不是并行的**：实际耗时（黑线）远高于三者中的最大值，接近三者之和（灰线）。MoE 每层是 分发(运) → 专家 GEMM(读+算) → 收回(运) 的依赖链。所以"提高重叠度"和"提高带宽"是同一量级的杠杆。如果完全重叠，batch 8192 时的耗时能从 2010 降到约 790 GPU·µs/token（约 2.5 倍）。这是软件、调度和芯片微架构可以争取的空间。

### 3.1 decode 的经济学（[O006](O006_decode_economics/run.py)，SIM）

![decode economics](O006_decode_economics/decode_economics.png)

EP32 decode 实例（32 张 H200）一轮的吞吐和瓶颈，按 batch 和上下文展开：

| 上下文 | H200 每实例能放下的请求数 | 能放下的最大 batch 下的 tok/s/GPU | 容量不受限时的上限 tok/s/GPU | 上限处的瓶颈 |
|---|---|---|---|---|
| 8K | 1384 | 438（b1024） | 497 | 网络（弹性 0.71） |
| 32K | 480 | 约 300（b480） | 386 | 网络 / HBM（0.54 / 0.41） |
| 128K | 128 | 123（b128） | 204 | HBM 带宽（0.69） |

三个关键观察：
1. **短上下文下，HBM 容量不是瓶颈，交互 SLO 才是。**
   - TPOT ≤ 50 ms 要求每用户 ≥ 20 tok/s，8K 下 batch 只能开到约 600，远小于 H200 能放下的 1384。
   - 这正是 O002 中"HBM 容量不受限、容量 +0 %"的原因。
2. **长上下文下，HBM 容量和带宽同时卡住。**
   - 从 8K 到 128K，H200 能放下的请求数降到约十分之一（1384 → 128）。在能放下的范围内，每卡吞吐从 438 降到 123，下降 3.6 倍；同样的 token 产出需要约 3.6 倍的 GPU 和 HBM。
   - 即使容量不受限，128K 的上限也只有 204 tok/s/GPU，而且仍受 HBM 带宽限制（弹性约 0.7），因为每轮要读的 KV 随上下文增长。
   - Kimi-K3 有 3/4 的层是 KDA 线性注意力，状态大小固定，已经大大缓解了这个问题。如果是全注意力模型，下降会更陡（INF）。
3. **batch 一旦做大（HBM 容量问题解决之后），decode 不会变成受算力限制，而是受网络限制。**
   - 8K 下 batch 到 1024 以后，网络弹性超过 HBM，并且一路升到 0.71；算力弹性始终 < 0.1。
   - 原因：每个 token 的 dispatch/combine 字节数是固定的，batch 越大，全对全通信的总量线性增长，而权重读取被分摊掉了。
   - 换句话说，"屋脊点在 100 token/专家"的算力墙，在 MoE 上会被网络墙抢先挡住。

### 3.2 系统级（[E0083](../experiments/E0083_prefill_breakdown/run.py)、[O002–O005](README.md)，SIM）

| 硬件 | 128 GPU、8K/1K 的最优容量 | 主瓶颈 |
|---|---|---|
| H200 | 21.20 req/s | prefill 受算力限制（弹性 0.59）；decode 受 HBM 带宽限制（0.51），网络紧随其后（0.47） |
| HBM 容量不受限 | 21.12（+0 %） | 同上 |
| + HBM 带宽 ×4 | 28.41（+34 %） | decode 受网络限制（0.62），prefill 受算力限制（0.65） |
| + 再加网络 ×2 | 34.75（+22 %） | prefill |
| + 再加算力 ×2 | 32.91（+16 %） | prefill |

在 8K/1K 下，输入与输出 token 之比是 8:1。H200 最优解每个请求在 prefill 上花约 3.1 GPU·秒，在 decode 上花约 3.0 GPU·秒，两边各占一半。所以输入越重的负载（agent、代码库问答、RAG），prefill 的算力需求占比越高。

prefill 同样受互联约束：每个 PP stage 的 EP 一旦超出 4 张卡，容量就下降 43–81 %（E0082）。所以"网络是下一个瓶颈"在两侧同时成立：decode 是全对全通信的带宽，prefill 是高速域的大小。

### 3.3 单项升级与可交互探索器（[O009](O009_single_lever/run.py)、[O008](O008_explorer/explorer.html)，SIM）

H200 今天（128 GPU、8K/1K、P:D 按可部署实例离散分配），只把一项资源翻倍：

| 升级 | Tier-3（O009，P4 固定） | 探索器模型（P:D 可选） | 升级后的瓶颈 |
|---|---|---|---|
| 算力 ×2 | **+20.3 %**（25.54 req/s） | +23.5 % | decode 侧；下一步互联 ×2 再 +37 % |
| 互联 ×2 | +15.8 %（24.59） | +16.1 % | 仍是 prefill 算力 |
| HBM 带宽 ×2 | +8.1 %（22.95） | +8.1 % | 仍是 prefill 算力 |
| HBM 容量 ×2 | 0（O002：容量不受限也是 0） | 0 | — |

两条教训：
- **"理想配比"不等于"可部署配比"**。探索器的第一版假设 P:D 连续可调，得出"互联 ×2 第一（+32 %）"。按 16/32/64 卡的实例离散分配后，这个理想配比无法部署，排序变成算力第一。离散 P:D 带来 4–19 % 的闲置 GPU 时间，这本身就是一个系统级的瓶颈。
- **瓶颈排序随负载变化**：同一套 H200，在 64K/2K 的 agent 负载下，最值钱的变成 HBM 带宽（+13.6 %）和互联（+12 %），算力只有 +1 %（探索器）。只看一种负载，会得出错误的硬件路线。

**交互探索器** [`O008_explorer/explorer.html`](O008_explorer/explorer.html)（单文件，离线可用）：
- 可以自由调节硬件四个倍数、重叠度、负载和 EP；
- 实时给出系统容量与提升、当前和下一个瓶颈、每个杠杆的优化价值、瓶颈迁移路径、两种资源构成的瓶颈相图；
- 模型由 340 个 Tier-3 单轮拟合，系统容量与 8 个 Tier-3 结果相差 −0.4 % 到 +3.8 %。

---

## 4. 回看：HBM 和内存紧缺本可以提前看到

EXT：
- DRAM 合约价 2026 年第一季度环比上涨约 80–95 %，第二季度预计再涨 58–63 %，NAND 预计涨 70–75 %。
- 原因是厂商把产能转向利润更高的 HBM，云厂商则用长期协议锁定供应。
- 厂商预计实质性扩产要到 2027 年末到 2028 年。

用第 2–3 节的机制，这件事在发生之前就能推出（INF + SIM）：
1. **MoE 稀疏化让每个 token 的权重读取变多**：激活率 1/56 意味着权重几乎无法被 batch 分摊，HBM 带宽和颗数成为 decode 的主要成本。
2. **长上下文和 agent 让每个请求的 KV 变大**：128K 时 H200 只能放下 8K 时约十分之一的请求，每 token 的 HBM 需求增长约 3.6 倍。这是乘法效应，不是加法。
3. **两者叠加，需求曲线比 HBM 产能曲线更陡**：HBM 产能扩张受晶圆、TSV、先进封装制约，扩产周期是年级别。而需求由模型结构和产品形态决定，变化是季度级别。
4. **挤出效应**：HBM 占用的晶圆比普通 DRAM 多，HBM 越紧，普通 DRAM 和 NAND 越被挤压。
5. **KV 缓存外存化**：前缀缓存和 KV 卸载把需求外溢到 DRAM 和 SSD，所以 NAND 也跟着涨。

**可以提前看到的先行指标是"每 token 所需的字节数"**，而不是 GPU 出货量。只要跟踪模型的稀疏度和精度、主流上下文长度、以及 agent 的调用占比，就能在价格反应之前看到需求的拐点。

---

## 5. 下一个硬伤：scale-up 互联

### 5.1 为什么是互联（SIM + INF）

- **机制**：第 2 节的取舍。HBM 容量变便宜以后，推理系统会用更大的 batch 和更宽的 EP 去追屋脊点，而两者都让每秒的全对全通信字节数线性增长。算力被网络挡在前面（O006：算力弹性 < 0.1，网络 0.71）。
- **系统级**：HBM 带宽 ×4 之后，网络 ×2 带来 +22 %，算力 ×2 只带来 +16 %（O005）；算力 ×2 之后，网络 ×2 再带来约 +37 %（探索器）。在今天的 H200 上，网络 ×2 带来 +16 %（O009），排在算力之后、HBM 之前。
- **结构性**：prefill 的 EP 一出高速域就崩（E0082）。高速域多大，决定了能用多大的并行组，这不是靠多买卡能解决的。
- **模型趋势放大它**：专家数增加和 top-k 增大，都会让每 token 的分发字节数上升，同时让每 token 的计算量下降。

### 5.2 产业上已经出现的信号（EXT）

- **高速域在快速扩大**：NVIDIA 路线图把 NVLink 域从 72 卡扩到 576 卡，再扩到 1152 卡；机架之间要用直连光互联。
- **但交付落后于路线图**：据 SemiAnalysis（2026 年 7 月），承载 NVL576 的 Kyber 机架推迟到 2028 年，可量产的共封装光学（CPO）NVSwitch 要到 Feynman 一代。近期机架内只能靠铜缆，NVL576 可能延期或小批量出货。NVIDIA 回应称路线图不变。
- **光器件已经紧张**：据 TrendForce，NVIDIA 预先锁定了大量 EML 激光器产能，其他买家的交期可能超过 2027 年。有市场报告称高速数通光模块需求超过供给约 30 %（单一来源，需谨慎）。Yole 认为真正的短缺在上游：200G/lane 所需的高良率化合物半导体产能。也有机构（LightCounting）认为 2026 年中会缓解，各方判断不一。

### 5.3 判断（INF）

在 2027–2028 年这个窗口：
- 光互联（CPO）的成熟度落后于高速域扩张的需求；
- 铜缆受距离和功耗限制；
- 激光器和交换芯片的产能集中在少数厂商。

这与 2024–2026 年的 HBM 高度相似：**需求由模型结构推动、增长快，而供给受制于少数工艺和封装环节、扩产慢。**

可以预期互联会出现类似的紧缺和议价权转移：
- 产业链上：交换芯片、铜缆和连接器、光模块、激光器、CPO 封装；
- 竞争格局上：谁能提供更大、更便宜的高速域，谁在 MoE 推理上就有结构性优势。

---

### 5.4 把"互联"拆开：scale-up 带宽、scale-up 域大小、scale-out 带宽（[O010](O010_interconnect_split/run.py)、[O011](O011_domain_rebalance/run.py)，SIM）

H200 的 128 卡是 16 个 HGX 节点：节点内 8 卡经 NVLink/NVSwitch 全互联（450 GB/s/方向），节点间每卡一张 400 Gb/s IB 网卡（50 GB/s/方向，经 PCIe Gen5），比 NVLink 慢 9 倍。单轮（引擎实算）：

| 只把一项降到一半速度 | prefill 一轮（PP4×EP4，751 ms） | decode 一轮（EP32 b512，43 ms） |
|---|---|---|
| scale-up（NVLink） | **+34 %** | +3 % |
| scale-out（IB + GPU→网卡 PCIe） | +0.3 % | **+44 %** |
| NVLink 域 8 → 32 卡（不加任何带宽） | −0.3 % | **−37 %** |

**prefill 吃 scale-up，decode 吃 scale-out**：prefill 把 EP 组关在节点内，decode 的 EP32 跨 4 个节点。前面"互联 ×2"的收益是两者混在一起的结果。

系统级（Tier-3，H200 其余不变）：

| 升级 | 容量 | 说明 |
|---|---|---|
| **NVLink 域 8 → 32 卡**，GPU 挪给 prefill（P6:D1×EP32 b1200） | **25.97（+22.5 %）** | decode 一个实例就够；b1200 还没到显存上限（约 1263），探索器估计 +29 % |
| 算力 ×2 | 25.54（+20.3 %） | O009 |
| scale-up 带宽 ×2 | 24.25（+14.2 %） | prefill 获益 |
| scale-out 带宽 ×2 | 21.34（+0.5 %） | decode 变快（TPOT 35 → 22 ms），但系统仍卡在 prefill |
| NVLink 域 32 卡，P:D 不变（64:64） | 21.35（+0.5 %） | 同上：省下的 decode 卡要挪给 prefill 才变成容量 |

由此得到四条更精确的结论：
1. **在 HGX H200 上，对 MoE 推理最值钱的单项升级是把 NVLink 域扩到能装下 EP 组**：它不增加任何带宽，只改拓扑，收益与算力翻倍相当甚至更高。
2. **域大小是门槛型杠杆**：8 → 16 卡几乎无收益（EP32 仍跨域），到 32 卡才跳升。按"每次翻倍"做投资评估会错过它，这是逐步优化的盲区。
3. **拓扑升级的收益要靠重新分配资源才能兑现**：P:D 不变时，域扩大只让每用户速度翻倍（28 → 49 tok/s），容量几乎不变。
4. **scale-out 带宽翻倍对 8K/1K 几乎无用**，因为它只加速 decode，而 decode 不是瓶颈。在长上下文 agent 负载下它的价值上升（探索器：+6.6 %，与域扩大相当）。

迁移路径（探索器，8K/1K）：域扩到 32 卡（+29 %）→ HBM 带宽 ×2（+25 %）→ 算力 ×2（+33 %）→ scale-up 带宽 ×2（+20 %）→ HBM（+25 %）。64K/2K agent 负载：HBM 带宽（+14 %）→ 算力（+41 %）→ HBM → scale-up（+31 %）→ ……

**产业含义**：NVL72 这类机柜把 HGX 上 decode 的 scale-out 问题变成了 scale-up 问题，价值从网卡、光模块转向 NVLink 交换芯片和机柜内铜互联；域继续扩大到多机柜（NVL576、NVL1152）时，scale-up 本身需要光（CPO）。所以"下一个硬伤"更准确的表述是：**能否用光把 scale-up 域做大，让 MoE 的并行组留在高速域内**。scale-out 带宽在推理里的地位相对下降，主要留给 P/D 交接、跨节点 KV 缓存和训练。

## 6. 再往后：算力和功耗

- **SIM**：prefill 关键路径上 72–83 % 受算力限制（routed-expert GEMM 33–38 %、attention 投影 27–28 %）。输入越长、越重的负载，算力占比越高。
- **INF**：互联缓解以后，下一个约束是算力，以及与之相连的功耗、散热和先进封装产能。本项目**没有建模功耗**，这一点只是推断。
- **软件杠杆**：H200 上 prefill 约有 4 成计算单元空闲（E0083），计算与通信重叠不足。软件层面的重叠和调度，本质上是在用算法"制造"互联带宽和算力。

---

## 7. 对产业各方的含义

| 角色 | 含义 |
|---|---|
| **存储厂商** | 需求的驱动是"每 token 的字节数"（稀疏度 × 上下文长度 × agent 占比），而不只是 GPU 出货量。线性注意力或混合注意力、FP4 权重、KV 压缩会削弱这个驱动，这是需求端最大的不确定性。 |
| **GPU / 加速器厂商** | 加算力的收益在下降，扩大高速域和提高每卡互联带宽的收益在上升（O005：+22 % 对 +16 %）。HBM 带宽和互联带宽的配比应随 MoE 稀疏度调整。 |
| **网络 / 光通信厂商** | scale-up 互联正在成为推理系统的一等资源，而不是附属品。交换芯片、CPO、激光器的产能和良率是 2027–2028 年的关键约束。 |
| **云 / 推理服务商** | 同样的硬件，在 8K 交互负载和 128K agent 负载下的单卡产出相差约 3.6 倍（O006）。按负载形态划分资源池（P/D 分离、长短上下文分池）和按 token 字节数定价，都比按 GPU 小时定价更贴近成本。 |
| **模型开发者** | 模型结构就是硬件需求。专家数和 top-k 决定互联需求；注意力类型决定 HBM 容量需求；权重精度决定 HBM 带宽需求。"互联友好"的 MoE（专家局部路由、分组专家）会成为一个设计目标。 |

---

## 8. 怎样提前认识下一个瓶颈：一个可操作的框架

对每一代"模型 × 负载"，算出四个需求比值，再和每一代硬件的供给比值比较：

| 需求比值（每输出 token） | 由谁推动 | 对应的供给 |
|---|---|---|
| FLOP | 激活参数量、输入:输出比 | 算力（FLOP/s） |
| HBM 读取字节数 | 激活率、精度、KV 读取量（上下文长度） | HBM 带宽 |
| 驻留字节数（每个并发请求的 KV 和状态） | 上下文长度、注意力类型 | HBM 容量（以及 DRAM / SSD 分层） |
| 互联字节数（全对全通信、TP 集合通信） | 专家数、top-k、EP 宽度、batch | scale-up 带宽和高速域大小 |

**判定规则**：需求比值的增长率减去供给的增长率，差值最大的资源，就是下一阶段的瓶颈和下一个涨价的环节。

具体做法：
- **持续测量**：用本项目这样的仿真器，对每个新模型和新负载算出各资源的弹性（O004、O006 的方法）。弹性随时间上升最快的资源，就是先行指标。
- **观察信号**：
  - 新模型的专家数和 top-k；
  - 主流上下文长度和 agent 调用占比；
  - 高速域规模的路线图兑现情况；
  - 光器件交期和激光器产能。

---

## 9. 局限

- **单一模型和硬件**：只有 Kimi-K3 一个模型、H200 一种硬件基准。成本模型是 roofline 上界，没有用实测 kernel 效率校准。
- **假设硬件的近似**：用时间膨胀模拟，延迟略偏乐观（O001）；O005 没有为每个场景重新搜索，收益是下限。
- **未建模的因素**：功耗、散热、成本（$/GPU、$/GB）都没有建模，所以"议价权"和"涨价"的判断属于推断。
- **长上下文只分析了 decode**：long-context 的 prefill（MLA 部分随上下文呈二次增长）没有分析。
- **外部信息的时效**：外部报道截至 2026 年中，2026 年 9–11 月的价格和路线图变化未核实。

---

## 来源（EXT）

- [Bloomberg：2026 AI boom memory chip shortage](https://www.bloomberg.com/graphics/2026-ai-boom-memory-chip-shortage/)
- [The Register：DRAM prices expected to double in Q1 (2026-02-02)](https://www.theregister.com/2026/02/02/dram_prices_expected_to_double/)
- [GamesBeat / Counterpoint：Memory chip prices soar up to 90% in Q1 2026](https://gamesbeat.com/memory-chip-prices-soar-up-to-90-in-q1-2026-counterpoint/)
- [TrendForce：Samsung, SK reportedly hike server DRAM prices 60–70% (2026-01-06)](https://www.trendforce.com/news/2026/01/06/news-samsung-sk-reportedly-hike-server-dram-prices-60-70-google-microsoft-in-the-queue/)
- [I-Connect007 / TrendForce：AI server demand to drive memory contract price increases in 2Q26](https://iconnect007.com/article/149414/ai-server-demand-to-drive-memory-contract-price-increases-in-2q26-as-csps-secure-supply-via-longterm-agreements/149411/pcb)
- [HPCwire：Huang shares Nvidia roadmap showing NVL1152 scale-up, CPO (2026-03-17)](https://www.hpcwire.com/2026/03/17/huang-shares-nvidia-roadmap-showing-more-chips-nvl1152-scale-up-cpo/)
- [HPCwire：Inside Nvidia's silicon photonics roadmap (2026-04-20)](https://www.hpcwire.com/2026/04/20/inside-nvidias-silicon-photonics-roadmap/)
- [Tom's Hardware：Nvidia's Kyber rack for Rubin Ultra slips to 2028](https://www.tomshardware.com/pc-components/gpus/nvidias-kyber-rack-for-rubin-ultra-slips-to-2028)
- [DatacenterDynamics：Nvidia pushes Kyber release to 2028](https://www.datacenterdynamics.com/en/news/nvidia-pushes-kyber-release-to-2028-following-manufacturing-concerns-report/)
- [SemiAnalysis：Nvidia – the inference kingdom expands](https://newsletter.semianalysis.com/p/nvidia-the-inference-kingdom-expands)
- [Yole：Optical transceivers at the chokepoint of AI growth](https://www.yolegroup.com/strategy-insights/opinion-optical-transceivers-at-the-chokepoint-of-ai-growth-and-supply-chain-constraints/)
- [SDxCentral：Nvidia's aggressive laser procurement spurs supply chain fears](https://www.sdxcentral.com/news/nvidias-aggressive-laser-procurement-spurs-supply-chain-fears/)
- [I-Connect007 / TrendForce：EML and CW-DFB LD capacity in 2026](https://iconnect007.com/article/150254/ai-data-center-expansion-to-push-eml-and-cwdfb-ld-monthly-capacity-to-507m-units-in-2026/150251/ein)
- [Lightwave：AI scale-up raises the stakes for transceivers and CPO adoption](https://www.lightwaveonline.com/home/article/55362899/ai-scale-up-raises-the-stakes-for-transceivers-and-cpo-adoption)
