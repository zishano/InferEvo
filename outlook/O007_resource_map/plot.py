"""Chart of O007: per generated token, compute / HBM read / interconnect
(GPU-microseconds each would cost alone, and the engine's actual) and HBM
occupancy per GPU vs the H200 limit, one knob per column.

    ./ie.sh outlook/O007_resource_map/plot.py
"""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e6e3"
SERIES = [("compute", "算：计算", "#2a78d6", "-", "o"),
          ("HBM read", "读：HBM 读取", "#eb6834", "--", "s"),
          ("network", "运：互联通信", "#1baf7a", ":", "^")]
WEIGHTS, KV, LIMIT = "#b9b8b2", "#6250d6", "#e34948"

rows = json.loads(Path(sorted(glob.glob(str(HERE / "result-*.json")))[-1]).read_text())["points"]
knobs = [("batch", "batch（每个 EP32 实例同时 decode 的请求数）\n上下文 8K，32 张 H200", "batch"),
         ("context", "上下文长度（token）\nbatch 512，EP32", "context"),
         ("ep", "EP 宽度（每实例 GPU 数）\n每卡 16 个请求，上下文 8K", "ep")]

fig, axes = plt.subplots(2, 3, figsize=(17, 10), dpi=150, sharey="row",
                         gridspec_kw={"height_ratios": [1.35, 1]})
for col, (knob, xlabel, key) in enumerate(knobs):
    pts = [r for r in rows if r["knob"] == knob]
    x = list(range(len(pts))) if knob == "ep" else [r[key] for r in pts]
    top, bot = axes[0][col], axes[1][col]
    # SLO band: TPOT > 50 ms (< 20 tokens/s/user)
    bad = [xi for xi, r in zip(x, pts) if r["tokens_per_s_user"] < 20]
    if bad:
        lo = bad[0] if knob == "ep" else bad[0] / 2 ** 0.5
        hi = (bad[-1] + 0.5) if knob == "ep" else bad[-1] * 2 ** 0.5
        top.axvspan(lo, hi, color="#f1f0ec", zorder=0)
        top.text(lo * (1.03 if knob != "ep" else 1) + (0.05 if knob == "ep" else 0), 9000,
                 "TPOT > 50 ms\n（违反交互 SLO）", fontsize=8, color=MUTED, va="top")
    for k, label, c, ls, mk in SERIES:
        top.plot(x, [r["per_token_gpu_us"][k] for r in pts], ls, color=c, lw=2, marker=mk, ms=6, label=label)
    top.plot(x, [sum(r["per_token_gpu_us"].values()) for r in pts], "-", color=MUTED, lw=1, alpha=0.6,
             label="算 + 读 + 运（完全串行）")
    top.plot(x, [r["actual_per_token_gpu_us"] for r in pts], "-", color=INK, lw=2.5, marker="D", ms=5,
             label="实际（引擎实算，含争用与依赖）")
    # bottleneck label above each point
    for xi, r in zip(x, pts):
        b = max(r["per_token_gpu_us"], key=r["per_token_gpu_us"].get)
        name = {"compute": "算", "HBM read": "读", "network": "运"}[b]
        top.annotate(name, (xi, r["actual_per_token_gpu_us"]), xytext=(0, 7), textcoords="offset points",
                     ha="center", fontsize=8, color=INK)
    top.set_yscale("log")
    top.set_ylim(150, 12000)
    # occupancy
    w = [r["hbm_gb_per_gpu"]["weights"] for r in pts]
    kv = [r["hbm_gb_per_gpu"]["kv_state"] for r in pts]
    width = 0.6 if knob == "ep" else None
    if knob == "ep":
        bot.bar(x, w, width, color=WEIGHTS, label="权重")
        bot.bar(x, kv, width, bottom=w, color=KV, label="KV + 状态")
    else:
        bot.fill_between(x, 0, w, color=WEIGHTS, label="权重", step=None)
        bot.fill_between(x, w, [a + b for a, b in zip(w, kv)], color=KV, alpha=0.85, label="KV + 状态")
        bot.plot(x, [a + b for a, b in zip(w, kv)], "-", color=KV, lw=1.5)
    lim = pts[0]["h200_usable_gb"]
    bot.axhline(lim, color=LIMIT, ls="--", lw=1.5)
    right = knob == "ep"
    bot.text(0.99 if right else 0.01, lim + 8, f"H200 可用 {lim:.0f} GB", color=LIMIT, fontsize=8,
             ha="right" if right else "left", transform=bot.get_yaxis_transform())
    for xi, r in zip(x, pts):
        if not r["fits_h200"]:
            bot.annotate("放不下", (xi, r["hbm_gb_per_gpu"]["total"]), xytext=(0, 4), textcoords="offset points",
                         ha="center", fontsize=8, color=LIMIT)
    for ax in (top, bot):
        ax.grid(color=GRID)
        ax.spines[["top", "right"]].set_visible(False)
        if knob == "ep":
            ax.set_xticks(x, [f"EP{r['ep']}\n({r['batch']} 请求)" for r in pts])
            ax.set_xlim(-0.6, len(x) - 0.4)
        else:
            ax.set_xscale("log", base=2)
            if knob == "context":
                ax.set_xticks(x, [f"{v // 1024}K" if v >= 1024 else str(v) for v in x])
            else:
                ax.set_xticks(x, [str(v) for v in x])
    bot.set_xlabel(xlabel, fontsize=9)
    bot.set_ylim(0, 480)
axes[0][0].set_ylabel("每生成 1 个 token 的 GPU·微秒（对数）\n（该资源单独计时；最高者即瓶颈）", fontsize=9)
axes[1][0].set_ylabel("存：每卡 HBM 占用（GB）", fontsize=9)
axes[0][0].set_title("① 调 batch：读 ↓（权重被分摊），存 ↑；\n瓶颈 读 → 运，但先撞上 SLO 和显存", fontsize=10)
axes[0][1].set_title("② 调上下文：读 ↑、算 ↑（KV 读取），存 ↑↑；\n运 不变，瓶颈始终是 读，32K 起放不下", fontsize=10)
axes[0][2].set_title("③ 调 EP 宽度：读 ↓、存 ↓（专家摊到更多卡），\n运 ↑（跨节点流量增加）：用 运 换 读 和 存", fontsize=10)
h, l = axes[0][0].get_legend_handles_labels()
h2, l2 = axes[1][2].get_legend_handles_labels()
fig.legend(h + h2, l + l2, loc="upper center", ncol=7, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.965))
fig.suptitle("Kimi-K3 decode 在 H200 上：每生成 1 个 token 的 算 / 读 / 运 / 存（O007，Tier-3 算子图）", fontsize=13, y=0.995)
fig.text(0.01, 0.005, "算 / 读 / 运 = 一轮 decode 中最忙的那张 GPU（或最忙的那条链路）在该资源上的总时间 × GPU 数 ÷ token 数；"
         "实际 = 引擎对同一轮的仿真时间。实际远高于三者中的最大值、接近三者之和：MoE 每层 分发(运)→专家 GEMM(读+算)→收回(运) 是串行依赖。"
         "灰色区：每用户 < 20 tok/s。", fontsize=8, color=MUTED, wrap=True)
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
fig.savefig(HERE / "resource_map.png")
