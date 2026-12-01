"""Chart of O006: decode tokens/s/GPU vs batch per EP32 instance, by context;
filled markers fit H200 HBM capacity, hollow ones need more; dotted line =
50 ms TPOT (20 tokens/s/user) limit.

    ./ie.sh outlook/O006_decode_economics/plot.py
"""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
r = json.loads(Path(sorted(glob.glob(str(HERE / "result-*.json")))[-1]).read_text())
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)
colors = {8704: "#2a78d6", 32768: "#eb6834", 131072: "#1baf7a"}
for c, col in colors.items():
    pts = [p for p in r["points"] if p["context"] == c]
    x = [p["batch"] for p in pts]
    a.plot(x, [p["tokens_per_s_gpu"] for p in pts], "-", color=col, lw=2, label=f"context {c // 1024}K (H200 holds {r['h200_max_requests'][str(c)]})")
    for p in pts:
        a.plot(p["batch"], p["tokens_per_s_gpu"], "o", ms=6, color=col, mfc=col if p["fits_h200"] else "white", mew=2)
    b.plot(x, [p["elasticity"]["HBM"] for p in pts], "-", color=col, lw=2)
    b.plot(x, [p["elasticity"]["network"] for p in pts], "--", color=col, lw=2)
for ax in (a, b):
    ax.set_xscale("log", base=2)
    ax.set_xlabel("decode batch per EP32 instance (32 H200)")
    ax.grid(color="#e6e6e3")
    ax.spines[["top", "right"]].set_visible(False)
a.set_ylabel("output tokens/s per GPU")
a.set_title("Decode throughput: filled = fits H200 HBM, hollow = needs more HBM", fontsize=10)
a.legend(frameon=False, fontsize=8, loc="upper left")
b.set_ylabel("round elasticity (resource at half rate)")
b.set_title("Solid: HBM bandwidth, dashed: network (compute < 0.1 everywhere)", fontsize=10)
b.set_ylim(0, 1)
fig.suptitle("Kimi-K3 decode on H200 (Tier-3 round pricing, O006)", fontsize=11)
fig.tight_layout()
fig.savefig(HERE / "decode_economics.png")
