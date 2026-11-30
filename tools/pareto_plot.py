"""Pareto-front chart of search ledgers (display only): x = tok/s/user
(p50 of 1 / TPOT), y = output tok/s/GPU, both at each deployment's SLO
capacity point. Every evaluation is a faint dot; each ledger's front (no
other evaluation is higher on both axes) is a line. Writes an HTML page,
or a PNG image when the output ends in .png.

    ./ie.sh tools/pareto_plot.py out.png "Tier-3 search=<ledger>" "Tier-1 search=<ledger>"
"""
import html
import json
import sys
from pathlib import Path


def series(label, path):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    pts = [{"u": r["tokens_per_s_user"], "g": r["tokens_per_s_gpu"], "cap": r["capacity_rps"], "key": r["key"],
            "ttft": (r["ttft_p99_ms"] or 0) / 1e3, "tpot": r["tpot_p50_ms"] or 0, "bound": r["bottleneck"]}
           for r in rows if r["capacity_rps"] > 0]
    front, best = [], -1.0
    for p in sorted(pts, key=lambda p: (-p["g"], -p["u"])):
        if p["u"] > best:
            front.append(p)
            best = p["u"]
    front.sort(key=lambda p: p["u"])
    return {"label": label, "file": Path(path).name, "evals": len(rows), "points": pts, "front": front}


def png(out, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors, styles = ["#2a78d6", "#eb6834"], [("-", "o", None), ("--", "o", "white")]
    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=150)
    for i, d in enumerate(data):
        col, (ls, mk, face) = colors[i % 2], styles[i % 2]
        front = {p["key"] for p in d["front"]}
        rest = [p for p in d["points"] if p["key"] not in front]
        ax.scatter([p["u"] for p in rest], [p["g"] for p in rest], s=12, color=col, alpha=0.25, linewidths=0)
        ax.plot([p["u"] for p in d["front"]], [p["g"] for p in d["front"]], ls, color=col, lw=2, marker=mk, ms=6,
                mfc=face or col, mec=col, mew=2, label=f"{d['label']} front ({len(d['front'])} of {d['evals']})")
        if d["front"]:
            top = d["front"][0]
            ax.annotate(f"{top['g']:.1f} tok/s/GPU, {top['u']:.1f} tok/s/user\n{top['key']}",
                        (top["u"], top["g"]), xytext=(12, -6 - 26 * i), textcoords="offset points", fontsize=8,
                        color="#333")
    ax.scatter([], [], s=12, color="#888", alpha=0.4, label="other evaluations")
    ax.set_xlabel("tok/s/user  (per-user decode speed, 1 / TPOT p50)")
    ax.set_ylabel("tok/s/GPU  (output tokens, all 128 GPUs)")
    ax.set_title("H200 Pareto front, 128 GPUs, ISL 8192 / OSL 1024, SLO TTFT <= 5 s, TPOT <= 50 ms", fontsize=11)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(color="#e6e6e3")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out)


def main(out, specs):
    data = [series(*s.split("=", 1)) for s in specs]
    if str(out).endswith(".png"):
        png(out, data)
        for d in data:
            print(f"{d['label']}: {d['evals']} evaluations, {len(d['front'])} on the front")
        return
    page = Path(__file__).with_name("pareto_plot.html").read_text()
    page = page.replace("/*DATA*/[]", json.dumps(data)).replace(
        "<!--SOURCES-->", " · ".join(f"{html.escape(d['label'])}: {html.escape(d['file'])} ({d['evals']} evaluations)"
                                     for d in data))
    Path(out).write_text(page)
    for d in data:
        print(f"{d['label']}: {d['evals']} evaluations, {len(d['front'])} on the front")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
