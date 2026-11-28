"""E0065: AFD potential from the cost model's own decode-round graphs.

Attention-FFN disaggregation (AFD) moves the routed experts of a decode
instance onto separate "FFN" GPUs. On homogeneous GPUs it cannot beat
colocated wide EP under a roofline (same bytes over the same GPUs, plus
micro-batching to keep both sides busy re-reads weights); its upside is
hetero hardware *if* attention and experts speed up differently from
H200 to B300. This measures that, per operator group, from the exported
round graph (the same graph Tier-2 prices): each group's bound = its max
per-resource total service (validation.round_bounds), group alone.

    ./ie.sh experiments/E0065_afd_potential/run.py
"""
import json
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from adapters import tier1
from adapters.cost_model import cost_model_version
from adapters.engines import source_identity

HERE = Path(__file__).parent
GROUPS = {   # kernel name -> group; AFD's FFN side = "routed experts"
    "routed experts": {"expert_up", "expert_down", "dispatch", "combine"},
    "shared experts": {"sw_up", "sw_down"},
    "attention core": {"sa", "state_store"},
}
CONTEXT = 8704                   # mean decode context of 8K/1K (8192 + 512)
CASES = [(16, 128), (32, 256), (64, 512), (32, 1024), (32, 2048), (32, 4096)]


def group_of(name):
    m = re.search(r"layer\d+\.([^.]+)", name)
    kernel = m.group(1) if m else ""
    return next((g for g, ks in GROUPS.items() if kernel in ks), "other attention-side")


def bounds(args):
    hw, ep, batch = args
    t = tier1._template(hw, 4, ep, "d", None, pp=1)
    try:
        ops = t.export([{"q_len": 1, "kv_len": CONTEXT, "lm_head_len": 1}] * batch, list(range(batch)),
                       details=True)["operations"]
    except ValueError as e:                              # state + weights exceed HBM
        return {"infeasible": str(e)}
    load = defaultdict(lambda: defaultdict(float))       # group -> resource -> s
    for op in ops:
        g = group_of(op["work"]["details"]["name"])
        for d in op["work"]["demands"]:
            for r, v in d["resources"].items():
                load[g][r] += v
                load["all"][r] += v
    out = {}
    for g, res in load.items():
        kind = defaultdict(float)
        for r, v in res.items():
            kind[r.split(":")[0]] = max(kind[r.split(":")[0]], v)
        out[g] = {"bound_ms": max(res.values()) * 1e3, "by_kind_ms": {k: v * 1e3 for k, v in kind.items()}}
    return out


def main():
    jobs = [(hw, ep, b) for ep, b in CASES for hw in ("h200", "b300")]
    with ProcessPoolExecutor(len(jobs)) as pool:
        res = dict(zip(jobs, pool.map(bounds, jobs)))
    table = {}
    for ep, b in CASES:
        h, bb = res["h200", ep, b], res["b300", ep, b]
        if "infeasible" in h or "infeasible" in bb:
            table[f"EP{ep} b{b}"] = {"h200": h.get("infeasible", "ok"), "b300": bb.get("infeasible", "ok")}
            print(f"EP{ep} batch {b}: infeasible -", table[f"EP{ep} b{b}"], flush=True)
            continue
        row = {g: {"h200_ms": h[g]["bound_ms"], "b300_ms": bb[g]["bound_ms"],
                   "b300_speedup": h[g]["bound_ms"] / bb[g]["bound_ms"],
                   "h200_kind_ms": h[g]["by_kind_ms"], "b300_kind_ms": bb[g]["by_kind_ms"]} for g in h}
        table[f"EP{ep} b{b}"] = row
        print(f"EP{ep} batch {b} (context {CONTEXT}): group bound H200 / B300 ms, B300 speedup, binding resource")
        for g in ["all", "routed experts", "shared experts", "attention core", "other attention-side"]:
            r = row[g]
            bind = lambda kinds: max(kinds, key=kinds.get)
            print(f"  {g:22s} {r['h200_ms']:8.2f} / {r['b300_ms']:7.2f}  x{r['b300_speedup']:.2f}  "
                  f"({bind(r['h200_kind_ms'])} / {bind(r['b300_kind_ms'])})", flush=True)
    cmv = cost_model_version()
    (HERE / f"result-{cmv[:12]}.json").write_text(json.dumps(
        {"experiment": "E0065", "cost_model_version": cmv, "source_identity": source_identity(),
         "context": CONTEXT, "groups": {g: sorted(k) for g, k in GROUPS.items()}, "table": table}, indent=1))


if __name__ == "__main__":
    main()
