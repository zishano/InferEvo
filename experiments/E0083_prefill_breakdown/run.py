"""E0083: where the prefill round of the Tier-3 H200 optimum spends its time.

Optimum (E0081/E0082): P4 x (TP4, PP4 x EP4, 16 GPUs on 2 nodes), expert
chunking 8, rank dispatch, budget 8192 + D2 x EP32 b512; prefill-bound at
21.43 req/s. At 8K/1K one prefill round is one request's whole 8192-token
prompt (q 8192, kv 0, one logits row).

A. Graph (no contention): the round's exported operator graph; each
   operator's isolated time (validation.round_bounds.isolated_time);
   critical path split by operator category and by the resource that bounds
   each operator; per-GPU resource loads; critical path with one category
   twice as fast.
B. Engine (with contention, as Tier-3 prices rounds): the round's makespan
   at peak rates and with compute / HBM / network derated to half
   (elasticity = (t / t0 - 1) / (2 - 1), the search's attribution method),
   priced by `simthesizer --price-rounds` into a temporary cache.

Analysis only: no capacity probes.

    ./ie.sh experiments/E0083_prefill_breakdown/run.py
"""
import collections
import copy
import json
import re
import subprocess
import tempfile
from pathlib import Path

from adapters.cost_model import cost_model_version
from adapters.engines import SIMTHESIZER, enable_bridge_imports, source_identity
from adapters.tier3_engine import tier3_config
from adapters.topologies import Deployment, tier2_config
from validation.round_bounds import isolated_time

HERE = Path(__file__).parent
OPT = Deployment(hardware="h200", prefill_instances=4, prefill_ep=4, prefill_pp=4, prefill_budget=8192,
                 prefill_moe_chunks=8, prefill_dispatch="ranks",
                 decode_instances=2, decode_ep=32, decode_budget=512, decode_max_batch=512)
ROW = [8192, 0, 1]                     # (q, kv, logits rows): one whole 8K prompt
DERATE = 0.5

CATEGORIES = [                         # first match wins; tested on the normalized name
    ("TP all-gather / reduce", r"all_gather|reduce"),
    ("MoE dispatch / combine", r"dispatch|combine"),
    ("MoE routed-expert GEMM", r"^expert_(up|down)"),
    ("Shared expert", r"^sw_"),
    ("MoE router", r"^(gate|routed_)"),
    ("Attention core (KDA / MLA)", r"^(sa|mla|kda_core|attn_core)"),
    ("Attention projections", r"^(kda_|wq|wkv|wk|wv|wo|output_gate|attn_gate|q_|kv_)"),
    ("Dense FFN", r"^dense_"),
    ("PP stage transfer", r"^pp#"),
    ("Norm / residual / elementwise", r"norm|res|add|bridge|fan|append|state_store|beta"),
]


def kind(op):
    n = op["work"].get("details", {}).get("name", "?")
    n = re.sub(r"^request\d+\.", "", n)
    n = re.sub(r"^layer\d+\.", "", n)
    n = re.sub(r"\.(rank|chunk|expert|e|r|c|g)\d+", "", n)
    return re.sub(r"\d+", "#", n)


def category(k):
    return next((c for c, pat in CATEGORIES if re.search(pat, k)), "Other (embedding, logits, I/O)")


def bound_by(work):
    """Resource type of the operator's slowest demand component."""
    best, res = -1.0, "none"
    for d in work["demands"]:
        for r, v in d["resources"].items():
            if v > best:
                best, res = v, r.split(":")[0]
    return {"hbm": "HBM", "fabric": "network", "compute": "compute"}.get(res, res)


def critical(ops, times):
    fin, arg = {}, {}
    for o in ops:                                  # exported in topological order
        ps = o["parents"]
        best = max(ps, key=fin.__getitem__) if ps else None
        fin[o["id"]] = (fin[best] if best is not None else 0.0) + times[o["id"]]
        arg[o["id"]] = best
    end = max(fin, key=fin.get)
    path, n = [], end
    while n is not None:
        path.append(n)
        n = arg[n]
    return fin[end], path


def graph_analysis(runner):
    enable_bridge_imports()
    from rooflang_bridge.kimi_k3_shared import KimiTemplate
    t = KimiTemplate(runner["tp"], runner["ep"], runner["hardware"], runner["routing_seed"], stage="p",
                     pp=runner["pp"], expert_tp=runner.get("expert_tp", 1), lowering=runner["lowering"],
                     attention_groups=runner.get("attention_groups"))
    ops = t.export([{"q_len": ROW[0], "kv_len": ROW[1], "lm_head_len": ROW[2]}], [0], details=True)["operations"]
    byid = {o["id"]: o for o in ops}
    times = {o["id"]: isolated_time(o["work"]) for o in ops}
    cats = {o["id"]: category(kind(o)) for o in ops}
    cp, path = critical(ops, times)
    on_path = collections.defaultdict(float)
    on_path_res = collections.defaultdict(float)
    for n in path:
        on_path[cats[n]] += times[n]
        on_path_res[bound_by(byid[n]["work"])] += times[n]
    serial = collections.defaultdict(float)
    for n, x in times.items():
        serial[cats[n]] += x
    load = collections.defaultdict(float)
    for o in ops:
        for d in o["work"]["demands"]:
            for r, v in d["resources"].items():
                load[r] += v
    per_type = {}
    for r, v in load.items():
        t_ = {"hbm": "HBM", "fabric": "network", "compute": "compute"}.get(r.split(":")[0], r.split(":")[0])
        per_type[t_] = max(per_type.get(t_, 0.0), v)
    faster = {}
    for c in sorted(set(cats.values())):           # one category twice as fast
        scaled = {n: x / 2 if cats[n] == c else x for n, x in times.items()}
        faster[c] = critical(ops, scaled)[0]
    return {"operations": len(ops), "critical_path_s": cp, "serial_s": sum(times.values()),
            "critical_by_category_s": dict(on_path), "critical_by_resource_s": dict(on_path_res),
            "serial_by_category_s": dict(serial), "max_load_per_gpu_s": per_type,
            "critical_path_if_category_2x_faster_s": faster}


def engine_round(runner, efficiency=None):
    r = copy.deepcopy({k: v for k, v in runner.items() if k != "kind"})
    if efficiency:
        r["hardware"] = dict(r["hardware"], efficiency=efficiency)
    binary = SIMTHESIZER / "target" / "release" / "simthesizer"
    with tempfile.TemporaryDirectory(prefix="e0083-") as tmp:
        cache = Path(tmp) / "cache.jsonl"
        r["round_cache"] = dict(r["round_cache"], path=str(cache))
        spec = Path(tmp) / "spec.json"
        spec.write_text(json.dumps({"runner": r, "batches": [[ROW]], "shard": [0, 1]}))
        subprocess.run([str(binary), "--price-rounds", str(spec)], check=True, capture_output=True, text=True)
        return json.loads(cache.read_text().splitlines()[-1])["seconds"]


def main():
    cfg = tier3_config(tier2_config(OPT))
    runner = cfg["system"]["prefill_instances"][0]["model_runner"]
    fractions = runner["round_cache"]["stage_fractions"]
    g = graph_analysis(runner)
    with __import__("concurrent.futures").futures.ThreadPoolExecutor(4) as pool:
        jobs = {"peak": None, "compute x0.5": {"compute": DERATE}, "HBM x0.5": {"memory": DERATE},
                "network x0.5": {"network": DERATE}}
        times = dict(zip(jobs, pool.map(lambda e: engine_round(runner, e), jobs.values())))
    t0 = times["peak"]
    elasticity = {k: (v / t0 - 1) / (1 / DERATE - 1) for k, v in times.items() if k != "peak"}
    stage = t0 * max(fractions)
    out = {"experiment": "E0083", "deployment": OPT.key, "round": {"q": ROW[0], "kv": ROW[1], "lm": ROW[2]},
           "stage_fractions": fractions, "graph": g, "engine_round_s": times, "elasticity": elasticity,
           "stage_time_s": stage, "prefill_tokens_per_s_per_instance": ROW[0] / stage,
           "cost_model_version": cost_model_version(), "source_identity": source_identity()}
    (HERE / f"result-{out['cost_model_version'][:12]}.json").write_text(json.dumps(out, indent=1))

    cp = g["critical_path_s"]
    print(f"round: {ROW[0]}-token prompt, {g['operations']} operators, PP{runner['pp']} x EP{runner['ep']}, TP{runner['tp']}")
    print(f"engine round {t0 * 1e3:.1f} ms (critical path alone {cp * 1e3:.1f} ms, serial sum {g['serial_s'] * 1e3:.0f} ms); "
          f"slowest stage {stage * 1e3:.1f} ms -> {ROW[0] / stage:,.0f} prompt tokens/s per instance")
    print("max load per GPU: " + ", ".join(f"{k} {v * 1e3:.1f} ms" for k, v in g["max_load_per_gpu_s"].items()))
    print("\ncritical path by category              ms   share   CP if 2x faster")
    for c, v in sorted(g["critical_by_category_s"].items(), key=lambda kv: -kv[1]):
        f = g["critical_path_if_category_2x_faster_s"][c]
        print(f"  {c:34s} {v * 1e3:7.1f}  {v / cp:6.1%}   {f * 1e3:7.1f} ms ({f / cp - 1:+.1%})")
    print("\ncritical path by bounding resource: " + ", ".join(
        f"{k} {v * 1e3:.1f} ms ({v / cp:.0%})" for k, v in sorted(g["critical_by_resource_s"].items(), key=lambda kv: -kv[1])))
    print("\nengine round with one resource at half rate: " + ", ".join(
        f"{k} {times[k] * 1e3:.1f} ms (elasticity {e:.2f})" for k, e in elasticity.items()))


if __name__ == "__main__":
    main()
