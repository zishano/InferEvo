"""E0079: Tier-3 (D29) against recorded Tier-2 runs (no new Tier-2 runs).

Every recorded Tier-2 run whose workload is reproducible is replayed on
Tier-3 with the identical deployment and workload, and compared on the
metrics of its experiment:
  E0052  P1:D1 8K/1K, 240 calls at 2.4 / 2.8 req/s (official, fp8), steady window
  E0062  decode fits EP32 b256, EP64 b512 / b1024 (tiny-prompt bursts A, B)
  E0068  decode fits EP16 b256, EP32 b512 (bursts A, B)
  E0071  prefill PP4xEP4 mc8 rd fits (A, B) and budget 4096 / 8192 checks
Bursts use the whole run (warm = cool = 0), as the fits did. Tier-3 cost is
reported per case (round-cache misses dominate; caches persist per layout).

    ./ie.sh experiments/E0079_tier3_validation/run.py [case-prefix ...]
"""
import importlib.util
import json
import multiprocessing
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from adapters import steady, tier1_engine as te, workloads
from adapters.cost_model import cost_model_version
from adapters.engines import source_identity
from adapters.fit_layout import RUN_A, RUN_B, layout_dep
from adapters.tier3_engine import tier3_config
from adapters.topologies import tier2_config

HERE = Path(__file__).parent
E = HERE.parent
SLO = {"ttft_s": 5.0, "tpot_s": 0.05}


def _e0052():
    spec = importlib.util.spec_from_file_location("e0052", E / "E0052_instance_tier2_confirm" / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CASES


def cases():
    out = {}
    for name, (dep, wl) in _e0052().items():
        out[f"e0052-{name}"] = (dep, wl, E / "E0052_instance_tier2_confirm" / "tier2" / f"{name}.jsonl", 0.1)
    for exp, fits, seeds in (("E0062_large_decode_instances", (("h200", 32, 256), ("b300", 32, 256), ("h200", 64, 512),
                                                                ("b300", 64, 512), ("b300", 64, 1024)), (62, 63)),
                             ("E0068_decode_batch16", (("h200", 16, 256), ("b300", 16, 256), ("h200", 32, 512),
                                                       ("b300", 32, 512)), (68, 69))):
        for hw, ep, batch in fits:
            dep = layout_dep(hw, 4, ep, 1, decode_batch=batch)
            heldout = 300 if (exp, hw, ep, batch) == ("E0068_decode_batch16", "h200", 16, 256) else batch * 3 // 2
            folder = E / exp / f"{hw}-tp4-ep{ep}-pp1-b{batch}" / "tier2"
            out[f"{exp[:5].lower()}-{hw}-ep{ep}-b{batch}-A"] = (dep, (batch, 1000.0, 16, 96, seeds[0]),
                                                                  folder / f"A-{dep.key}.jsonl", 0.0)
            out[f"{exp[:5].lower()}-{hw}-ep{ep}-b{batch}-B"] = (dep, (heldout, 1000.0, 32, 128, seeds[1]),
                                                                  folder / f"B-{dep.key}.jsonl", 0.0)
    options = {"moe_chunks": 8, "dispatch": "ranks"}
    for hw in ("h200", "b300"):
        folder = E / "E0071_prefill_budgets" / f"{hw}-tp4-ep4-pp4-mc8-rd" / "tier2"
        dep = layout_dep(hw, 4, 4, 4, options=options)
        out[f"e0071-{hw}-A"] = (dep, RUN_A, folder / f"A-{dep.key}.jsonl", 0.0)
        out[f"e0071-{hw}-B"] = (dep, RUN_B, folder / f"B-{dep.key}.jsonl", 0.0)
        for budget in (4096, 8192):
            d = layout_dep(hw, 4, 4, 4, budget=budget, options=options)
            out[f"e0071-{hw}-budget{budget}"] = (d, (24, 1.5, 8192, 64, 71), folder / f"budget{budget}-{d.key}.jsonl", 0.0)
    return {k: v for k, v in out.items() if v[2].exists()}


def pick(m):
    return {"ttft_p50": m["ttft_ms"]["p50"], "ttft_p99": m["ttft_ms"]["p99"], "tpot_p50": m["tpot_ms"]["p50"],
            "tok_s_gpu": m["tokens_per_s_gpu"]}


def run(item):
    name, (dep, wl, recorded, window) = item
    with tempfile.TemporaryDirectory(prefix="e0079-") as tmp:
        tmp = Path(tmp)
        te.write_config(tier3_config(tier2_config(dep)), tmp / "c.toml")
        rows = workloads.fixed(*wl[:4], seed=wl[4])
        t0 = time.perf_counter()
        te.run(tmp / "c.toml", workloads.write(rows, tmp / "w.jsonl"), tmp / "r.jsonl")
        wall = time.perf_counter() - t0
        t3 = pick(steady.metrics(tmp / "r.jsonl", dep.gpus, SLO, warm=window, cool=window))
    t2 = pick(steady.metrics(recorded, dep.gpus, SLO, warm=window, cool=window))
    return name, {"deployment": dep.key, "workload": list(wl), "tier3_wall_s": wall, "tier3": t3, "tier2": t2,
                  "rel_err": {k: t3[k] / t2[k] - 1 for k in t3}, "recorded": str(recorded.relative_to(E))}


def main(prefixes):
    todo = {k: v for k, v in cases().items() if not prefixes or any(k.startswith(p) for p in prefixes)}
    out = {}
    with ProcessPoolExecutor(min(16, len(todo)), mp_context=multiprocessing.get_context("fork")) as pool:
        for name, r in pool.map(run, sorted(todo.items())):
            out[name] = r
            e = r["rel_err"]
            print(f"{name:34s} TTFT p50 {e['ttft_p50']:+.1%} p99 {e['ttft_p99']:+.1%}  TPOT p50 {e['tpot_p50']:+.1%}  "
                  f"tok/s/GPU {e['tok_s_gpu']:+.1%}  ({r['tier3_wall_s']:.0f} s)", flush=True)
    cmv = cost_model_version()
    path = HERE / f"result-{cmv[:12]}.json"
    old = json.loads(path.read_text())["cases"] if path.exists() else {}
    path.write_text(json.dumps({"experiment": "E0079", "cost_model_version": cmv, "source_identity": source_identity(),
                                "cases": {**old, **out}}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
