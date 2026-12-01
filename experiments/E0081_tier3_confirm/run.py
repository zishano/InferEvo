"""E0081: Tier-3 confirmation of the current optima and their ablations
(replaces the deferred Tier-2 confirmations, D28 / D29).

128 GPUs, 8K/1K Poisson, SLO TTFT 5 s / TPOT 50 ms. Per deployment:
Tier-1 capacity (600 s probes, the reports' numbers; n/a without a
validated surrogate) and Tier-3 capacity (300 s probes, direct decode-slot
stability test, prewarm + parallel probes). Optima: P4 PP4xEP4 mc8 rd
budget 4096 + D1 x EP64 b512; each ablation
changes one thing. H200 only (user, 2026-11-30: B300 is no longer tested).
Tier-3 capacities use D30 (capped at the measured service rate); Tier-1
results are reused from the result file when present.

    ./ie.sh experiments/E0081_tier3_confirm/run.py [case-prefix ...]
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from adapters.cost_model import cost_model_version
from adapters.engines import source_identity
from adapters.topologies import Deployment
from agent import search

HERE = Path(__file__).parent
PREFILL = dict(prefill_instances=4, prefill_ep=4, prefill_pp=4, prefill_budget=4096, prefill_moe_chunks=8,
               prefill_dispatch="ranks")
H200 = Deployment(hardware="h200", **PREFILL, decode_instances=1, decode_ep=64, decode_budget=512, decode_max_batch=512)


def decode(d, ep, batch):
    return replace(d, decode_instances=64 // ep, decode_ep=ep, decode_budget=batch, decode_max_batch=batch)


CASES = {
    "h200-optimum": H200,
    "h200-ep32-b256": decode(H200, 32, 256),
    "h200-budget2048": replace(H200, prefill_budget=2048),
    "h200-no-rank-dispatch": replace(H200, prefill_dispatch="leader"),
    "h200-no-expert-chunks": replace(H200, prefill_moe_chunks=1),
    # Tier-3 search optimum (D2 x EP32 b512, chunks 4) and the cross terms.
    "h200-ep32-b512": decode(H200, 32, 512),
    "h200-chunks4": replace(H200, prefill_moe_chunks=4),
    "h200-ep32-b512-chunks4": replace(decode(H200, 32, 512), prefill_moe_chunks=4),
}


PRIOR = {}                                       # Tier-1 results kept from earlier runs (unchanged by D30)


def score(name):
    d = CASES[name]
    out = {"deployment": d.key}
    if "tier1" in PRIOR.get(name, {}):
        out["tier1"] = PRIOR[name]["tier1"]
    else:
        out.update(_tier1(d))
    t0 = time.perf_counter()
    e3 = search.evaluate(search.Problem(hardware=d.hardware, duration=300.0, tier=3), d)
    out["tier3"] = {k: e3.get(k) for k in ("capacity_rps", "probe_capacity_rps", "service_rps", "tpot_p50_ms",
                                            "ttft_p99_ms", "tokens_per_s_gpu", "bottleneck")}
    out["tier3"]["wall_s"] = time.perf_counter() - t0
    return name, out


def _tier1(d):
    out = {}
    try:
        t0 = time.perf_counter()
        e1 = search.evaluate(search.Problem(hardware=d.hardware, duration=600.0), d)
        out["tier1"] = {k: e1[k] for k in ("capacity_rps", "tpot_p50_ms", "ttft_p99_ms", "tokens_per_s_gpu", "bottleneck")}
        out["tier1"]["wall_s"] = time.perf_counter() - t0
    except KeyError as exc:                      # no validated Tier-1 surrogate for this layout
        out["tier1"] = {"capacity_rps": None, "reason": str(exc)}
    return out


def main(prefixes):
    names = [n for n in CASES if not prefixes or any(n.startswith(p) for p in prefixes)]
    cmv = cost_model_version()
    path = HERE / f"result-{cmv[:12]}.json"
    done = json.loads(path.read_text())["cases"] if path.exists() else {}
    PRIOR.update(done)
    with ThreadPoolExecutor(4) as pool:          # the core cap bounds engine processes
        for name, r in pool.map(score, names):
            done[name] = r
            t1, t3 = r["tier1"]["capacity_rps"], r["tier3"]["capacity_rps"]
            print(f"{name:24s} Tier-1 {t1 if t1 is None else round(t1, 2)}  Tier-3 {t3:.2f} req/s  "
                  f"(Tier-3 {r['tier3']['wall_s'] / 60:.1f} min)", flush=True)
            path.write_text(json.dumps({"experiment": "E0081", "cost_model_version": cmv,
                                        "source_identity": source_identity(), "cases": done}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
