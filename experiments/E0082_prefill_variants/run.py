"""E0082: prefill-side variants of the Tier-3 H200 optimum (E0081: P4 PP4 x
EP4 budget 4096 mc8 rd + D2 x EP32 b512, 21.43 req/s, prefill-bound,
TTFT p99 4.4 s). 128 GPUs, 8K/1K Poisson, SLO TTFT 5 s / TPOT 50 ms,
Tier-3 only (300 s probes, direct stability test). Each variant changes one
prefill-side thing; TP variants change both sides (the state handoff needs
equal attention TP). Variants the launcher or check() refuse are recorded
as infeasible. Capacities use D30 (capped at the measured service rate).

    ./ie.sh experiments/E0082_prefill_variants/run.py [case-prefix ...]
"""
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from adapters.cost_model import cost_model_version
from adapters.engines import source_identity
from adapters.topologies import Deployment, check, tier2_config
from agent import search

HERE = Path(__file__).parent
BASE = Deployment(hardware="h200", prefill_instances=4, prefill_ep=4, prefill_pp=4, prefill_budget=4096,
                  prefill_moe_chunks=8, prefill_dispatch="ranks",
                  decode_instances=2, decode_ep=32, decode_budget=512, decode_max_batch=512)

CASES = {
    "base": BASE,
    "pp2-ep8": replace(BASE, prefill_ep=8, prefill_pp=2),
    "pp1-ep16": replace(BASE, prefill_ep=16, prefill_pp=1),
    "pp8-ep4": replace(BASE, prefill_instances=2, prefill_pp=8),
    "ep2-etp2": replace(BASE, prefill_ep=2, prefill_etp=2),
    "budget8192": replace(BASE, prefill_budget=8192),
    # P:D 5:3; an EP16 decode instance holds 176 requests of 9216 tokens -> b128
    "p5-d3ep16-b128": replace(BASE, prefill_instances=5, decode_instances=3, decode_ep=16,
                              decode_budget=128, decode_max_batch=128),
    "tp2": replace(BASE, prefill_tp=2, decode_tp=2),
    # TP8 needs >= 8 GPUs per prefill stage -> PP2 x EP8
    "tp8-pp2-ep8": replace(BASE, prefill_tp=8, decode_tp=8, prefill_ep=8, prefill_pp=2),
}
FIELDS = ("capacity_rps", "probe_capacity_rps", "service_rps", "tokens_per_s_gpu", "tokens_per_s_user", "prefill_tokens_per_s_gpu",
          "decode_tokens_per_s_gpu", "ttft_p99_ms", "tpot_p50_ms", "bottleneck", "wall_s")


def score(name):
    d = CASES[name]
    out = {"deployment": d.key, "gpus": d.gpus}
    pb = search.Problem(hardware=d.hardware, duration=300.0, tier=3)
    why = check(d, pb.context)
    if why:
        return name, {**out, "infeasible": why}
    try:
        tier2_config(d)
    except subprocess.CalledProcessError as exc:
        lines = (exc.stderr or b"").decode(errors="replace").strip().splitlines()
        return name, {**out, "infeasible": ["launcher: " + (lines[-1] if lines else str(exc))]}
    e = search.evaluate(pb, d)
    return name, {**out, **{k: e.get(k) for k in FIELDS}}


def main(prefixes):
    names = [n for n in CASES if not prefixes or any(n.startswith(p) for p in prefixes)]
    assert all(CASES[n].gpus == 128 for n in names), {n: CASES[n].gpus for n in names}
    cmv = cost_model_version()
    path = HERE / f"result-{cmv[:12]}.json"
    done = json.loads(path.read_text())["cases"] if path.exists() else {}
    t0 = time.perf_counter()
    with ThreadPoolExecutor(4) as pool:          # the core cap bounds engine processes
        for name, r in pool.map(score, names):
            done[name] = r
            if "infeasible" in r:
                print(f"{name:16s} infeasible: {r['infeasible'][0]}", flush=True)
            else:
                print(f"{name:16s} {r['capacity_rps']:6.2f} req/s  {r['tokens_per_s_gpu']:6.1f} tok/s/GPU  "
                      f"{r['tokens_per_s_user']:5.1f} tok/s/user  TTFT p99 {r['ttft_p99_ms'] / 1e3:.2f} s  "
                      f"TPOT {r['tpot_p50_ms']:.1f} ms  {r['bottleneck']}  ({r['wall_s'] / 60:.1f} min)", flush=True)
            path.write_text(json.dumps({"experiment": "E0082", "cost_model_version": cmv,
                                        "source_identity": source_identity(), "cases": done}, indent=1))
    print(f"wall {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main(sys.argv[1:])
