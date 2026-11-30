"""E0080: Tier-3 capacity of the H200 optimum (P4 PP4xEP4 mc8 rd budget 4096
+ D1 x EP64 b512), 128 GPUs, 8K/1K, SLO 5 s / 50 ms, 300 s probes with the
direct decode-slot stability test, parallel strategies (D29): prewarm of the
layout's round keys (24 processes), then 3 probes at a time. Records wall
time per phase; a first run on an empty cache measures the cold cost.

    ./ie.sh experiments/E0080_tier3_capacity/run.py
"""
import json
import time
from pathlib import Path

from adapters import steady
from adapters.cost_model import cost_model_version
from adapters.engines import source_identity
from adapters.tier3_engine import prewarm, tier3_config
from adapters.topologies import Deployment, tier2_config
from agent import search

HERE = Path(__file__).parent
DEP = Deployment(hardware="h200", prefill_instances=4, decode_instances=1, prefill_ep=4, prefill_pp=4,
                 prefill_budget=4096, prefill_moe_chunks=8, prefill_dispatch="ranks",
                 decode_ep=64, decode_budget=512, decode_max_batch=512)


def main():
    pb = search.Problem(hardware="h200", duration=300.0, tier=3)
    t0 = time.perf_counter()
    priced = prewarm(tier3_config(tier2_config(DEP)), pb.isl, pb.osl)
    t1 = time.perf_counter()
    cap = steady.capacity_parallel(lambda r: search.run(pb, DEP, r), 0.25, 1.0, steps=6)
    t2 = time.perf_counter()
    m = cap["at_rate"]
    out = {"deployment": DEP.key, "prewarm_s": t1 - t0, "keys_priced": sum(priced.values()),
           "capacity_search_s": t2 - t1, "probes": len(cap["probes"]), "capacity_rps": cap["rate"],
           "tpot_p50_ms": m["tpot_ms"]["p50"], "ttft_p99_ms": m["ttft_ms"]["p99"],
           "decode_slot_wait_s": m["decode_slot_wait_s"], "tokens_per_s_gpu": m["tokens_per_s_gpu"]}
    print(json.dumps(out))
    cmv = cost_model_version()
    path = HERE / f"result-{cmv[:12]}.json"
    runs = json.loads(path.read_text())["runs"] if path.exists() else []
    path.write_text(json.dumps({"experiment": "E0080", "cost_model_version": cmv, "source_identity": source_identity(),
                                "runs": runs + [out]}, indent=1))


if __name__ == "__main__":
    main()
