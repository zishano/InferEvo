"""O009: on today's H200, which single lever is worth most? System-level
Tier-3 check of the explorer's ranking (model: network x2 +32 %, HBM
bandwidth x2 +17 %, compute x2 +17 %).

Scenarios (adapters.hypothetical, dilation 2): compute2, hbm-bw2, network2
(HBM capacity as H200) and H200 itself. Deployments (128 GPUs, prefill
P4 x PP4 x EP4 b8192 mc8 rd):
  D2 x EP32 b512   (H200 optimum)
  D2 x EP32 b1024
  D1 x EP64 b2048  (the explorer's choice with network x2)
Tier-3 capacity (D30), 8K/1K; best deployment per scenario.

    ./ie.sh outlook/O009_single_lever/run.py
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from adapters.cost_model import cost_model_version
from adapters.engines import source_identity
from adapters.topologies import Deployment
from agent import search

HERE = Path(__file__).parent
PREFILL = dict(hardware="h200", prefill_instances=4, prefill_ep=4, prefill_pp=4, prefill_budget=8192,
               prefill_moe_chunks=8, prefill_dispatch="ranks")
DEPS = {"D2xEP32 b512": Deployment(**PREFILL, decode_instances=2, decode_ep=32, decode_budget=512, decode_max_batch=512),
        "D2xEP32 b1024": Deployment(**PREFILL, decode_instances=2, decode_ep=32, decode_budget=1024, decode_max_batch=1024),
        "D1xEP64 b2048": Deployment(**PREFILL, decode_instances=1, decode_ep=64, decode_budget=2048, decode_max_batch=2048)}
SCEN = (None, "compute2", "hbm-bw2", "network2")
FIELDS = ("capacity_rps", "service_rps", "tokens_per_s_gpu", "tokens_per_s_user", "ttft_p99_ms", "tpot_p50_ms",
          "bottleneck", "wall_s")


def score(job):
    scen, name = job
    e = search.evaluate(search.Problem(hardware="h200", duration=300.0, tier=3, scenario=scen,
                                       decode_batches=search.DECODE_BATCHES + (1024, 2048)), DEPS[name])
    return job, {"deployment": DEPS[name].key, **{k: e.get(k) for k in FIELDS}}


def main():
    jobs = [(s, n) for s in SCEN for n in DEPS]
    with ThreadPoolExecutor(6) as pool:
        res = dict(pool.map(score, jobs))
    out = {s or "h200": {n: res[(s, n)] for n in DEPS} for s in SCEN}
    cmv = cost_model_version()
    (HERE / f"result-{cmv[:12]}.json").write_text(json.dumps(
        {"study": "O009", "results": out, "cost_model_version": cmv, "source_identity": source_identity()}, indent=1))
    base = max(r["capacity_rps"] for r in out["h200"].values())
    for s, rows in out.items():
        top = max(rows.values(), key=lambda r: r["capacity_rps"])
        print(f"\n{s}: best {top['capacity_rps']:.2f} req/s ({top['capacity_rps'] / base - 1:+.1%} vs H200)")
        for n, r in rows.items():
            print(f"  {n:14s} {r['capacity_rps']:6.2f} req/s  {r['tokens_per_s_gpu']:6.1f} tok/s/GPU  "
                  f"{r['tokens_per_s_user']:5.1f} tok/s/user  TPOT {r['tpot_p50_ms']:.1f} ms  {r['bottleneck']}")


if __name__ == "__main__":
    main()
