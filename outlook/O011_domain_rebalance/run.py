"""O011: does a 32-GPU NVLink domain pay off once the GPUs it frees in decode
go to prefill? (O010 kept P:D at 64:64 and stayed prefill-bound; the
explorer's optimum with domain 32 is P6 x PP4xEP4 + D1 x EP32.)

Tier-3 capacity (D30), 128 GPUs, 8K/1K, prefill P6 x PP4 x EP4 b8192 mc8 rd
(96 GPUs) + decode D1 x EP32 (32 GPUs) at max batch 1024 / 1200 (the worker's
memory check - weights + KV at 9216 tokens + activation arena - holds about
1263; b1280 failed with OOM), on H200 (NVLink domain 8) and with a 32-GPU
NVLink domain (adapters.hypothetical "domain32").

    ./ie.sh outlook/O011_domain_rebalance/run.py
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from adapters.cost_model import cost_model_version
from adapters.engines import source_identity
from adapters.topologies import Deployment
from agent import search

HERE = Path(__file__).parent
FIELDS = ("capacity_rps", "service_rps", "tokens_per_s_gpu", "tokens_per_s_user", "ttft_p99_ms", "tpot_p50_ms",
          "bottleneck", "wall_s")


def dep(batch):
    return Deployment(hardware="h200", prefill_instances=6, prefill_ep=4, prefill_pp=4, prefill_budget=8192,
                      prefill_moe_chunks=8, prefill_dispatch="ranks", decode_instances=1, decode_ep=32,
                      decode_budget=batch, decode_max_batch=batch)


JOBS = [(None, 1024), ("domain32", 1024), ("domain32", 1200)]


def score(job):
    scen, b = job
    e = search.evaluate(search.Problem(hardware="h200", duration=300.0, tier=3, scenario=scen), dep(b))
    return job, {"deployment": dep(b).key, **{k: e.get(k) for k in FIELDS}}


def main():
    with ThreadPoolExecutor(3) as pool:
        res = dict(pool.map(score, JOBS))
    out = {f"{s or 'h200'} b{b}": r for (s, b), r in res.items()}
    cmv = cost_model_version()
    (HERE / f"result-{cmv[:12]}.json").write_text(json.dumps(
        {"study": "O011", "results": out, "cost_model_version": cmv, "source_identity": source_identity()}, indent=1))
    for k, r in out.items():
        print(f"{k:16s} {r['capacity_rps']:6.2f} req/s  {r['tokens_per_s_gpu']:6.1f} tok/s/GPU  {r['tokens_per_s_user']:5.1f} "
              f"tok/s/user  TPOT {r['tpot_p50_ms']:.1f} ms  TTFT p99 {r['ttft_p99_ms'] / 1e3:.2f} s  {r['bottleneck']}")


if __name__ == "__main__":
    main()
