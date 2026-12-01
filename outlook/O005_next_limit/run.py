"""O005: after HBM, which resource limits next? System-level check of the
O004 inference (prefill compute-bound, decode network-bound at HBM x4).

The O003 optimum (unlimited HBM capacity, HBM bandwidth x4: P5 x D3 EP16
b128, prefill budget 8192, mc4, rank dispatch) and its P:D neighbours
(P4 x D4, P6 x D2), Tier-3 capacity (D30) under
  hbm-capacity-bw4            (O003 scenario)
  hbm-capacity-bw4-compute2   (+ compute x2)
  hbm-capacity-bw4-network2   (+ network x2)
128 GPUs, 8K/1K. Time dilation 4 in every scenario (adapters.hypothetical).

    ./ie.sh outlook/O005_next_limit/run.py
"""
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from adapters.cost_model import cost_model_version
from adapters.engines import source_identity
from adapters.topologies import Deployment
from agent import search

HERE = Path(__file__).parent
O003 = json.loads((HERE.parent / "O003_hbm_capacity_bw4" / "summary.json").read_text())
LEDGER = [json.loads(l) for l in (HERE.parent / "O003_hbm_capacity_bw4" / "ledger.jsonl").read_text().splitlines() if l]
BEST = Deployment.of(next(r["deployment"] for r in LEDGER if r["key"] == O003["best"]["key"]))
DEPLOYMENTS = {f"P{p}xD{8 - p}": replace(BEST, prefill_instances=p, decode_instances=8 - p) for p in (4, 5, 6)}
SCENARIOS = ("hbm-capacity-bw4", "hbm-capacity-bw4-compute2", "hbm-capacity-bw4-network2")
FIELDS = ("capacity_rps", "service_rps", "tokens_per_s_gpu", "tokens_per_s_user", "ttft_p99_ms", "tpot_p50_ms",
          "bottleneck", "wall_s")


def score(job):
    scen, name = job
    e = search.evaluate(search.Problem(hardware="h200", duration=300.0, tier=3, scenario=scen,
                                       decode_batches=search.DECODE_BATCHES + (1024, 2048)), DEPLOYMENTS[name])
    return job, {"deployment": DEPLOYMENTS[name].key, **{k: e.get(k) for k in FIELDS}}


def main():
    jobs = [(s, n) for s in SCENARIOS for n in DEPLOYMENTS]
    with ThreadPoolExecutor(4) as pool:
        res = dict(pool.map(score, jobs))
    out = {s: {n: res[(s, n)] for n in DEPLOYMENTS} for s in SCENARIOS}
    cmv = cost_model_version()
    (HERE / f"result-{cmv[:12]}.json").write_text(json.dumps(
        {"study": "O005", "results": out, "cost_model_version": cmv, "source_identity": source_identity()}, indent=1))
    base = max(r["capacity_rps"] for r in out[SCENARIOS[0]].values())
    for s in SCENARIOS:
        top = max(out[s].values(), key=lambda r: r["capacity_rps"])
        print(f"\n{s}: best {top['capacity_rps']:.2f} req/s ({top['capacity_rps'] / base - 1:+.1%} vs HBM x4)")
        for n, r in out[s].items():
            print(f"  {n}: {r['capacity_rps']:6.2f} req/s  {r['tokens_per_s_gpu']:6.1f} tok/s/GPU  "
                  f"{r['tokens_per_s_user']:6.1f} tok/s/user  TTFT p99 {r['ttft_p99_ms'] / 1e3:.2f} s  "
                  f"TPOT {r['tpot_p50_ms']:.1f} ms  {r['bottleneck']}  ({r['wall_s'] / 60:.0f} min)")


if __name__ == "__main__":
    main()
