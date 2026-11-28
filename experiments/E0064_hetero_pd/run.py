"""E0064: heterogeneous P/D on a 128-GPU fleet of 64 B300 + 64 H200 (Phase 5).

Question: with a fixed mixed fleet, is one P/D deployment that puts prefill
and decode on different GPU types better than two homogeneous 64-GPU
deployments? Comparative advantage in this cost model: B300 prefill ~1.9x
H200 (native FP4 vs W4A16 at BF16 rate), decode ~1.67x (HBM 8 vs 4.8 TB/s).
  homogeneous: the 64-GPU optima of H200 and B300 (searches
               20261128-*-64gpu-*), capacities summed
  hetero B->H: prefill 4 x 16 B300 (PP4xEP4 mc8 rd) + decode H200 (4 x EP16
               b128 | 2 x EP32 b256)
  hetero H->B: prefill 4 x 16 H200 + decode B300 (4 x EP16 b128 | 2 x EP32 b256)
Spine between the pods: topologies.SPINE (3200 GB/s, ASSUMED) and an 8:1
oversubscribed 400 GB/s variant. 8K/1K, SLO 5 s / 50 ms, 600 s probes, Tier-1.

    ./ie.sh experiments/E0064_hetero_pd/run.py <h200-64 ledger> <b300-64 ledger>
"""
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from adapters.cost_model import cost_model_version
from adapters.engines import source_identity
from adapters.topologies import Deployment, tier2_config
from agent import search
from agent import search as S

HERE = Path(__file__).parent
SLOW_SPINE = {"bandwidth_gbs": 400.0, "latency_us": 5.0}


def hetero(p_hw, d_hw, d_ep, batch):
    return Deployment(hardware=p_hw, decode_hardware=d_hw, prefill_instances=4, decode_instances=64 // d_ep,
                      prefill_ep=4, prefill_pp=4, prefill_budget=2048, prefill_moe_chunks=8,
                      prefill_dispatch="ranks", decode_ep=d_ep, decode_budget=batch, decode_max_batch=batch)


def best(ledger):
    rows = [json.loads(l) for l in Path(ledger).read_text().splitlines() if l.strip()]
    return Deployment.of(max(rows, key=lambda e: e["capacity_rps"])["deployment"])


_TIER2 = S.tier2_config


def score(args):
    d, gpus, spine = args
    pb = search.Problem(hardware=d.hardware, gpus=gpus, duration=600.0)
    # Every job sets the spine its runs use (pool workers may be reused).
    S.tier2_config = (lambda dep, *a, **k: _TIER2(dep, spine=spine)) if spine else _TIER2
    if not search.legal(pb, d) or d.gpus != gpus:
        return None
    e = search.evaluate(pb, d)
    return {k: e[k] for k in ("capacity_rps", "tokens_per_s_gpu", "tokens_per_s_user", "tpot_p50_ms",
                              "ttft_p99_ms", "bottleneck")}


def main(h200_64, b300_64):
    homo = {"h200 x64": best(h200_64), "b300 x64": best(b300_64)}
    het = {f"{p}->{d} EP{ep} b{b}": hetero(p, d, ep, b) for p, d in (("b300", "h200"), ("h200", "b300"))
           for ep, b in ((16, 128), (32, 256))}
    jobs = [(n, d, 64, None) for n, d in homo.items()] + [(n, d, 128, None) for n, d in het.items()] + \
           [(n + " slow spine", d, 128, SLOW_SPINE) for n, d in het.items()]
    for _, d, _, spine in jobs:
        tier2_config(d, spine=spine)
    with ProcessPoolExecutor(len(jobs), mp_context=multiprocessing.get_context("fork")) as pool:
        res = dict(zip([n for n, *_ in jobs], pool.map(score, [(d, g, s) for _, d, g, s in jobs])))
    homo_sum = sum(res[n]["capacity_rps"] for n in homo)
    print(f"homogeneous halves: " + " + ".join(f"{n} {res[n]['capacity_rps']:.2f} ({homo[n].key})" for n in homo)
          + f" = {homo_sum:.2f} req/s")
    for n, *_ in jobs[2:]:
        r = res[n]
        print(f"{n:34s} " + ("n/a" if r is None else f"{r['capacity_rps']:6.2f} req/s ({r['capacity_rps'] / homo_sum - 1:+.1%} vs "
              f"homogeneous) {r['tokens_per_s_user']:5.1f} tok/s/user TPOT {r['tpot_p50_ms']:.1f} ms ({r['bottleneck']})"), flush=True)
    cmv = cost_model_version()
    (HERE / f"result-{cmv[:12]}.json").write_text(json.dumps(
        {"experiment": "E0064", "cost_model_version": cmv, "source_identity": source_identity(),
         "homogeneous": {n: d.key for n, d in homo.items()}, "homogeneous_sum_rps": homo_sum,
         "results": res}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
