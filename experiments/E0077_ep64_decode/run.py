"""E0077: EP64 decode instances in the search (E0062 EP64 b512 fits).

1. Head to head at 600 s (Tier-1, 128 GPUs, 8K/1K, SLO 5 s / 50 ms): the
   current optima's prefill (P4 PP4xEP4 mc8 rd, budget 4096) with decode
   D2 x EP32 (H200 b256, B300 b512: the optima) vs D1 x EP64 b512.
2. Searches with the EP64 fits in a frozen model set: 8K/1K pareto (vs
   E0076's pareto search without them) and agent sessions (vs the
   2026-11-28 wide-EP agent search), both 56 evaluations.

    ./ie.sh experiments/E0077_ep64_decode/run.py <hw>=<old ledger>,<new ledger> ... [agent:<hw>=<old>,<new> ...]
"""
import importlib.util
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from adapters.cost_model import cost_model_version
from adapters.engines import source_identity
from adapters.topologies import Deployment, tier2_config
from agent import search

HERE = Path(__file__).parent
_spec = importlib.util.spec_from_file_location("e0067", HERE.parent / "E0067_wide_decode_pareto" / "run.py")
E0067 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E0067)


def dep(hw, decode_ep, batch):
    return Deployment(hardware=hw, prefill_instances=4, decode_instances=64 // decode_ep, prefill_ep=4,
                      prefill_pp=4, prefill_budget=4096, prefill_moe_chunks=8, prefill_dispatch="ranks",
                      decode_ep=decode_ep, decode_budget=batch, decode_max_batch=batch)


CANDIDATES = [dep("h200", 32, 256), dep("h200", 64, 512), dep("b300", 32, 512), dep("b300", 64, 512)]


def score(d):
    e = search.evaluate(search.Problem(hardware=d.hardware, duration=600.0), d)
    return {k: e[k] for k in ("capacity_rps", "tokens_per_s_gpu", "tokens_per_s_user", "ttft_p99_ms",
                              "tpot_p50_ms", "bottleneck", "decode_tokens_per_s_gpu", "prefill_tokens_per_s_gpu")}


def compare(old, new):
    a, b = E0067.summary(E0067.rows(old)), E0067.summary(E0067.rows(new))
    return {"old": a, "new": b, "best_capacity_change": b["best_capacity_rps"] / a["best_capacity_rps"] - 1,
            "hypervolume_ratio": b["hypervolume"] / a["hypervolume"],
            "ep64_evaluations": sum(1 for r in E0067.rows(new) if r["deployment"]["decode_ep"] == 64),
            "ledgers": [old, new]}


def main(args):
    for d in CANDIDATES:
        tier2_config(d)
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("fork")) as pool:
        head = dict(zip((d.key for d in CANDIDATES), pool.map(score, CANDIDATES)))
    for key, r in head.items():
        print(f"{key}: {r['capacity_rps']:.2f} req/s, TPOT p50 {r['tpot_p50_ms']:.1f} ms, "
              f"decode {r['decode_tokens_per_s_gpu']:.0f} tok/s/GPU")
    searches = {}
    for item in args:
        name, paths = item.split("=", 1)
        searches[name] = compare(*paths.split(","))
        s = searches[name]
        print(f"{name}: best {s['old']['best_capacity_rps']:.2f} -> {s['new']['best_capacity_rps']:.2f} "
              f"({s['best_capacity_change']:+.1%}, eval {s['new']['best_found_at_eval']}) {s['new']['best']}; "
              f"hypervolume x{s['hypervolume_ratio']:.3f}; EP64 evaluations {s['ep64_evaluations']}")
    cmv = cost_model_version()
    (HERE / f"result-{cmv[:12]}.json").write_text(json.dumps(
        {"experiment": "E0077", "cost_model_version": cmv, "source_identity": source_identity(),
         "head_to_head_600s": head, "searches": searches}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
