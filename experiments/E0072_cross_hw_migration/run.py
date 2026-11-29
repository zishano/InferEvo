"""E0072 (Phase 6): mechanism migration between H200 and B300 at the
current optima (128 GPUs, 8K/1K, SLO 5 s / 50 ms, 600 s probes, Tier-1).

Optima (E0071): H200 P4 PP4xEP4 mc8 rd budget 4096 + D2 x EP32 b256;
                B300 same with decode b512.
  transfer:      each optimum's structure deployed on the other hardware
  leave-one-out: from each optimum, one change off at a time —
                 moe_chunks 8 -> 1, dispatch ranks -> leader, budget 4096 ->
                 2048, decode EP32 -> EP16 (per-GPU batch kept, D4),
                 decode 16 -> 8 per GPU (B300 only)
A variant without a validated surrogate is reported as n/a (reason kept).

    ./ie.sh experiments/E0072_cross_hw_migration/run.py
"""
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from adapters.cost_model import cost_model_version
from adapters.engines import source_identity
from adapters.topologies import Deployment, tier2_config
from agent import search

HERE = Path(__file__).parent


def opt(hw, batch):
    return Deployment(hardware=hw, prefill_instances=4, decode_instances=2, prefill_ep=4, prefill_pp=4,
                      prefill_budget=4096, prefill_moe_chunks=8, prefill_dispatch="ranks",
                      decode_ep=32, decode_budget=batch, decode_max_batch=batch)


OPT = {"h200": opt("h200", 256), "b300": opt("b300", 512)}


def variants(hw):
    d = OPT[hw]
    v = {"optimum": d,
         "- moe_chunks": replace(d, prefill_moe_chunks=1),
         "- rank dispatch": replace(d, prefill_dispatch="leader"),
         "- budget 4096": replace(d, prefill_budget=2048),
         "- wide decode (EP16, same per-GPU batch)": replace(d, decode_ep=16, decode_instances=4,
                                                             decode_budget=d.decode_max_batch // 2,
                                                             decode_max_batch=d.decode_max_batch // 2)}
    # moe_chunks / rank dispatch have no budget-4096 fits apart from both on:
    # measured at budget 2048 against "- budget 4096" (the same with both on)
    v["@2048 - rank dispatch (mc8, leader)"] = replace(d, prefill_budget=2048, prefill_dispatch="leader")
    v["@2048 - both (mc1, leader)"] = replace(d, prefill_budget=2048, prefill_dispatch="leader", prefill_moe_chunks=1)
    if d.decode_max_batch == 512:
        v["- 16 per GPU (b256)"] = replace(d, decode_budget=256, decode_max_batch=256)
    other = "b300" if hw == "h200" else "h200"
    v[f"transfer: {other} optimum structure"] = replace(OPT[other], hardware=hw)
    return v


def score(args):
    hw, name, d = args
    pb = search.Problem(hardware=hw, duration=600.0)
    if not search.legal(pb, d):
        from agent.controller import models_for
        try:
            models_for(d)
            why = "not legal (capacity / topology check)"
        except KeyError as e:
            why = str(e)
        return {"n/a": why}
    e = search.evaluate(pb, d)
    return {k: e[k] for k in ("capacity_rps", "tokens_per_s_gpu", "tokens_per_s_user", "tpot_p50_ms", "ttft_p99_ms",
                              "bottleneck")}


def main():
    jobs = [(hw, n, d) for hw in OPT for n, d in variants(hw).items()]
    for _, _, d in jobs:
        try:
            tier2_config(d)
        except Exception:
            pass
    with ProcessPoolExecutor(len(jobs), mp_context=multiprocessing.get_context("fork")) as pool:
        res = {(hw, n): r for (hw, n, _), r in zip(jobs, pool.map(score, jobs))}
    out = {}
    for hw in OPT:
        base = res[hw, "optimum"]["capacity_rps"]
        print(f"{hw}: optimum {OPT[hw].key} {base:.2f} req/s")
        for n in variants(hw):
            r = res[hw, n]
            out.setdefault(hw, {})[n] = dict(r, key=variants(hw)[n].key)
            if "n/a" in r:
                print(f"  {n:44s} n/a: {r['n/a'][:90]}")
            elif n != "optimum":
                print(f"  {n:44s} {r['capacity_rps']:6.2f} req/s ({r['capacity_rps'] / base - 1:+.1%}) "
                      f"TPOT {r['tpot_p50_ms']:.1f} ms ({r['bottleneck']})", flush=True)
    cmv = cost_model_version()
    (HERE / f"result-{cmv[:12]}.json").write_text(json.dumps(
        {"experiment": "E0072", "cost_model_version": cmv, "source_identity": source_identity(),
         "optima": {hw: d.key for hw, d in OPT.items()}, "results": out}, indent=1))


if __name__ == "__main__":
    main()
