"""E0070 (Phase 6): how does the optimal Kimi-K3 deployment shift on faster
hypothetical hardware? B300 base; scenarios scale HBM bandwidth, network
bandwidth or compute (FP4/FP8/BF16 rates alike) by 2x, singly and combined.

The bridge only derates (efficiency in (0, 1]), so a scenario with
multipliers m is priced as efficiency m / max(m) and every time divided by
max(m): exact for bandwidth / FLOP terms; fixed latencies (link alpha) are
then max(m)x too heavy relative to the true scenario (CAVEAT, small for these
rounds; kernel overhead is 0 at peak).

Graph bounds (validation.round_bounds, no contention), context 8704:
  decode: EP16 b128, EP32 b256 / b512, EP64 b512 / b1024 (8 and 16 per GPU)
  prefill: PP4xEP4 mc8 rank dispatch, last 2048-token chunk of an 8K prompt
Projection (ANALYTIC): per-GPU side rates = the Tier-1 B300 rates at 128 GPUs
(prefill 0.520 req/s/GPU E0063; decode EP32 b256 0.439 E0063) times each
scenario's graph-bound speedup (decode layouts scaled by their graph ratio to
EP32 b256: assumes equal Tier-1 / graph realisation across layouts). Capacity
of the best decode layout with the continuous P:D optimum,
X = 128 p d / (p + d).

    ./ie.sh experiments/E0070_future_hardware/run.py
"""
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from adapters import tier1
from adapters.cost_model import cost_model_version
from adapters.engines import source_identity

HERE = Path(__file__).parent
HW = "b300"
SCENARIOS = {"base": {}, "hbm x2": {"memory": 2}, "network x2": {"network": 2}, "compute x2": {"compute": 2},
             "hbm+network x2": {"memory": 2, "network": 2}, "all x2": {"memory": 2, "network": 2, "compute": 2}}
DECODE = ((16, 128), (32, 256), (32, 512), (64, 512), (64, 1024))
CONTEXT = 8704
PREFILL_RATE, DECODE_RATE = 0.5197, 0.4391          # req/s per GPU, Tier-1 B300 (E0063)


def priced(scenario):
    m = {k: float(SCENARIOS[scenario].get(k, 1)) for k in ("compute", "memory", "network")}
    top = max(m.values())
    eff = {k: v / top for k, v in m.items() if v != top}
    return eff or None, top


def bound(args):
    scenario, kind, ep, batch = args
    eff, top = priced(scenario)
    try:
        if kind == "d":
            t = tier1._template(HW, 4, ep, "d", eff, pp=1)
            s = tier1.bound_of(t, [(i, 1, CONTEXT) for i in range(batch)], HW) / top
            return batch / s / ep                                       # decode tok/s per GPU
        t = tier1._template(HW, 4, 4, "p", eff, pp=4, options={"moe_chunks": 8, "dispatch": "ranks"})
        return 2048 / (tier1.bound_of(t, [(0, 2048, 8192)], HW) / top)  # prefill tok/s (relative use)
    except ValueError:
        return None


def main():
    jobs = [(s, "d", ep, b) for s in SCENARIOS for ep, b in DECODE] + [(s, "p", 4, 0) for s in SCENARIOS]
    with ProcessPoolExecutor(min(48, len(jobs)), mp_context=multiprocessing.get_context("fork")) as pool:
        res = dict(zip(jobs, pool.map(bound, jobs)))
    ref_d, ref_p = res["base", "d", 32, 256], res["base", "p", 4, 0]
    out = {}
    print(f"{HW}: graph-bound speedups vs base; projected 128-GPU capacity (ANALYTIC)")
    for s in SCENARIOS:
        p_rate = PREFILL_RATE * res[s, "p", 4, 0] / ref_p
        layouts = {f"EP{ep} b{b}": DECODE_RATE * res[s, "d", ep, b] / ref_d for ep, b in DECODE if res[s, "d", ep, b]}
        best = max(layouts, key=layouts.get)
        d_rate = layouts[best]
        cap = 128 * p_rate * d_rate / (p_rate + d_rate)
        out[s] = {"prefill_speedup": res[s, "p", 4, 0] / ref_p,
                  "decode_tok_s_gpu": {f"EP{ep} b{b}": res[s, "d", ep, b] for ep, b in DECODE},
                  "best_decode": best, "prefill_rate": p_rate, "decode_rate": d_rate,
                  "prefill_gpu_share": d_rate / (p_rate + d_rate), "capacity_rps": cap}
        print(f"  {s:15s} prefill x{out[s]['prefill_speedup']:.2f}  decode " +
              " ".join(f"{k} {v:4.0f}" if v else f"{k} n/a" for k, v in out[s]["decode_tok_s_gpu"].items()) +
              f" | best {best}, prefill share {out[s]['prefill_gpu_share']:.0%}, capacity {cap:5.1f} req/s", flush=True)
    cmv = cost_model_version()
    (HERE / f"result-{cmv[:12]}.json").write_text(json.dumps(
        {"experiment": "E0070", "evidence": "ANALYTIC: Tier-1 base rates x graph-bound speedups", "hardware": HW,
         "cost_model_version": cmv, "source_identity": source_identity(), "context": CONTEXT, "results": out}, indent=1))


if __name__ == "__main__":
    main()
