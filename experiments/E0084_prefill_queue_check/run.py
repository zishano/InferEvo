"""E0084: is the prefill queue of the Tier-3 H200 optimum stable at its
capacity (E0082: 21.43 req/s)? E0083 found the measured prefill throughput
(21.16 req/s equivalent) below the offered rate.

Optimum P4 x (TP4, PP4 x EP4) b8192 mc8 rd + D2 x EP32 b512, 128 GPUs,
8K/1K Poisson (seed 1), 300 s of arrivals, Tier-3. Rates: 20.0 (below),
21.43 (capacity), 22.0 (above). Per probe, inside the metrics window
(10 %..90 % of arrivals): TTFT by thirds, prefill wait (TTFT minus the
window's minimum TTFT) by thirds, the prefill backlog (arrived, no first
token) every 30 s, first-token completions per second vs arrivals per
second, and the current stability verdict.

    ./ie.sh experiments/E0084_prefill_queue_check/run.py [rate ...]
"""
import json
import statistics
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from adapters import steady, workloads
from adapters import tier1_engine as te
from adapters.cost_model import cost_model_version
from adapters.engines import source_identity
from adapters.tier3_engine import prewarm, tier3_config
from adapters.topologies import Deployment, tier2_config
from agent import search

HERE = Path(__file__).parent
OPT = Deployment(hardware="h200", prefill_instances=4, prefill_ep=4, prefill_pp=4, prefill_budget=8192,
                 prefill_moe_chunks=8, prefill_dispatch="ranks",
                 decode_instances=2, decode_ep=32, decode_budget=512, decode_max_batch=512)
PB = search.Problem(hardware="h200", duration=300.0, tier=3)


def probe(rate):
    cfg = tier3_config(tier2_config(OPT))
    with tempfile.TemporaryDirectory(prefix="e0084-") as tmp:
        tmp = Path(tmp)
        rows = workloads.fixed(max(PB.requests, round(rate * PB.duration)), rate, PB.isl, PB.osl, seed=1)
        te.write_config(cfg, tmp / "c.toml")
        te.run(tmp / "c.toml", workloads.write(rows, tmp / "w.jsonl"), tmp / "r.jsonl")
        m = steady.metrics(tmp / "r.jsonl", OPT.gpus, PB.slo, sides=(
            OPT.prefill_instances * OPT.width("prefill"), OPT.decode_instances * OPT.width("decode")), direct=True)
        cs = steady.calls(tmp / "r.jsonl")
    arrivals = sorted(c["arrival"] for c in cs)
    w0, w1 = steady._q(arrivals, 0.1), steady._q(arrivals, 0.9)
    win = sorted((c for c in cs if w0 <= c["arrival"] <= w1), key=lambda c: c["arrival"])
    third = len(win) // 3
    parts = [win[:third], win[third:2 * third], win[2 * third:]]
    floor = min(c["ttft"] for c in win)
    firsts = sorted(c["emit"][0] for c in cs)
    backlog = []
    t = w0
    while t <= w1:
        arrived = sum(a <= t for a in arrivals)
        started = sum(f <= t for f in firsts)
        backlog.append([round(t - w0, 1), arrived - started])
        t += 30.0
    done = sum(w0 <= f <= w1 for f in firsts)
    return rate, {
        "offered_rate": m["offered_rate"], "first_tokens_per_s": done / (w1 - w0),
        "ttft_mean_s_by_third": [statistics.fmean(c["ttft"] for c in p) for p in parts],
        "ttft_median_s_by_third": [statistics.median(c["ttft"] for c in p) for p in parts],
        "prefill_wait_mean_s_by_third": [statistics.fmean(c["ttft"] - floor for c in p) for p in parts],
        "ttft_floor_s": floor, "backlog_every_30s": backlog,
        "ttft_p99_ms": m["ttft_ms"]["p99"], "tpot_p50_ms": m["tpot_ms"]["p50"],
        "slo_attainment": m["slo_attainment"], "stable": m["stable"], "queue": m["queue"],
        "queue_growth": m["queue_growth"], "decode_slot_wait_s": m["decode_slot_wait_s"]}


def main(rates):
    prewarm(tier3_config(tier2_config(OPT)), PB.isl, PB.osl)
    with ThreadPoolExecutor(len(rates)) as pool:
        res = dict(pool.map(probe, rates))
    cmv = cost_model_version()
    (HERE / f"result-{cmv[:12]}.json").write_text(json.dumps(
        {"experiment": "E0084", "deployment": OPT.key, "probes": res, "cost_model_version": cmv,
         "source_identity": source_identity()}, indent=1))
    for rate, r in res.items():
        print(f"\nrate {rate}: offered {r['offered_rate']:.2f}/s, first tokens {r['first_tokens_per_s']:.2f}/s, "
              f"stable={r['stable']} (queue {r['queue']}, TTFT growth {r['queue_growth']:.2f}), "
              f"SLO attainment {r['slo_attainment']:.3f}, TTFT p99 {r['ttft_p99_ms'] / 1e3:.2f} s")
        print("  TTFT mean by third   " + " / ".join(f"{x:.2f}" for x in r["ttft_mean_s_by_third"]) + " s")
        print("  prefill wait by third " + " / ".join(f"{x:.2f}" for x in r["prefill_wait_mean_s_by_third"])
              + f" s (TTFT floor {r['ttft_floor_s']:.2f} s)")
        print("  backlog every 30 s   " + " ".join(str(b) for _, b in r["backlog_every_30s"]))


if __name__ == "__main__":
    main([float(x) for x in sys.argv[1:]] or [20.0, 21.43, 22.0])
