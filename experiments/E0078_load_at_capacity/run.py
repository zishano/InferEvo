"""E0078: the load at the reported capacity of the current optima.

Runs each optimum at its capacity rate (600 s probe, Tier-1, the probe
search.run uses: fixed 8192 in / 1024 out tokens, Poisson, seed 1) and
measures from the per-token emission times: requests, token rates,
concurrency in the system, before the first token (queue + prefill) and
after it; the decode batch actually in service; the wait for a decode slot
(the first inter-token gap minus the request's median gap, which a mean TPOT
spreads over 1023 gaps); and that wait's trend over the probe.

    ./ie.sh experiments/E0078_load_at_capacity/run.py
"""
import json
import statistics
import tempfile
from pathlib import Path

from adapters import steady, tier1_engine as te, workloads
from adapters.cost_model import cost_model_version
from adapters.engines import source_identity
from adapters.topologies import Deployment, tier2_config
from agent import search

HERE = Path(__file__).parent
OPTIMA = {   # E0077 600 s capacities
    "h200": (64, 512, 19.655688577709917),
    "b300": (32, 512, 36.44123631221413),
}


def deployment(hw, decode_ep, batch):
    return Deployment(hardware=hw, prefill_instances=4, decode_instances=64 // decode_ep, prefill_ep=4,
                      prefill_pp=4, prefill_budget=4096, prefill_moe_chunks=8, prefill_dispatch="ranks",
                      decode_ep=decode_ep, decode_budget=batch, decode_max_batch=batch)


def level(events, t0, t1):
    """Time-weighted mean and peak of a +1/-1 count over [t0, t1]."""
    n, area, peak, last = 0, 0.0, 0, t0
    for t, step in sorted(events):
        if t > t0:
            area += n * (min(t, t1) - max(last, t0)) if last < t1 else 0.0
            last = max(last, t)
        n += step
        if t0 <= t <= t1:
            peak = max(peak, n)
    if last < t1:
        area += n * (t1 - last)
    return {"mean": area / (t1 - t0), "max": peak}


def measure(hw):
    decode_ep, batch, rate = OPTIMA[hw]
    d = deployment(hw, decode_ep, batch)
    pb = search.Problem(hardware=hw, duration=600.0)
    with tempfile.TemporaryDirectory(prefix="e0078-") as tmp:
        tmp = Path(tmp)
        te.write_config(te.tier1_config(tier2_config(d), search._models(d, None)), tmp / "c.toml")
        rows = workloads.fixed(max(pb.requests, round(rate * pb.duration)), rate, pb.isl, pb.osl, seed=1)
        te.run(tmp / "c.toml", workloads.write(rows, tmp / "w.jsonl"), tmp / "r.jsonl")
        m = steady.metrics(tmp / "r.jsonl", d.gpus, pb.slo)
        cs = sorted(steady.calls(tmp / "r.jsonl"), key=lambda c: c["arrival"])
    arrivals = [c["arrival"] for c in cs]
    w0, w1 = steady._q(arrivals, 0.1), steady._q(arrivals, 0.9)
    gap = [statistics.median(b - a for a, b in zip(c["emit"][2:], c["emit"][3:])) for c in cs]
    start = [c["emit"][1] - g for c, g in zip(cs, gap)]           # entered a decode batch
    wait = [max(0.0, s - c["emit"][0]) for c, s in zip(cs, start)]
    window = [i for i, c in enumerate(cs) if w0 <= c["arrival"] <= w1]
    q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
    steady_gap = statistics.median(gap[i] for i in window)
    service = d.decode_instances * batch / ((pb.osl - 1) * steady_gap)
    span, bins = arrivals[-1] - arrivals[0], 6
    trend = []
    for k in range(bins):
        lo, hi = arrivals[0] + k * span / bins, arrivals[0] + (k + 1) * span / bins
        part = [wait[i] for i, c in enumerate(cs) if lo <= c["arrival"] < hi or (k == bins - 1 and c["arrival"] == hi)]
        trend.append({"arrival_s": [round(lo - arrivals[0]), round(hi - arrivals[0])], "requests": len(part),
                      "decode_slot_wait_s": statistics.fmean(part)})
    return {
        "deployment": d.key, "input_tokens": pb.isl, "output_tokens": pb.osl, "arrivals": "Poisson, seed 1",
        "rate_rps": rate, "requests": len(cs), "probe_s": pb.duration,
        "input_tokens_per_s": m["prefill_tokens_per_s"], "output_tokens_per_s": m["decode_tokens_per_s"],
        "slo_attainment": m["slo_attainment"], "stable_by_current_check": m["stable"],
        "decode_growth": m["decode_growth"], "ttft_ms": m["ttft_ms"], "tpot_ms": m["tpot_ms"],
        "in_system": level([(c["arrival"], 1) for c in cs] + [(c["emit"][-1], -1) for c in cs], w0, w1),
        "before_first_token": level([(c["arrival"], 1) for c in cs] + [(c["emit"][0], -1) for c in cs], w0, w1),
        "in_decode_batch": level([(s, 1) for s in start] + [(c["emit"][-1], -1) for c in cs], w0, w1),
        "waiting_for_decode_slot": level([(c["emit"][0], 1) for c in cs] + [(max(c["emit"][0], s), -1)
                                                                            for c, s in zip(cs, start)], w0, w1),
        "decode_slots": d.decode_instances * batch, "prefill_instances": d.prefill_instances,
        "prefill_round": {"max_requests": d.prefill_max_batch, "tokens": d.prefill_budget},
        "decode_slot_wait_s": {"mean": statistics.fmean(wait[i] for i in window),
                               "p50": q([wait[i] for i in window], 0.5), "p99": q([wait[i] for i in window], 0.99)},
        "steady_gap_ms": steady_gap * 1e3, "decode_service_rps": service, "utilization": rate / service,
        "wait_trend": trend,
    }


def main():
    out = {hw: measure(hw) for hw in OPTIMA}
    for hw, r in out.items():
        print(f"{hw}: {r['rate_rps']:.2f} req/s ({r['requests']} requests, 8192/1024), in system "
              f"{r['in_system']['mean']:.0f} (max {r['in_system']['max']}), decode batch "
              f"{r['in_decode_batch']['mean']:.0f}/{r['decode_slots']}, waiting {r['waiting_for_decode_slot']['mean']:.0f} "
              f"(max {r['waiting_for_decode_slot']['max']}), slot wait mean {r['decode_slot_wait_s']['mean']:.1f} s "
              f"p99 {r['decode_slot_wait_s']['p99']:.1f} s, utilization {r['utilization']:.3f}, trend "
              + " ".join(f"{b['decode_slot_wait_s']:.1f}" for b in r["wait_trend"]))
    cmv = cost_model_version()
    (HERE / f"result-{cmv[:12]}.json").write_text(json.dumps(
        {"experiment": "E0078", "cost_model_version": cmv, "source_identity": source_identity(), "results": out},
        indent=1))


if __name__ == "__main__":
    main()
