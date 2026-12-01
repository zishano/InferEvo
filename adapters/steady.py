"""Steady-state serving metrics and SLO capacity search.

Burst runs (all requests arrive in a few seconds) measure drain speed; here
metrics cover only calls that *arrive* inside a steady window (between the
`warm` and `1 - cool` quantiles of call arrival times), and throughput
counts tokens *emitted* inside that window. Capacity = the highest offered
rate at which >= `target` of window calls meet the SLO and no queue is
growing: prefill (TTFT p50 of the window's last third <= 2x its first third,
or below the TTFT SLO's 1/4) and decode (decode time = e2e - TTFT, last
third p50 <= 1.25x first third). The decode check catches P/D backlog where
calls wait for a decode slot: that wait is one inter-token gap, invisible in
mean TPOT. A run whose calls emit tokens with zero gaps (> 1 % of gaps;
SIM-DEFECT-3: preempted P/D decode requests in the legacy scheduler) is
invalid, never a capacity point.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path


def calls(result_jsonl: Path) -> list[dict]:
    """Per LLM call: arrival (start of the call in its chain), input,
    token emission times, ttft, mean tpot."""
    out = []
    for line in Path(result_jsonl).read_text().splitlines():
        r = json.loads(line)
        t = r["arrival_time"]
        for s in r["sub_requests"]:
            t += s.get("interval") or 0.0
            if s["kind"] != "llm":
                t += s["duration"]
                continue
            lat, emit, e = s["token_latency"], [], t
            for gap in lat:
                e += gap
                emit.append(e)
            out.append({"arrival": t, "input": s["input_tokens"], "emit": emit, "ttft": lat[0],
                        "request": r["request_id"], "session_arrival": r["arrival_time"],
                        "zero_gaps": sum(gap <= 1e-9 for gap in lat[1:]), "gaps": len(lat) - 1,
                        "tpot": statistics.fmean(lat[1:]) if len(lat) > 1 else 0.0})
            t = e
    return out


def _q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))] if v else None


def slot_wait(c: dict) -> float | None:
    """Wait for a decode slot after the first token: the first inter-token
    gap minus the call's median later gap (None below 4 tokens)."""
    if len(c["emit"]) < 4:
        return None
    later = sorted(b - a for a, b in zip(c["emit"][1:], c["emit"][2:]))
    return max(0.0, c["emit"][1] - c["emit"][0] - later[len(later) // 2])


def metrics(result_jsonl: Path, gpus: int, slo: dict, warm: float = 0.1, cool: float = 0.1,
            sides: tuple[int, int] | None = None, direct: bool = False, time_scale: float = 1.0) -> dict:
    """`sides` = (prefill GPUs, decode GPUs) adds per-side throughput: prefill =
    input tokens whose prefill (first token) completes in the window, decode =
    output tokens emitted in the window, each per GPU of its own side.
    `direct` (Tier-3, D29): a decode-slot queue is also detected directly — the
    mean wait for a decode slot grows from the window's first to its last
    third by more than 0.25 s and at least doubles (E0078)."""
    cs = calls(result_jsonl)
    arrivals = sorted(c["arrival"] for c in cs)
    w0, w1 = _q(arrivals, warm), _q(arrivals, 1 - cool)
    win = sorted((c for c in cs if w0 <= c["arrival"] <= w1), key=lambda c: c["arrival"])
    ok = [c["ttft"] <= slo["ttft_s"] and c["tpot"] <= slo["tpot_s"] for c in win]
    span = w1 - w0
    emitted = sum(w0 <= e <= w1 for c in cs for e in c["emit"])
    good = sum(w0 <= e <= w1 for c, g in zip(win, ok) if g for e in c["emit"])
    third = max(1, len(win) // 3)
    early = statistics.median(c["ttft"] for c in win[:third])
    late = statistics.median(c["ttft"] for c in win[-third:])
    decode = lambda part: statistics.median(c["emit"][-1] - c["arrival"] - c["ttft"] for c in part)
    prefill_queue = not (late <= 2 * early or late <= slo["ttft_s"] / 4)
    decode_growth = decode(win[-third:]) / decode(win[:third]) if decode(win[:third]) > 0 else 1.0
    zero = sum(c["zero_gaps"] for c in win) / max(1, sum(c["gaps"] for c in win))
    prefilled = sum(c["input"] for c in cs if c["emit"] and w0 <= c["emit"][0] <= w1)
    # Service rates over the window's last two thirds: a decode call lasts
    # OSL x TPOT (~36 s at 8K/1K), so the window's start (10 % of arrivals,
    # ~30 s) still has decode ramping up; whole-window token rates read
    # ~2 % low (E0084 check). Used by cap_by_service (D30).
    s0 = w0 + span / 3
    late_span = max(w1 - s0, 1e-9)
    service = {"prefill_tokens_per_s": sum(c["input"] for c in cs if c["emit"] and s0 <= c["emit"][0] <= w1) / late_span,
               "decode_tokens_per_s": sum(s0 <= e <= w1 for c in cs for e in c["emit"]) / late_span}
    # session JCT (agent DAGs; = e2e for single calls): sessions starting in the window
    ends = {}
    for c in cs:
        if w0 <= c["session_arrival"] <= w1:
            ends[c["request"]] = max(ends.get(c["request"], 0.0), c["emit"][-1] - c["session_arrival"])
    jct = sorted(ends.values())
    first_wait = last_wait = None
    if direct:
        waits = [[w for w in map(slot_wait, part) if w is not None] for part in (win[:third], win[-third:])]
        first_wait, last_wait = (statistics.fmean(w) if w else 0.0 for w in waits)
    slot_queue = direct and last_wait - first_wait > max(0.25 * time_scale, first_wait)
    queue = ("invalid" if zero > 0.01 else "prefill" if prefill_queue
             else "decode" if decode_growth > 1.25 or slot_queue else None)
    return {"window_s": span, "window_calls": len(win), "offered_rate": (len(win) - 1) / span,
            "slo": slo, "slo_attainment": sum(ok) / len(ok),
            # which SLO fails (diagnosis: TTFT -> prefill side, TPOT -> decode side)
            "ttft_violation": sum(c["ttft"] > slo["ttft_s"] for c in win) / len(win),
            "tpot_violation": sum(c["tpot"] > slo["tpot_s"] for c in win) / len(win),
            "tokens_per_s_gpu": emitted / span / gpus,
            "prefill_tokens_per_s": prefilled / span, "decode_tokens_per_s": emitted / span,
            **({"prefill_tokens_per_s_gpu": prefilled / span / sides[0],
                "decode_tokens_per_s_gpu": emitted / span / sides[1]} if sides else {}),
            "goodput_tokens_per_s_gpu": good / span / gpus,
            "ttft_ms": {"p50": _q([c["ttft"] for c in win], .5) * 1e3, "p99": _q([c["ttft"] for c in win], .99) * 1e3},
            "tpot_ms": {"p50": _q([c["tpot"] for c in win], .5) * 1e3, "p99": _q([c["tpot"] for c in win], .99) * 1e3},
            # per-user decode speed (aiconfigurator-style tokens/s/user): 1 / TPOT
            "tokens_per_s_user": {"p50": 1 / _q([c["tpot"] for c in win if c["tpot"] > 0], .5),
                                  "p10": 1 / _q([c["tpot"] for c in win if c["tpot"] > 0], .9)},
            "service_tokens_per_s": service,
            "queue_growth": late / early if early else None, "decode_growth": decode_growth,
            "decode_slot_wait_s": {"first_third": first_wait, "last_third": last_wait},
            "zero_gap_fraction": zero,
            "jct_s": {"p50": _q(jct, .5), "p99": _q(jct, .99), "sessions": len(jct)},
            "queue": queue, "stable": queue is None}


def meets(m: dict, target: float = 0.9) -> bool:
    return m["stable"] and m["slo_attainment"] >= target


def service_rate(m: dict, isl: int, osl: int) -> float | None:
    """Requests per second the deployment completed in a probe's window:
    the slower of prefill (prompt tokens / ISL) and decode (output tokens /
    OSL). In an overloaded probe this is the bottleneck side's service
    rate. Measured over the window's last two thirds (decode has ramped
    up). None for probes without throughput (decode KV overflow)."""
    t = m.get("service_tokens_per_s")
    if not t:
        return None
    return min(t["prefill_tokens_per_s"] / isl, t["decode_tokens_per_s"] / osl)


def cap_by_service(cap: dict, isl: int, osl: int, target: float = 0.9) -> dict:
    """Capacity = min(highest passing rate, service rate measured at the
    lowest failing probe above it) (D30, E0084): a 300 s probe cannot tell
    utilization 0.99 from 1.003, but an overloaded probe measures the
    bottleneck's service rate. Fixed ISL/OSL only. Throughput figures of
    the passing probe scale to the capped rate; latencies stay (they were
    measured at the higher rate)."""
    fails = sorted((float(r), m) for r, m in cap["probes"].items()
                   if float(r) > cap["rate"] and not meets(m, target))
    service = next((x for _, m in fails if (x := service_rate(m, isl, osl)) is not None), None)
    out = dict(cap, probe_rate=cap["rate"], service_rate=service)
    if service is not None and cap["rate"] > service:
        out["rate"] = service
        m = cap.get("at_rate")
        if m:
            f = service / m["offered_rate"] if m["offered_rate"] > service else 1.0
            out["at_rate"] = dict(m, **{k: m[k] * f for k in (
                "tokens_per_s_gpu", "prefill_tokens_per_s", "decode_tokens_per_s", "prefill_tokens_per_s_gpu",
                "decode_tokens_per_s_gpu", "goodput_tokens_per_s_gpu") if k in m}, service_scale=f)
    return out


def capacity(run, lo: float, hi: float, target: float = 0.9, steps: int = 7) -> dict:
    """Bisect (geometric) the highest rate with meets(run(rate)). `run(rate)`
    returns metrics. Expands `hi` if it still meets, shrinks `lo` if it fails."""
    seen = {}
    def ok(rate):
        seen[rate] = run(rate)
        return meets(seen[rate], target)
    while ok(hi) and hi < lo * 1e4:
        lo, hi = hi, hi * 2
    while not ok(lo) and lo > 1e-4:
        hi, lo = lo, lo / 2
    if not meets(seen[lo], target):
        return {"rate": 0.0, "probes": seen}
    for _ in range(steps):
        mid = (lo * hi) ** 0.5
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return {"rate": lo, "at_rate": seen[lo], "probes": {f"{k:.4g}": v for k, v in seen.items()}}


def capacity_parallel(run, lo: float, hi: float, target: float = 0.9, steps: int = 6, width: int = 3) -> dict:
    """`capacity` with `width` probes at a time (threads; each probe is an
    engine subprocess). Bracketing tries hi, 2 hi, ... (or lo, lo / 2, ...)
    `width` at a time; refinement splits the log-interval into width + 1
    parts per round. With width + 1 a power of two dividing 2**steps it
    lands on the same grid as `capacity`'s bisection, so a rate-monotone
    SLO test gives the same rate in about steps / log2(width + 1) rounds."""
    from concurrent.futures import ThreadPoolExecutor
    import math
    seen = {}
    with ThreadPoolExecutor(width) as pool:
        def probe(rates):
            rates = [r for r in rates if r not in seen]
            for r, m in zip(rates, pool.map(run, rates)):
                seen[r] = m
        # Bracket: hi meets -> push up; lo fails -> push down (as capacity).
        while True:
            probe([hi * 2 ** k for k in range(width)])
            ups = [hi * 2 ** k for k in range(width)]
            bad = next((r for r in ups if not meets(seen[r], target)), None)
            if bad is not None or ups[-1] >= lo * 1e4:
                if bad is None:
                    lo, hi = ups[-1], ups[-1] * 2
                    break
                good = [r for r in ups if r < bad]
                lo, hi = (good[-1] if good else lo), bad
                break
            lo, hi = ups[-1], ups[-1] * 2
        while lo > 1e-4:
            downs = [lo / 2 ** k for k in range(width)]
            probe(downs)
            ok = next((r for r in downs if meets(seen[r], target)), None)
            if ok is not None:
                fails = [r for r in downs if r > ok]
                lo, hi = ok, (fails[-1] if fails else hi)
                break
            hi, lo = downs[-1], downs[-1] / 2
        if lo not in seen:
            probe([lo])
        if not meets(seen[lo], target):
            return {"rate": 0.0, "probes": seen}
        parts = width + 1
        for _ in range(max(1, round(steps / math.log2(parts)))):
            grid = [lo * (hi / lo) ** (i / parts) for i in range(1, parts)]
            probe(grid)
            ok = [r for r in grid if meets(seen[r], target)]
            # monotone test: the boundary lies after the last passing rate
            last = max(ok) if ok else lo
            above = [r for r in grid if r > last]
            lo, hi = last, (min(above) if above else hi)
    return {"rate": lo, "at_rate": seen[lo], "probes": {f"{k:.4g}": v for k, v in seen.items()}}
