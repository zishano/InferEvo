"""E0064 analysis: is heterogeneous P/D on {H200, B300} worth a mixed pool?

Per-GPU side rates (req/s per GPU) come from the 128-GPU E0063 runs where
that side is the bottleneck (lower ends of the 2^(1/64) capacity grid).
Capacity of a P/D deployment = min(prefill GPUs x prefill rate, decode GPUs
x decode rate). The hetero runs of run.py check this side independence.
Continuous limit, instance granularity ignored (it moves single points by
+-8 %, E0064 notes), so these are bounds on the specialisation gain only.

    ./ie.sh experiments/E0064_hetero_pd/bound.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
E0063 = Path(__file__).parents[1] / "E0063_wide_decode"


def main():
    caps = json.loads(max(E0063.glob("result-*.json"), key=lambda p: p.stat().st_mtime).read_text())["results"]
    het = json.loads(max(HERE.glob("result-*.json"), key=lambda p: p.stat().st_mtime).read_text())
    c = lambda k: caps[k]["capacity_rps"]
    rate = {  # (side, hardware): req/s per GPU, from a run where that side is the bottleneck
        ("prefill", "b300"): c("b300-p3x4-d5x4-ep4-16-pp4-1-b2048-128-m32-128-mc8-1-rdp") / 48,
        ("prefill", "h200"): c("h200-p3x4-d5x4-ep4-16-pp4-1-b2048-128-m32-128-mc8-1-rdp") / 48,
        ("decode", "b300"): c("b300-p4x4-d2x4-ep4-32-pp4-1-b2048-256-m32-256-mc8-1-rdp") / 64,
        ("decode", "h200"): c("h200-p4x4-d2x4-ep4-32-pp4-1-b2048-256-m32-256-mc8-1-rdp") / 64,
    }
    pB, pH, dB, dH = (rate[s, h] for s, h in (("prefill", "b300"), ("prefill", "h200"), ("decode", "b300"),
                                              ("decode", "h200")))
    balanced = lambda p, d: p * d / (p + d)                      # per GPU of a balanced homogeneous fleet
    homo64 = 64 * balanced(pB, dB) + 64 * balanced(pH, dH)
    mixed64 = 64 * (dH + dB) / (1 + dB / pB)                     # B300 prefill, H200 + rest-of-B300 decode
    free = pB / (balanced(pB, dB) + pB / dH * balanced(pH, dH))  # B300 prefill : H200 decode at pB/dH
    predicted = {"b300->h200 EP32 b256": min(64 * pB, 64 * dH), "h200->b300 EP32 b256": min(64 * pH, 64 * dB)}
    measured = {k: het["results"][k]["capacity_rps"] for k in predicted}
    out = {"rate_per_gpu": {f"{s} {h}": round(v, 4) for (s, h), v in rate.items()},
           "comparative_advantage": {"prefill_b300_over_h200": pB / pH, "decode_b300_over_h200": dB / dH,
                                     "ratio": (pB / pH) / (dB / dH)},
           "bound_64_64_mixed_decode_pool": mixed64 / homo64 - 1, "bound_free_composition": free - 1,
           "side_independence": {k: {"predicted": predicted[k], "measured": measured[k],
                                     "err": measured[k] / predicted[k] - 1} for k in predicted}}
    print(json.dumps(out, indent=1))
    (HERE / "bound.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
