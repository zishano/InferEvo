"""E0066: is the wide-decode gain robust to cost-model assumptions? (Phase 5
acceptance: "robust across the sensitivity band", D11 ROBUST)

Tier-2 confirmations are deferred (D28 amendment), so this is graph-bound:
the decode round graph Tier-2 prices (validation.round_bounds lower bound),
per assumption of E0051's band (peak, calibrated profiles, network x0.5 /
x0.25, 10 us per kernel, compute x0.5), context 8704 (8K/1K mean).
Claim per hardware: decode tok/s/GPU rises EP16 b128 -> EP32 b256 -> EP64
b512 (per-GPU batch fixed at 8). ROBUST iff both steps gain under every
assumption.

    ./ie.sh experiments/E0066_wide_decode_robustness/run.py
"""
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from adapters import tier1
from adapters.cost_model import cost_model_version
from adapters.engines import ROOT, source_identity

HERE = Path(__file__).parent
PROFILES = json.loads((ROOT / "validation" / "cost_profiles.json").read_text())
CALIBRATED = {"h200": ("h200_dense_v1", "h200_pessimistic_v1"), "b300": ("b300_transfer_v1",)}
SWEEPS = {"network_x0.5": {"network": 0.5}, "network_x0.25": {"network": 0.25},
          "launch_10us": {"kernel_overhead_us": 10.0}, "compute_x0.5": {"compute": 0.5}}
LAYOUTS = ((16, 128), (32, 256), (64, 512))
CONTEXT = 8704


def assumptions(hw):
    return {"peak": {}, **{n: PROFILES[n]["efficiency"] for n in CALIBRATED[hw]}, **SWEEPS}


def bound(args):
    hw, name, ep, batch = args
    t = tier1._template(hw, 4, ep, "d", assumptions(hw)[name] or None, pp=1)
    s = tier1.bound_of(t, [(i, 1, CONTEXT) for i in range(batch)], hw)
    return {"round_ms": s * 1e3, "tok_s_gpu": batch / s / ep}


def main():
    jobs = [(hw, n, ep, b) for hw in ("h200", "b300") for n in assumptions(hw) for ep, b in LAYOUTS]
    with ProcessPoolExecutor(min(len(jobs), 48), mp_context=multiprocessing.get_context("fork")) as pool:
        res = dict(zip(jobs, pool.map(bound, jobs)))
    out, robust = {}, {}
    for hw in ("h200", "b300"):
        print(f"{hw}: decode tok/s/GPU at the graph bound (round ms), EP16 b128 / EP32 b256 / EP64 b512")
        steps_ok = True
        for n in assumptions(hw):
            r = [res[hw, n, ep, b] for ep, b in LAYOUTS]
            gains = [r[1]["tok_s_gpu"] / r[0]["tok_s_gpu"] - 1, r[2]["tok_s_gpu"] / r[1]["tok_s_gpu"] - 1]
            steps_ok &= all(g > 0 for g in gains)
            out[f"{hw} {n}"] = {"layouts": {f"EP{ep} b{b}": x for (ep, b), x in zip(LAYOUTS, r)},
                                "gain_ep16_to_ep32": gains[0], "gain_ep32_to_ep64": gains[1]}
            print(f"  {n:20s} " + " / ".join(f"{x['tok_s_gpu']:6.1f} ({x['round_ms']:5.1f})" for x in r)
                  + f"   EP16->32 {gains[0]:+.1%}  EP32->64 {gains[1]:+.1%}", flush=True)
        robust[hw] = steps_ok
    print("ROBUST (both steps gain under every assumption):", robust)
    cmv = cost_model_version()
    (HERE / f"result-{cmv[:12]}.json").write_text(json.dumps(
        {"experiment": "E0066", "evidence": "graph bound (no DES, no contention)", "cost_model_version": cmv,
         "source_identity": source_identity(), "context": CONTEXT, "results": out, "robust": robust}, indent=1))


if __name__ == "__main__":
    main()
