"""E0068: decode surrogates at 16 requests per GPU (EP16 b256, EP32 b512).

All validated decode fits hold 8 requests per GPU (EP16 b128 E0056, EP32
b256 / EP64 b512 E0062). Graph bound, context 8704: 8 -> 16 per GPU raises
decode tok/s/GPU +53..+66 % while the round grows only +20..+30 % (weights
are read once per round): H200 EP32 20.7 -> 25.7 ms (387 -> 622 tok/s/GPU),
B300 EP32 13.1 -> 16.0 ms (611 -> 999). B300 runs TPOT ~20 ms against a 50 ms
SLO, so the search can use the headroom once these fits exist. Same method as
E0062 (decode-only, tiny-prompt runs so rounds reach the target batch; fit C
B x 16/96, held-out D 1.5 B x 32/128; max_requests = largest held-out round
if its TPOT error passes D23, else half). Calibration runs, not
confirmations (D28 amendment).

    ./ie.sh experiments/E0068_decode_batch16/run.py <hw>-tp4-ep<E>-pp1-b<B>
"""
import json
import sys
from pathlib import Path

from adapters.engines import source_identity
from adapters.fit_layout import fit, layout_dep
from validation.decode_rounds import reconstruct_multi

HERE = Path(__file__).parent
E = HERE.parent
FITS = {f"{hw}-tp4-ep{ep}-pp1-b{b}": (hw, ep, b) for hw in ("h200", "b300") for ep, b in ((16, 256), (32, 512))}


def main(name):
    hw, ep, batch = FITS[name]
    out = HERE / name
    out.mkdir(exist_ok=True)
    heldout = int(sys.argv[2]) if len(sys.argv) > 2 else batch * 3 // 2   # SIM-DEFECT-4: H200 EP16 b256 uses 300
    runs = ((batch, 1000.0, 16, 96, 68), (heldout, 1000.0, 32, 128, 69))
    prefill = json.loads((E / f"E0040_grouped_surrogates/{hw}-tp4-ep16-pp1/result.json").read_text())["prefill"]
    prefill["key"] = dict(prefill["key"], ep=ep, groups=ep // 4)      # decode-only fit: prefill side unused
    result = fit(out, hw, 4, ep, 1, decode_requests=batch, prefill=prefill, runs=runs, threads=24,
                 log=lambda *a: print(*a, flush=True))
    dep = layout_dep(hw, 4, ep, 1, decode_batch=batch)
    sizes = {r: max(len(x.requests) for rs in reconstruct_multi(out / "tier2" / f"{r}-{dep.key}.jsonl").values()
                    for x in rs) for r in ("A", "B")}
    ok = abs(result["runs"]["B"]["rel_err_calibrated"]["tpot_p50"]) <= 0.05
    result["decode"]["key"]["max_requests"] = min(batch, sizes["B"]) if ok else batch // 2
    result.update({"max_round_requests": {"C(fit)": sizes["A"], "D(held-out)": sizes["B"]},
                   "validated_max_requests": result["decode"]["key"]["max_requests"],
                   "source_identity": source_identity(), "lowering": "grouped"})
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(name, "round sizes", sizes, "validated_max_requests", result["validated_max_requests"],
          "held-out TPOT", f"{result['runs']['B']['rel_err_calibrated']['tpot_p50']:+.1%}")


if __name__ == "__main__":
    main(sys.argv[1])
