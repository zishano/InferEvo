"""E0071: prefill surrogates validated at token budgets 4096 / 8192.

The B300 optimum is prefill-bound (E0068) and the graph bound says larger
prefill chunks pay for an 8K prompt (PP4xEP4 mc8 rd): B300 +30 % (4096),
+50 % (8192); H200 +18 % / +16 %. Prefill MoE at 2048-token chunks is
memory-bound (~43 tokens per expert per chunk; E0070: B300 prefill x1.49
from 2x HBM, x1.16 from 2x compute). Surrogates stopped at budget 2048.
Method: adapters/fit_layout.fit with budgets 128..8192 (Tier-2 prefill
samples per budget, prompts to 40k; load calibration on run A, held-out run
B at budget 2048 as D23), plus one loaded held-out run per new budget
(24 x 8192/64 at 1.5 req/s, Tier-2 vs calibrated Tier-1 TTFT p50). The
controller lists a budget > 2048 only if that check is within 5 %
(result["budget_checks"]). Calibration runs (D28 amendment).

    ./ie.sh experiments/E0071_prefill_budgets/run.py <hw>-tp4-ep4-pp4-mc8-rd
"""
import json
import sys
from pathlib import Path

from adapters import tier1
from adapters.engines import source_identity
from adapters.fit_layout import _loaded, fit, layout_dep

HERE = Path(__file__).parent
OPTIONS = {"moe_chunks": 8, "dispatch": "ranks"}
BUDGETS = (128, 512, 2048, 4096, 8192)
CHECK_RUN = (24, 1.5, 8192, 64, 71)


def main(name):
    hw = name.split("-")[0]
    out = HERE / name
    out.mkdir(exist_ok=True)
    result = fit(out, hw, 4, 4, 4, options=OPTIONS, budgets=BUDGETS, threads=24, log=lambda *a: print(*a, flush=True))
    models = {"p": tier1.Tier1Model(**result["prefill"]), "d": tier1.Tier1Model(**result["decode"])}
    checks = {}
    for b in (4096, 8192):
        dep = layout_dep(hw, 4, 4, 4, budget=b, options=OPTIONS)
        t2 = _loaded(dep, CHECK_RUN, out / "tier2" / f"budget{b}-{dep.key}.jsonl")
        t1 = _loaded(dep, CHECK_RUN, None, models)
        checks[str(b)] = {"tier2": t2, "tier1": t1, "ttft_p50_err": t1["ttft_p50"] / t2["ttft_p50"] - 1}
        print(name, f"budget {b}: TTFT p50 Tier-1 {t1['ttft_p50']:.0f} vs Tier-2 {t2['ttft_p50']:.0f} ms "
              f"({checks[str(b)]['ttft_p50_err']:+.1%})", flush=True)
    result.update({"budget_checks": checks, "source_identity": source_identity()})
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(name, "prefill held-out per budget", json.dumps(result["prefill_heldout"]))


if __name__ == "__main__":
    main(sys.argv[1])
