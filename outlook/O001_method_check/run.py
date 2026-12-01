"""O001: does the hypothetical-hardware method (adapters.hypothetical, D31)
reproduce H200 when nothing changes?

1. Round: the H200 optimum's 8192-token prefill round priced at peak and
   with compute, HBM and network all at half rate (dilation 2) must take
   2x (up to fixed latencies inside the graph).
2. System: the optimum's Tier-3 capacity under
   - "dilate2-check" (everything 2x slower in dilated time, converted back)
     must equal the H200 capacity (E0082 budget8192, 21.20 req/s, D30);
   - "hbm-capacity" (unlimited HBM capacity) must equal it too: the optimum
     is not memory-bound, so lifting the limit alone changes nothing.

    ./ie.sh outlook/O001_method_check/run.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "E0083_prefill_breakdown"))

from adapters.cost_model import cost_model_version
from adapters.engines import source_identity
from adapters.tier3_engine import tier3_config
from adapters.topologies import tier2_config
from agent import search

import run as e0083                                     # noqa: E402  (OPT, engine_round)

HERE = Path(__file__).parent
FIELDS = ("capacity_rps", "probe_capacity_rps", "service_rps", "tokens_per_s_gpu", "tokens_per_s_user",
          "ttft_p99_ms", "tpot_p50_ms", "bottleneck", "wall_s")


def main():
    opt = e0083.OPT
    runner = tier3_config(tier2_config(opt))["system"]["prefill_instances"][0]["model_runner"]
    base = e0083.engine_round(runner)
    half = e0083.engine_round(runner, {"compute": 0.5, "memory": 0.5, "network": 0.5})
    out = {"round": {"peak_s": base, "all_half_s": half, "ratio": half / base}, "capacity": {}}
    print(f"round: peak {base * 1e3:.1f} ms, all resources at half rate {half * 1e3:.1f} ms (ratio {half / base:.4f})")
    for name in (None, "hbm-capacity", "dilate2-check"):
        e = search.evaluate(search.Problem(hardware="h200", duration=300.0, tier=3, scenario=name), opt)
        out["capacity"][name or "h200"] = {k: e.get(k) for k in FIELDS}
        print(f"{name or 'h200':14s} capacity {e['capacity_rps']:.2f} req/s, {e['tokens_per_s_gpu']:.1f} tok/s/GPU, "
              f"TPOT {e['tpot_p50_ms']:.1f} ms, TTFT p99 {e['ttft_p99_ms'] / 1e3:.2f} s ({e['wall_s'] / 60:.1f} min)",
              flush=True)
    cmv = cost_model_version()
    (HERE / f"result-{cmv[:12]}.json").write_text(json.dumps(
        {"study": "O001", "deployment": opt.key, **out, "cost_model_version": cmv,
         "source_identity": source_identity()}, indent=1))


if __name__ == "__main__":
    main()
