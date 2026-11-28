"""E0069: Pareto-aware vs capacity-first candidate selection (ROADMAP Phase 5:
Pareto per workload; E0067 found the capacity-first search leaves the B300
mid-range frontier sparse).

Same extended space (decode 16/32/64), evaluator, budget (56 evals), 128 GPUs,
8K/1K, SLO 5 s / 50 ms, 300 s probes (Tier-1):
  capacity: --select capacity (default; E0067's extended ledgers)
  pareto:   --select pareto (even picks capacity-first, odd picks expand the
            frontier member with the largest exclusive hypervolume)
Reports best capacity (and the evaluation reaching it), hypervolume ratio,
frontiers, and how many final frontier points came from frontier picks.

    ./ie.sh experiments/E0069_pareto_selection/run.py <hw>=<capacity ledger>,<pareto ledger> ...
"""
import importlib.util
import json
import sys
from pathlib import Path

from adapters.cost_model import cost_model_version
from adapters.engines import source_identity

HERE = Path(__file__).parent
_spec = importlib.util.spec_from_file_location("e0067", HERE.parent / "E0067_wide_decode_pareto" / "run.py")
E0067 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E0067)


def main(pairs):
    out = {}
    for item in pairs:
        hw, paths = item.split("=", 1)
        cap_rows, par_rows = (E0067.rows(p) for p in paths.split(","))
        a, b = E0067.summary(cap_rows), E0067.summary(par_rows)
        why = {r["key"]: r["rationale"] for r in par_rows}
        from_front = sum(1 for p in b["frontier"] if why.get(p["key"], "").endswith("[frontier]"))
        out[hw] = {"capacity": a, "pareto": b, "hypervolume_ratio": b["hypervolume"] / a["hypervolume"],
                   "best_capacity_change": b["best_capacity_rps"] / a["best_capacity_rps"] - 1,
                   "pareto_frontier_points_from_frontier_picks": f"{from_front}/{len(b['frontier'])}",
                   "ledgers": paths.split(",")}
        print(f"{hw}: best capacity capacity-first {a['best_capacity_rps']:.2f} (eval {a['best_found_at_eval']}) vs "
              f"pareto {b['best_capacity_rps']:.2f} (eval {b['best_found_at_eval']}): {out[hw]['best_capacity_change']:+.1%}; "
              f"hypervolume x{out[hw]['hypervolume_ratio']:.3f}; frontier points {len(a['frontier'])} -> {len(b['frontier'])} "
              f"({from_front} from frontier picks)")
        for name, s in (("capacity", a), ("pareto", b)):
            print(f"  {name:8s} frontier: " + ", ".join(f"{p['tok_s_gpu']:.0f}@{p['tok_s_user']:.0f}" for p in s["frontier"]))
    cmv = cost_model_version()
    (HERE / f"result-{cmv[:12]}.json").write_text(json.dumps(
        {"experiment": "E0069", "cost_model_version": cmv, "source_identity": source_identity(), "results": out}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
