"""E0076: MAP-Elites (quality-diversity) selection vs Pareto-aware and
capacity-first selection (PHASE5_REPORT "not done: QD archive").

Three searches per hardware, started together with one frozen surrogate set
(INFEREVO_FITS_BEFORE), same extended space, evaluator, budget (56 evals),
128 GPUs, 8K/1K, SLO 5 s / 50 ms, 300 s probes (Tier-1):
  capacity: --select capacity
  pareto:   --select pareto (odd picks: frontier member of largest exclusive hypervolume)
  qd:       --select qd     (odd picks: least-expanded elite; niche = decode width x
                             tok/s/user bin of x1.15, search.niche)
Reports best capacity (and the evaluation reaching it), frontier hypervolume,
archive coverage (filled niches) and QD score (sum of elite capacities over the
union of niches any search filled).

    ./ie.sh experiments/E0076_qd_selection/run.py <hw>=<capacity>,<pareto>,<qd> ...
"""
import importlib.util
import json
import sys
from pathlib import Path

from adapters.cost_model import cost_model_version
from adapters.engines import source_identity
from agent import search

HERE = Path(__file__).parent
_spec = importlib.util.spec_from_file_location("e0067", HERE.parent / "E0067_wide_decode_pareto" / "run.py")
E0067 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E0067)
MODES = ("capacity", "pareto", "qd")


def archive(rs):
    best = {}
    for r in rs:
        if r["capacity_rps"] > 0:
            n = search.niche(r)
            best[n] = max(best.get(n, 0.0), r["capacity_rps"])
    return best


def main(items):
    out = {}
    for item in items:
        hw, paths = item.split("=", 1)
        rows = {m: E0067.rows(p) for m, p in zip(MODES, paths.split(","))}
        arch = {m: archive(r) for m, r in rows.items()}
        union = set().union(*arch.values())
        res = {}
        for m in MODES:
            s = E0067.summary(rows[m])
            s.update(niches=len(arch[m]), qd_score=sum(arch[m].values()),
                     invalid=sum(1 for r in rows[m] if r["capacity_rps"] <= 0))
            res[m] = s
        base = res["capacity"]
        for m in MODES:
            res[m]["hypervolume_ratio"] = res[m]["hypervolume"] / base["hypervolume"]
            res[m]["qd_score_ratio"] = res[m]["qd_score"] / base["qd_score"]
        out[hw] = {"modes": res, "niches_union": len(union), "ledgers": paths.split(",")}
        print(f"{hw}: niches filled by any search {len(union)}")
        for m in MODES:
            s = res[m]
            print(f"  {m:8s} best {s['best_capacity_rps']:.2f} (eval {s['best_found_at_eval']:2d}) "
                  f"hypervolume x{s['hypervolume_ratio']:.3f}  niches {s['niches']:2d}  QD x{s['qd_score_ratio']:.3f}  "
                  f"frontier {len(s['frontier'])}  invalid {s['invalid']}")
    cmv = cost_model_version()
    (HERE / f"result-{cmv[:12]}.json").write_text(json.dumps(
        {"experiment": "E0076", "cost_model_version": cmv, "source_identity": source_identity(), "results": out},
        indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
