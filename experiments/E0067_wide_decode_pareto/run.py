"""E0067: does wide EP push the Pareto frontier under identical constraints?
(Phase 5 acceptance; spec 15: extended vs fixed design space.)

Two searches per hardware with the same agent, evaluator, budget (56 evals),
128 GPUs, 8K/1K, SLO 5 s / 50 ms, 300 s probes (Tier-1):
  fixed:    decode instances of 16 GPUs only (--decode-width fixed, control)
  extended: decode instances of 16 / 32 / 64 GPUs (EP64 skipped without a
            validated surrogate)
Frontier space: tok/s/GPU (throughput) vs tok/s/user (interactivity), both
at capacity. Reports each frontier, its hypervolume (reference 0, 0), the
extended/fixed hypervolume ratio, fixed points dominated by the extended
frontier, best capacity and the evaluation at which each search reached it.

    ./ie.sh experiments/E0067_wide_decode_pareto/run.py <hw>=<fixed ledger>,<extended ledger> ...
"""
import json
import sys
from pathlib import Path

from adapters.cost_model import cost_model_version
from adapters.engines import source_identity

HERE = Path(__file__).parent


def rows(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def frontier(rs):
    pts = sorted({(r["tokens_per_s_gpu"], r["tokens_per_s_user"], r["key"]) for r in rs if r["capacity_rps"] > 0},
                 key=lambda p: (-p[0], -p[1]))
    out, best_user = [], -1.0
    for g, u, k in pts:                  # descending throughput: keep points that add interactivity
        if u > best_user:
            out.append((g, u, k))
            best_user = u
    return out


def hypervolume(front):
    hv, prev_u = 0.0, 0.0
    for g, u, _ in front:                # throughput descending, interactivity ascending
        hv += g * (u - prev_u)
        prev_u = u
    return hv


def summary(rs):
    f = frontier(rs)
    best = max(rs, key=lambda r: r["capacity_rps"])
    first = next(i for i, r in enumerate(rs, 1) if r["capacity_rps"] >= best["capacity_rps"] * (1 - 1e-9))
    wide = sum(1 for r in rs if r["deployment"]["decode_ep"] > 16)
    return {"evaluations": len(rs), "wide_decode_evaluations": wide, "best": best["key"],
            "best_capacity_rps": best["capacity_rps"], "best_found_at_eval": first,
            "hypervolume": hypervolume(f), "frontier": [{"tok_s_gpu": g, "tok_s_user": u, "key": k} for g, u, k in f]}


def main(pairs):
    out = {}
    for item in pairs:
        hw, paths = item.split("=", 1)
        fixed, extended = (rows(p) for p in paths.split(","))
        a, b = summary(fixed), summary(extended)
        dominated = [p for p in a["frontier"] if any(q["tok_s_gpu"] >= p["tok_s_gpu"] and q["tok_s_user"] >= p["tok_s_user"]
                                                     and q != p for q in b["frontier"])]
        out[hw] = {"fixed": a, "extended": b, "hypervolume_ratio": b["hypervolume"] / a["hypervolume"],
                   "capacity_gain": b["best_capacity_rps"] / a["best_capacity_rps"] - 1,
                   "fixed_frontier_points_dominated": f"{len(dominated)}/{len(a['frontier'])}",
                   "ledgers": paths.split(",")}
        print(f"{hw}: best capacity fixed {a['best_capacity_rps']:.2f} (eval {a['best_found_at_eval']}) -> extended "
              f"{b['best_capacity_rps']:.2f} (eval {b['best_found_at_eval']}, {b['wide_decode_evaluations']} wide evals): "
              f"{out[hw]['capacity_gain']:+.1%}; hypervolume x{out[hw]['hypervolume_ratio']:.3f}; fixed frontier points "
              f"dominated {out[hw]['fixed_frontier_points_dominated']}")
        for name, s in (("fixed", a), ("extended", b)):
            print(f"  {name:8s} frontier: " + ", ".join(f"{p['tok_s_gpu']:.0f}@{p['tok_s_user']:.0f}" for p in s["frontier"]))
    cmv = cost_model_version()
    (HERE / f"result-{cmv[:12]}.json").write_text(json.dumps(
        {"experiment": "E0067", "cost_model_version": cmv, "source_identity": source_identity(), "results": out}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
