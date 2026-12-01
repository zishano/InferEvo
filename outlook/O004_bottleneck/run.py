"""O004: what limits the optimum once HBM is no problem?

For the best deployment of H200 (reference search), O002 (unlimited HBM
capacity) and O003 (plus HBM bandwidth x4), price one round of each side
as Tier-3 does (engine, with contention) and its critical path (no
contention):
  prefill: one 8192-token prompt in chunks of the prefill budget (time =
           the sum over its chunks; critical path of the middle chunk)
  decode:  a full batch (max batch requests, q 1, kv ISL + OSL / 2)
and the round's elasticity to each resource: the round re-priced with that
resource at half its scenario rate, e = (t / t0 - 1) / (2 - 1). Round
times are in the scenario's true time (dilated time / D). The capacity-
limiting side is the search's bottleneck at the optimum.

Analysis only (no capacity probes).

    ./ie.sh outlook/O004_bottleneck/run.py
"""
import collections
import copy
import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "E0083_prefill_breakdown"))

from adapters import hypothetical
from adapters.cost_model import cost_model_version
from adapters.cores import core
from adapters.engines import SIMTHESIZER, enable_bridge_imports, source_identity
from adapters.topologies import Deployment
from agent import search
from validation.round_bounds import isolated_time

import run as e0083                                     # noqa: E402  (categories, critical path)

HERE = Path(__file__).parent
STUDIES = {"h200": (None, ROOT / "experiments" / "_optimize" /
                    "20261201-112436-h200-128gpu-isl8192-osl1024-pareto-t3.jsonl"),
           "hbm-capacity": ("hbm-capacity", HERE.parent / "O002_hbm_capacity" / "ledger.jsonl"),
           "hbm-capacity-bw4": ("hbm-capacity-bw4", HERE.parent / "O003_hbm_capacity_bw4" / "ledger.jsonl")}
ISL, OSL = 8192, 1024


def best(ledger):
    rows = [json.loads(l) for l in ledger.read_text().splitlines() if l.strip()]
    return max(rows, key=lambda r: r["capacity_rps"])


def rounds_of(side, dep):
    """Rounds whose times add up to the side's work for one prompt / one batch."""
    if side == "prefill":
        b = dep.prefill_budget
        return [[[min(b, ISL - s), s, int(s + b >= ISL)]] for s in range(0, ISL, b)]
    return [[[1, ISL + OSL // 2, 1]] * dep.decode_max_batch]


def price(runner, rows, efficiency):
    r = copy.deepcopy({k: v for k, v in runner.items() if k != "kind"})
    hw = dict(r["hardware"])
    hw.pop("efficiency", None)
    if efficiency:
        hw["efficiency"] = efficiency
    r["hardware"] = hw
    with tempfile.TemporaryDirectory(prefix="o004-") as tmp:
        r["round_cache"] = dict(r["round_cache"], path=str(Path(tmp) / "cache.jsonl"))
        spec = Path(tmp) / "spec.json"
        spec.write_text(json.dumps({"runner": r, "batches": [rows], "shard": [0, 1]}))
        with core():
            subprocess.run([str(SIMTHESIZER / "target" / "release" / "simthesizer"), "--price-rounds", str(spec)],
                           check=True, capture_output=True, text=True)
        return json.loads((Path(tmp) / "cache.jsonl").read_text().splitlines()[-1])["seconds"]


def graph(runner, side, rows):
    enable_bridge_imports()
    from rooflang_bridge.kimi_k3_shared import KimiTemplate
    t = KimiTemplate(runner["tp"], runner["ep"], runner["hardware"], runner["routing_seed"],
                     stage="p" if side == "prefill" else "d", pp=runner.get("pp", 1),
                     expert_tp=runner.get("expert_tp", 1), lowering=runner["lowering"],
                     attention_groups=runner.get("attention_groups"))
    ops = t.export([{"q_len": q, "kv_len": kv, "lm_head_len": lm} for q, kv, lm in rows],
                   list(range(len(rows))), details=True)["operations"]
    times = {o["id"]: isolated_time(o["work"]) for o in ops}
    cats = {o["id"]: e0083.category(e0083.kind(o)) for o in ops}
    byid = {o["id"]: o for o in ops}
    cp, path = e0083.critical(ops, times)
    by_cat, by_res = collections.defaultdict(float), collections.defaultdict(float)
    for n in path:
        by_cat[cats[n]] += times[n]
        by_res[e0083.bound_by(byid[n]["work"])] += times[n]
    return cp, dict(by_cat), dict(by_res)


def analyse(name):
    scen, ledger = STUDIES[name]
    if not ledger.exists():
        return name, None
    b = best(ledger)
    dep = Deployment.of(b["deployment"])
    sc = hypothetical.get(scen)
    d = sc.factor if sc else 1.0
    base_eff = (sc.efficiency() if sc else None) or {}
    cfg = search.tier3_cfg(search.Problem(hardware="h200", tier=3, scenario=scen), dep)
    out = {"deployment": dep.key, "capacity_rps": b["capacity_rps"], "bottleneck": b["bottleneck"],
           "tokens_per_s_gpu": b["tokens_per_s_gpu"], "tokens_per_s_user": b["tokens_per_s_user"], "sides": {}}
    for side in ("prefill", "decode"):
        runner = cfg["system"][f"{side}_instances"][0]["model_runner"]
        rounds = rounds_of(side, dep)
        effs = {"base": base_eff}
        for res in hypothetical.RESOURCES:
            effs[res] = dict(base_eff, **{res: base_eff.get(res, 1.0) * 0.5})
        t = {k: sum(price(runner, rows, e) for rows in rounds) / d for k, e in effs.items()}
        rows = rounds[len(rounds) // 2]
        cp, by_cat, by_res = graph(runner, side, rows)
        cp *= len(rounds)
        frac = (runner.get("round_cache") or {}).get("stage_fractions")
        out["sides"][side] = {
            "rounds": len(rounds), "rows": len(rows), "round_s": t["base"], "stage_s": t["base"] * max(frac) if frac else t["base"],
            "critical_path_s": cp / d, "critical_by_category_share": {k: v / cp for k, v in by_cat.items()},
            "critical_by_resource_share": {k: v / cp for k, v in by_res.items()},
            "elasticity": {r: t[r] / t["base"] - 1 for r in hypothetical.RESOURCES}}
    return name, out


def main():
    with ThreadPoolExecutor(3) as pool:
        res = {k: v for k, v in pool.map(analyse, STUDIES) if v}
    cmv = cost_model_version()
    (HERE / f"result-{cmv[:12]}.json").write_text(json.dumps(
        {"study": "O004", "results": res, "cost_model_version": cmv, "source_identity": source_identity()}, indent=1))
    for name, r in res.items():
        print(f"\n== {name}: {r['deployment']}  {r['capacity_rps']:.2f} req/s, {r['tokens_per_s_gpu']:.1f} tok/s/GPU, "
              f"{r['tokens_per_s_user']:.1f} tok/s/user, bottleneck {r['bottleneck']}")
        for side, s in r["sides"].items():
            top = sorted(s["critical_by_category_share"].items(), key=lambda kv: -kv[1])[:4]
            print(f"  {side:7s} round {s['round_s'] * 1e3:7.1f} ms (stage {s['stage_s'] * 1e3:6.1f} ms, CP "
                  f"{s['critical_path_s'] * 1e3:6.1f} ms) | elasticity " + ", ".join(
                      f"{k} {v:.2f}" for k, v in s["elasticity"].items()))
            print("          CP by resource " + ", ".join(f"{k} {v:.0%}" for k, v in sorted(
                s["critical_by_resource_share"].items(), key=lambda kv: -kv[1]) if v > 0.005)
                  + " | top " + ", ".join(f"{k} {v:.0%}" for k, v in top))


if __name__ == "__main__":
    main()
