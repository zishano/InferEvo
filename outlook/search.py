"""Shared driver of the outlook scenario searches: the same Tier-3 Pareto
search as the H200 reference (tools/optimize.py --tier 3 --select pareto,
56 evaluations, 128 GPUs, 8K/1K, D30 capacity) on a hypothetical scenario
(adapters.hypothetical). The ledger stays in the study's folder; the
summary compares the best deployment with the H200 reference search.

    ./ie.sh outlook/<study>/run.py
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "experiments" / "_optimize" / "20261201-112436-h200-128gpu-isl8192-osl1024-pareto-t3.jsonl"


def front(rows):
    out, best = [], -1.0
    for r in sorted((r for r in rows if r["capacity_rps"] > 0), key=lambda r: (-r["tokens_per_s_gpu"], -r["tokens_per_s_user"])):
        if r["tokens_per_s_user"] > best:
            out.append(r)
            best = r["tokens_per_s_user"]
    return out


def run(here: Path, scenario: str, evals: int = 56):
    ledger = here / "ledger.jsonl"
    if not ledger.exists() or sum(1 for _ in ledger.open()) < evals:
        ledger.unlink(missing_ok=True)
        t0 = time.time()
        subprocess.run([str(ROOT / "ie.sh"), str(ROOT / "tools" / "optimize.py"), "--hardware", "h200", "--tier", "3",
                        "--select", "pareto", "--evals", str(evals), "--scenario", scenario, "--ledger", str(ledger)],
                       cwd=ROOT, check=True, stdout=open(here / "search.log", "w"), stderr=subprocess.STDOUT)
        print(f"search: {(time.time() - t0) / 60:.0f} min")
    rows = [json.loads(l) for l in ledger.read_text().splitlines() if l.strip()]
    ref = [json.loads(l) for l in REFERENCE.read_text().splitlines() if l.strip()]
    best, rbest = max(rows, key=lambda r: r["capacity_rps"]), max(ref, key=lambda r: r["capacity_rps"])
    keep = ("key", "capacity_rps", "service_rps", "tokens_per_s_gpu", "tokens_per_s_user", "ttft_p99_ms",
            "tpot_p50_ms", "bottleneck")
    summary = {"scenario": scenario, "evaluations": len(rows), "best": {k: best.get(k) for k in keep},
               "reference_best": {k: rbest.get(k) for k in keep},
               "gain_vs_h200": best["capacity_rps"] / rbest["capacity_rps"] - 1,
               "front": [{k: r.get(k) for k in keep} for r in front(rows)],
               "reference": REFERENCE.name}
    (here / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{scenario}: best {best['key']} {best['capacity_rps']:.2f} req/s, {best['tokens_per_s_gpu']:.1f} tok/s/GPU, "
          f"{best['tokens_per_s_user']:.1f} tok/s/user, bottleneck {best['bottleneck']} "
          f"({summary['gain_vs_h200']:+.1%} vs H200 {rbest['capacity_rps']:.2f})")
    return summary


if __name__ == "__main__":
    sys.exit("run a study: ./ie.sh outlook/<study>/run.py")
