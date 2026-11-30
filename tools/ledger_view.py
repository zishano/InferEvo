"""Read-only view of a search ledger (experiments/_optimize/*.jsonl): one row
per evaluation at its capacity point.

  cap       SLO capacity (req/s; sess/s for agent ledgers)
  out tok/s output tokens per second, whole deployment
  in tok/s  input (prefill) tokens per second, whole deployment
  tok/s/GPU output tokens per second per GPU (all GPUs)
  tok/s/usr per-user decode speed, p50 of 1 / TPOT
  * marks the best capacity so far, P a point on the final Pareto front
  (tok/s/GPU vs tok/s/user).

    ./ie.sh tools/ledger_view.py <ledger.jsonl> [--sort cap]
"""
import argparse
import json
from pathlib import Path

from adapters.topologies import Deployment


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("ledger", type=Path)
    a.add_argument("--sort", choices=["order", "cap"], default="order")
    args = a.parse_args()
    rows = [json.loads(l) for l in args.ledger.read_text().splitlines() if l.strip()]
    if not rows:
        print("no evaluations yet")
        return
    front, best_user = set(), -1.0
    for r in sorted((r for r in rows if r["capacity_rps"] > 0), key=lambda r: (-r["tokens_per_s_gpu"], -r["tokens_per_s_user"])):
        if r["tokens_per_s_user"] > best_user:
            front.add(r["key"])
            best_user = r["tokens_per_s_user"]
    best, marks = 0.0, {}
    for r in rows:
        marks[id(r)] = "*" if r["capacity_rps"] > best else " "
        best = max(best, r["capacity_rps"])
    order = list(enumerate(rows, 1))
    if args.sort == "cap":
        order.sort(key=lambda x: -x[1]["capacity_rps"])
    head = (f"{'#':>3}   {'deployment':60s} {'cap':>7} {'out tok/s':>10} {'in tok/s':>10} {'tok/s/GPU':>9} "
            f"{'tok/s/usr':>9} {'TTFT99 s':>8} {'TPOT ms':>7} {'bound':>7} {'min':>5}")
    print(head)
    print("-" * len(head))
    for i, r in order:
        d = Deployment.of(r["deployment"])
        out = r["tokens_per_s_gpu"] * d.gpus
        inp = r["prefill_tokens_per_s_gpu"] * d.prefill_instances * d.width("prefill")
        ttft = (r["ttft_p99_ms"] or 0) / 1e3
        tpot = r["tpot_p50_ms"] or 0.0
        flag = marks[id(r)] + ("P" if r["key"] in front else " ")
        print(f"{i:>3} {flag} {r['key'][:60]:60s} {r['capacity_rps']:>7.2f} {out:>10,.0f} {inp:>10,.0f} "
              f"{r['tokens_per_s_gpu']:>9.1f} {r['tokens_per_s_user']:>9.1f} {ttft:>8.2f} {tpot:>7.1f} "
              f"{str(r['bottleneck']):>7} {r.get('wall_s', 0) / 60:>5.1f}")
    top = max(rows, key=lambda r: r["capacity_rps"])
    print(f"\n{len(rows)} evaluations; best {top['capacity_rps']:.2f} {top['key']}")


if __name__ == "__main__":
    main()
