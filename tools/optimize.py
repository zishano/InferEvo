"""Agent interface: find the best deployment for a GPU count, workload and SLO.

    ./optimize.sh --gpus 128 --isl 8192 --osl 1024
    ./optimize.sh --gpus 64 --isl 2000 --osl 500 --ttft-slo 2 --evals 16
    ./optimize.sh --gpus 128 --isl 8192 --osl 1024 --grid      # exhaustive check

Score of a deployment = SLO capacity: max Poisson rate with >= 90 % of
steady-window requests meeting TTFT/TPOT and no queue growth (Tier-1).
Agent loop (best-first): evaluate -> diagnose the side that breaks just above
capacity (growing queue, else TTFT -> prefill / TPOT -> decode) and the
resource bounding its rounds -> propose targeted moves (layouts with EP inside
a node first when network-bound, prefill budget, P<->D instances, TP, decode
batch) plus one probe per dimension -> expand the best-scoring deployment
next (agent/search.py). Every evaluation and its rationale go to a
JSONL ledger. Space: prefill instances of 16 GPUs (PP1 x EP16, PP2 x EP8,
PP4 x EP4); decode instances of 16 GPUs (same layouts) or 32 / 64 GPUs (EP32,
EP64), counts filling the GPU budget exactly; decode max batch 32..512 —
wherever Tier-1 surrogates exist (E0062 for the wide decode instances).
"""

import argparse
import heapq
import itertools
import json
import os
import multiprocessing
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from adapters import hypothetical
from adapters.engines import ROOT
from adapters.topologies import Deployment, check, tier2_config
from agent import search
from agent.search import BUDGETS, DECODE_BATCHES, INSTANCE_GPUS as EP, LAYOUTS


def args_():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--gpus", type=int, default=128, help="total GPUs (multiple of 32)")
    a.add_argument("--hardware", default="h200", choices=["h200", "b300"])
    a.add_argument("--workload", default="fixed", choices=["fixed", "agent"],
                   help="fixed: Poisson calls of --isl/--osl (req/s); agent: closed-loop coding sessions "
                        "of --turns calls (sessions/s, context 2k -> ~20k, tools 0.2-3 s)")
    a.add_argument("--turns", type=int, default=8)
    a.add_argument("--isl", type=int, default=8192)
    a.add_argument("--osl", type=int, default=1024)
    a.add_argument("--requests", type=int, default=600, help="minimum requests per probe")
    a.add_argument("--duration", type=float, default=300.0,
                   help="seconds of arrivals per probe (requests = max(--requests, rate x duration)); "
                        "short runs hide slowly growing queues")
    a.add_argument("--ttft-slo", type=float, default=5.0, help="seconds")
    a.add_argument("--tpot-slo", type=float, default=0.05, help="seconds")
    a.add_argument("--evals", type=int, default=16, help="agent evaluation budget")
    a.add_argument("--parallel", type=int, default=4, help="candidates evaluated concurrently")
    a.add_argument("--allow-fp8", action="store_true",
                   help="also search FP8 linear layers (M-FP8LINEAR): numerics differ from the official "
                        "checkpoint, model quality UNVERIFIED")
    a.add_argument("--feedback", default="resource", choices=search.GRANULARITIES,
                   help="feedback granularity the agent sees (Phase 3 ablation; default resource)")
    a.add_argument("--grid", action="store_true", help="evaluate the whole space instead")
    a.add_argument("--select", default="capacity", choices=["capacity", "pareto", "qd"],
                   help="capacity: expand children of the highest-capacity parent first (default); pareto: "
                        "alternate that with the frontier point of largest exclusive hypervolume; qd: alternate "
                        "it with the least-expanded elite of a MAP-Elites archive (niche = decode width x "
                        "tok/s/user bin)")
    a.add_argument("--decode-width", default="wide", choices=["wide", "fixed"],
                   help="wide: decode instances of 16/32/64 GPUs (default); fixed: 16 only (control)")
    a.add_argument("--tier", type=int, default=1, choices=[1, 3],
                   help="evaluator: 1 = fitted surrogates (default); 3 = cached operator-level round timelines "
                        "with the direct decode-slot stability test (D29)")
    a.add_argument("--ledger", type=Path, default=None, help="JSONL ledger (default experiments/_optimize/)")
    a.add_argument("--scenario", default=None, choices=sorted(hypothetical.SCENARIOS),
                   help="hypothetical hardware (outlook studies, D31; Tier-3 only): "
                        + "; ".join(f"{k}: {v.note}" for k, v in hypothetical.SCENARIOS.items()))
    return a.parse_args()


A = args_()
os.environ.setdefault("INFEREVO_FITS_BEFORE", repr(time.time()))   # freeze the surrogate set (controller._frozen)
PB = search.Problem(hardware=A.hardware, gpus=A.gpus, isl=A.isl, osl=A.osl, ttft_s=A.ttft_slo,
                    tpot_s=A.tpot_slo, requests=A.requests, duration=A.duration, allow_precision=A.allow_fp8,
                    workload=A.workload, turns=A.turns, tier=A.tier, scenario=A.scenario,
                    decode_batches=search.DECODE_BATCHES + (hypothetical.EXTRA_DECODE_BATCHES if A.scenario
                                                            and hypothetical.get(A.scenario).unlimited_memory else ()),
                    decode_layouts=search.DECODE_LAYOUTS if A.decode_width == "wide" else search.LAYOUTS)
if A.scenario and A.tier != 3:
    raise SystemExit("--scenario needs --tier 3")
N = PB.instances
if A.gpus % EP or N < 2:
    raise SystemExit("--gpus must be a multiple of 16 and >= 32")
TPS = PB.tps
evaluate = partial(search.evaluate, PB)
UNIT = "sess/s" if A.workload == "agent" else "req/s"     # capacity unit
REJECTED = set()          # keys the launcher refused (memory admission check() misses)


def legal(d):
    return d.key not in REJECTED and search.legal(PB, d)


def layout(d):
    return "\n".join(
        f"  {side:7}: {getattr(d, side + '_instances')} x {d.width(side)} GPUs | PP{getattr(d, side + '_pp')} x "
        f"(attention TP{getattr(d, side + '_tp')} x DP{d.stage_gpus(side) // getattr(d, side + '_tp')}), "
        f"MoE EP{getattr(d, side + '_ep')} x ETP{getattr(d, side + '_etp')} | "
        f"{getattr(d, side + '_budget')} tokens/round, max batch {getattr(d, side + '_max_batch')}"
        + (f", MoE chunks {getattr(d, side + '_moe_chunks')}" if getattr(d, side + "_moe_chunks") > 1 else "")
        + (", dispatch from every TP rank" if getattr(d, side + "_dispatch") == "ranks" else "")
        + (", FP8 linears (quality UNVERIFIED)" if getattr(d, side + "_linear") == "fp8" else "")
        for side in ("prefill", "decode"))


def moves(dep, e):
    side = search.diagnose(e["evidence"], A.feedback)
    return search.moves(PB, dep, side, e.get("resource") if A.feedback == "resource" else None)


def new_ledger(stem: str) -> Path:
    """A ledger path no other search uses (exclusive create; concurrent
    searches started in the same second get -2, -3, ...)."""
    folder = ROOT / "experiments" / "_optimize"
    folder.mkdir(parents=True, exist_ok=True)
    for n in itertools.count(1):
        path = folder / (stem + (f"-{n}" if n > 1 else "") + ".jsonl")
        try:
            path.open("x").close()
            return path
        except FileExistsError:
            continue


def main():
    shape = f"agent{A.turns}" if A.workload == "agent" else f"isl{A.isl}-osl{A.osl}"
    ledger = A.ledger or new_ledger(time.strftime(
        f"%Y%m%d-%H%M%S-{A.hardware}-{A.gpus}gpu-{shape}" + ("-fp8" if A.allow_fp8 else "")
        + ("-d16" if A.decode_width == "fixed" else "") + ("-" + A.select if A.select != "capacity" else "") + ("-t3" if A.tier == 3 else "") + (f"-{A.scenario}" if A.scenario else "")))
    start = Deployment(hardware=A.hardware, prefill_instances=N // 2, decode_instances=N - N // 2, prefill_budget=512)
    print(f"{A.gpus} x {A.hardware.upper()} ({N} instances x {EP} GPUs), "
          + (f"agent sessions x {A.turns} turns, " if A.workload == "agent" else f"ISL {A.isl} OSL {A.osl}, ")
          + f"SLO TTFT<={A.ttft_slo}s TPOT<={A.tpot_slo*1e3:.0f}ms; score = SLO capacity (Tier-{A.tier}, {UNIT})"
          + (f"; HYPOTHETICAL {A.scenario}: {hypothetical.get(A.scenario).note}" if A.scenario else ""))
    if not legal(start):
        raise SystemExit("no legal start deployment:\n  " + "\n  ".join(check(start, PB.context)))
    seen, tie = {}, itertools.count()
    if A.grid:
        todo = [(Deployment(hardware=A.hardware, prefill_instances=p, decode_instances=N - p, prefill_budget=b,
                            prefill_tp=t, decode_tp=t, prefill_ep=pl[0], prefill_pp=pl[1],
                            decode_ep=dl[0], decode_pp=dl[1], decode_max_batch=m, decode_budget=m), "grid")
                for p in range(1, N) for t in TPS for b in BUDGETS for pl in LAYOUTS for dl in LAYOUTS
                for m in DECODE_BATCHES]
        todo = [(d, why) for d, why in todo if legal(d)]
    heap = [(0.0, 0, next(tie), start, "start: balanced P:D, budget 512")]
    workers = A.parallel if not A.grid else min(64, len(todo))
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
        def batch(items):
            kept = []
            for d, why in items:                     # launcher configs, serially
                try:
                    tier2_config(d)
                    kept.append((d, why))
                except subprocess.CalledProcessError as exc:   # infeasible: skip, never propose again
                    REJECTED.add(d.key)
                    lines = (exc.stderr or b"").decode(errors="replace").strip().splitlines()
                    print(f"  [--] {d.key} rejected by the launcher: {lines[-1] if lines else exc}", flush=True)
            items = kept
            for (d, why), e in zip(items, pool.map(evaluate, [d for d, _ in items])):
                e["rationale"] = why
                seen[d.key] = e
                with ledger.open("a") as f:
                    f.write(json.dumps(e) + "\n")
                print(("  [%2d] %-46s %6.3f " + UNIT + "  %8.0f tok/s  %5.1f tok/s/GPU  %6.1f tok/s/user  "
                       "bottleneck=%-7s | %s") % (
                    len(seen), d.key, e["capacity_rps"], e["tokens_per_s_gpu"] * d.gpus, e["tokens_per_s_gpu"],
                    e["tokens_per_s_user"], e["bottleneck"], why), flush=True)
                yield d, e
        if A.grid:
            list(batch(todo))
        elif A.select in ("pareto", "qd"):
            # pending: (move prio, tie, deployment, why, parent key). Even picks
            # follow the capacity rule (as --select capacity); odd picks expand
            # the frontier member with the largest exclusive hypervolume
            # (pareto) or the least-expanded MAP-Elites elite (qd).
            pending = [(0, next(tie), start, "start: balanced P:D, budget 512", None)]
            parent_cap = lambda c: seen[c[4]]["capacity_rps"] if c[4] in seen else 0.0

            expanded = {}                             # parent key -> odd picks taken from it

            def pick(step):
                by_capacity = lambda i: (-parent_cap(pending[i]), pending[i][0], pending[i][1])
                if step % 2 == 0:
                    return min(range(len(pending)), key=by_capacity)
                if A.select == "qd":
                    elites = set(search.elites(list(seen.values())).values())
                    ok = [i for i in range(len(pending)) if pending[i][4] in elites]
                    if not ok:
                        return min(range(len(pending)), key=by_capacity)
                    i = min(ok, key=lambda i: (expanded.get(pending[i][4], 0), -parent_cap(pending[i]),
                                               pending[i][0], pending[i][1]))
                    expanded[pending[i][4]] = expanded.get(pending[i][4], 0) + 1
                    return i
                front = search.frontier(list(seen.values()))
                gain = dict(zip((r["key"] for r in front), search.hv_contributions(front)))
                ok = [i for i in range(len(pending)) if pending[i][4] in gain]
                return min(ok, key=lambda i: (-gain[pending[i][4]], pending[i][0], pending[i][1])) if ok \
                    else min(range(len(pending)), key=by_capacity)
            step = 0
            while pending and len(seen) < A.evals:
                picked = []
                while pending and len(picked) < min(A.parallel, A.evals - len(seen)):
                    _, _, d, why, _ = pending.pop(pick(step))
                    if d.key not in seen and d.key not in {p.key for p, _ in picked}:
                        picked.append((d, why + ((" [frontier]" if A.select == "pareto" else " [elite]")
                                                 if step % 2 else "")))
                        step += 1
                for d, e in batch(picked):
                    for prio, nxt, why in moves(d, e):
                        if nxt.key not in seen and legal(nxt):
                            pending.append((prio, next(tie), nxt, why, d.key))
        else:
            while heap and len(seen) < A.evals:
                picked = []
                while heap and len(picked) < min(A.parallel, A.evals - len(seen)):
                    _, _, _, d, why = heapq.heappop(heap)
                    if d.key not in seen and d.key not in {p.key for p, _ in picked}:
                        picked.append((d, why))
                for d, e in batch(picked):
                    for prio, nxt, why in moves(d, e):
                        if nxt.key not in seen and legal(nxt):
                            heapq.heappush(heap, (-e["capacity_rps"], prio, next(tie), nxt, why))
    ranked = sorted(seen.values(), key=lambda e: -e["capacity_rps"])
    best = ranked[0]
    front = [e for e in ranked if e["capacity_rps"] > 0 and not any(
        o["tokens_per_s_gpu"] >= e["tokens_per_s_gpu"] and o["tokens_per_s_user"] >= e["tokens_per_s_user"]
        and (o["tokens_per_s_gpu"] > e["tokens_per_s_gpu"] or o["tokens_per_s_user"] > e["tokens_per_s_user"])
        for o in ranked)]
    d = Deployment.of(best["deployment"])
    print(f"\nbest: {best['key']}  capacity {best['capacity_rps']:.3f} {UNIT}, {best['tokens_per_s_gpu']:.1f} tok/s/GPU, "
          f"{best['tokens_per_s_user']:.1f} tok/s/user, TTFT p99 {best['ttft_p99_ms']:.0f} ms, TPOT p50 {best['tpot_p50_ms']:.1f} ms")
    print(f"  per side: prefill {best['prefill_tokens_per_s_gpu']:.0f} input tok/s per prefill GPU, "
          f"decode {best['decode_tokens_per_s_gpu']:.1f} output tok/s per decode GPU")
    print(layout(d))
    print("Pareto (tok/s/GPU vs tok/s/user):")
    for e in sorted(front, key=lambda e: -e["tokens_per_s_gpu"]):
        print("  %-46s %5.1f tok/s/GPU  %6.1f tok/s/user  %6.3f " % (
            e["key"], e["tokens_per_s_gpu"], e["tokens_per_s_user"], e["capacity_rps"]))
    print(f"\nevaluations: {len(seen)}  ledger: {ledger}")
    print(f"reproduce: ./simulate.sh --hardware {A.hardware} --p {d.prefill_instances} --d {d.decode_instances} "
          f"--p-tp {d.prefill_tp} --p-ep {d.prefill_ep} --p-etp {d.prefill_etp} --p-pp {d.prefill_pp} "
          f"--d-tp {d.decode_tp} --d-ep {d.decode_ep} --d-etp {d.decode_etp} --d-pp {d.decode_pp} "
          f"--p-budget {d.prefill_budget} --d-max-batch {d.decode_max_batch} --p-moe-chunks {d.prefill_moe_chunks} --p-dispatch {d.prefill_dispatch} "
          f"--p-linear {d.prefill_linear} --d-linear {d.decode_linear} "
          f"--isl {A.isl} --osl {A.osl} "
          f"--rate {best['capacity_rps']!r} --requests {max(A.requests, round(best['capacity_rps'] * A.duration))} "
          f"--ttft-slo {A.ttft_slo} --tpot-slo {A.tpot_slo}")


if __name__ == "__main__":
    main()
