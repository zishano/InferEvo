"""Deployment search primitives shared by optimize.sh and experiments (Phase 3).

A `Problem` fixes the frozen evaluator: hardware, GPU count, workload
(fixed ISL/OSL Poisson), SLO and probe length (D22). `evaluate` scores one
deployment by SLO capacity on Tier-1 and keeps the raw feedback just above
capacity; `diagnose` turns that feedback into a bottleneck side at a chosen
granularity; `moves` maps the side to ordered candidate deployments.

Feedback granularity (Phase 3 ablation):
  resource - queue + which hardware resource bounds the bottleneck side's
          round (graph-bound elasticity to compute/memory/network x0.5):
          a network-bound side tries layouts that keep EP inside one
          NVLink node first (E0042);
  queue - per-side queue growth (prefill TTFT drift, decode backlog), then the
          SLO split (D22);
  slo   - only which SLO breaks more (TTFT -> prefill, TPOT -> decode);
  none  - capacity only: no side, every move is an undirected probe.

`speedup` = {"p": k, "d": k} divides one side's Tier-1 round time by k: the
counterfactual "this side is k x faster" used to label the true bottleneck.
"""

from __future__ import annotations

import tempfile
import time
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

from adapters import hypothetical, tier1, steady, tier1_engine as te, workloads
from adapters.tier3_engine import prewarm, tier3_config
from adapters.topologies import DISPATCH, LINEAR, MOE_CHUNKS, Deployment, check, tier2_config
from agent.controller import models_for

BUDGETS = (128, 512, 2048, 4096, 8192)   # 4096/8192 only where a fit validates them (E0071)
INSTANCE_GPUS = 16
LAYOUTS = ((16, 1), (8, 2), (4, 4))          # (MoE ranks per stage, PP) with 16 GPUs
# Decode may use wider instances: EP32 / EP64 halve / quarter each GPU's expert
# bytes per token at the same per-GPU batch (E0062).
DECODE_LAYOUTS = LAYOUTS + ((32, 1), (64, 1))
DECODE_BATCHES = (32, 64, 128, 256, 512)
GRANULARITIES = ("resource", "queue", "slo", "none")
NODE_GPUS = 8                                # NVLink domain (H200 / B300 HGX)
NETWORK_BOUND = 0.5                          # network elasticity that reorders moves
FACTOR = 2.0                                 # counterfactual derate / speedup


@dataclass(frozen=True)
class Problem:
    hardware: str = "h200"
    gpus: int = 128
    isl: int = 8192
    osl: int = 1024
    ttft_s: float = 5.0
    tpot_s: float = 0.05
    requests: int = 600          # minimum requests per probe
    duration: float = 300.0      # seconds of arrivals per probe (D22)
    # "fixed": Poisson calls of isl/osl tokens (rate in req/s); "agent":
    # closed-loop coding sessions (workloads.agent_sessions, rate in
    # sessions/s, >= `sessions` per probe, system wrapped in agent_dag).
    workload: str = "fixed"
    turns: int = 8
    sessions: int = 150
    # Semantics-changing mechanisms (M-FP8LINEAR) are searched only if allowed:
    # the official checkpoint precision is the baseline (U1).
    allow_precision: bool = False
    # Decode instance layouts the search may move to: DECODE_LAYOUTS (wide EP,
    # Phase 5) or LAYOUTS (16-GPU instances only, the fixed-space control).
    decode_layouts: tuple = DECODE_LAYOUTS
    # Evaluator: 1 = fitted surrogates; 3 = cached operator-level round
    # timelines with the direct decode-slot stability test (D29).
    tier: int = 1
    # Decode max-batch values the search may use (per instance).
    decode_batches: tuple = DECODE_BATCHES
    # Hypothetical hardware (adapters.hypothetical, outlook studies, D31); Tier-3 only.
    scenario: str | None = None

    @property
    def slo(self):
        return {"ttft_s": self.ttft_s, "tpot_s": self.tpot_s}

    @property
    def context(self):
        """Longest call context (input + output): the KV legality check."""
        return workloads.agent_max_context(self.turns) if self.workload == "agent" else self.isl + self.osl

    @property
    def instances(self):
        return self.gpus // INSTANCE_GPUS

    @property
    def tps(self):
        return (4, 8) if self.hardware == "h200" else (4,)


def side_layout(d, side):
    return getattr(d, side + "_ep"), getattr(d, side + "_pp")


def set_layout(d, side, layout):
    return replace(d, **{side + "_ep": layout[0], side + "_pp": layout[1]})


def _models(dep, speedup):
    models = models_for(dep)
    for side, k in (speedup or {}).items():
        m = models[side]
        models[side] = replace(m, coef=[c / k for c in m.coef])
    return models


DECODE_RECOMPUTE = "Kimi Decode requires one query token per request"


def tier3_cfg(pb: Problem, dep: Deployment) -> dict:
    """Tier-3 config, with the hypothetical scenario applied (D31)."""
    sc = hypothetical.get(pb.scenario)
    cfg = tier3_config(tier2_config(dep), retention=dep.kv_retention, efficiency=sc.efficiency() if sc else None,
                       unlimited_hbm=bool(sc and sc.unlimited_memory), fabric=sc.fabric() if sc else None,
                       domain=sc.domain if sc else 8)
    return hypothetical.apply_system(cfg, sc) if sc else cfg


def run(pb: Problem, dep: Deployment, rate: float, speedup=None) -> dict:
    sc = hypothetical.get(pb.scenario)
    if sc and pb.tier != 3:
        raise ValueError("hypothetical scenarios are Tier-3 only")
    d_ = sc.factor if sc else 1.0                # time dilation: rates in dilated units here
    if pb.tier == 3:
        if speedup:
            raise ValueError("Tier-3 prices rounds from the cost model; counterfactual speedups are Tier-1 only")
        cfg = tier3_cfg(pb, dep)
    else:
        cfg = te.tier1_config(tier2_config(dep), _models(dep, speedup), retention=dep.kv_retention)
    with tempfile.TemporaryDirectory(prefix="opt-") as tmp:
        tmp = Path(tmp)
        if pb.workload == "agent":
            cfg = dict(cfg, system={"kind": "agent_dag", "inner": cfg["system"]})
            rows = workloads.agent_sessions(max(pb.sessions, round(rate * pb.duration)), pb.turns, rate, seed=1,
                                            streams=dep.kv_retention)
        else:
            rows = workloads.fixed(max(pb.requests, round(rate * pb.duration * d_)), rate, pb.isl, pb.osl, seed=1)
        te.write_config(cfg, tmp / "c.toml")
        wl = workloads.write(rows, tmp / "w.jsonl")
        try:
            te.run(tmp / "c.toml", wl, tmp / "r.jsonl")
        except RuntimeError as exc:
            if pb.tier != 3 or DECODE_RECOMPUTE not in str(exc):
                raise
            # The decode backlog outgrew KV memory: waiting requests were
            # preempted and must recompute their context on the decode
            # instance, which the Kimi decode graph cannot price. Only an
            # unbounded decode backlog gets here, so the probe is overloaded.
            return {"offered_rate": rate, "stable": False, "slo_attainment": 0.0, "queue": "decode",
                    "ttft_violation": 0.0, "tpot_violation": 1.0, "decode_growth": None, "queue_growth": None,
                    "decode_kv_overflow": True}
        return steady.metrics(tmp / "r.jsonl", dep.gpus, {k: v * d_ for k, v in pb.slo.items()}, sides=(
            dep.prefill_instances * dep.width("prefill"), dep.decode_instances * dep.width("decode")),
            direct=pb.tier == 3, time_scale=d_)


def representative_round(pb: Problem, d: Deployment, side: str):
    """One round of a side at its configured size: a prefill chunk of `budget`
    tokens at half the prompt as context; a full decode batch at mean context
    ISL + OSL/2. Returns (stage, tp, ep, pp, batch)."""
    if side == "prefill":
        q = min(d.prefill_budget, pb.isl)
        return "p", d.prefill_tp, d.prefill_ep, d.prefill_pp, [(0, q, max(0, pb.isl // 2 - q))]
    kv = pb.isl + pb.osl // 2
    return "d", d.decode_tp, d.decode_ep, d.decode_pp, [(i, 1, kv) for i in range(d.decode_max_batch)]


@lru_cache(maxsize=256)
def _elasticity(hw, stage, tp, ep, pp, batch):
    base = tier1.bound_of(tier1._template(hw, tp, ep, stage, None, pp=pp), list(batch), hw)
    out = {}
    for kind in ("compute", "memory", "network"):
        t = tier1.bound_of(tier1._template(hw, tp, ep, stage, {kind: 1 / FACTOR}, pp=pp), list(batch), hw)
        out[kind] = (t / base - 1) / (FACTOR - 1)
    return {"round_ms": base * 1e3, "elasticity": out}


def attribution(pb: Problem, d: Deployment, side: str) -> dict:
    """Graph-bound resource elasticity of one representative round of `side`
    (1 = round time scales fully with that resource; screening evidence)."""
    if getattr(d, f"{side}_etp") != 1:         # the Tier-1 template has no expert TP: no screening value
        return None
    stage, tp, ep, pp, batch = representative_round(pb, d, side)
    return _elasticity(d.hardware, stage, tp, ep, pp, tuple(batch))


def diagnose(evidence: dict | None, granularity: str = "queue") -> str:
    """Bottleneck side from the feedback of the first failing probe above capacity."""
    if granularity == "none":
        return "unknown"
    if evidence is None:
        return "none"
    if granularity in ("queue", "resource") and evidence.get("queue"):
        return evidence["queue"]
    return "prefill" if evidence["ttft_violation"] >= evidence["tpot_violation"] else "decode"


def evaluate(pb: Problem, dep: Deployment, speedup=None) -> dict:
    try:
        return _evaluate(pb, dep, speedup)
    except Exception as exc:                     # name the deployment; keep the exception type
        exc.add_note(f"evaluation of {dep.key}")
        raise


def _evaluate(pb: Problem, dep: Deployment, speedup=None) -> dict:
    t0 = time.perf_counter()
    if pb.tier == 3:
        # Parallel strategies (D29): price the run's round keys in parallel
        # first, then probe several rates at once.
        if pb.workload == "fixed":
            prewarm(tier3_cfg(pb, dep), pb.isl, pb.osl)
        cap = steady.capacity_parallel(lambda r: run(pb, dep, r, speedup), 0.25, 1.0, steps=6)
        if pb.workload == "fixed":           # D30: never above the bottleneck's measured service rate
            cap = steady.cap_by_service(cap, pb.isl, pb.osl)
    else:
        cap = steady.capacity(lambda r: run(pb, dep, r, speedup), 0.25, 1.0, steps=6)
    fails = [m for r, m in cap["probes"].items() if not steady.meets(m) and float(r) > cap["rate"]]
    above = min(fails, key=lambda m: m["offered_rate"]) if fails else None
    evidence = None if above is None else {
        "rate": above["offered_rate"], "ttft_violation": above["ttft_violation"],
        "tpot_violation": above["tpot_violation"], "queue": above.get("queue"),
        "decode_growth": above.get("decode_growth"), "queue_growth": above.get("queue_growth")}
    m = cap.get("at_rate")
    side = diagnose(evidence)
    sc = hypothetical.get(pb.scenario)
    out = {"key": dep.key, "deployment": asdict(dep), "capacity_rps": cap["rate"],
            **({"probe_capacity_rps": cap["probe_rate"], "service_rps": cap["service_rate"]}
               if "probe_rate" in cap else {}),
            "tokens_per_s_gpu": m["tokens_per_s_gpu"] if m else 0.0,
            "tokens_per_s_user": m["tokens_per_s_user"]["p50"] if m else 0.0,
            "prefill_tokens_per_s_gpu": m["prefill_tokens_per_s_gpu"] if m else 0.0,
            "decode_tokens_per_s_gpu": m["decode_tokens_per_s_gpu"] if m else 0.0,
            "ttft_p99_ms": m["ttft_ms"]["p99"] if m else None, "tpot_p50_ms": m["tpot_ms"]["p50"] if m else None,
            "jct_p50_s": m["jct_s"]["p50"] if m else None, "jct_p99_s": m["jct_s"]["p99"] if m else None,
            "bottleneck": side, "evidence": evidence, "speedup": speedup or {},
            "resource": attribution(pb, dep, side) if side in ("prefill", "decode") and not sc else None,
            "wall_s": time.perf_counter() - t0}
    return undilate(out, sc) if sc else out


def undilate(e: dict, sc) -> dict:
    """Dilated-time results back to the scenario's true time (D31)."""
    d = sc.factor
    e = dict(e, scenario=sc.name, time_dilation=d)
    for k in ("capacity_rps", "probe_capacity_rps", "service_rps", "tokens_per_s_gpu", "tokens_per_s_user",
              "prefill_tokens_per_s_gpu", "decode_tokens_per_s_gpu"):
        if e.get(k) is not None:
            e[k] = e[k] * d
    for k in ("ttft_p99_ms", "tpot_p50_ms", "jct_p50_s", "jct_p99_s"):
        if e.get(k) is not None:
            e[k] = e[k] / d
    if e.get("evidence"):
        e["evidence"] = dict(e["evidence"], rate=e["evidence"]["rate"] * d)
    return e


def legal(pb: Problem, dep: Deployment) -> bool:
    """Deployments the engine accepts, memory holds (same check as
    simulate.sh) and Tier-1 surrogates cover."""
    sc = hypothetical.get(pb.scenario)
    if check(dep, pb.context, memory=not (sc and sc.unlimited_memory)):
        return False
    if pb.tier == 3:                 # prices rounds from the cost model, needs no surrogate
        return True
    try:
        models_for(dep)
    except KeyError:
        return False
    return True


def refill(pb: Problem, d: Deployment) -> Deployment | None:
    """`d` with as many decode instances as fill the GPU budget exactly (None
    if the remainder is not a positive multiple of the decode width)."""
    if d is None:
        return None
    rest = pb.gpus - d.prefill_instances * d.width("prefill")
    width = d.width("decode")
    if rest < width or rest % width:
        return None
    return replace(d, decode_instances=rest // width)


def rescale_batch(old: Deployment, new: Deployment, batches: tuple = DECODE_BATCHES) -> Deployment:
    """A wider (narrower) decode instance keeps the per-GPU decode concurrency:
    its max batch scales with the width (nearest DECODE_BATCHES value). Without
    this, EP32 was only ever tried at the EP16 batch (E0063)."""
    want = old.decode_max_batch * new.width("decode") // old.width("decode")
    batch = min(batches, key=lambda b: abs(b - want))
    return replace(new, decode_max_batch=batch, decode_budget=batch)


def moves(pb: Problem, dep: Deployment, side: str, resource: dict | None = None) -> list[tuple[int, Deployment, str]]:
    """Moves targeted at `side` first (priority 0), then one probe per dimension
    (1). `resource` = attribution(side): if the side is network-bound, layouts
    whose MoE group fits one NVLink node lead, smallest EP first."""
    out = []
    b = BUDGETS.index(dep.prefill_budget)
    # one decode instance <-> its width in prefill instances
    k = max(1, dep.width("decode") // dep.width("prefill"))
    shift_p = refill(pb, replace(dep, prefill_instances=dep.prefill_instances + k))
    shift_d = refill(pb, replace(dep, prefill_instances=dep.prefill_instances - k)) \
        if dep.prefill_instances > k else None
    other_tp = [replace(dep, prefill_tp=t, decode_tp=t) for t in pb.tps if t != dep.prefill_tp]
    batches = pb.decode_batches
    k = batches.index(dep.decode_max_batch)
    batch = lambda j: replace(dep, decode_max_batch=batches[j], decode_budget=batches[j])
    other_layout = {"prefill": [(set_layout(dep, "prefill", l), f"PP{l[1]} x EP{l[0]}") for l in LAYOUTS
                                if l != side_layout(dep, "prefill")],
                    "decode": [(d, f"PP{l[1]} x EP{l[0]}") for l in pb.decode_layouts if l != side_layout(dep, "decode")
                               for d in [refill(pb, rescale_batch(dep, set_layout(dep, "decode", l), batches))]
                               if d is not None]}
    chunks = [(replace(dep, prefill_moe_chunks=c), c) for c in MOE_CHUNKS if c != dep.prefill_moe_chunks]
    dispatch = [(replace(dep, prefill_dispatch=v), v) for v in DISPATCH if v != dep.prefill_dispatch]
    linear = {s: [(replace(dep, **{f"{s}_linear": v}), v) for v in LINEAR if v != getattr(dep, f"{s}_linear")]
              if pb.allow_precision else [] for s in ("prefill", "decode")}
    # M-KVRETAIN keys on token streams, which only agent sessions declare.
    retain = [replace(dep, kv_retention=not dep.kv_retention)] if pb.workload == "agent" else []
    if side == "prefill":
        if b + 1 < len(BUDGETS):
            out.append((0, replace(dep, prefill_budget=BUDGETS[b + 1]), "TTFT breaks first: larger prefill chunks"))
        if shift_p is not None:
            out.append((0, shift_p, "TTFT breaks first: move one instance D->P"))
        out += [(0, d, f"TTFT breaks first: prefill layout {name}") for d, name in other_layout["prefill"]]
        out += [(0, d, f"TTFT breaks first: MoE chunks {c} (M-MOECHUNK)") for d, c in chunks
                if c > dep.prefill_moe_chunks]
        out += [(0, d, "TTFT breaks first: dispatch from every TP rank (M-RANKDISPATCH)")
                for d, v in dispatch if v == "ranks"]
        out += [(0, d, "TTFT breaks first: FP8 linears (M-FP8LINEAR, quality UNVERIFIED)")
                for d, v in linear["prefill"] if v == "fp8"]
        out += [(0, d, "prefill re-computes session history: keep it (M-KVRETAIN)")
                for d in retain if d.kv_retention]
    elif side == "decode":
        if shift_d is not None:
            out.append((0, shift_d, "TPOT breaks first: move one instance P->D"))
        if k + 1 < len(DECODE_BATCHES):
            out.append((0, batch(k + 1), "decode saturates: larger decode batch"))
        out += [(0, d, "TPOT breaks first: other attention TP") for d in other_tp]
        out += [(0, d, f"TPOT breaks first: decode layout {name}") for d, name in other_layout["decode"]]
        out += [(0, d, "decode HBM-bound: FP8 linears (M-FP8LINEAR, quality UNVERIFIED)")
                for d, v in linear["decode"] if v == "fp8"]
    el = (resource or {}).get("elasticity", {})
    if side in ("prefill", "decode") and el and max(el, key=el.get) == "network" and el["network"] >= NETWORK_BOUND:
        local = sorted((d.key for d, _ in other_layout[side] if getattr(d, side + "_ep") <= NODE_GPUS
                        < getattr(dep, side + "_ep")), key=lambda k: next(
                            getattr(d, side + "_ep") for d, _ in other_layout[side] if d.key == k))
        lead = [m for k in local for m in out if m[1].key == k]
        out = [(0, d, f"{side} round network-bound (elasticity {el['network']:.2f}): {why.split(': ')[-1]}, EP inside one node")
               for _, d, why in lead] + [m for m in out if m[1].key not in local]
    probes = ([(1, shift_p, "probe D->P")] if shift_p is not None else []) + \
             ([(1, shift_d, "probe P->D")] if shift_d is not None else []) + \
             [(1, d, f"probe TP{d.prefill_tp}") for d in other_tp] + \
             [(1, replace(dep, prefill_budget=BUDGETS[j]), f"probe budget {BUDGETS[j]}")
              for j in (b - 1, b + 1) if 0 <= j < len(BUDGETS)] + \
             [(1, d, f"probe {s} layout {name}") for s, ds in other_layout.items() for d, name in ds] + \
             [(1, batch(j), f"probe decode batch {DECODE_BATCHES[j]}") for j in (k - 1, k + 1)
              if 0 <= j < len(DECODE_BATCHES)] + \
             [(1, d, f"probe prefill MoE chunks {c}") for d, c in chunks] + \
             [(1, d, f"probe prefill dispatch {v}") for d, v in dispatch] + \
             [(1, d, f"probe {s} linear {v}") for s, ds in linear.items() for d, v in ds] + \
             [(1, d, f"probe kv retention {d.kv_retention}") for d in retain]
    return [m for m in out + probes if m[1] is not None]


def ordered(pb: Problem, dep: Deployment, side: str, resource: dict | None = None) -> list[tuple[Deployment, str]]:
    """The legal candidates in the order the agent would evaluate them (deduped)."""
    seen, out = {dep.key}, []
    for _, d, why in sorted(moves(pb, dep, side, resource), key=lambda m: m[0]):
        if d.key not in seen and legal(pb, d):
            seen.add(d.key)
            out.append((d, why))
    return out


def frontier(rows: list[dict], x: str = "tokens_per_s_gpu", y: str = "tokens_per_s_user") -> list[dict]:
    """Non-dominated rows (maximise x and y), x descending / y ascending."""
    out, best_y = [], float("-inf")
    for r in sorted((r for r in rows if r.get("capacity_rps", 0) > 0), key=lambda r: (-r[x], -r[y])):
        if r[y] > best_y:
            out.append(r)
            best_y = r[y]
    return out


def hv_contributions(front: list[dict], x: str = "tokens_per_s_gpu", y: str = "tokens_per_s_user") -> list[float]:
    """Exclusive 2-D hypervolume of each point of `frontier()` (reference 0, 0):
    point i alone dominates (x[i+1], x[i]] x (y[i-1], y[i]]."""
    return [(r[x] - (front[i + 1][x] if i + 1 < len(front) else 0.0))
            * (r[y] - (front[i - 1][y] if i > 0 else 0.0)) for i, r in enumerate(front)]


USER_BIN = 1.15     # tok/s/user niche width (geometric)


def niche(r: dict) -> tuple[int, int]:
    """MAP-Elites behaviour descriptor: decode instance width and a geometric
    tok/s/user bin (interactivity), so elites spread along the frontier's
    latency axis and over decode structures."""
    import math
    return Deployment.of(r["deployment"]).width("decode"), int(math.log(max(r["tokens_per_s_user"], 1.0)) // math.log(USER_BIN))


def elites(rows: list[dict]) -> dict[tuple[int, int], str]:
    """Archive: niche -> key of its highest-capacity feasible row."""
    best: dict[tuple[int, int], dict] = {}
    for r in rows:
        if r.get("capacity_rps", 0) > 0:
            n = niche(r)
            if n not in best or r["capacity_rps"] > best[n]["capacity_rps"]:
                best[n] = r
    return {n: r["key"] for n, r in best.items()}
