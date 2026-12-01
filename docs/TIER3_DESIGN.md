# Tier-3: cached operator-level round timelines (D29)

Tier-2 executes every operator of every round in one global fluid DES
(~700k operators and ~400k events per EP64 b512 decode round, each event
re-solving global fair shares; the Python worker re-exports the whole graph
each round): ~30 s per round, months per 512-GPU 8K/1K probe. Tier-2 is
frozen (D29). Tier-3 keeps Tier-2's operator-level round timing but computes
each distinct round once.

## Execution

- **System level = Tier-1.** Same config conversion as `tier1_config`
  (non-shared system, scalar models, legacy per-rank scheduler limits): the
  P/D pools, schedulers, KV topology, PP overlap and handoff already validated
  for Tier-1. Only the round time changes.
- **Round time = isolated operator-level simulation.** A `rooflang` runner
  in cache mode prices a round by requesting its graph from the worker (as
  Tier-2 does), building the operators and their dependencies in a private
  graph (no KV bookkeeping, no reservations) and running the engine on it
  alone. The makespan is the round time; the round then executes as one
  logical step per PP stage, split by layer share (as Tier-1).
- **Cache.** Key = (stage, request count, per-Attention-group aggregates of
  the batch as in Tier-1's features — max requests, max query tokens, max
  KV tokens and causal pairs per group, total tokens), KV aggregates
  quantized geometrically (ratio 1.02 by default). Hits reuse the cached
  time; the cache persists on disk per layout and cost-model version, so
  later probes and searches reuse it.

## What Tier-3 does not represent (vs Tier-2)

- Contention between concurrent rounds on shared resources (PP stages of
  one prefill instance, KV handoff flows on decode NICs, other instances on
  shared links).
- Batch detail below the key (exact per-request contexts inside a bucket,
  expert routing of the particular requests).
- Tier-1's scalar-state approximations (whole-request state reservation,
  one MLA replica per handoff).

These are measured, not assumed: Tier-3 is validated against recorded Tier-2
runs (no new Tier-2 runs), target the D23 bound (TPOT / TTFT p50 within 5 %).

## Worker (direction A)

Parametric round graphs: for a round whose structure the engine already
holds (same stage, request count and group placement), the worker sends
only the values that differ (context-dependent operators) instead of the
whole graph. Values are computed by the same code, so a parametric export
equals a full export. Changes the worker file, hence the cost-model version.

## Probes

Stability by a direct test (`steady.metrics(direct=True)`): the mean wait
for a decode slot (first inter-token gap minus the call's median later gap,
E0078) must not grow from the window's first to its last third by more than
0.25 s while at least doubling. It detects the decode backlog the
decode-time median misses, so Tier-3 probes are 300 s.

Decode KV overflow: when a probe's decode backlog (requests whose KV has
arrived and that wait for a decode slot) outgrows KV memory, the scheduler
preempts waiting requests, which then recompute their context on the decode
instance. The Kimi decode graph takes one query token per request, so such
a round cannot be priced; Tier-3 marks the probe overloaded (not stable,
`decode_kv_overflow`, bottleneck decode) instead of failing the search.
Only an unbounded decode backlog reaches it (first seen at 32 req/s on
P3 x D5 EP16 b32, already unstable at 24 req/s, capacity ~7 req/s); Tier-1
priced these rounds silently with its decode surrogate.

Launcher rejections: the Tier-2 launcher admits a deployment only if its
shared-execution memory model (weights, KV and peak workspace) holds one
round; `check()` covers weights and KV only. The optimizer records a
rejected candidate as infeasible, prints the launcher's reason and never
proposes it again (first seen: D4 x PP4 x EP4 b128, "resource admission
blocked ... insufficient memory").

Capacity rule (D30, E0084): capacity = min(highest passing rate, service
rate measured at the lowest failing probe above it), service rate = the
slower of prompt tokens / ISL and output tokens / OSL per second over the
probe window's last two thirds. The direct stability tests cannot separate
utilization 0.99 from 1.003 in 300 s; an overloaded probe measures the
bottleneck's service rate directly.

## Parallel strategies

- **Prewarm** (`tier3_engine.prewarm`, engine `--price-rounds`): before a
  layout's first probe, every decode key up to the instance's batch limit at
  mean KV in [ISL, ISL + OSL] and each prefill chunk are priced by
  parallel engine processes into the shared cache (same init and pricing path as an
  inline miss, so the same seconds). Keys a run still misses are priced
  inline.
- **Parallel probes** (`steady.capacity_parallel`): 3 rates at a time;
  refinement splits the log-interval into 4 per round, the same 1/64 grid as
  the 6-step bisection, so a rate-monotone SLO test gives the same capacity
  in half the rounds.
- **Core cap** (`adapters/cores.py`, user 2026-11-30): every engine run and
  prewarm shard holds one of `INFEREVO_MAX_CORES` (default 64) machine-wide
  flock slots, so searches, evaluations, probes and prewarm together never
  run more than 64 engine processes at once.

## Validation (E0079) and cost (E0080)

Against all 28 reproducible recorded Tier-2 runs:
- 8K/1K steady load (E0052, P1:D1): TTFT p50/p99 within 0.5 %, TPOT p50
  within 1.6 %, tok/s/GPU within 0.2 % (Tier-2 4.3 h, Tier-3 2.5 min cold).
- Round pricing: decode TPOT within 2.3 % in every decode-fit burst (batch
  up to 1024, EP16-EP64); prefill TTFT within 1 % in the E0071 checks.
- Not represented: P/D handoff contention. Tiny-prompt bursts give TTFT
  -3..-42 % and tok/s/GPU +4..+35 % (prefill rounds back to back, each
  followed by KV / state handoff that contends with all-to-all in Tier-2);
  H200 runs with 64 output tokens give TPOT -3..-40 % (KV arrival waits).
  Both are system-level effects shared with Tier-1; at 8K/1K they are ~1 %.

Cost at 128 GPUs (H200 optimum, 8K/1K): prewarm 9 min cold (1008 decode
keys, 24 processes), capacity search 2.5-3 min (15 probes, 3 at a time);
warm cache: 2.6 min in all. Capacity 19.23 req/s, identical cold and warm.
