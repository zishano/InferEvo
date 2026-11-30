# SIM-PERF-1: incremental resource solver (APPLIED, simthesizer a579f20)

Performance only: every result is byte-identical to simthesizer 060f807.
Cost model version unchanged (c83958b00317; it hashes the Python cost model,
not the Rust engine).

**Motivation.** EP64 b512 Tier-2 fits ran > 20 h. After SIM-DEFECT-5 the
engine's resource model dominates: recording a 256-request EP64 run took
2300 s, of which the engine used 1704 s CPU and the two workers ~240 s.

**Where the time went (060f807, EP64 32 requests, worker replies replayed).**
Rate solve 128 s of 177 s. Every event re-solved progressive filling from a
scan of all active work: 4.6 M solves for 7.2 M events, on average 258
demands, 167 resources, 9 filling steps per solve, each step re-summing
every growing demand's coefficients; plus a scan of all active demands for
the next boundary, and memmoves of the active vector on every removal.

**Change (crates/simthesizer-core/src/resources.rs).**
- The in-service set (demands past setup latency with work left and some
  resource), per-resource user lists in demand order and their coefficient
  sums persist across solves; insert/remove on state transitions.
- Filling runs over dense arrays of the resources that still have growing
  users (dead ones swapped out); a resource's usage is re-summed only when
  one of its users freezes, skipped when none is left; four independent
  sums run interleaved.
- Demand states live in one array; setup, in-service and instant demands are
  kept in lists; nodes finish by countdown, reported in node order.
- The next boundary is kept by advance (setup and in-service candidates) and
  by the rate refresh (in-service, new rates) instead of a scan.
- Active/waiting work: dense ids, tombstones instead of shifting; FxHash for
  the filling memo, which is skipped for sets above 128 demands (they do not
  repeat; the memo is exact either way).

**Why exact.** Each value goes through the same floating-point operations in
the same order: usage sums add the same users in demand order (a frozen user
in an interleaved sum adds +0 to a sum >= +0, which leaves its bits); per-
resource updates are independent; the min over step candidates and over
boundary candidates is order-free because every candidate is >= +0 and never
NaN (no -0 arises: remaining starts at 1.0 and x - x = +0). Debug builds
assert at every event that the kept service and setup sets equal the
historical scan and that the kept boundary equals the historical boundary
scan bit for bit.

**Validation.**
- Engine suite passes (including the bitwise reference-solver tests).
- Debug cross-check (every event) on four replayed cases: PP4xEP4 16
  requests, EP32 64, EP64 32, EP64 128: all identical.
- Release outputs byte-identical to 060f807 on five replayed cases, including
  EP64 256 requests (all of v4..v8 and the recording run).
- Identity frozen cases (mechanisms/identity.py): results identical, parsed
  configs equal.

**Effect (engine only, worker replies replayed, H200 P1:D1 TP4).**

| Case | 060f807 | a579f20 |
|---|---|---|
| EP64, 256 x (16 in, 16 out), decode batch to 256 | 3672 s | 789 s (x4.7) |
| EP64, 128 x (16, 4) | 750 s | 211 s (x3.6) |
| EP64, 32 x (16, 8) | 168 s | 54 s (x3.1) |
| EP32, 64 x (512, 16) | 63 s | 61 s |
| PP4xEP4, 16 x (2048, 16) | 12 s | 12 s |

Rows 2-5 ran one at a time; the 256-request runs shared the machine with
each other. EP32 and PP4 runs are bound by graph building and reply decoding,
not by the resource model, so they do not change.
Benchmark method: `tools/worker_replay.py` recorded each worker's replies by
call index and replayed them (a diverging request aborts the replay), so
engine time is measured without the Python graph export.

**Remaining cost.** EP64: filling steps (freezing users of saturated
resources, re-summing hub resources) are ~55 % of engine time; advance ~15 %.
In live runs the Python graph export adds its own time (not changed here:
the worker is part of the cost-model hash).
