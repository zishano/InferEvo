# SIM-DEFECT-4: admission deadlock under P/D handoff backlog (FIXED, simthesizer 107e2a0)

**Symptom.** Tier-2 aborts at drain: `resource admission blocked: N waiting
nodes; insufficient memory or cyclic reservations`.

**Minimal repro (2026-11-28).** H200 P1:D1, prefill TP4 EP16 PP1 budget
2048, decode TP4 EP16, burst of `workloads.fixed(n, 1000.0, 32, 128,
seed=69)`: n = 257 and 300 complete; n = 384 fails with decode max batch
256 and with 192 (fails in ~17 s). Lowering decode
`device_mem_utilization` 0.9 -> 0.8 does not help.

**Cause (traced with a diagnostic build).** Each finished prefill's handoff
reserves its decode-side KV (`kv:<r>:d`, sized for the full lifetime). With
384 requests all 384 reservations sat on the decode GPUs (130 of 135 GB;
H200 EP16 weights ~119 GB/GPU) while decode runs at most 256; the next
decode round's workspace (`workspace:d0:*`, 7.43 GB/GPU) could not be
reserved, and nothing could finish without that round: deadlock. Engine
capacity is min(HBM, utilisation x device_mem) for weights, KV and
workspace alike, so `device_mem_utilization` did not help.

**Fix (vLLM-style: the KV pool excludes peak activation memory).** Schedulers
declare their largest rounds (`Scheduler::peak_rounds`: one request at the
full budget; a full batch); the Rooflang runner asks the worker for their
peak per-GPU workspace (`peak_workspace` op, synthetic ids, export is pure)
and declares it as KV headroom; admission of a reservation that adds `kv:`
memory requires held non-workspace memory + new + headroom <= capacity
(in-flight workspace uses the headroom). No headroom declared (Tier-1,
other runners) = unchanged. Unit test `kv_reservations_leave_workspace_headroom`.

**Verification.** Repro (384 requests) completes (384 results; was a deadlock
at ~17 s). Rust and Python suites pass. Default-off identity: the three
frozen cases are byte-identical to a2f0da6. Cost model version
b7f1f2e85632 -> c83958b00317 (the worker file is hashed); pricing is
unchanged, Tier-1 never declares headroom, so earlier Tier-1 results and
fits stand (D6: no baseline re-evaluation needed).

**Impact (before the fix).** Bursty Tier-2 runs on H200 EP16 (fit held-out
runs); failed loudly, never silently; Tier-1 unaffected. The H200 EP16 b256
fit used a 300-request held-out run as a workaround (still valid).
