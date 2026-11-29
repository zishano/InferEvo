# SIM-DEFECT-5: peak workspace re-priced on every arrival (FIXED, simthesizer 060f807)

**Symptom.** EP64 b512 fits (E0062) ran > 15 h without finishing; a 32-request
x 8-token EP64 Tier-2 run did not complete one request in 25 min.

**Measurement (2026-11-29, timing shim around both workers +
`--output-wall-profile`, H200 P1:D1 TP4 EP64).** 4 requests x 2 tokens: 185 s,
of which 179 s worker round trips: `peak_workspace` called once per request
per worker, 17-28 s each (prefill 27 s, decode 18 s); round graphs 0.1-1 s.

**Cause.** SIM-DEFECT-4's fix (107e2a0) priced the KV headroom in
`SingleInstanceSystem::prepare_graph`; `PdDisaggregationSystem` calls
`prepare_graph` on every arrival (shared execution), so every request asked
both workers to export the peak rounds again (same result each time): about
45 s x requests, serial (512 requests ~6.4 h, 768 ~9.6 h at EP64).

**Fix.** `RooflangRunner` caches the priced headroom keyed by the peak rounds
and re-applies it (`kv_headroom` is idempotent). Engine suite OK; 4-request
EP64 output byte-identical to the defective build; 185 s -> 50 s; 32 requests
> 25 min -> 300 s. Pricing unchanged.

**Remaining cost (not a defect).** After the fix Tier-2 time at EP64 is the
engine's fluid rate solve: `resource_rates` 197 of 300 s (32 requests), 784
of 940 s (128 requests, 29 done), ~6-9 M rate solves; each event re-solves
global max-min rates over all active flows. Worker graph export: 0.1 s
(batch 1) to 2.6 s (batch 64) per decode round, 5-8 s per prefill round.

**Affected results.** None numerically (outputs identical). Wall time of
every Kimi Tier-2 run since 107e2a0 (E0062 EP64 fits, E0068 H200 EP16 b256,
E0071 budget checks).
