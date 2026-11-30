# Phase 6 report — cross-hardware prediction and migration

Date 2026-11-28. Engine simthesizer `a2f0da6`, rooflang `dbe1486` (clean),
cost model `b7f1f2e85632`. 128 GPUs, 8K/1K, SLO 5 s / 50 ms, 600 s probes,
Tier-1 (Tier-2 confirmations deferred by the user, D28 amendment). Evidence
levels per D11; projections are labelled ANALYTIC.

## Acceptance (ROADMAP Phase 6)

| Criterion | Status | Evidence |
|---|---|---|
| Independent H200 and B300 optimisation | met | separate searches per hardware (E0067, E0069, E0071); optima diverge (below) |
| Mechanism transfer both ways | met | E0072 transfer + leave-one-out at both optima |
| Parametric future hardware (HBM bw, FP4 rate, scale-up) | met (ANALYTIC) | E0070: HBM / network / compute x2 (graph-bound, ANALYTIC); E0073: HBM capacity (H200 needs 1.5x for 16+ per GPU on EP16; B300 never capacity-bound up to 32 per GPU); E0074: scale-up domain proxy +1..+3 % (decode HBM-bound; value is robustness to network efficiency) |
| Long-term knowledge base | partial | `docs/MECHANISM_CATALOG.md` (adopted / rejected / screened-out with evidence), `mechanisms/lineage.jsonl`, experiment log; no automated retrieval |

## Optima (600 s, Tier-1)

| | H200 | B300 |
|---|---|---|
| Phase 4 end | 15.0 req/s | 24.9 req/s |
| Now | **19.7 req/s** P4 PP4xEP4 mc8 rd budget 4096 + D1 x EP64 b512 (TPOT 29.0 ms, decode-bound; E0077) | **36.4 req/s** same prefill + D2 x EP32 b512 (TPOT 32.6 ms, decode-bound) |

The optima now differ: B300 spends its TPOT headroom (19 ms at b256 vs a
50 ms SLO) on 16 decode requests per GPU and gains from larger prefill
chunks; H200 has neither (b512 decode fails held-out −12.1 %, EP16 b256 fails
engine admission; budget 4096 +1 %) and instead widens decode to one EP64
instance at 8 per GPU (+15 %). B300 EP64 at 8 per GPU loses (−6 %); at 16
per GPU it fails validation (E0062 b1024, −16.4 %).

## Round 1 — future hardware (E0070, ANALYTIC)

- **Question.** Which resource moves capacity, and does the optimum's
  structure shift on faster hardware?
- **Method.** B300 graph bounds with HBM, network or compute x2 (singly and
  combined), priced by derating the other resources (the bridge only
  derates) and rescaling time; Tier-1 base rates times graph speedups.
- **Result.** Capacity ratio: HBM x2 x1.58, compute x2 x1.12, network x2
  x1.055, HBM+network x1.71, all x2.00. The best decode layout is unchanged
  in every scenario; the prefill share of GPUs stays 61–68 %.
- **Assumptions.** Equal Tier-1 / graph realisation across layouts
  (absolute projections overstate: base 41.8 vs measured 32.7 req/s; ratios
  only); fixed latencies over-weighted by the derate trick.
- **Finding passed on.** B300 prefill at 2048-token chunks is memory-bound
  (x1.49 from HBM, x1.16 from compute; ~43 tokens per expert per chunk).

## Round 2 — larger prefill chunks (E0071, adopted)

- **Why.** Round 1's finding plus a prefill-bound B300 optimum; graph bound
  for an 8K prompt: B300 +30 % (4096) / +50 % (8192), H200 +18 % / +16 %.
- **Mechanism.** Prefill budgets 4096 / 8192 as search values; surrogates
  fitted per budget (`fit(budgets=...)`), each new budget listed only after a
  loaded held-out check within 5 % (D23 extended).
- **Correctness.** B300 4096 −0.8 %, 8192 −1.5 %; H200 4096 −3.2 %, 8192
  −12.0 % (rejected).
- **Result.** B300 32.7 -> 36.4 req/s (+11.4 %), TTFT p99 2.9 -> 0.7 s;
  8192 loses under load (33.4) although the graph bound favours it. H200
  +1.1 % (one grid step), TTFT p99 halved.
- **Keep.** Yes.

## Round 3 — migration (E0072)

Capacity lost when one change is switched off at each optimum:

| Change | H200 | B300 |
|---|---|---|
| wide decode (EP32 -> EP16, per-GPU batch kept) | −15.9 % | −20.3 % |
| prefill budget 4096 -> 2048 | −1.1 % | −10.3 % |
| 16 -> 8 decode requests per GPU | n/a (no H200 model) | −22.9 % |
| rank dispatch (at budget 2048) | −5.3 % | −9.3 % |
| expert chunking + rank dispatch (at budget 2048) | −22.0 % | −24.5 % |

Every change gains on both GPUs; magnitudes differ 2–10x. Transfer is
asymmetric: H200's structure on B300 loses 22.9 %; B300's is not deployable
on H200. E0055's lossless H200 -> B300 transfer no longer holds.

## Limits

- Tier-1 only; b128–b512 decode surrogates are load-calibrated on tiny
  prompts; Tier-2 at 8K contexts deferred.
- E0070 is a projection, not a search on new hardware; scale-up domain and
  HBM capacity are not explored.
- SIM-DEFECT-4 (admission deadlock under P/D handoff backlog) FIXED in
  simthesizer 107e2a0 (KV headroom for the peak round workspace). H200 EP16 b256 validated with a smaller held-out burst but holds
  only 176 requests at 8K contexts: no H200 gain from 16 per GPU at 8K/1K.
- EP64 decode fits done (E0062, E0077). They took 16–24 h on the engine of
  that time: SIM-DEFECT-5 (peak workspace re-priced on every arrival) and the
  resource solver; after SIM-PERF-1 (byte-identical, 3–5x on EP64) a
  768-request held-out run takes ~2.4 h. The H200 migration rows (Round 3)
  were measured at the EP32 optimum; at the EP64 optimum, EP64 -> EP32
  costs −13 % (E0077).
