# Phase 5 report — open cross-layer architecture exploration

Date 2026-11-28. Engine simthesizer `a2f0da6`, rooflang `dbe1486` (branches
`inferevo/phase1-base`, clean), cost model `b7f1f2e85632` (unchanged in this
phase). All tests at 128 GPUs (D28); Tier-2 confirmations deferred by the
user (D28 amendment), so performance claims are Tier-1 (surrogates of Tier-2)
and robustness is graph-bound. Evidence levels per D11.

## Acceptance (ROADMAP Phase 5)

| Criterion | Status | Evidence |
|---|---|---|
| Pareto frontier pushed under identical constraints | met | E0067: same agent, evaluator, budget (56 evals), 128 GPUs, 8K/1K, SLO 5 s / 50 ms. Hypervolume x1.060 (H200), x1.059 (B300); best capacity +9.1 % / +13.9 % (300 s probes), +12.7 % / +12.7 % at 600 s (E0063) |
| Robust across the sensitivity band | conditional | E0066 (graph bound): EP16 -> EP32 decode tok/s/GPU +21..+39 % under 6 of 7 (H200) / 5 of 6 (B300) assumptions incl. both calibrated profiles; fails only at 10 us per kernel (eager decode). Holds with CUDA-graph decode (0.43 us calibrated gap) |
| Mechanisms spanning serving DAG, compute graph, placement | partial | placement / resource organisation explored (wide EP: adopted; heterogeneous P/D: rejected; AFD: screened out by graph bound). QD archive (MAP-Elites) tried as a selection rule (E0076: dominated by Pareto-aware selection). Not done: KDA/MLA separate parallelism, DCP |

## Capacity (128 GPUs, 8K/1K, SLO 5 s / 50 ms, 600 s probes, Tier-1, official precision)

| | H200 | B300 |
|---|---|---|
| Phase 4 end (decode batch 128) | 15.0 req/s (P4 D4 EP16 b128, TPOT 43 ms, 115 tok/s/GPU) | 24.9 req/s (P3 D5 EP16 b128 rd, TPOT 18 ms, 199 tok/s/GPU) |
| + wide-EP decode instances | **16.9 req/s** (P4 D2 x EP32 b256 rd, TPOT 37 ms, 131 tok/s/GPU) | 28.1 req/s (P4 D2 x EP32 b256 rd, TPOT 19 ms, 224 tok/s/GPU) |
| + 16 decode requests per GPU (E0068) | no validated model (EP16 b256 infeasible in engine admission; EP32 b512 fails held-out −12.1 %) | 32.7 req/s (P4 D2 x EP32 b512 rd, TPOT 27.5 ms, 263 tok/s/GPU, prefill-bound) |
| + prefill budget 4096 (E0071, Phase 6 finding E0070) | 17.1 req/s (+1 %, TTFT p99 halved) | **36.4 req/s** (TPOT 32.6 ms, 287 tok/s/GPU, decode-bound) |
| + EP64 decode instance (E0077) | **19.7 req/s** (P4 D1 x EP64 b512 rd, +15 %, TPOT 29.0 ms, decode 310 tok/s/GPU) | — (EP64 b512 34.1, 8 per GPU; 16 per GPU fails validation) |

Capacities sit on a 2^(1/64) grid (geometric bisection, `steady.capacity`):
~1.1 % per capacity, so a ratio is +-1.5 %. Both +12.7 % gains are exactly
11 grid steps.

## Round 1 — wide-EP decode instances (adopted)

- **Why this direction.** Both Phase 4 optima are decode-heavy (H200 P4 D4
  decode-bound). E0065: routed-expert bytes are 51–65 % of the decode round
  bound at 8 requests per GPU. Doubling EP halves each GPU's expert bytes
  while its share of the batch stays: graph bound +38 % tok/s/GPU (E0062).
- **Bottleneck.** Decode HBM (routed experts), then decode TPOT.
- **Mechanism.** Decode instance width (16 / 32 / 64 GPUs) as a search
  dimension; the decode batch scales with the width (per-GPU concurrency
  kept, `search.rescale_batch`); the P:D split refills to 128 GPUs
  (`search.refill`). No engine change: the launcher already lowers any EP.
- **Components modified.** `agent/search.py` (DECODE_LAYOUTS, refill,
  rescale_batch, Problem.decode_layouts), `agent/controller.py` (batch-keyed
  decode fits incl. E0062), `tools/optimize.py` (`--decode-width`), new
  Tier-1 decode surrogates (E0062).
- **Correctness.** E0062 surrogates: held-out rounds reach 256, TPOT −1.6 %
  (H200), −2.0 % (B300); context dependence from 120 graph-bound anchors up
  to 48k tokens. `run_tests.sh` OK. The agent finds the optimum unaided
  (E0067: evaluation 28 of 56 on H200, 31 on B300; 0 invalid candidates).
- **Predicted result.** +12.7 % capacity on both (600 s); decode-bound tok/s
  per decode GPU H200 230 -> 262 (+14 %), B300 358 -> 448 (+25 %), below
  the graph bound (TPOT SLO and decode admission bind first).
- **Assumptions.** Decode runs on CUDA graphs (E0066); network >= x0.25 of
  datasheet for EP32, >= x0.5 for EP64; decode contention scale calibrated
  on tiny-prompt loaded runs (E0056 / E0062 alike, so EP16 b128 vs EP32
  b256 is like for like), not yet confirmed by Tier-2 at 8K contexts.
- **Keep.** Yes: default search space.
- **EP64 (E0062, E0077).** Fits validated at b512 (held-out TPOT −2.7 %
  H200, −4.8 % B300); contention grows with width (decode scale over the
  graph bound EP32 x1.37 / x1.27 -> EP64 x1.57 / x1.41), so the graph
  bound's +27 % shrinks to +17 % decode tok/s/GPU. H200: P4 D1 x EP64 b512
  19.66 req/s vs 17.07 (+15 %), found by the search unaided. B300: EP64 at
  8 per GPU loses to EP32 at 16 per GPU (34.1 vs 36.4) but halves TPOT;
  EP64 at 16 per GPU fails held-out validation (−16.4 %). Conditional on
  network >= x0.5 of datasheet and CUDA-graph decode (E0066).
- **Next.** Tier-2 confirmation when resumed.

## Round 2 — heterogeneous P/D on {H200, B300} (rejected)

- **Why.** Comparative-advantage hypothesis: B300 is 1.83x H200 on prefill
  but 1.66x on decode (per-GPU side rates from E0063).
- **Mechanism.** `Deployment.decode_hardware`; two pods (one cluster per
  side) bridged by a spine link, ASSUMED 3200 GB/s (non-blocking for 64
  H200 NICs), 400 GB/s variant; `topologies.hetero_topology`.
- **Components.** `adapters/topologies.py`, `agent/controller.py` (decode
  surrogate chosen by decode hardware). Default off: homogeneous keys and
  configs unchanged.
- **Correctness.** Configs carry the right GPU model per side and the bridge
  on the KV path; side independence: hetero capacities predicted from the
  homogeneous per-GPU side rates within −1.1 / +0.5 % (one grid step).
- **Result (E0064).** Forced type splits of a 64 + 64 fleet lose against two
  homogeneous 64-GPU optima (24.33 req/s): −31 % (B300 prefill, H200
  decode), −25 % (reverse). Ideally balanced the specialisation gain is
  <= +1.7 % (64 + 64 with a mixed decode pool) / +2.5 % (free composition):
  below the model's resolution and the side rates' own nonlinearity. Spine
  irrelevant: KV handoff 681 MB/request = 11–12 GB/s, ~3 % of 400 GB/s.
- **Caveat.** Throughput at equal GPU count only. Splitwise (arXiv:2311.18677)
  reports its heterogeneous gains under cost and power budgets (cheaper GPUs
  for the token phase); the project has no sourced GPU prices, so the
  cost-normalised question is open.
- **Keep.** Code kept (inert by default); direction not pursued.

## Round 3 — Attention-FFN disaggregation (screened out)

- **Why.** ROADMAP Phase 5 candidate; the decode bottleneck is expert HBM.
- **Method (E0065).** Per operator group of the decode round graph (the
  graph Tier-2 prices): max per-resource load, H200 vs B300.
- **Result.** At every memory-feasible batch all groups are HBM-bound with
  B300 x1.60 (the HBM ratio); routed experts turn fabric-bound (x2.00) at
  EP64 b512 and EP32 b1024; nothing is compute-bound; EP32 b2048 exceeds H200
  HBM. So homogeneous AFD at best ties colocated wide EP (same bytes over the
  same HBM, plus micro-batch weight re-reads), and hetero AFD's only
  advantage (1.25, fabric-bound regime) would ride on cross-pod InfiniBand.
- **Caveat.** A statement about this cost model, not about AFD in general.
  MegaScale-Infer (arXiv:2504.02263) reports up to 1.9x per-GPU decode
  throughput over its baselines and Step-3 (arXiv:2507.19427) builds on AFD;
  their gains involve effects RoofLang's roofline does not represent: GEMM
  efficiency as a function of batch size (efficiency here is peak or one
  constant per profile), per-module hardware choice, M2N communication.
- **Keep.** Not implemented (a new system kind and lowering, ~1 day, saved).
  Revisit with a batch-dependent efficiency model (InferSim grouped-GEMM MFU
  curves are in `references/infersim`) or hardware that makes decode
  compute-bound.

## Comparison dimensions (spec 15), round 1

| | fixed space (16-GPU decode) | extended (16/32/64) |
|---|---|---|
| best capacity, 300 s (H200 / B300) | 15.66 / 25.22 req/s | 17.07 / 28.72 req/s |
| evaluations to the best | 21 / 31 | 28 / 31 |
| hypervolume (tok/s/GPU x tok/s/user) | 1 | x1.060 / x1.059 |
| invalid candidates | 0 / 0 | 0 / 0 |
| evaluation cost | 0.92 / 1.19 CPU-h | 0.98 / 1.23 CPU-h |
| extension cost | — | ~55 min Tier-2 per hardware (EP32 fits), ~120 lines of search/controller code, no engine diff |

The extended search spent 17–18 of its 56 evaluations on wide layouts, so
its B300 mid-range frontier is sparser than the control's (e.g. 96 vs 119
tok/s/GPU near 86 tok/s/user); the extended space contains the fixed one, so
this is search allocation, not a design limit — a Pareto-aware archive
would address it.

## Search: Pareto-aware selection (E0069)

`--select pareto` alternates capacity-first picks with expanding the
frontier member of largest exclusive hypervolume. Same best capacity at
equal budget (H200 17.07, B300 33.42), hypervolume x1.274 (H200) / x1.072
(B300); most new frontier points come from frontier picks (12/15, 11/15).
Searches freeze their surrogate set at start (`INFEREVO_FITS_BEFORE`): a fit
finishing mid-search had confounded the first B300 comparison.

## Search: MAP-Elites selection (E0076)

`--select qd` keeps an archive of the best deployment per niche (decode
width x tok/s/user bin of x1.15) and alternates capacity-first picks with
expanding the least-expanded elite. Three searches per hardware with one
frozen surrogate set: all reach the same optimum (17.26 / 37.64 req/s at
300 s); hypervolume vs capacity-first pareto x1.31 / x1.08, qd x1.05 /
x1.06; filled niches pareto 21 / 24, qd 18 / 19, capacity 17 / 21. QD
selection loses to Pareto selection on every metric, including the
coverage it targets: in a 2-D objective space the frontier is a better
expansion signal than niche novelty. Code kept as an option; pareto remains
the recommended mode.

## Lessons

- A structural move must keep the operating point: the first wide-decode
  search tried EP32 only at the EP16 batch (half the per-GPU concurrency)
  and rejected it 5 times (fixed by `rescale_batch`).
- The sides of a P/D deployment are independent to within one capacity grid
  step (E0064): per-GPU side rates predict mixed deployments.
- 128-GPU Tier-2 is effectively serial over instances (~1 day per 1200
  requests); graph bounds carry structural screening (E0065, E0066) cheaply.

## Limits

- Tier-1 only in this phase; b128 / b256 decode surrogates are
  load-calibrated on tiny prompts; Tier-2 at 8K contexts is deferred.
- Robustness is graph-bound (no contention); the hetero spine is ASSUMED.
- AFD and hetero conclusions hold for this roofline cost model and this GPU
  pair; they are model predictions, not hardware results.
