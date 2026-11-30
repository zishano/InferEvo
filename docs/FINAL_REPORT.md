# InferEvo final report

Date 2026-11-30. Engines: simthesizer `c487c90`, rooflang `dbe1486`
(branches `inferevo/phase1-base`), cost model `c83958b00317` (pricing
identical to `b7f1f2e85632`; see SIM-DEFECT-4). Model Kimi-K3 (official
precision unless marked), hardware H200 and B300, all deployment tests at
128 GPUs (D28). Evidence levels per D11. Simulated gains are model
predictions, not hardware results.

## 1. What was built

An agent-driven explorer of LLM inference architectures on two engines:
Simthesizer (discrete-event serving simulation) and RoofLang (operator cost
model), with a two-tier evaluator (Tier-2: RoofLang graph + fluid DES;
Tier-1: validated surrogates of Tier-2 round time, same scheduler, router
and KV code).

| Deliverable (spec 17) | Where |
|---|---|
| Architecture, components, data / control flow, execution contract, dependencies | `docs/ARCHITECTURE.md`, `docs/COMPONENT_DESIGN.md` |
| Agent optimisation flow, mechanism extension flow, independent validation | `docs/ARCHITECTURE.md` §3–5, `agent/README.md`, `mechanisms/` |
| Integrated system, Kimi-K3 description, H200 / B300 descriptions | `engines/` (branches), `adapters/`, `validation/hardware.py` (sourced facts) |
| RoofLang adapter, Agent controller, Mechanism registry, Dense feedback | `adapters/`, `agent/controller.py` + `agent/search.py`, `mechanisms/registry.py`, `agent/search.py` (diagnose / attribution) |
| Validation and tests | `validation/`, `tests/`, engine suites, `mechanisms/identity.py` |
| Reproducible configs | `experiments/E*/run.py` + version-keyed results, `experiments/_optimize/` ledgers |
| Results per round, bottlenecks, failures, Pareto, cross-hardware, sensitivity | `experiments/README.md`, `docs/PHASE{1..6}_REPORT.md` |
| Decisions and change records | `docs/DECISIONS.md` (D1–D28), `docs/changes/` |
| Mechanism knowledge (adopted, rejected, screened out) | `docs/MECHANISM_CATALOG.md`, `mechanisms/lineage.jsonl`, receipts |

## 2. Phases

| Phase | Result | Report |
|---|---|---|
| 0 Audit | repos, references, feasibility | `docs/REFERENCE_ANALYSIS.md`, `docs/TECH_SOURCE_MAP.md` |
| 1 Cost model + baseline | official structure and precision, sourced hardware, CPU math references | `PHASE1_REPORT.md` |
| 2 Integration | shared execution, Tier-1 runner (1–4 % of Tier-2), agent workloads | `PHASE2_REPORT.md` |
| 3 Dense feedback + search | diagnosis matches counterfactuals 5/5; feedback ablation | `PHASE3_REPORT.md` |
| 4 Controlled mechanisms | registry, impact closure, A–E lifecycle; 4 mechanisms promoted | `PHASE4_REPORT.md` |
| 5 Cross-layer architecture | wide-EP decode adopted; hetero P/D rejected; AFD screened out; Pareto-aware search (MAP-Elites selection tried, dominated, E0076) | `PHASE5_REPORT.md` |
| 6 Cross-hardware | independent optima, migration, future hardware (HBM bw / capacity, scale-up) | `PHASE6_REPORT.md` |

## 3. Results (128 GPUs, 8K/1K, SLO TTFT 5 s / TPOT 50 ms, 600 s probes, Tier-1)

| Stage | H200 | B300 |
|---|---|---|
| Phase 3 end (no new mechanisms) | 9.9 req/s | — |
| Phase 4 end (mechanisms, batch 128) | 15.0 | 24.9 |
| + wide-EP decode (EP32) | 16.9 | 28.1 |
| + 16 decode requests per GPU | — (no valid model at 8K) | 32.7 |
| + prefill budget 4096 | 17.1 | **36.4** |
| + one EP64 decode instance (H200) | **19.7** | — (34.1: 8 per GPU loses to EP32 at 16) |

Optima: prefill 4 x 16 GPUs PP4xEP4, expert chunking (8) + rank dispatch,
budget 4096; decode 1 x 64 GPUs EP64 batch 512 (H200; needs network >= x0.5
of datasheet and CUDA-graph decode, E0066) / 2 x 32 GPUs EP32 batch 512
(B300). Agent workload (8-turn sessions, KV retention): H200 7.50, B300
16.35 sessions/s (300 s; prefill budgets 4096 / 8192; decode surrogates ~8 %
optimistic at agent contexts).
FP8 linears (opt-in, quality UNVERIFIED) add ~7–8 % on top (Phase 4).

## 4. Control experiments (spec 15)

| Required experiment | Evidence |
|---|---|
| Fixed mechanisms + manual configuration | Phase 1 baseline E0007; Phase 3 start |
| Classical parameter-level DSE | grids (E0016–E0023, E0043 99-point grid; `--grid`), random search (E0019, E0021) |
| Agent autonomous parameter search | E0042 / E0043 (reaches the grid optimum in 16 evals), all `experiments/_optimize` searches |
| Agent mechanism combination | A–E step D co-searches (E0044, E0047, E0049, E0059); searches over all promoted options |
| Agent-added mechanisms | M-MOECHUNK, M-RANKDISPATCH, M-FP8LINEAR, M-KVRETAIN through the lifecycle (Phase 4) |
| Agent cross-layer architecture exploration | Phase 5: E0062–E0069, E0077 (wide EP incl. EP64; hetero P/D; AFD), selection rules E0069 / E0076 |
| Component control strategies | E0075: impact-closure regression selection catches 7/7 faults the full suite catches at 20–35 of 67 units; changed-only 5/7; none 0/7; one fault no suite caught -> test added (simthesizer 5069517) |
| Feedback granularity | E0042 / E0043 (resource = queue > slo > none) |
| H200 / B300 independent optimisation + migration | E0055, E0072 |
| Robustness to cost-model assumptions | E0051 (mechanisms ROBUST), E0066 (wide EP conditional on CUDA-graph decode) |

Value of extending the design space over a fixed one (spec 15, last
paragraph): at equal budget and evaluator, the extended space raises best
capacity +9 / +14 % and frontier hypervolume x1.06 (E0067); successive
extensions take H200 from 9.9 to 19.7 req/s and B300 from 24.9 (Phase 4
end) to 36.4; each extension's contribution is measured by leave-one-out on
both GPUs (E0072, E0077).

## 5. Credibility

- Tier-1 is validated against Tier-2 per layout (held-out runs, D23; budgets
  > 2048 by their own loaded check, E0071). Per instance at 8K/1K Tier-1 is
  within ~1 % of Tier-2 (E0052, batch 64); agent contexts ~8 % optimistic
  (E0060).
- Tier-2 confirmations at 128 GPUs were deferred by the user (cost ~1 day per
  1200 requests, D28 amendment). Batch 128–512 decode surrogates are
  load-calibrated on tiny prompts only.
- Simulator defects found and fixed: SIM-DEFECT-1 (batched weight reads),
  -2 (fixed state in non-shared handoff), -3 (negative surrogate
  coefficients -> NNLS), -4 (admission deadlock: KV took round workspace),
  -5 (peak workspace re-priced on every arrival: wall time only).
- Simulator speed: SIM-PERF-1 made the resource solver incremental with
  byte-identical results (EP64 Tier-2 3–5x faster; verified by replay,
  per-event debug cross-checks and the identity cases).
- Sources verified at the cited level (`docs/TECH_SOURCE_MAP.md`); assumed
  values are labelled (e.g. hetero spine).

## 6. Open, needing a decision

- Tier-2 confirmations of the final optima (deferred by the user).
- An external-LLM mechanism proposer (needs approval; mechanisms so far were
  proposed by the research agent itself).
- Cost-normalised comparisons (no sourced GPU prices).
- A batch-dependent GEMM efficiency model (could change the AFD conclusion).
