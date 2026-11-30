"""Derive a Tier-1 engine config from a Tier-2 (shared Rooflang) Kimi config.

Only execution changes: every instance's `rooflang` runner becomes a native
`step_model` runner with fitted coefficients for its stage, models switch to
the scalar Kimi description, and the system runs non-shared. Schedulers,
P/D pools, KV topology, hardware allocation and workload stay identical, so
Tier-1 vs Tier-2 differences isolate the cost surrogate (plus the documented
scalar-state approximations: whole-request state reservation and one MLA
replica per P->D handoff). Scheduler limits are converted from per-instance
(shared) to the legacy per-rank convention (divided by EP).

PP: the fitted model predicts a whole round (all stages, boundary sends
included); the step runner splits it by each stage's layer share and
overlaps up to PP rounds. The scalar P->D handoff spreads over the
stage-major group (per-layer stage ownership is a Tier-2 detail).
"""

from __future__ import annotations

import copy
import subprocess
import tomllib
from pathlib import Path

from adapters.engines import SIMTHESIZER, enable_bridge_imports
from adapters.tier1 import Tier1Model

SCALAR_MODULE = "rooflang_bridge.kimi_k3_scalar"


def _scalar_model(model: dict) -> dict:
    model = copy.deepcopy(model)
    cmd = model["command"]
    cmd[cmd.index("--module") + 1] = SCALAR_MODULE
    return model


def convert(tier2: dict, runner, retention: bool = False) -> dict:
    """The legacy (non-shared) execution of a Tier-2 config, shared by
    Tier-1 and Tier-3: `runner(stage, rooflang_runner, pp, stage_fractions)`
    returns each instance's new runner. `retention` (M-KVRETAIN): prefill
    schedulers cache stream prefixes with KDA state snapshots every KDA
    chunk, and P/D routes a stream to one prefill instance."""
    cfg = copy.deepcopy(tier2)
    system = cfg["system"]
    system["shared_execution"] = False
    if retention:
        system["prefill_routing"] = "stream"
    for key in ("allow_gpu_sharing", "kv_handoff"):
        system.pop(key, None)
    system["model"] = _scalar_model(system["model"])
    for key in ("prefill_layer_stages", "decode_layer_stages"):
        system.get("kv_topology", {}).pop(key, None)
    enable_bridge_imports()
    from rooflang_bridge.kimi_k3_shared import layer_stages
    for side, stage in (("prefill_instances", "p"), ("decode_instances", "d")):
        for leaf in system[side]:
            pp = leaf["model_runner"].get("pp", 1)
            stages = layer_stages(pp)
            leaf["model_runner"] = runner(stage, leaf["model_runner"], pp,
                                          [stages.count(s) / len(stages) for s in range(pp)])
            leaf["model"] = _scalar_model(leaf["model"])
            # The legacy scheduler treats batch/token limits as per-rank and
            # multiplies them by EP; shared Kimi applies them per instance.
            sched, ep = leaf["scheduler"], leaf["model_runner"]["ep"]
            if retention and side == "prefill_instances":
                sched["enable_prefix_caching"] = True
                sched["state_checkpoint_tokens"] = 64       # KDA chunk: state materialized there
            keys = ("max_batch", "max_num_batched_tokens")
            if any(sched[key] % ep for key in keys):
                sched["instance_limits"] = True      # e.g. 32 requests on an EP64 instance
            else:
                for key in keys:
                    sched[key] //= ep
    return cfg


def tier1_config(tier2: dict, models: dict[str, Tier1Model], retention: bool = False) -> dict:
    """models: {"p": prefill model, "d": decode model}."""
    def runner(stage, rooflang, pp, fractions):
        m = models[stage]
        if (m.key["tp"], m.key["ep"], m.key.get("pp", 1)) != (rooflang["tp"], rooflang["ep"], pp):
            raise ValueError(f"{stage} surrogate layout {m.key} != runner TP/EP/PP")
        lowering = rooflang.get("lowering")
        used = {k: v for k, v in lowering.items() if k != "kind"} if isinstance(lowering, dict) else {}
        if fitted_options(m.key) != used:
            raise ValueError(f"{stage} surrogate fitted with lowering options {fitted_options(m.key)}, runner uses {used}")
        return {
            "kind": "step_model", "tp": rooflang["tp"], "ep": rooflang["ep"],
            "groups": m.key["groups"], "coefficients": list(m.coef),
            **({"instance_id": rooflang["instance_id"]} if "instance_id" in rooflang else {}),
            **({"stage_fractions": fractions} if pp > 1 else {}),
        }
    return convert(tier2, runner, retention)


def fitted_options(key: dict) -> dict:
    """Lowering options a surrogate was fitted with (E0045 keys carry moe_chunks directly)."""
    return key.get("options", {"moe_chunks": key["moe_chunks"]} if "moe_chunks" in key else {})


def write_config(cfg: dict, path: Path) -> None:
    enable_bridge_imports()
    from rooflang_bridge.configuration import toml_document
    path.write_text(toml_document(cfg))


def run(config: Path, workload: Path, output: Path, trace: Path | None = None) -> subprocess.CompletedProcess:
    """Run the engine; `trace` adds the (small, Tier-1) graph trace for feedback."""
    binary = SIMTHESIZER / "target" / "release" / "simthesizer"
    subprocess.run(["cargo", "build", "--release", "--locked", "-q"], cwd=SIMTHESIZER,
                   check=True, capture_output=True)
    extra = ["--output-graph-trace", str(trace)] if trace else []
    from adapters.cores import core
    with core():                                   # machine-wide core cap
        done = subprocess.run([str(binary), "--config", str(config), "--workload", str(workload),
                               "--output-jsonl", str(output), *extra], capture_output=True, text=True)
    if done.returncode:                            # keep the engine's own message
        raise RuntimeError(f"simthesizer exit {done.returncode} ({config}):\n{done.stderr[-4000:]}")
    return done


def load(path: Path) -> dict:
    return tomllib.loads(path.read_text())
