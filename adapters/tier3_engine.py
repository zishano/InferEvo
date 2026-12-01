"""Derive a Tier-3 engine config (D29, docs/TIER3_DESIGN.md) from a Tier-2
(shared Rooflang) Kimi config.

Same legacy execution as Tier-1 (`tier1_engine.convert`: non-shared system,
scalar models, per-rank scheduler limits, PP split by layer share); only the
round time differs: each instance keeps its Rooflang runner in round-cache
mode, which prices a round by its operator graph run alone and caches the
time by batch shape. One cache file per instance layout (node names
normalized) and engine / cost-model identity, shared by every run of it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil

from adapters.cost_model import cost_model_version
from adapters.engines import ROOT, enable_bridge_imports, source_identity
from adapters.tier1_engine import convert

CACHE = ROOT / "experiments" / "_tier3_cache"
RATIO = 1.02


def _layout_digest(runner: dict, ratio: float, extra: dict | None = None) -> str:
    """Instances of one layout differ only in node names: number nodes by
    first appearance so they share a cache."""
    layout = {k: v for k, v in runner.items() if k not in ("instance_id", "command", "shared_execution")}
    text, seen = json.dumps(layout, sort_keys=True), {}
    text = re.sub(r'(?<![A-Za-z0-9])n(\d+)(?=[-"/:_])', lambda m: "n%d" % seen.setdefault(m.group(1), len(seen)), text)
    engine = source_identity()["simthesizer"]
    identity = {"layout": text, "ratio": ratio, "cost_model": cost_model_version(),
                "engine": [engine["commit"], engine.get("dirty_digest", "")], **({"extra": extra} if extra else {})}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]


BRIDGE_GBS = 8 * 450.0          # per joined NVSwitch pair: never below the GPUs' NVLink edges


def _domain_links(topology: dict, domain: int) -> dict:
    """Join the NVSwitches of each group of domain / 8 consecutive nodes (all pairs)."""
    links = list(topology.get("links", []))
    for cl in topology["clusters"]:
        n, k = cl.get("n_nodes", 1), domain // 8
        for g0 in range(0, n, k):
            group = list(range(g0, min(n, g0 + k)))
            links += [{"src": f"{cl['id']}/n{a}-nvswitch", "dst": f"{cl['id']}/n{b}-nvswitch",
                       "bandwidth_gbs": BRIDGE_GBS, "latency_us": 0.5} for i, a in enumerate(group) for b in group[i + 1:]]
    return {**topology, "links": links}


def tier3_config(tier2: dict, retention: bool = False, ratio: float = RATIO, efficiency: dict | None = None,
                 unlimited_hbm: bool = False, fabric: dict | None = None, domain: int = 8) -> dict:
    """`efficiency` (hypothetical scenarios, adapters.hypothetical) derates
    the round graphs' hardware; it is part of the layout, hence of the cache.
    `unlimited_hbm` runs the worker through adapters/hypothetical_worker.py
    (no HBM capacity checks; same round times); its cache is kept apart and
    seeded from the layout's regular cache (identical entries). `fabric`
    (scale_up / scale_out factors in (0, 1]) and `domain` (GPUs per NVLink
    domain) run the same worker with those edits (D31 amendment)."""
    enable_bridge_imports()
    from rooflang_bridge.kimi_k3_shared import describe

    def runner(stage, rooflang, pp, fractions):
        if efficiency:
            rooflang = {**rooflang, "hardware": {**rooflang["hardware"], "efficiency": dict(efficiency)}}
        if domain != 8:
            hw = rooflang["hardware"]
            rooflang = {**rooflang, "hardware": {**hw, "topology": _domain_links(hw["topology"], domain)}}
        meta = describe({"tp": rooflang["tp"], "ep": rooflang["ep"], "pp": pp,
                         "expert_tp": rooflang.get("expert_tp", 1)})
        worker_init = {
            "model": {k: meta[k] for k in ("pre", "block", "post", "layers")},
            "memory": {k: meta[k] for k in ("weight_bytes_per_device", "kv_bytes_per_token_per_device",
                                            "kv_bytes_per_request_per_device")},
            "state_layers": meta["state_layers"],
        }
        CACHE.mkdir(parents=True, exist_ok=True)
        path = CACHE / f"{stage}-{_layout_digest(rooflang, ratio)}.jsonl"
        worker = str(ROOT / "adapters" / "hypothetical_worker.py")
        if unlimited_hbm and not fabric and domain == 8:          # legacy form: same cache identity as before
            seed = path
            path = CACHE / f"{stage}-{_layout_digest(rooflang, ratio, {'hbm': 'unlimited'})}.jsonl"
            if seed.exists() and not path.exists():
                part = path.with_name(f"{path.name}.{os.getpid()}.part")
                shutil.copy(seed, part)
                os.replace(part, path)
            rooflang = {**rooflang, "command": [rooflang["command"][0], worker]}
        elif fabric or domain != 8:
            f = fabric or {}
            args = ["--capacity", "unlimited" if unlimited_hbm else "h200",
                    "--scale-up", repr(float(f.get("scale_up", 1.0))), "--scale-out", repr(float(f.get("scale_out", 1.0))),
                    "--domain", str(domain)]
            path = CACHE / f"{stage}-{_layout_digest(rooflang, ratio, {'worker': args})}.jsonl"
            rooflang = {**rooflang, "command": [rooflang["command"][0], worker, *args]}
        return {**rooflang, "shared_execution": False,
                "round_cache": {"worker_init": worker_init, "ratio": ratio,
                                **({"stage_fractions": fractions} if pp > 1 else {}), "path": str(path)}}

    return convert(tier2, runner, retention)


def prewarm(cfg: dict, isl: int, osl: int, processes: int | None = None) -> dict:
    """Price in parallel the round keys a fixed ISL/OSL run visits, before
    the run: per layout, every decode key up to the instance's batch limit
    at mean KV in [ISL, ISL + OSL], and each prompt chunk of the prefill
    budget. Shards run as separate engines (`--price-rounds`); keys a run
    still misses are priced inline. Returns {cache path: keys priced}."""
    import subprocess
    import tempfile
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    from adapters.cores import core, limit
    from adapters.engines import SIMTHESIZER

    processes = processes or limit()      # shards; the core cap bounds what runs at once
    specs = {}
    for side in ("prefill_instances", "decode_instances"):
        for leaf in cfg["system"][side]:
            runner = {k: v for k, v in leaf["model_runner"].items() if k != "kind"}
            path = runner["round_cache"]["path"]
            if path in specs:
                continue
            sched, ep = leaf["scheduler"], runner["ep"]
            scale = 1 if sched.get("instance_limits") else ep
            if runner["stage"] == "d":
                specs[path] = ({"runner": runner, "decode": {"max_requests": sched["max_batch"] * scale,
                                                             "kv": [isl, isl + osl]}}, processes)
            else:
                budget = sched["max_num_batched_tokens"] * scale
                chunks = [[[min(budget, isl - start), start, int(start + budget >= isl)]]
                          for start in range(0, isl, budget)]
                specs[path] = ({"runner": runner, "batches": chunks}, 1)
    binary = SIMTHESIZER / "target" / "release" / "simthesizer"
    with tempfile.TemporaryDirectory(prefix="prewarm-") as tmp:
        jobs = []
        for path, (spec, shards) in specs.items():
            for shard in range(shards):
                file = Path(tmp) / f"{len(jobs)}.json"
                file.write_text(json.dumps({**spec, "shard": [shard, shards]}))
                jobs.append((path, file))

        def price(job):
            path, file = job
            with core():                           # machine-wide core cap
                out = subprocess.run([str(binary), "--price-rounds", str(file)], capture_output=True, text=True)
            if out.returncode:                     # keep the engine's own message
                raise RuntimeError(f"price-rounds exit {out.returncode}:\n{out.stderr[-4000:]}")
            return path, json.loads(out.stdout.strip().splitlines()[-1])["priced"]

        priced = {}
        with ThreadPoolExecutor(max(1, min(processes, len(jobs)))) as pool:
            for path, n in pool.map(price, jobs):
                priced[path] = priced.get(path, 0) + n
    return priced
