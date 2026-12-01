"""O007: compute / HBM traffic / HBM occupancy / interconnect per generated
token - one map of how they trade off (Kimi-K3 decode on H200).

For each point, the decode round of n requests at context c on a TP4 x EPg
instance is exported as its operator graph (the Tier-3 round) and every
operator's resource demands are summed per device:
  compute  = FLOP time on the busiest GPU          ("算")
  HBM read = HBM transfer time on the busiest GPU  ("读")
  network  = transfer time on the busiest fabric link (NVLink / NIC) ("运")
Each is reported per generated token as GPU-microseconds:
  load_s x GPUs / n  (what the round would cost if that resource alone limited)
plus the engine's actual round (Tier-3 pricing, with contention and overlap).
HBM occupancy per GPU ("存") = weights + (n / DP groups) x (state + c x KV per
token), from the bridge's memory description; H200 usable = 0.9 x device
memory (the scheduler and validation.capacity).

Knobs, one at a time:
  batch   n = 64 .. 8192,        c = 8704 (8K/1K mid-decode), EP32
  context c = 2K .. 128K,        n = 512,                     EP32
  EP      g = 16 / 32 / 64,      16 requests per GPU,         c = 8704

    ./ie.sh outlook/O007_resource_map/run.py
"""
import collections
import copy
import json
import subprocess
import tempfile
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from adapters.cores import core
from adapters.cost_model import cost_model_version
from adapters.engines import SIMTHESIZER, enable_bridge_imports, source_identity
from adapters.tier3_engine import tier3_config
from adapters.topologies import Deployment, tier2_config

HERE = Path(__file__).parent
TP, CTX = 4, 8704
POINTS = ([("batch", 32, n, CTX) for n in (64, 128, 256, 512, 1024, 2048, 4096, 8192)]
          + [("context", 32, 512, c) for c in (2048, 8704, 32768, 65536, 131072)]
          + [("ep", g, 16 * g, CTX) for g in (16, 32, 64)])
TYPES = {"compute": "compute", "hbm": "HBM read", "fabric": "network"}


def runner_for(ep):
    dep = Deployment(hardware="h200", prefill_instances=4, prefill_ep=4, prefill_pp=4, prefill_budget=8192,
                     prefill_moe_chunks=8, prefill_dispatch="ranks", decode_instances=64 // ep, decode_ep=ep,
                     decode_budget=512, decode_max_batch=512)
    cfg = tier3_config(tier2_config(dep), unlimited_hbm=True)
    leaf = cfg["system"]["decode_instances"][0]
    return leaf["model_runner"], leaf["scheduler"]["device_mem"]


def loads(runner, n, c):
    enable_bridge_imports()
    from rooflang_bridge import kimi_k3_shared
    if not getattr(kimi_k3_shared, "_o007_unlimited", False):   # as adapters/hypothetical_worker.py:
        base = kimi_k3_shared._hardware                       # no HBM capacity check, same timing

        def unlimited(config):
            hw, gpus, memories, info = base(config)
            for m in memories:
                m.capacity_gb *= 1000
            return hw, gpus, memories, info
        kimi_k3_shared._hardware, kimi_k3_shared._o007_unlimited = unlimited, True
    t = kimi_k3_shared.KimiTemplate(runner["tp"], runner["ep"], runner["hardware"], runner["routing_seed"], stage="d",
                     expert_tp=runner.get("expert_tp", 1), lowering=runner["lowering"],
                     attention_groups=runner.get("attention_groups"))
    ops = t.export([{"q_len": 1, "kv_len": c, "lm_head_len": 1}] * n, list(range(n)), details=False)["operations"]
    load = collections.defaultdict(float)
    for o in ops:
        for d in o["work"]["demands"]:
            for r, v in d["resources"].items():
                load[r] += v
    out = {}
    for r, v in load.items():
        k = TYPES.get(r.split(":")[0])
        if k:
            out[k] = max(out.get(k, 0.0), v)
    return out


def engine(runner, n, c):
    r = copy.deepcopy({k: v for k, v in runner.items() if k != "kind"})
    with tempfile.TemporaryDirectory(prefix="o007-") as tmp:
        r["round_cache"] = dict(r["round_cache"], path=str(Path(tmp) / "c.jsonl"))
        spec = Path(tmp) / "s.json"
        spec.write_text(json.dumps({"runner": r, "batches": [[[1, c, 1]] * n], "shard": [0, 1]}))
        with core():
            subprocess.run([str(SIMTHESIZER / "target" / "release" / "simthesizer"), "--price-rounds", str(spec)],
                           check=True, capture_output=True, text=True)
        return json.loads((Path(tmp) / "c.jsonl").read_text().splitlines()[-1])["seconds"]


def main():
    enable_bridge_imports()
    from rooflang_bridge.kimi_k3_shared import describe
    runners = {g: runner_for(g) for g in sorted({p[1] for p in POINTS})}
    with ProcessPoolExecutor(len(POINTS), mp_context=multiprocessing.get_context("fork")) as pp, \
            ThreadPoolExecutor(len(POINTS)) as pool:
        ld = pp.map(loads, *zip(*[(runners[p[1]][0], p[2], p[3]) for p in POINTS]))
        rt = list(pool.map(lambda p: engine(runners[p[1]][0], p[2], p[3]), POINTS))
        ld = list(ld)
    rows = []
    for (knob, g, n, c), l, t in zip(POINTS, ld, rt):
        meta = describe({"tp": TP, "ep": g, "pp": 1, "expert_tp": 1})
        dp = g // TP
        per_req = meta["kv_bytes_per_request_per_device"] + c * meta["kv_bytes_per_token_per_device"]
        mem = meta["weight_bytes_per_device"] + n / dp * per_req
        usable = 0.9 * runners[g][1]                         # scheduler device memory x utilization
        rows.append({"knob": knob, "ep": g, "gpus": g, "batch": n, "context": c,
                     "per_token_gpu_us": {k: v * g / n * 1e6 for k, v in l.items()},
                     "actual_per_token_gpu_us": t * g / n * 1e6, "round_s": t,
                     "tokens_per_s_user": 1 / t, "tokens_per_s_gpu": n / (t * g),
                     "hbm_gb_per_gpu": {"weights": meta["weight_bytes_per_device"] / 1e9,
                                        "kv_state": n / dp * per_req / 1e9, "total": mem / 1e9},
                     "h200_usable_gb": usable / 1e9, "fits_h200": mem <= usable})
    cmv = cost_model_version()
    (HERE / f"result-{cmv[:12]}.json").write_text(json.dumps(
        {"study": "O007", "points": rows, "cost_model_version": cmv, "source_identity": source_identity()}, indent=1))
    for r in rows:
        p = r["per_token_gpu_us"]
        print(f"{r['knob']:7s} EP{r['ep']:<2d} n {r['batch']:5d} c {r['context']:6d} | GPU-us/token: compute "
              f"{p['compute']:7.1f} HBM {p['HBM read']:7.1f} net {p['network']:7.1f} actual {r['actual_per_token_gpu_us']:7.1f}"
              f" | HBM/GPU {r['hbm_gb_per_gpu']['total']:6.1f} GB of {r['h200_usable_gb']:.0f} | {r['tokens_per_s_user']:5.1f} tok/s/user")


if __name__ == "__main__":
    main()
