"""O006: decode economics of Kimi-K3 on H200 - where do HBM capacity, HBM
bandwidth, compute and network take over as batch and context grow?

Decode instance of the H200 optimum (TP4, EP32, 32 GPUs, rank dispatch
default lowering). One decode round of n requests at context c (q 1, kv c)
is priced as Tier-3 does (engine, with contention), with the unlimited-HBM
worker so batches beyond H200 capacity can be priced (round times are
identical, O001/D31). Per point:
  tokens/s/GPU = n / (round time x 32)
  elasticity to compute / HBM / network (resource at half rate)
  H200 fits? n <= the instance's KV capacity at context c
    (validation.capacity, the legality check of the searches)
Arithmetic intensity of a routed expert: 896 experts, top-16, FP4 weights
(3584 x 3072 x 3) -> ~4 FLOP per weight byte per token; tokens per expert
per round = n x 16 / 896.

Analysis only (no capacity probes).

    ./ie.sh outlook/O006_decode_economics/run.py
"""
import copy
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from adapters.cores import core
from adapters.cost_model import cost_model_version
from adapters.engines import SIMTHESIZER, source_identity
from adapters.tier3_engine import tier3_config
from adapters.topologies import Deployment, tier2_config

HERE = Path(__file__).parent
EP, TP = 32, 4
CONTEXTS = (8704, 32768, 131072)
BATCHES = (64, 128, 256, 512, 1024, 2048, 4096, 8192)
DEP = Deployment(hardware="h200", prefill_instances=4, prefill_ep=4, prefill_pp=4, prefill_budget=8192,
                 prefill_moe_chunks=8, prefill_dispatch="ranks", decode_instances=2, decode_ep=EP,
                 decode_budget=512, decode_max_batch=512)
RES = {"compute": "compute", "HBM": "memory", "network": "network"}


def price(runner, n, c, efficiency=None):
    r = copy.deepcopy({k: v for k, v in runner.items() if k != "kind"})
    if efficiency:
        r["hardware"] = dict(r["hardware"], efficiency=efficiency)
    with tempfile.TemporaryDirectory(prefix="o006-") as tmp:
        r["round_cache"] = dict(r["round_cache"], path=str(Path(tmp) / "c.jsonl"))
        spec = Path(tmp) / "s.json"
        spec.write_text(json.dumps({"runner": r, "batches": [[[1, c, 1]] * n], "shard": [0, 1]}))
        with core():
            subprocess.run([str(SIMTHESIZER / "target" / "release" / "simthesizer"), "--price-rounds", str(spec)],
                           check=True, capture_output=True, text=True)
        return json.loads((Path(tmp) / "c.jsonl").read_text().splitlines()[-1])["seconds"]


def capacity(c):
    from validation.capacity import Layout, evaluate
    return evaluate(Layout("h200", EP, TP, 1), contexts=(c,)).max_requests[c]


def main():
    runner = tier3_config(tier2_config(DEP), unlimited_hbm=True)["system"]["decode_instances"][0]["model_runner"]
    jobs = [(n, c, k) for c in CONTEXTS for n in BATCHES for k in (None, *RES)]
    with ThreadPoolExecutor(48) as pool:
        times = dict(zip(jobs, pool.map(lambda j: price(runner, j[0], j[1], {RES[j[2]]: 0.5} if j[2] else None), jobs)))
    caps = {c: capacity(c) for c in CONTEXTS}
    rows = []
    for c in CONTEXTS:
        for n in BATCHES:
            t = times[(n, c, None)]
            rows.append({"context": c, "batch": n, "round_s": t, "tokens_per_s_gpu": n / (t * EP),
                         "tokens_per_s_user": 1 / t, "tokens_per_expert": n * 16 / 896,
                         "fits_h200": n <= caps[c],
                         "elasticity": {k: times[(n, c, k)] / t - 1 for k in RES}})
    cmv = cost_model_version()
    (HERE / f"result-{cmv[:12]}.json").write_text(json.dumps(
        {"study": "O006", "decode_instance": f"TP{TP} EP{EP} (32 GPUs)", "h200_max_requests": caps, "points": rows,
         "cost_model_version": cmv, "source_identity": source_identity()}, indent=1))
    for c in CONTEXTS:
        print(f"\ncontext {c}: H200 holds {caps[c]} requests per EP32 instance")
        print("  batch  tok/expert  round ms  tok/s/GPU  tok/s/user  fits  elasticity compute / HBM / network")
        for r in rows:
            if r["context"] == c:
                e = r["elasticity"]
                print(f"  {r['batch']:5d}  {r['tokens_per_expert']:9.1f}  {r['round_s'] * 1e3:8.1f}  {r['tokens_per_s_gpu']:9.1f}"
                      f"  {r['tokens_per_s_user']:10.1f}  {'yes' if r['fits_h200'] else 'NO ':4s}  "
                      f"{e['compute']:.2f} / {e['HBM']:.2f} / {e['network']:.2f}")


if __name__ == "__main__":
    main()
