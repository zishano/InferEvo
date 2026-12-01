"""O008 data: engine-priced rounds (Tier-3 pricing, with contention) on H200
and on hypothetical hardware, to fit the explorer's model.

Hardware variants: speed multipliers m >= 1 for compute / HBM bandwidth /
network, priced by time dilation (D31: efficiency m / D, time / D).
Decode: TP4 x EP g (16 / 32 / 64), n = 64 .. 2048 requests at context c
(8704, 32768), unlimited-HBM worker (round times identical, D31).
Prefill: one 8192-token prompt on the optimum's PP4 x EP4 instance (mc8,
rank dispatch, budget 8192). Writes rounds.json.

    ./ie.sh outlook/O008_explorer/generate.py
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
VARIANTS = [{}, {"memory": 2}, {"memory": 4}, {"network": 2}, {"network": 4}, {"compute": 2},
            {"memory": 4, "network": 2}, {"memory": 4, "compute": 2}, {"memory": 4, "network": 2, "compute": 2}]
EPS, BATCHES, CONTEXTS = (16, 32, 64), (64, 128, 256, 512, 1024, 2048), (8704, 32768)


def runners(ep):
    dep = Deployment(hardware="h200", prefill_instances=4, prefill_ep=4, prefill_pp=4, prefill_budget=8192,
                     prefill_moe_chunks=8, prefill_dispatch="ranks", decode_instances=64 // ep, decode_ep=ep,
                     decode_budget=512, decode_max_batch=512)
    s = tier3_config(tier2_config(dep), unlimited_hbm=True)["system"]
    return s["prefill_instances"][0]["model_runner"], s["decode_instances"][0]["model_runner"]


def price(runner, rows, speed):
    d = max([1.0, *speed.values()])
    eff = {r: speed.get(r, 1.0) / d for r in ("compute", "memory", "network")}
    eff = {k: v for k, v in eff.items() if v < 1}
    r = copy.deepcopy({k: v for k, v in runner.items() if k != "kind"})
    if eff:
        r["hardware"] = dict(r["hardware"], efficiency=eff)
    with tempfile.TemporaryDirectory(prefix="o008-") as tmp:
        r["round_cache"] = dict(r["round_cache"], path=str(Path(tmp) / "c.jsonl"))
        spec = Path(tmp) / "s.json"
        spec.write_text(json.dumps({"runner": r, "batches": [rows], "shard": [0, 1]}))
        with core():
            subprocess.run([str(SIMTHESIZER / "target" / "release" / "simthesizer"), "--price-rounds", str(spec)],
                           check=True, capture_output=True, text=True)
        return json.loads((Path(tmp) / "c.jsonl").read_text().splitlines()[-1])["seconds"] / d


def main():
    run = {g: runners(g) for g in EPS}
    jobs = [("prefill", 4, 8192, 0, v) for v in VARIANTS]
    jobs += [("decode", g, n, c, v) for v in VARIANTS for g in EPS for n in BATCHES for c in CONTEXTS]

    def one(j):
        side, g, n, c, v = j
        if side == "prefill":
            return price(run[32][0], [[8192, 0, 1]], v)
        return price(run[g][1], [[1, c, 1]] * n, v)

    with ThreadPoolExecutor(64) as pool:
        secs = list(pool.map(one, jobs))
    rows = [{"side": s, "ep": g, "batch": n, "context": c, "speed": v, "round_s": t}
            for (s, g, n, c, v), t in zip(jobs, secs)]
    (HERE / "rounds.json").write_text(json.dumps(
        {"study": "O008", "rounds": rows, "cost_model_version": cost_model_version(),
         "source_identity": source_identity()}, indent=1))
    print(f"{len(rows)} rounds priced")


if __name__ == "__main__":
    main()
