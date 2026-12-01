"""O008 data, interconnect split (D31 amendment): engine-priced rounds with
scale-up (NVLink) / scale-out (InfiniBand + GPU-NIC PCIe) speeds and NVLink
domain sizes, to fit the explorer's split model. Writes rounds_fabric.json.

Decode: TP4 x EP g in {16, 32, 64} x NVLink domain {8, 16, 32, 64} (one case
per distinct min(domain, g)), speeds base / scale_up x2 / scale_out x2,
n = 64 .. 2048 at context 8704 and 32768.
Prefill: one 8192-token prompt on PP4 x EP4, PP2 x EP8 and PP1 x EP16
(16 GPUs, mc8, rank dispatch) x domain {8, 16} x speeds base / compute x2 /
HBM x2 / scale_up x2 / scale_out x2. Speeds by time dilation (D31).

    ./ie.sh outlook/O008_explorer/generate_fabric.py
"""
import copy
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

from adapters import hypothetical
from adapters.cores import core
from adapters.cost_model import cost_model_version
from adapters.engines import SIMTHESIZER, source_identity
from adapters.tier3_engine import tier3_config
from adapters.topologies import Deployment, tier2_config

HERE = Path(__file__).parent
BATCHES, CONTEXTS = (64, 128, 256, 512, 1024, 2048), (8704, 32768)
DECODE_CASES = [(16, 8), (16, 16), (32, 8), (32, 16), (32, 32), (64, 8), (64, 16), (64, 32), (64, 64)]
PREFILL_LAYOUTS = [(4, 4), (8, 2), (16, 1)]                     # (EP, PP), 16 GPUs
SPEEDS = {"base": (), "su2": (("scale_up", 2.0),), "so2": (("scale_out", 2.0),),
          "c2": (("compute", 2.0),), "h2": (("memory", 2.0),)}


def dep(ep=32, pep=4, ppp=4):
    return Deployment(hardware="h200", prefill_instances=4, prefill_ep=pep, prefill_pp=ppp, prefill_budget=8192,
                      prefill_moe_chunks=8, prefill_dispatch="ranks", decode_instances=64 // ep, decode_ep=ep,
                      decode_budget=512, decode_max_batch=512)


@lru_cache(maxsize=None)
def runner(side, ep, pep, ppp, speed, domain):
    sc = hypothetical.Scenario("gen", unlimited_memory=True, speed=SPEEDS[speed], domain=domain)
    fab = sc.fabric() or ({"scale_up": 1.0, "scale_out": 1.0} if speed == "base" else None)
    cfg = tier3_config(tier2_config(dep(ep, pep, ppp)), efficiency=sc.efficiency(), unlimited_hbm=True,
                       fabric=fab, domain=domain)
    leaf = cfg["system"][f"{side}_instances"][0]["model_runner"]
    return json.dumps(leaf), sc.factor


def price(side, ep, pep, ppp, speed, domain, rows):
    text, d = runner(side, ep, pep, ppp, speed, domain)
    r = {k: v for k, v in json.loads(text).items() if k != "kind"}
    with tempfile.TemporaryDirectory(prefix="o008f-") as tmp:
        r["round_cache"] = dict(r["round_cache"], path=str(Path(tmp) / "c.jsonl"))
        spec = Path(tmp) / "s.json"
        spec.write_text(json.dumps({"runner": r, "batches": [rows], "shard": [0, 1]}))
        with core():
            subprocess.run([str(SIMTHESIZER / "target" / "release" / "simthesizer"), "--price-rounds", str(spec)],
                           check=True, capture_output=True, text=True)
        return json.loads((Path(tmp) / "c.jsonl").read_text().splitlines()[-1])["seconds"] / d


def main():
    jobs = []
    for g, dom in DECODE_CASES:
        for sp in ("base", "su2", "so2"):
            for n in BATCHES:
                for c in CONTEXTS:
                    jobs.append(("decode", g, 4, 4, sp, dom, n, c))
    for pep, ppp in PREFILL_LAYOUTS:
        for dom in (8, 16):
            for sp in SPEEDS:
                jobs.append(("prefill", 32, pep, ppp, sp, dom, 8192, 0))
    for j in {(j[0], j[1], j[2], j[3], j[4], j[5]) for j in jobs}:       # build configs serially (launcher)
        runner(*j)

    def one(j):
        side, g, pep, ppp, sp, dom, n, c = j
        rows = [[1, c, 1]] * n if side == "decode" else [[8192, 0, 1]]
        return price(side, g, pep, ppp, sp, dom, rows)

    with ThreadPoolExecutor(64) as pool:
        secs = list(pool.map(one, jobs))
    fr = {}
    for pep, ppp in PREFILL_LAYOUTS:
        cfg = json.loads(runner("prefill", 32, pep, ppp, "base", 8)[0])
        fr[f"{pep}x{ppp}"] = max((cfg.get("round_cache") or {}).get("stage_fractions") or [1.0])
    rows = [{"side": s, "ep": g if s == "decode" else pep, "pp": 1 if s == "decode" else ppp, "domain": dom,
             "speed": dict(SPEEDS[sp]), "batch": n, "context": c, "round_s": t}
            for (s, g, pep, ppp, sp, dom, n, c), t in zip(jobs, secs)]
    (HERE / "rounds_fabric.json").write_text(json.dumps(
        {"study": "O008-fabric", "rounds": rows, "prefill_stage_fraction": fr,
         "cost_model_version": cost_model_version(), "source_identity": source_identity()}, indent=1))
    print(f"{len(rows)} rounds priced; prefill stage fractions {fr}")


if __name__ == "__main__":
    main()
