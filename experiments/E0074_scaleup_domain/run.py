"""E0074 (Phase 6): what a large NVLink scale-up domain buys wide-EP decode
(ANALYTIC proxy; no NVL72 preset exists).

Presets have 8-GPU NVLink nodes joined by InfiniBand (per GPU: H200 NVLink
450 / IB 50 / PCIe 64 GB/s; B300 900 / 100 / 128). Proxy for one scale-up
domain spanning the instance: on the decode round graph Tier-2 prices,
every demand on an `infiniband` or `pcie` fabric resource is rescaled to
NVLink speed (time x link bw / NVLink bw); the bound is recomputed with
validation.round_bounds. Ignores switch latency and NVLink-domain
contention (optimistic for the scale-up case). Context 8704.

    ./ie.sh experiments/E0074_scaleup_domain/run.py
"""
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from adapters import tier1
from adapters.cost_model import cost_model_version
from adapters.engines import source_identity
from validation.round_bounds import round_bounds

HERE = Path(__file__).parent
LINKS = {"h200": {"nvlink": 450.0, "infiniband": 50.0, "pcie": 64.0},
         "b300": {"nvlink": 900.0, "infiniband": 100.0, "pcie": 128.0}}
CASES = [(hw, ep, n) for hw in ("h200", "b300") for ep in (16, 32, 64) for n in (8, 16)]
CONTEXT = 8704


def scaled(ops, hw):
    f = {k: v / LINKS[hw]["nvlink"] for k, v in LINKS[hw].items() if k != "nvlink"}
    for op in ops:
        for d in op["work"]["demands"]:
            for r in list(d["resources"]):
                kind = r.split("|")[2] if r.startswith("fabric:") and r.count("|") >= 3 else ""
                if kind in f:
                    d["resources"][r] *= f[kind]
    return ops


def bound(case):
    hw, ep, n = case
    t = tier1._template(hw, 4, ep, "d", None, pp=1)
    b = n * ep
    try:
        ops = t.export([{"q_len": 1, "kv_len": CONTEXT, "lm_head_len": 1}] * b, list(range(b)), details=False)["operations"]
    except ValueError:
        return None
    base = round_bounds(ops, hw).lower_s
    up = round_bounds(scaled(ops, hw), hw).lower_s
    return {"tok_s_gpu": b / base / ep, "tok_s_gpu_scaleup": b / up / ep, "gain": base / up - 1}


def main():
    with ProcessPoolExecutor(len(CASES), mp_context=multiprocessing.get_context("fork")) as pool:
        res = dict(zip(CASES, pool.map(bound, CASES)))
    out = {}
    for hw in ("h200", "b300"):
        print(f"{hw}: decode tok/s/GPU at the graph bound, 8-GPU NVLink nodes + IB -> one scale-up domain (proxy)")
        for ep in (16, 32, 64):
            cells = []
            for n in (8, 16):
                r = res[hw, ep, n]
                out[f"{hw} EP{ep} {n}/GPU"] = r
                cells.append(f"{n}/GPU " + ("n/a" if r is None else
                             f"{r['tok_s_gpu']:5.0f} -> {r['tok_s_gpu_scaleup']:5.0f} ({r['gain']:+.0%})"))
            print(f"  EP{ep:<3d} " + "   ".join(cells), flush=True)
    cmv = cost_model_version()
    (HERE / f"result-{cmv[:12]}.json").write_text(json.dumps(
        {"experiment": "E0074", "evidence": "ANALYTIC proxy (IB/PCIe demands at NVLink speed)", "links_gbs": LINKS,
         "cost_model_version": cmv, "source_identity": source_identity(), "context": CONTEXT, "results": out}, indent=1))


if __name__ == "__main__":
    main()
