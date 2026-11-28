"""E0063: wide decode instances at 128 GPUs, 8K/1K, 600 s probes (Tier-1).

The first wide-decode search (20261128-144937-*) only tried EP32 at the EP16
batch (<= 128): two EP32 instances then hold half the decode concurrency and
lose. Head to head here, per-GPU decode concurrency kept (EP32 -> b256,
EP64 -> b512 when its E0062 fit exists), prefill PP4xEP4 mc8 (rank dispatch
both ways), against the EP16 b128 optima.

    ./ie.sh experiments/E0063_wide_decode/run.py
"""
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from adapters.cost_model import cost_model_version
from adapters.engines import source_identity
from adapters.topologies import Deployment, tier2_config
from agent import search

HERE = Path(__file__).parent


def dep(hw, p, d_ep, batch, rd):
    width = d_ep
    d = (128 - 16 * p) // width
    return Deployment(hardware=hw, prefill_instances=p, decode_instances=d, prefill_ep=4, prefill_pp=4,
                      prefill_budget=2048, prefill_moe_chunks=8, prefill_dispatch="ranks" if rd else "leader",
                      decode_ep=d_ep, decode_budget=batch, decode_max_batch=batch)


CANDIDATES = [dep(hw, p, d_ep, b, rd) for hw in ("h200", "b300") for rd in (False, True)
              for p, d_ep, b in ((3, 16, 128), (4, 16, 128), (2, 32, 256), (4, 32, 256), (6, 32, 256),
                                 (4, 64, 512))]


def score(d):
    pb = search.Problem(hardware=d.hardware, duration=600.0)
    if not search.legal(pb, d) or d.gpus != 128:
        return None
    e = search.evaluate(pb, d)
    return {k: e[k] for k in ("capacity_rps", "tokens_per_s_gpu", "tokens_per_s_user", "ttft_p99_ms", "tpot_p50_ms",
                              "prefill_tokens_per_s_gpu", "decode_tokens_per_s_gpu", "bottleneck")}


if __name__ == "__main__":
    for d in CANDIDATES:
        try:
            tier2_config(d)
        except Exception:
            pass
    with ProcessPoolExecutor(len(CANDIDATES), mp_context=multiprocessing.get_context("fork")) as pool:
        res = dict(zip([d.key for d in CANDIDATES], pool.map(score, CANDIDATES)))
    for k, r in sorted(res.items()):
        print(f"{k:62s} " + ("n/a (not legal / no surrogate)" if r is None else
              f"{r['capacity_rps']:6.2f} req/s {r['tokens_per_s_gpu']:6.1f} tok/s/GPU {r['tokens_per_s_user']:5.1f} tok/s/user "
              f"TPOT {r['tpot_p50_ms']:5.1f} ms decode {r['decode_tokens_per_s_gpu']:6.1f}/GPU ({r['bottleneck']})"), flush=True)
    cmv = cost_model_version()
    (HERE / f"result-{cmv[:12]}.json").write_text(json.dumps(
        {"experiment": "E0063", "cost_model_version": cmv, "source_identity": source_identity(), "results": res}, indent=1))
