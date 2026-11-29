"""E0073 (Phase 6): HBM capacity as the decode-batch limit (ANALYTIC).

E0068: 16 decode requests per GPU gives +53..+66 % decode tok/s/GPU (graph
bound) but H200 cannot hold it at 8K (EP16: 176 requests per instance).
Per decode layout (TP4; EP16 / 32 / 64) and per-GPU HBM capacity (x1, x1.5,
x2 of the datasheet; H200 141 GB, B300 per validation/hardware.py), the
largest per-GPU batch whose KV at context 9216 plus the peak round workspace
(exported round graph at that batch, the SIM-DEFECT-4 quantity) fits, using
validation.capacity (utilisation 0.9).

    ./ie.sh experiments/E0073_hbm_capacity/run.py
"""
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from adapters import tier1
from adapters.cost_model import cost_model_version
from adapters.engines import source_identity
from validation.capacity import SPECS, Layout, evaluate

HERE = Path(__file__).parent
CONTEXT = 9216
PER_GPU = (8, 16, 32)
EPS = (16, 32, 64)
SCALES = (1.0, 1.5, 2.0)


def workspace_gb(args):
    hw, ep, per_gpu = args
    t = tier1._template(hw, 4, ep, "d", None, pp=1)
    batch = [{"q_len": 1, "kv_len": CONTEXT, "lm_head_len": 1}] * (per_gpu * ep)
    try:
        return max(t.export(batch, list(range(len(batch))), details=False)["workspace"].values()) / 1e9
    except ValueError:            # bridge refuses: state + weights exceed this GPU's HBM
        return None


def main():
    jobs = [(hw, ep, n) for hw in ("h200", "b300") for ep in EPS for n in PER_GPU]
    with ProcessPoolExecutor(len(jobs), mp_context=multiprocessing.get_context("fork")) as pool:
        ws = dict(zip(jobs, pool.map(workspace_gb, jobs)))
    out = {}
    for hw in ("h200", "b300"):
        cap0 = SPECS[hw].facts["hbm_capacity_gb"].value
        print(f"{hw} (datasheet {cap0:g} GB): max per-GPU decode batch at {CONTEXT} tokens incl. peak workspace")
        for scale in SCALES:
            row = {}
            for ep in EPS:
                fits = []
                for n in PER_GPU:
                    w = ws[hw, ep, n]
                    if w is None and scale == 1.0:
                        continue
                    w = w if w is not None else max(v for (h, e, m), v in ws.items() if h == hw and e == ep and v) * n / 8
                    r = evaluate(Layout(hw, ep, 4), contexts=(CONTEXT,), capacity_gb=cap0 * scale, reserve_gb=w)
                    if r.max_requests and r.max_requests[CONTEXT] >= n * ep:
                        fits.append(n)
                row[f"EP{ep}"] = max(fits) if fits else 0
            out[f"{hw} x{scale:g}"] = {"capacity_gb": cap0 * scale, "max_per_gpu_batch": row}
            print(f"  HBM x{scale:<3g} ({cap0 * scale:5.0f} GB): " + "  ".join(f"{k} {v:2d}" for k, v in row.items()), flush=True)
    cmv = cost_model_version()
    (HERE / f"result-{cmv[:12]}.json").write_text(json.dumps(
        {"experiment": "E0073", "evidence": "ANALYTIC (static capacity + exported workspace)", "cost_model_version": cmv,
         "source_identity": source_identity(), "context": CONTEXT,
         "workspace_gb": {f"{h} EP{e} {n}/GPU": v for (h, e, n), v in ws.items()}, "results": out}, indent=1))


if __name__ == "__main__":
    main()
