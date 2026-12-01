"""O008: the analytic model behind the interactive explorer (explorer.html),
fitted to Tier-3 engine rounds, and its check against Tier-3 system
results. Writes model.json (embedded into the page by build.py).

Data: rounds.json (generate.py: 9 hardware variants x decode EP16/32/64 x
n 64..2048 x context 8704 / 32768, and the optimum's 8192-token prefill
round) plus the 16 H200 rounds of O007 (n to 8192, context to 128K).

Decode round of n requests at context c on a TP4 x EP g instance, hardware
speed multipliers x (compute, HBM bandwidth, network):
  compute  C = (n / g) (k0 + k1 c) / x_c
  HBM      H = h_g (a_e f(n) + a_o g + n (b0 + b1 c)) / g / x_h,
             f(n) = 1 - (1 - 16/896)^n   (experts touched by the batch)
  network  N = (n / g) N_g / x_n
  round    = (C^p + H^p + N^p)^(1/p)       p ~ 1.26: mostly serial
The shapes come from the operator graphs (O007); all coefficients are fitted
jointly to the engine rounds (Levenberg-Marquardt, relative error), so C, H,
N are effective (they include contention) rather than bare loads.
Overlap knob of the explorer: p' = p / (1 - overlap) (overlap 1 = max).
Memory per GPU = W_g + n / (g / 4) (state + c x KV per token).
Prefill (8192-token round, PP4 x EP4, 16 GPUs): round =
  (A^q / x_c^q + B^q / x_h^q + D^q / x_n^q)^(1/q), fitted to the 9 variants;
slowest stage = 0.258 x round; attention core (2.9 %, compute) grows with
the prompt. System (128 GPUs, discrete P:D as deployable: P prefill instances of 16
GPUs + decode instances of g = 16 / 32 / 64 GPUs): capacity = kappa x
min(P x prefill rate, D x decode rate), best P and g, decode at the largest
batch within the TPOT SLO and HBM capacity; kappa calibrates the H200
optimum to its Tier-3 capacity (21.20 req/s, D30). A continuous P:D
(O008 first draft) overstated gains: the ideal split is often not
deployable (O009).

    ./ie.sh outlook/O008_explorer/fit.py
"""
import glob
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
MEM = {16: 118785247712, 32: 73583495648, 64: 50982619616}          # weights per device (describe())
KV_TOKEN, STATE = 27648, 113614848                                   # bytes per device
USABLE = 135.098892288e9                                             # 0.9 x H200 device memory (scheduler)
TOPK, EXPERTS = 16, 896
PREFILL = {"stage_fraction": 0.258, "gpus": 16, "tokens": 8192, "attention_share": 0.029}
DEC = "k0 k1 ae ao b0 b1 n16 n32 n64 h16 h64 p".split()


def f(n):
    return 1 - (1 - TOPK / EXPERTS) ** n


def lm(fun, q, lo, hi, iters=400):
    """Levenberg-Marquardt with box clipping (numpy only)."""
    q, lam = np.array(q, float), 1e-3
    r = fun(q)
    cost = r @ r
    for _ in range(iters):
        J = np.empty((len(r), len(q)))
        for j in range(len(q)):
            h = 1e-6 * max(abs(q[j]), 1e-12)
            dq = q.copy()
            dq[j] += h
            J[:, j] = (fun(dq) - r) / h
        JtJ = J.T @ J
        while True:
            qn = np.clip(q + np.linalg.solve(JtJ + lam * np.diag(np.diag(JtJ)) + 1e-30 * np.eye(len(q)), -J.T @ r), lo, hi)
            rn = fun(qn)
            if rn @ rn < cost:
                q, r, cost, lam = qn, rn, rn @ rn, lam / 3
                break
            lam *= 4
            if lam > 1e12:
                return q
    return q


def decode_parts(d, n, c, g, xc=1.0, xh=1.0, xn=1.0):
    n, c, g = np.asarray(n, float), np.asarray(c, float), np.asarray(g, float)
    comp = n / g * (d["k0"] + d["k1"] * c) / xc
    hs = np.where(g == 16, d["h16"], np.where(g == 64, d["h64"], 1.0))
    hbm = hs * (d["ae"] * f(n) + d["ao"] * g + n * (d["b0"] + d["b1"] * c)) / g / xh
    net = n / g * np.where(g == 16, d["n16"], np.where(g == 64, d["n64"], d["n32"])) / xn
    return comp, hbm, net


def decode_round(d, n, c, g, xc=1.0, xh=1.0, xn=1.0, overlap=0.0):
    comp, hbm, net = decode_parts(d, n, c, g, xc, xh, xn)
    p = d["p"] / max(1e-6, 1 - overlap)
    return (comp ** p + hbm ** p + net ** p) ** (1 / p)


def fit_decode(rounds, o007):
    rows = [r for r in rounds if r["side"] == "decode"] + [
        {"batch": p["batch"], "context": p["context"], "ep": p["ep"], "speed": {}, "round_s": p["round_s"]} for p in o007]
    n, c, g = (np.array([r[k] for r in rows], float) for k in ("batch", "context", "ep"))
    xc, xh, xn = (np.array([r["speed"].get(k, 1) for r in rows], float) for k in ("compute", "memory", "network"))
    y = np.array([r["round_s"] for r in rows])
    # start: the graph-load shapes of O007 (per-token GPU-seconds)
    o = [p for p in o007 if p["knob"] == "batch"]
    q0 = [2.1e-4, 5e-9, 0.4, 2e-4, 5e-4, 1e-8, 8e-4, 8e-4, 9e-4, 1.0, 1.0, 1.3]
    lo = np.array([1e-12] * 9 + [0.3, 0.3, 1.0])
    hi = np.array([np.inf] * 9 + [3.0, 3.0, 8.0])
    pred = lambda q: decode_round(dict(zip(DEC, q)), n, c, g, xc, xh, xn)
    q = lm(lambda q: pred(q) / y - 1, q0, lo, hi)
    e = pred(q) / y - 1
    return dict(zip(DEC, map(float, q))), {"rounds": len(y), "max": float(np.max(np.abs(e))),
                                           "p90": float(np.percentile(np.abs(e), 90)),
                                           "median": float(np.median(np.abs(e)))}


def fit_prefill(rounds):
    rows = [r for r in rounds if r["side"] == "prefill"]
    x = np.array([[r["speed"].get(k, 1) for k in ("compute", "memory", "network")] for r in rows], float)
    y = np.array([r["round_s"] for r in rows])
    pred = lambda q: ((q[0] / x[:, 0]) ** q[3] + (q[1] / x[:, 1]) ** q[3] + (q[2] / x[:, 2]) ** q[3]) ** (1 / q[3])
    q = lm(lambda q: pred(q) / y - 1, [0.45, 0.12, 0.25, 1.2], np.array([1e-6, 1e-6, 1e-6, 1.0]),
           np.array([10, 10, 10, 8.0]))
    e = pred(q) / y - 1
    return {"A": float(q[0]), "B": float(q[1]), "D": float(q[2]), "q": float(q[3]), **PREFILL}, {
        "rounds": len(y), "max": float(np.max(np.abs(e))), "median": float(np.median(np.abs(e)))}


def prefill_gpu_s(pf, isl, xc=1.0, xh=1.0, xn=1.0):
    q = pf["q"]
    rnd = ((pf["A"] / xc) ** q + (pf["B"] / xh) ** q + (pf["D"] / xn) ** q) ** (1 / q)
    rnd += rnd * pf["attention_share"] * (isl / pf["tokens"] - 1) * (pf["A"] / xc) / rnd  # attention grows with the prompt
    return rnd * pf["stage_fraction"] * pf["gpus"] * isl / pf["tokens"]


def best_decode(d, c, osl, xc=1, xh=1, xn=1, cap=1.0, tpot=0.05, eps=(16, 32, 64), overlap=0.0):
    best = None
    for g in eps:
        lo, hi = 1, 1 << 15                        # largest n within the SLO and the HBM capacity
        while lo < hi:
            mid = (lo + hi + 1) // 2
            ok = (decode_round(d, mid, c, g, xc, xh, xn, overlap) <= tpot
                  and MEM[g] + mid / (g / 4) * (STATE + c * KV_TOKEN) <= USABLE * cap)
            lo, hi = (mid, hi) if ok else (lo, mid - 1)
        t = float(decode_round(d, lo, c, g, xc, xh, xn, overlap))
        gs = osl * t * g / lo
        if best is None or gs < best[0]:
            best = (gs, g, lo, t)
    return best


def capacity(model, x, isl=8192, osl=1024, kappa=None, fixed=None):
    d, pf = model["decode"], model["prefill"]
    kap = model.get("kappa", 1.0) if kappa is None else kappa
    xc, xh, xn, cap = x.get("compute", 1), x.get("hbm_bw", 1), x.get("network", 1), x.get("hbm_cap", 1)
    p = prefill_gpu_s(pf, isl, xc, xh, xn)
    if fixed:                                       # fixed decode EP / batch, P:D in 16-GPU instances
        g, n, pis = fixed
        c = isl + osl / 2
        while n > 1 and decode_round(d, n, c, g, xc, xh, xn) > 0.05:
            n -= 1
        d_rate = n / float(decode_round(d, n, c, g, xc, xh, xn)) / osl
        return max(kap * min(pi * 16 / p, (128 - 16 * pi) // g * d_rate) for pi in pis)
    dd = best_decode(d, isl + osl / 2, osl, xc, xh, xn, cap)
    return kap * 128 / (p + dd[0]), dd, p


def decode_at(d, c, g, x, cap, tpot=0.05, overlap=0.0, nmax=1 << 15):
    """Largest batch on an EP g instance within the TPOT SLO and HBM capacity -> (n, round s)."""
    xc, xh, xn = x
    lo, hi = 0, nmax
    while lo < hi:
        mid = (lo + hi + 1) // 2
        ok = (decode_round(d, mid, c, g, xc, xh, xn, overlap) <= tpot
              and MEM[g] + mid / (g / 4) * (STATE + c * KV_TOKEN) <= USABLE * cap)
        lo, hi = (mid, hi) if ok else (lo, mid - 1)
    return (lo, float(decode_round(d, lo, c, g, xc, xh, xn, overlap))) if lo else (0, None)


def capacity_discrete(model, x, isl=8192, osl=1024, kappa=None, eps=(16, 32, 64), prefill=range(1, 8), batches=None):
    """128 GPUs as P prefill instances of 16 GPUs + decode instances of g GPUs
    (same g); capacity = kappa x min(prefill rate, decode rate), best P and g."""
    d, pf = model["decode"], model["prefill"]
    kap = model.get("kappa_discrete", 1.0) if kappa is None else kappa
    xs = (x.get("compute", 1), x.get("hbm_bw", 1), x.get("network", 1))
    c = isl + osl / 2
    p_rate = 16 / prefill_gpu_s(pf, isl, *xs)
    best = (0.0, None)
    for g in eps:
        n, t = decode_at(d, c, g, xs, x.get("hbm_cap", 1), nmax=(batches or {}).get(g, 1 << 15))
        if not n:
            continue
        d_rate = n / t / osl
        for pi in prefill:
            k = (128 - 16 * pi) // g
            if k < 1 or (128 - 16 * pi) % g:
                continue
            cap = kap * min(pi * p_rate, k * d_rate)
            if cap > best[0]:
                best = (cap, {"P": pi, "D": k, "ep": g, "batch": n, "tpot_ms": t * 1e3,
                              "bound": "prefill" if pi * p_rate < k * d_rate else "decode"})
    return best


def main():
    rounds = json.loads((HERE / "rounds.json").read_text())["rounds"]
    o007 = json.loads(Path(sorted(glob.glob(str(ROOT / "outlook/O007_resource_map/result-*.json")))[-1]).read_text())["points"]
    d, derr = fit_decode(rounds, o007)
    pf, perr = fit_prefill(rounds)
    model = {"decode": d, "prefill": pf}
    model["kappa_discrete"] = 21.2012 / capacity_discrete(model, {}, kappa=1.0)[0]
    o009 = {32: 1024, 64: 2048}
    sims = [("H200 最优解（D30，标定点）", {}, 21.20, {}),
            ("HBM 容量不受限（O002 搜索）", {"hbm_cap": 1000}, 21.12, {}),
            ("HBM 带宽 ×4 + 容量不受限（O003 搜索）", {"hbm_cap": 1000, "hbm_bw": 4}, 28.41, {}),
            ("…同上 + 算力 ×2（O005，EP16 b128，P4–6）", {"hbm_cap": 1000, "hbm_bw": 4, "compute": 2}, 32.91,
             {"eps": (16,), "prefill": (4, 5, 6), "batches": {16: 128}}),
            ("…同上 + 互联 ×2（O005，EP16 b128，P4–6）", {"hbm_cap": 1000, "hbm_bw": 4, "network": 2}, 34.75,
             {"eps": (16,), "prefill": (4, 5, 6), "batches": {16: 128}}),
            ("H200 + 算力 ×2（O009，P4）", {"compute": 2}, 25.54, {"eps": (32, 64), "prefill": (4,), "batches": o009}),
            ("H200 + HBM 带宽 ×2（O009，P4）", {"hbm_bw": 2}, 22.95, {"eps": (32, 64), "prefill": (4,), "batches": o009}),
            ("H200 + 互联 ×2（O009，P4）", {"network": 2}, 24.59, {"eps": (32, 64), "prefill": (4,), "batches": o009})]
    table = []
    for name, x, sim, kw in sims:
        cap, info = capacity_discrete(model, x, **kw)
        table.append({"scenario": name, "x": x, "sim_rps": sim, "model_rps": cap, "constrained": bool(kw), "model_point": info})
        print(f"{name:44s} Tier-3 {sim:6.2f}  model {cap:6.2f}  ({cap / sim - 1:+.1%})  {info}")
    print("decode fit", {k: (f"{v:.1%}" if isinstance(v, float) else v) for k, v in derr.items()})
    print("prefill fit", {k: (f"{v:.1%}" if isinstance(v, float) else v) for k, v in perr.items()}, pf)
    print("decode params", {k: round(v, 9) for k, v in d.items()}, "kappa_discrete", round(model["kappa_discrete"], 4))
    out = {**model, "fit_error": {"decode": derr, "prefill": perr}, "validation": table,
           "memory": {"weights": MEM, "kv_token": KV_TOKEN, "state": STATE, "usable": USABLE},
           "topk": TOPK, "experts": EXPERTS,
           "decode_ranges": {"batch": [64, 8192], "context": [2048, 131072], "speed": [1, 4]}}
    (HERE / "model.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
