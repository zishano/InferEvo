"""O008: the analytic model behind the interactive explorer (explorer.html),
fitted to Tier-3 engine rounds, and its check against Tier-3 system
results. Writes model.json (embedded into the page by build.py).

Data: rounds.json (generate.py: 9 hardware variants, NVLink domain 8),
rounds_fabric.json (generate_fabric.py: scale-up / scale-out speeds and
NVLink domains 8-64, three prefill layouts) and the 16 H200 rounds of O007.

Hardware multipliers x (relative to H200): compute, HBM bandwidth (hbm_bw),
scale-up = NVLink bandwidth (su), scale-out = InfiniBand + GPU-NIC PCIe
bandwidth (so), HBM capacity (hbm_cap); domain = GPUs per NVLink domain
(H200 8; 16 / 32 / 64 join consecutive nodes, adapters.hypothetical).

Decode round of n requests at context c on a TP4 x EP g instance, NVLink
domain D, k = (g, min(D, g)):
  compute  C = (n / g) (k0 + k1 c) / x_c
  HBM      H = h_g (a_e f(n) + a_o g + n (b0 + b1 c)) / g / x_h,
             f(n) = 1 - (1 - 16/896)^n   (experts touched by the batch)
  scale-up U = (n / g) u_k / x_su,  scale-out O = (n / g) o_k / x_so
  round    = (C^p + H^p + U^p + O^p)^(1/p)
Shapes from the operator graphs (O007); coefficients fitted jointly to the
engine rounds (Levenberg-Marquardt, relative error): effective values that
include contention. Explorer overlap knob: p' = p / (1 - overlap).
Prefill (8192-token prompt on a 16-GPU instance, layout L in PP4 x EP4,
PP2 x EP8, PP1 x EP16, domain 8 or >= 16): round = (A^q/x_c^q + B^q/x_h^q +
U^q/x_su^q + O^q/x_so^q)^(1/q) per (L, domain), shared q; slowest stage =
the layout's stage fraction x round; attention core (2.9 %, compute) grows
with the prompt.
System (128 GPUs, deployable discrete P:D: P prefill instances of 16 GPUs +
decode instances of g = 16 / 32 / 64 GPUs; best prefill layout, P and g):
capacity = kappa x min(P x prefill rate, D x decode rate), decode at the
largest batch within the TPOT SLO and HBM capacity; kappa calibrates the
H200 optimum to its Tier-3 capacity (21.20 req/s, D30).

    python outlook/O008_explorer/fit.py      (numpy only)
"""
import glob
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
MEM = {16: 118785247712, 32: 73583495648, 64: 50982619616}          # decode weights per device (describe())
KV_TOKEN, STATE = 27648, 113614848                                   # bytes per device
DEVICE = 150109880320                                               # H200 device memory (preset, label 141 GB)
USABLE = 0.9 * DEVICE                                                # scheduler: weights + KV / state
WORKSPACE = 464.4e6                                                  # decode activation arena per request x 1/EP
                                                                      # (KimiTemplate.export, linear in n, O011)
TOPK, EXPERTS = 16, 896
KEYS = [(16, 8), (16, 16), (32, 8), (32, 16), (32, 32), (64, 8), (64, 16), (64, 32), (64, 64)]
LAYOUTS = ["4x4", "8x2", "16x1"]                                      # prefill EP x PP on 16 GPUs
BASE = ["k0", "k1", "ae", "ao", "b0", "b1", "h16", "h64", "p"]
DEC = BASE + [f"u{g}_{d}" for g, d in KEYS] + [f"o{g}_{d}" for g, d in KEYS]


def f(n):
    return 1 - (1 - TOPK / EXPERTS) ** n


def lm(fun, q, lo, hi, iters=500):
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


def key(g, dom):
    return (int(g), int(min(dom, g)))


def decode_parts(d, n, c, g, dom, x):
    comp = n / g * (d["k0"] + d["k1"] * c) / x["compute"]
    hs = d["h16"] if g == 16 else d["h64"] if g == 64 else 1.0
    hbm = hs * (d["ae"] * f(n) + d["ao"] * g + n * (d["b0"] + d["b1"] * c)) / g / x["hbm_bw"]
    k = "%d_%d" % key(g, dom)
    return comp, hbm, n / g * d["u" + k] / x["su"], n / g * d["o" + k] / x["so"]


def decode_round(d, n, c, g, dom, x, overlap=0.0):
    p = d["p"] / max(1e-6, 1 - overlap)
    return sum(v ** p for v in decode_parts(d, n, c, g, dom, x)) ** (1 / p)


def xof(speed):
    """Engine speed dict (compute / memory / network / scale_up / scale_out) -> model multipliers."""
    net = speed.get("network", 1.0)
    return {"compute": speed.get("compute", 1.0), "hbm_bw": speed.get("memory", 1.0),
            "su": speed.get("scale_up", net), "so": speed.get("scale_out", net)}


def fit_decode(rows):
    def pred(q):
        d = dict(zip(DEC, q))
        return np.array([decode_round(d, r["batch"], r["context"], r["ep"], r.get("domain", 8), xof(r["speed"]))
                         for r in rows])
    y = np.array([r["round_s"] for r in rows])
    q0 = [9.8e-5, 2e-9, 0.165, 0.0095, 3.8e-4, 2.4e-8, 1.07, 0.92, 1.27] + [7e-4] * len(KEYS) + [7e-4] * len(KEYS)
    lo = np.array([1e-12] * 6 + [0.3, 0.3, 1.0] + [1e-9] * (2 * len(KEYS)))
    hi = np.array([np.inf] * 6 + [3.0, 3.0, 8.0] + [np.inf] * (2 * len(KEYS)))
    q = lm(lambda q: pred(q) / y - 1, q0, lo, hi)
    e = pred(q) / y - 1
    return dict(zip(DEC, map(float, q))), {"rounds": len(y), "max": float(np.max(np.abs(e))),
                                           "p90": float(np.percentile(np.abs(e), 90)),
                                           "median": float(np.median(np.abs(e)))}


def prefill_round(pf, layout, dom, x, isl=8192):
    k = pf["parts"]["%s_%d" % (layout, 16 if dom >= 16 else 8)]
    q = pf["q"]
    a = k["A"] / x["compute"]
    base = (a ** q + (k["B"] / x["hbm_bw"]) ** q + (k["U"] / x["su"]) ** q + (k["O"] / x["so"]) ** q) ** (1 / q)
    return base + a * pf["attention_share"] * (isl / pf["tokens"] - 1)


def fit_prefill(rows):
    combos = sorted({("%dx%d" % (r["ep"], r["pp"]), 16 if r.get("domain", 8) >= 16 else 8) for r in rows})
    names = [f"{c[0]}_{c[1]}" for c in combos]

    def unpack(q):
        return {"q": q[-1], "attention_share": 0.029, "tokens": 8192,
                "parts": {nm: dict(zip("ABUO", q[4 * i:4 * i + 4])) for i, nm in enumerate(names)}}

    def pred(q):
        pf = unpack(q)
        return np.array([prefill_round(pf, "%dx%d" % (r["ep"], r["pp"]), r.get("domain", 8), xof(r["speed"]))
                         for r in rows])
    y = np.array([r["round_s"] for r in rows])
    q0 = [0.45, 0.15, 0.25, 0.05] * len(names) + [1.3]
    lo = np.array([1e-6] * (4 * len(names)) + [1.0])
    hi = np.array([20.0] * (4 * len(names)) + [8.0])
    q = lm(lambda q: pred(q) / y - 1, q0, lo, hi)
    e = pred(q) / y - 1
    pf = unpack(q)
    pf["parts"] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in pf["parts"].items()}
    pf["q"] = float(pf["q"])
    return pf, {"rounds": len(y), "max": float(np.max(np.abs(e))), "median": float(np.median(np.abs(e)))}


def X(**kw):
    x = {"compute": 1.0, "hbm_bw": 1.0, "su": 1.0, "so": 1.0, "hbm_cap": 1.0, "domain": 8}
    if "network" in kw:
        kw = dict(kw, su=kw.get("su", kw["network"]), so=kw.get("so", kw["network"]))
        kw.pop("network")
    x.update(kw)
    return x


def mem_ok(n, c, cmax, g, cap):
    """Scheduler (weights + KV at the mean context <= 0.9 x memory) and worker
    (weights + KV at the longest context + activation arena <= memory) checks."""
    sched = MEM[g] + n / (g / 4) * (STATE + c * KV_TOKEN) <= USABLE * cap
    worker = MEM[g] + n / (g / 4) * (STATE + cmax * KV_TOKEN) + n * WORKSPACE / g <= DEVICE * cap
    return sched and worker


def decode_at(d, c, g, x, tpot=0.05, nmax=1 << 15, cmax=None):
    cmax = cmax or c
    lo, hi = 0, nmax
    while lo < hi:
        mid = (lo + hi + 1) // 2
        ok = (decode_round(d, mid, c, g, x["domain"], x) <= tpot and mem_ok(mid, c, cmax, g, x["hbm_cap"]))
        lo, hi = (mid, hi) if ok else (lo, mid - 1)
    return (lo, float(decode_round(d, lo, c, g, x["domain"], x))) if lo else (0, None)


def capacity(model, x, isl=8192, osl=1024, kappa=None, eps=(16, 32, 64), prefill=range(1, 8), layouts=LAYOUTS,
             batches=None):
    d, pf = model["decode"], model["prefill"]
    kap = model.get("kappa", 1.0) if kappa is None else kappa
    c = isl + osl / 2
    rates = {L: 16 / (prefill_round(pf, L, x["domain"], x, isl) * model["stage_fraction"][L] * 16 * isl / 8192)
             for L in layouts}
    L = max(rates, key=rates.get)
    best = (0.0, None)
    for g in eps:
        n, t = decode_at(d, c, g, x, nmax=(batches or {}).get(g, 1 << 15), cmax=isl + osl)
        if not n:
            continue
        d_rate = n / t / osl
        for pi in prefill:
            k = (128 - 16 * pi) // g
            if k < 1 or (128 - 16 * pi) % g:
                continue
            cap = kap * min(pi * rates[L], k * d_rate)
            if cap > best[0]:
                best = (cap, {"P": pi, "prefill": L, "D": k, "ep": g, "batch": n, "tpot_ms": round(t * 1e3, 1),
                              "bound": "prefill" if pi * rates[L] < k * d_rate else "decode"})
    return best


def main():
    old = json.loads((HERE / "rounds.json").read_text())["rounds"]
    new = json.loads((HERE / "rounds_fabric.json").read_text())
    o007 = json.loads(Path(sorted(glob.glob(str(ROOT / "outlook/O007_resource_map/result-*.json")))[-1]).read_text())["points"]
    dec = ([dict(r, domain=8) for r in old if r["side"] == "decode"] + [r for r in new["rounds"] if r["side"] == "decode"]
           + [{"batch": p["batch"], "context": p["context"], "ep": p["ep"], "domain": 8, "speed": {}, "round_s": p["round_s"]}
              for p in o007])
    pre = ([dict(r, ep=4, pp=4, domain=8) for r in old if r["side"] == "prefill"]
           + [r for r in new["rounds"] if r["side"] == "prefill"])
    d, derr = fit_decode(dec)
    pf, perr = fit_prefill(pre)
    model = {"decode": d, "prefill": pf, "stage_fraction": new["prefill_stage_fraction"]}
    model["kappa"] = 21.2012 / capacity(model, X(), kappa=1.0)[0]
    sims = [("H200 最优解（D30，标定点）", X(), 21.20, {}),
            ("HBM 容量不受限（O002 搜索）", X(hbm_cap=1000), 21.12, {}),
            ("HBM 带宽 ×4 + 容量不受限（O003 搜索）", X(hbm_cap=1000, hbm_bw=4), 28.41, {}),
            ("…同上 + 算力 ×2（O005，EP16 b128，P4–6）", X(hbm_cap=1000, hbm_bw=4, compute=2), 32.91,
             {"eps": (16,), "prefill": (4, 5, 6), "batches": {16: 128}, "layouts": ["4x4"]}),
            ("…同上 + 互联 ×2（O005，EP16 b128，P4–6）", X(hbm_cap=1000, hbm_bw=4, network=2), 34.75,
             {"eps": (16,), "prefill": (4, 5, 6), "batches": {16: 128}, "layouts": ["4x4"]})]
    p4 = {"eps": (32, 64), "prefill": (4,), "batches": {32: 1024, 64: 2048}, "layouts": ["4x4"]}
    sims += [("H200 + 算力 ×2（O009，P4）", X(compute=2), 25.54, p4),
             ("H200 + HBM 带宽 ×2（O009，P4）", X(hbm_bw=2), 22.95, p4),
             ("H200 + 互联 ×2（O009，P4）", X(network=2), 24.59, p4)]
    o010 = sorted(glob.glob(str(ROOT / "outlook/O010_interconnect_split/result-*.json")))
    if o010:
        res = json.loads(Path(o010[-1]).read_text())["results"]
        for name, sc, x in [("scale-up ×2", "scaleup2", X(su=2)), ("scale-out ×2", "scaleout2", X(so=2)),
                            ("NVLink 域 16 卡", "domain16", X(domain=16)), ("NVLink 域 32 卡", "domain32", X(domain=32)),
                            ("NVLink 域 64 卡", "domain64", X(domain=64))]:
            sim = max(r["capacity_rps"] for r in res[sc].values())
            sims.append((f"H200 + {name}（O010，P4）", x, sim,
                         {"eps": (32, 64), "prefill": (4,), "batches": {32: 1024, 64: 2048}, "layouts": ["4x4", "16x1"]}))
    o011 = sorted(glob.glob(str(ROOT / "outlook/O011_domain_rebalance/result-*.json")))
    if o011:
        res = json.loads(Path(o011[-1]).read_text())["results"]
        for k, x, b in [("h200 b1024", X(), 1024), ("domain32 b1024", X(domain=32), 1024), ("domain32 b1200", X(domain=32), 1200)]:
            if k in res:
                label = ("H200" if k.startswith("h200") else "NVLink 域 32 卡") + f" · P6 + D1×EP32 b{b}（O011）"
                sims.append((label, x, res[k]["capacity_rps"],
                             {"eps": (32,), "prefill": (6,), "batches": {32: b}, "layouts": ["4x4"]}))
    table = []
    for name, x, sim, kw in sims:
        cap, info = capacity(model, x, **kw)
        table.append({"scenario": name, "x": x, "sim_rps": sim, "model_rps": cap, "constrained": bool(kw), "model_point": info})
        print(f"{name:44s} Tier-3 {sim:6.2f}  model {cap:6.2f}  ({cap / sim - 1:+.1%})  {info}")
    print("decode fit", {k: (f"{v:.1%}" if isinstance(v, float) else v) for k, v in derr.items()})
    print("prefill fit", {k: (f"{v:.1%}" if isinstance(v, float) else v) for k, v in perr.items()})
    print("decode u/o (us per token-GPU):", {k: round(d["u" + k] * 1e6, 1) for k in ["%d_%d" % kk for kk in KEYS]},
          {k: round(d["o" + k] * 1e6, 1) for k in ["%d_%d" % kk for kk in KEYS]})
    print("prefill parts (ms):", {k: {kk: round(vv * 1e3) for kk, vv in v.items()} for k, v in pf["parts"].items()},
          "q", round(pf["q"], 3), "kappa", round(model["kappa"], 4))
    out = {**model, "fit_error": {"decode": derr, "prefill": perr}, "validation": table,
           "memory": {"weights": MEM, "kv_token": KV_TOKEN, "state": STATE, "usable": USABLE, "device": DEVICE,
                      "workspace": WORKSPACE},
           "topk": TOPK, "experts": EXPERTS, "keys": KEYS, "layouts": LAYOUTS}
    (HERE / "model.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
