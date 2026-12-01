"""Hypothetical hardware scenarios for the outlook studies (outlook/, D31).

Tier-3 only. A scenario never changes the cost model or the engine:

- Unlimited HBM capacity: each instance's scheduler device memory is scaled
  by MEMORY_SCALE and the legality check skips weights / KV capacity (round
  times do not depend on memory capacity: Tier-3 prices a round alone).
- Faster resources by time dilation (as E0070): the bridge only derates
  (efficiency in (0, 1]), so speed multipliers m (>= 1) are simulated as
  efficiency m / D with every time D = max(m) times longer: round graphs
  derated, P/D handoff links at bandwidth x (m_network / D) and latency x D,
  probe duration, SLO and the absolute stability threshold x D. Results
  convert back: rates and throughput x D, latencies / D. Exact for
  bandwidth and FLOP terms; fixed latencies inside round graphs (link alpha)
  stay undilated, i.e. D x too light in true time (CAVEAT, small for these
  rounds; kernel overhead is 0 at peak).
- Interconnect split (scale-up / scale-out, D31 amendment): "network" scales
  every GPU-to-GPU link (the bridge's derate); "scale_up" scales NVLink (and
  the bridges of a larger domain), "scale_out" scales InfiniBand and the
  GPU-to-NIC PCIe path plus the P/D handoff links; they are applied by the
  scenario worker (adapters/hypothetical_worker.py) on the built hardware
  graph. "domain" (GPUs per NVLink domain, H200 = 8) joins the NVSwitches of
  consecutive nodes by bridges, so GPU traffic inside the domain is routed
  over NVLink (RoofLang routes by least sum of 1 / bandwidth).
"""
from __future__ import annotations

from dataclasses import dataclass

MEMORY_SCALE = 1000          # x device memory: capacity never binds
EXTRA_DECODE_BATCHES = (1024, 2048)
RESOURCES = ("compute", "memory", "network")
FABRICS = ("scale_up", "scale_out")


@dataclass(frozen=True)
class Scenario:
    name: str
    unlimited_memory: bool = False
    speed: tuple = ()                    # ((resource, multiplier >= 1), ...)
    dilate: float | None = None          # override D (validation of the dilation)
    domain: int = 8                      # GPUs per NVLink (scale-up) domain
    note: str = ""

    @property
    def split(self) -> bool:
        """Interconnect handled per fabric by the scenario worker."""
        m = dict(self.speed)
        return self.domain != 8 or any(k in m for k in FABRICS)

    def fabric(self) -> dict | None:
        """Scale-up / scale-out bandwidth factors in (0, 1] for the worker (dilated)."""
        if not self.split:
            return None
        m = dict(self.speed)
        return {k: m.get(k, m.get("network", 1.0)) / self.factor for k in FABRICS}

    @property
    def factor(self) -> float:
        return float(self.dilate or max([1.0, *(m for _, m in self.speed)]))

    def efficiency(self) -> dict | None:
        m = dict(self.speed)
        eff = {r: m.get(r, 1.0) / self.factor for r in RESOURCES if not (r == "network" and self.split)}
        eff = {r: v for r, v in eff.items() if v < 1.0}
        if any(v <= 0 or v > 1 for v in eff.values()):
            raise ValueError(f"{self.name}: efficiencies {eff} outside (0, 1]")
        return eff or None


SCENARIOS = {s.name: s for s in (
    Scenario("hbm-capacity", unlimited_memory=True,
             note="HBM capacity unlimited (weights, KV); H200 bandwidths and compute"),
    Scenario("hbm-capacity-bw4", unlimited_memory=True, speed=(("memory", 4.0),),
             note="HBM capacity unlimited and HBM bandwidth x4; H200 compute and network"),
    Scenario("hbm-capacity-bw4-compute2", unlimited_memory=True, speed=(("memory", 4.0), ("compute", 2.0)),
             note="as hbm-capacity-bw4, plus compute x2"),
    Scenario("hbm-capacity-bw4-network2", unlimited_memory=True, speed=(("memory", 4.0), ("network", 2.0)),
             note="as hbm-capacity-bw4, plus network (NVLink, NIC, P/D links) x2"),
    Scenario("compute2", speed=(("compute", 2.0),), note="H200 with compute x2"),
    Scenario("hbm-bw2", speed=(("memory", 2.0),), note="H200 with HBM bandwidth x2 (capacity as H200)"),
    Scenario("network2", speed=(("network", 2.0),), note="H200 with network (NVLink, NIC, P/D links) x2"),
    Scenario("scaleup2", speed=(("scale_up", 2.0),), note="H200 with NVLink (scale-up) bandwidth x2"),
    Scenario("scaleout2", speed=(("scale_out", 2.0),), note="H200 with IB + GPU-NIC PCIe (scale-out) bandwidth x2"),
    Scenario("domain16", domain=16, note="H200 with 16-GPU NVLink domains"),
    Scenario("domain32", domain=32, note="H200 with 32-GPU NVLink domains"),
    Scenario("domain64", domain=64, note="H200 with 64-GPU NVLink domains"),
    Scenario("dilate2-check", dilate=2.0,
             note="validation: everything 2x slower in dilated time = H200 exactly"),
)}


def get(name: str | None) -> Scenario | None:
    if name is None:
        return None
    if name not in SCENARIOS:
        raise KeyError(f"unknown scenario {name!r}; known: {sorted(SCENARIOS)}")
    return SCENARIOS[name]


def apply_system(cfg: dict, sc: Scenario) -> dict:
    """Scheduler memory and P/D handoff links of a Tier-3 config (in place)."""
    system = cfg["system"]
    inner = system.get("inner", system)
    if sc.unlimited_memory:
        for side in ("prefill_instances", "decode_instances"):
            for leaf in inner[side]:
                leaf["scheduler"]["device_mem"] = int(leaf["scheduler"]["device_mem"] * MEMORY_SCALE)
    d = sc.factor
    if d != 1.0:
        m = dict(sc.speed)
        net = m.get("scale_out", m.get("network", 1.0)) / d
        for link in inner.get("kv_topology", {}).get("links", []):
            link["bandwidth"] = link["bandwidth"] * net
            link["latency"] = link["latency"] * d
    return cfg
