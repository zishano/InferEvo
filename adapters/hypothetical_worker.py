"""Rooflang worker for hypothetical hardware (adapters.hypothetical, D31).
Not on the cost-model path: it edits the hardware graph the unchanged Kimi
shared template builds, then runs the unchanged worker.

    hypothetical_worker.py                      unlimited HBM capacity (legacy form)
    hypothetical_worker.py [--capacity unlimited|h200] [--scale-up F]
                           [--scale-out F] [--domain N]

- capacity unlimited: every memory capacity x CAPACITY_SCALE (only the
  template's OOM checks stop binding; timing does not depend on capacity).
- scale-up F (0, 1]: NVLink edges and domain bridges at F x bandwidth.
- scale-out F (0, 1]: InfiniBand and PCIe edges (GPU -> NIC path) at F x.
- domain N (multiple of 8): the NVSwitches of each group of N / 8
  consecutive nodes are joined by bridges in the topology (tier3_config);
  collectives inside a group use the intra-node (NVLink) aggregate bandwidth.
Aggregate (collective) bandwidths scale with the fabric they use. Latencies
are unchanged. The Tier-3 cache of such runs is kept apart (tier3_config).
"""
import argparse
import re
import runpy
import sys
from pathlib import Path

CAPACITY_SCALE = 1000
SCALE_UP_EDGES, SCALE_OUT_EDGES = {"nvlink", "bridge"}, {"infiniband", "pcie"}

SCRIPTS = Path(__file__).resolve().parents[1] / "engines" / "simthesizer" / "scripts"


def _node(device):
    m = re.search(r"/n(\d+)-", device.name)
    return int(m.group(1)) if m else None


def patch(capacity="unlimited", scale_up=1.0, scale_out=1.0, domain=8):
    """Wrap kimi_k3_shared._hardware with the scenario's hardware edits."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    from rooflang_bridge import kimi_k3_shared
    base = getattr(kimi_k3_shared, "_hypothetical_base", kimi_k3_shared._hardware)
    nodes_per_domain = max(1, domain // 8)

    def hardware(config):
        hw, gpus, memories, info = base(config)
        if capacity == "unlimited":
            for m in (memories.values() if isinstance(memories, dict) else memories):
                m.capacity_gb = m.capacity_gb * CAPACITY_SCALE
        if scale_up != 1.0 or scale_out != 1.0:
            for _, _, data in hw._graph.edges(data=True):
                for edge in data["fabrics"]:
                    f = scale_up if edge.name in SCALE_UP_EDGES else scale_out if edge.name in SCALE_OUT_EDGES else 1.0
                    edge.src_to_dst_bandwidth_gbs *= f
                    edge.dst_to_src_bandwidth_gbs *= f
        if scale_up != 1.0 or scale_out != 1.0 or nodes_per_domain > 1:
            aggregate = hw.find_aggregate_bandwidth
            by_node = {}
            for g in gpus:
                by_node.setdefault(_node(g), []).append(g)
            pair = next((v[:2] for v in by_node.values() if len(v) >= 2), None)
            intra = aggregate(pair) if pair else None           # NVLink rate (already scale_up-free)

            def find_aggregate_bandwidth(devices, _aggregate=aggregate):
                nodes = {_node(d) for d in devices}
                if len(nodes) <= 1:
                    return _aggregate(devices) * scale_up
                if intra and None not in nodes and len({n // nodes_per_domain for n in nodes}) == 1:
                    return intra * scale_up                    # one NVLink domain: intra-node rate
                return _aggregate(devices) * scale_out
            hw.find_aggregate_bandwidth = find_aggregate_bandwidth
        hw._clear_lookup_caches()
        return hw, gpus, memories, info

    kimi_k3_shared._hypothetical_base = base
    kimi_k3_shared._hardware = hardware
    return kimi_k3_shared


def main(argv):
    a = argparse.ArgumentParser()
    a.add_argument("--capacity", choices=["unlimited", "h200"], default="unlimited")
    a.add_argument("--scale-up", type=float, default=1.0)
    a.add_argument("--scale-out", type=float, default=1.0)
    a.add_argument("--domain", type=int, default=8)
    args, rest = a.parse_known_args(argv)
    patch(args.capacity, args.scale_up, args.scale_out, args.domain)
    sys.argv = [str(SCRIPTS / "rooflang_worker.py"), *rest]
    runpy.run_path(str(SCRIPTS / "rooflang_worker.py"), run_name="__main__")


if __name__ == "__main__":
    main(sys.argv[1:])
