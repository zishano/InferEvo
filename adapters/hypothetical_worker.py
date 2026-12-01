"""Rooflang worker with unlimited HBM capacity (hypothetical scenarios,
adapters.hypothetical, D31). Scales every memory capacity the Kimi shared
template builds by CAPACITY_SCALE, then runs the unchanged worker. Timing
does not depend on capacity: only the template's OOM checks (resident
weights, persistent state + workspace) stop binding. Not on the cost-model
path; the Tier-3 cache of such runs is kept apart (tier3_config).
"""
import runpy
import sys
from pathlib import Path

CAPACITY_SCALE = 1000

SCRIPTS = Path(__file__).resolve().parents[1] / "engines" / "simthesizer" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from rooflang_bridge import kimi_k3_shared  # noqa: E402

_hardware = kimi_k3_shared._hardware


def _unlimited(config):
    hw, gpus, memories, info = _hardware(config)
    for m in (memories.values() if isinstance(memories, dict) else memories):
        m.capacity_gb = m.capacity_gb * CAPACITY_SCALE
    return hw, gpus, memories, info


kimi_k3_shared._hardware = _unlimited
sys.argv = [str(SCRIPTS / "rooflang_worker.py"), *sys.argv[1:]]
runpy.run_path(str(SCRIPTS / "rooflang_worker.py"), run_name="__main__")
