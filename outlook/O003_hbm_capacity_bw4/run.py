"""O003: H200 with unlimited HBM capacity and 4x HBM bandwidth (compute and
network as H200; time dilation 4, D31). Tier-3 Pareto search, 56
evaluations, 128 GPUs, 8K/1K, D30 capacity; decode batches up to 2048 per
instance. Scenario "hbm-capacity-bw4" (adapters.hypothetical).

    ./ie.sh outlook/O003_hbm_capacity_bw4/run.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import search  # noqa: E402  (outlook/search.py)

if __name__ == "__main__":
    search.run(HERE, "hbm-capacity-bw4")
