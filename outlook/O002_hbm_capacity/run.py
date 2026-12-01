"""O002: H200 with unlimited HBM capacity (weights and KV never bind; HBM
bandwidth, compute and network as H200). Tier-3 Pareto search, 56
evaluations, 128 GPUs, 8K/1K, D30 capacity; decode batches up to 2048 per
instance. Scenario "hbm-capacity" (adapters.hypothetical, D31).

    ./ie.sh outlook/O002_hbm_capacity/run.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import search  # noqa: E402  (outlook/search.py)

if __name__ == "__main__":
    search.run(HERE, "hbm-capacity")
