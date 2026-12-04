"""Run the original Slime entry point on a Ray cluster owned by this process."""
import os
from pathlib import Path
import runpy
import sys

import ray


if __name__ == "__main__":
    source = Path(__file__).resolve().parents[2]
    # The driver and Ray workers need the same checkout and public Megatron fork.
    sys.path.insert(0, str(source))
    os.environ.pop("RAY_ADDRESS", None)
    ray.init(address="local", include_dashboard=False)
    try:
        resources = ray.cluster_resources()
        if resources.get("NPU") != 1 or resources.get("GPU", 0):
            raise RuntimeError(f"Expected one NPU in the assigned container, got {resources}")
        entry = str(source / "train.py")
        sys.argv[0] = entry
        runpy.run_path(entry, run_name="__main__")
    finally:
        ray.shutdown()
