"""Ray resource selection for the opt-in, single-visible-device Ascend entry."""
import os

import ray


def on_ascend():
    return os.environ.get("SLIME_ASCEND_950") == "1"


def resource_name():
    return "NPU" if on_ascend() else "GPU"


def actor_resources(amount):
    if on_ascend():
        return {"num_gpus": 0, "resources": {"NPU": amount}}
    return {"num_gpus": amount}


def assigned_id():
    if on_ascend():
        ids = ray.get_runtime_context().get_accelerator_ids()["NPU"]
        (assigned,) = ids
        return int(assigned)
    return ray.get_gpu_ids()[0]


def ascend_local_id(assigned):
    visible = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
    if len(visible) != 1 or assigned not in (0, int(visible[0])):
        raise ValueError(f"Expected one visible NPU matching Ray id {assigned}, got {visible}")
    return 0
