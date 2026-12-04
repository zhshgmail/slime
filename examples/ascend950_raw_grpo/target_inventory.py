"""Identify native providers and the allocator DSO in the active target environment."""
import hashlib
import importlib.metadata as meta
import importlib.util
import json
import os
from pathlib import Path
import sys

providers = {}
for name in ("torch", "torch_npu", "sglang", "sgl_kernel_npu", "torch_memory_saver", "ray",
             "sglang_router", "transformer_engine", "megatron_adaptor", "mbridge", "slime"):
    spec = importlib.util.find_spec(name)
    if not spec:
        raise ModuleNotFoundError(name)
    providers[name] = {"file": spec.origin}
    try:
        providers[name]["version"] = meta.version(name)
    except meta.PackageNotFoundError:
        pass
root = Path(providers["torch_memory_saver"]["file"]).parent.parent
hook = root / os.environ.get("SLIME_NPU_TMS_LIBRARY", "torch_memory_saver_hook_mode_preload.abi3.so")
with hook.open("rb") as f:
    hook_sha = hashlib.file_digest(f, "sha256").hexdigest()
print(json.dumps({"python":sys.executable, "version":sys.version, "providers":providers,
                  "tms_hook":str(hook), "tms_hook_sha256":hook_sha}, indent=2))
