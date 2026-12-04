# Qwen2.5-0.5B GRPO from the original Slime driver on Ascend 950DT

This experimental recipe starts at THUDM/slime commit bf14dc21. It selects single-card BF16 Megatron training, weight conversion with Megatron-Bridge, SGLang decode graphs, and physical memory offload. The CPU component tests exercise the training schedule, Ray resource requests, clipping gradients, reward scoring and the saved data cursor. Target training, cold resume and matched throughput require separate measurements.

Copy this directory to a writable location. With Git and Python available, run:

```bash
bash acquire_sources.sh sources
python prepare.py --source sources/source --deps sources/deps
```

In the CANN 9.3 SGLang-Ascend image, expose one available 950DT, the Qwen2.5-0.5B-Instruct model under /inputs/model, and the two GSM8K parquet files under /inputs/data. The file hashes and original workload are in workload.json. Supply an ARM64 CPython 3.12 wheelhouse for the packages in install.sh. The [public wheel preparation tool](https://gitcode.com/zhengshencn_hwca/npu-autoport-pipeline/blob/8ce1dafe1de6a39da7488504198fb4849e885044/docs/examples/slime-gsm8k-minimal-training/public-cann/download_wheels.py) can build this wheelhouse on a connected machine. The installer verifies the pinned Ray, router and PyArrow archives and records the installed wheel hashes in install-record/verified-wheels.json. It also writes and reads a Parquet table with the recipe’s NumPy version before training. The container also needs the matching torch-npu runtime and NPU memory saver preload library. The results directory must have space for distributed checkpoints and rollout traces.

For the pinned CANN 9.3 image, prepare two Python source overrides before training. The SGLang graph runner passes the NPU graph by keyword to the memory saver. The saver forwards automatic dispatch capture to torch-npu so decode replay can update the captured inputs. Copy these two stock files from the same image, then run:

```bash
bash prepare_graph_sources.sh npu_cudagraph_backend.py entrypoint.py graph-sources
```

Bind `graph-sources/npu_cudagraph_backend.py` read-only at `/sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/graph_runner/npu_cudagraph_backend.py` and `graph-sources/entrypoint.py` read-only at `/usr/local/python3.12.14/lib/python3.12/site-packages/torch_memory_saver/entrypoint.py` in both training containers. The preparation command checks both stock source hashes before applying the patch.

The image’s stock preload hook can fail at `aclrtMallocPhysical` during the first decode capture. Build the Ascend hook from the pinned supplier fork. Run the compiler in the training image with the checked-out source on a writable mount.

```bash
git clone https://github.com/zhshgmail/sgl-kernel-npu.git
git -C sgl-kernel-npu checkout --detach 71b08a84be0abf8dd49cde38a0a1a734ed100c18
cd sgl-kernel-npu/contrib/torch_memory_saver/csrc
cann=/usr/local/Ascend/ascend-toolkit/latest
g++ -O2 -std=c++17 -fPIC -shared -DTMS_HOOK_MODE_PRELOAD=1 -DTMS_BACKEND_ASCEND=1 \
    -I"$cann/include" api_forwarder.cpp core.cpp entrypoint.cpp \
    -L"$cann/lib64" -lascendcl -ldl -o torch_memory_saver_hook_mode_preload.abi3.so
```

Bind the resulting library read-only at `/usr/local/python3.12.14/lib/python3.12/site-packages/torch_memory_saver_hook_mode_preload.abi3.so` alongside the two Python files. This hook queries the device allocation granularity. Inside a tracked region, positive requests that are multiples of the reported minimum granularity use pausable physical mappings. The tag selects which mappings to pause or resume. Other positive requests, including those made outside the region or without a known granularity, use the native ACL allocator. Return to the recipe directory before invoking the commands below.

```bash
bash install.sh /path/to/wheelhouse
.venv/bin/python verify_sglang_parser.py
bash run.sh continuous
bash run.sh resume
```

The parser check constructs the SGLang serving arguments for both training arms and checks the nine decode batch sizes before device execution. The continuous command starts 20 GRPO updates. The last command launches a new process and loads checkpoint 9 written by the continuous run. Ray uses a short private socket directory under /tmp. Set SLIME_RAY_TMPDIR to a short writable mount path to choose where Ray writes its session files. Each arm stores its own log, input hashes, traces and evaluation. The reference for throughput is an independently attributable implementation at the same workload and on the same hardware.
