# GSM8K training and checkpoint resume on one Ascend 950DT

Run both commands in a dedicated single-device environment. Install this Slime fork and make the single-card Megatron port available at commit `c4aae9dfd1d1fb2015d4c7a7dd1fd97cc9fb0ba3` in [the Megatron fork](https://github.com/zhshgmail/Megatron-LM). This revision preserves per-token gradient normalization on the target PyTorch 2.12 stack by omitting a redundant singleton pipeline broadcast. It also avoids broadcasting the common checkpoint dictionary to the only rank. Shard-integrity checks still run. The previously measured 16-update run used Python 3.12.14, torch 2.12.0, torch-npu 2.12.0.post2, Ray 2.58.1 and SGLang-Ascend 0.5.22.dev792 with CANN 9.3. Source the CANN environment before launching. Each command starts and shuts down its own local Ray cluster.

For the public CANN 9.3 SGLang-Ascend image, create a venv with access to its installed PyTorch, torch-npu and SGLang packages. The original Slime training entry imports W&B at startup even when tracking is disabled. These are the overlay versions read back on the 950DT host.

```bash
python3 -m venv --system-site-packages "$WORK/venv"
source "$WORK/venv/bin/activate"
python -m pip install 'ray[default]==2.58.1' 'omegaconf==2.4.0' 'accelerate==1.16.0' \
    'blobfile==3.0.0' 'tensorboard==2.22.0' 'wandb==0.31.3'
```


```bash
bash examples/ascend_gsm8k/train.sh train20 "$MODEL_DIR" "$GSM8K_DIR" "$MEGATRON_DIR" "$RUN_DIR"
bash examples/ascend_gsm8k/train.sh resume9 "$MODEL_DIR" "$GSM8K_DIR" "$MEGATRON_DIR" "$RUN_DIR"
```

Use the Qwen2.5-0.5B-Instruct HF directory and the original GSM8K message/label Parquet files. The launcher checks both dataset hashes before starting Ray. Use the same output root for both invocations. The first command saves after rollout IDs 9 and 19 and requests a greedy evaluation on all 1,319 questions before and after training. The new process explicitly loads checkpoint 9 from the first command, including its sampler cursor, and requests rollouts 10 through 19. Each stage retains the actual command, training log, sample traces and its own checkpoints. An existing stage directory indicates a previous attempt. Choose a new root for a new trial.

This example uses the independent port's Megatron local backend, native FIA, eager rollout engine, and HF initial weights. BSHD on this upstream revision requires a fixed microbatch. This example uses one sequence per microbatch and accumulates 32 responses per global update. The frozen supplier run used dynamic token batching, graph capture, a different initial checkpoint layout and a different serving memory fraction. Both stages ran on a dedicated 950DT with one physical device exposed. Ray workers inherited the container’s device visibility, including the CPU-scheduled rollout manager. On the full 1,319-question evaluation, the continuous run scored 627 before training and 655 after update 19. A new process resumed from checkpoint 9, consumed the same 320 training prompt/label positions for updates 10–19, and scored 648. The scores describe one execution of each path.

Compare the two saved training traces on CPU with the original Slime environment.

```bash
python examples/ascend_gsm8k/compare_resume.py "$RUN_DIR/train20" "$RUN_DIR/resume9"
```

The report joins responses by rollout and sample ID, checks the prompt tokens, group and label, and compares rewards and generated tokens. It compares recorded log probabilities only along the common generated prefix, where both executions saw the same token history and selected the same token. Offsets are zero-based response-token positions. The default training sampler uses temperature 1, so exact token agreement answers a different question from held-out GSM8K accuracy.

### Two rollouts with Megatron Bridge

Use the same single-device environment, model and Parquet files. The tested Bridge comes from the public [Megatron-Bridge fork](https://github.com/zhshgmail/Megatron-Bridge/commit/7fcf4286f2a62c703cddd074f713894b3faa199b). Its `src/megatron/bridge` tree matches all 238 files in the runtime that loaded the Qwen2 weights on 950DT. Both this revision and its base declare 0.3.0rc0. In the recipe environment, the base commit imports the optional distillation package `modelopt` during startup and fails before Qwen2 can load. The fork defers that import until distillation is requested.

Fetch the tested source into a new directory (the commands below run from its parent). With the matching Megatron checkout and the example's Python environment active, confirm the import path before starting Ray.

```bash
git init Megatron-Bridge
git -C Megatron-Bridge fetch --depth=1 https://github.com/zhshgmail/Megatron-Bridge.git 7fcf4286f2a62c703cddd074f713894b3faa199b
git -C Megatron-Bridge checkout --detach FETCH_HEAD
export BRIDGE_DIR="$PWD/Megatron-Bridge/src"
PYTHONPATH="$BRIDGE_DIR:$MEGATRON_DIR${PYTHONPATH:+:$PYTHONPATH}" python - <<'PYTHON'
import inspect
import os
from pathlib import Path
from megatron.bridge import AutoBridge

source = Path(inspect.getfile(AutoBridge)).resolve()
assert source.is_relative_to(Path(os.environ["BRIDGE_DIR"]).resolve()), source
print(source)
PYTHON
```

```bash
PYTHONPATH="$BRIDGE_DIR${PYTHONPATH:+:$PYTHONPATH}" bash examples/ascend_gsm8k/train.sh bridge2 \
    "$MODEL_DIR" "$GSM8K_DIR" "$MEGATRON_DIR" "$RUN_DIR"
```

Start from the original BF16 HF directory. Slime constructs the local Qwen2 Bridge provider, imports the HF weights with AutoBridge, and compares the initial push with SGLang's original weights. The two training rollouts each use eight prompts, four responses per prompt and one optimizer update. Between rollouts the colocated updater sends the actor snapshot through Bridge to SGLang. This stage writes its command, log and both sample traces under `bridge2`. It skips held-out evaluation and checkpoint saving. After training, the launcher reads the two optimizer records and both saved traces. It checks that each of the 32 distinct responses per rollout contains generated tokens from the expected engine version (1, then 2) and writes the counts, losses and gradient norms to `bridge2/handoff.json`. To repeat this check on CPU, run `python examples/ascend_gsm8k/check_bridge_handoff.py "$RUN_DIR/bridge2"`.

#### SGLang warm-up on CANN 9.3

If warm-up exits in `alloc_extend_kernel` with CANN error `207000`, check the SGLang allocator loaded by the rollout worker. In image revision `0.5.22.dev792+g04f740580`, requests for fewer than 200 new KV pages always select the custom kernel. Setting an environment variable on this revision alone still takes that path.

For that revision, the [SGLang allocator backport](https://github.com/zhshgmail/sglang/commit/4fe3d53941b62a21dfd0d2811ee72fcffeca6672) adds an opt-in switch for the existing eager allocator. Use its `python/sglang/srt/hardware_backend/npu/allocator_npu.py` with the matching SGLang installation, then export `SGLANG_NPU_USE_NAIVE_ALLOC_EXTEND=1` before starting Ray. To check which source the rollout environment will load, run the following in its Python environment.

```bash
python -c 'import inspect; from sglang.srt.hardware_backend.npu import allocator_npu as a; print(a.__file__); print(inspect.getsource(a.NPUPagedTokenToKVPoolAllocator.__init__))'
```

The first backport moved the original 950DT run past page allocation. Its next failing operator was `write_req_to_token_pool_triton`, which writes the prefix and newly allocated slot IDs to each request's table. To use the existing PyTorch implementation for both stages, use the [two-file SGLang revision](https://github.com/zhshgmail/sglang/commit/ee727e3db18948ecccea44bbad75953089c0cc56). In addition to the allocator above, this revision updates `sglang/srt/mem_cache/allocation.py`. Both modules must come from this revision and the worker must inherit the switch. Confirm successful rollout and weight handoff using both optimizer steps and the weight versions in the two sample traces.

With the eager allocator and request-table writer active, the 950DT scheduler subsequently reported `compute_position_kernel` during prefill. For this image, the [position backport](https://github.com/zhshgmail/sglang/commit/41ede949388d9b1eb7ec85f8ddfc0adb5b570a90) includes both earlier fixes. Apply the three SGLang files from that commit, including `python/sglang/srt/model_executor/forward_batch_info.py`. Export `SGLANG_NPU_USE_TORCH_POSITION=1` alongside `SGLANG_NPU_USE_NAIVE_ALLOC_EXTEND=1` before starting the Ray workers. The new switch computes prefill positions and request offsets with PyTorch while preserving the selected attention backend. An unmodified image ignores it. Verify the worker's imported files and use the two optimizer records and rollout traces above to judge training.


### Full GSM8K evaluation and checkpoint resume with Bridge

After configuring the three SGLang modules and two environment flags above, run the same 20-update GRPO and full-test-set evaluation with Bridge actor loading and weight export:

```bash
export PYTHONPATH="$BRIDGE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export SGLANG_NPU_USE_NAIVE_ALLOC_EXTEND=1 SGLANG_NPU_USE_TORCH_POSITION=1
bash examples/ascend_gsm8k/train.sh bridge20 "$MODEL_DIR" "$GSM8K_DIR" "$MEGATRON_DIR" "$RUN_DIR"
bash examples/ascend_gsm8k/train.sh bridge-resume9 "$MODEL_DIR" "$GSM8K_DIR" "$MEGATRON_DIR" "$RUN_DIR"
python examples/ascend_gsm8k/compare_resume.py "$RUN_DIR/bridge20" "$RUN_DIR/bridge-resume9"
```

The second invocation opens the checkpoint from rollout 9 in `bridge20/save` and uses the same Bridge conversion for subsequent rollouts. Both stages retain evaluation samples for rescoring. The published raw-mode scores above apply to their original runs.

### Run the two Bridge updates with TransformerEngineNPU

Use the same single-card environment and SGLang fixes described above. The tested TE package was Ascend/TransformerEngineNPU at `47d604491f2fb6f284fa470352b127ca20e5eaea` with the Autoport evaluation-dropout patch. Build it with the active training interpreter. The two-update run used CANN 9.3, torch 2.12.0 and torch-npu 2.12.0.post2.

```bash
git clone https://gitcode.com/Ascend/TransformerEngineNPU.git "$WORK/te"
git -C "$WORK/te" checkout --detach 47d604491f2fb6f284fa470352b127ca20e5eaea
git -C "$WORK/te" apply "$AUTOPORT_DIR/docs/examples/mcore-te-full-workflow/eval-attention-dropout/eval_dropout.patch"
python -m pip install --no-deps --no-build-isolation --target "$WORK/te-site" "$WORK/te"
export PYTHONPATH="$WORK/te-site:$BRIDGE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export SGLANG_NPU_USE_NAIVE_ALLOC_EXTEND=1 SGLANG_NPU_USE_TORCH_POSITION=1
SLIME_TRANSFORMER_IMPL=transformer_engine bash examples/ascend_gsm8k/train.sh bridge2 "$MODEL_DIR" "$GSM8K_DIR" "$MEGATRON_DIR" "$RUN_DIR"
```

The original actor selected the Qwen2 Bridge TE layer specification. Both optimizer updates completed, and the second set of 32 responses used weight version 2. The archived run's final checker initially rejected a scalar gradient norm printed as an NPU tensor. The corrected checker was replayed on the original log and traces. This run covered single-device BF16 training and online weight transfer.

To measure the longer BF16 TE recipe with the same environment and model, export `SLIME_TRANSFORMER_IMPL=transformer_engine` before both the `bridge20` and `bridge-resume9` commands above. Use one output root so that the second process can load the first process's checkpoint 9. Check each training response against the serving version active for its rollout:

```bash
python examples/ascend_gsm8k/check_bridge_handoff.py "$RUN_DIR/bridge20" --schedule bridge20
python examples/ascend_gsm8k/check_bridge_handoff.py "$RUN_DIR/bridge-resume9" --schedule bridge-resume9
```

The continuous run uses rollout IDs 0–19 and serving versions 1–20. The resumed run uses rollout IDs 10–19 and its new serving process assigns versions 1–10. Check the checkpoint load and the saved input cursor separately when comparing the two runs.
