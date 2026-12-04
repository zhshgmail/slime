# GSM8K training and checkpoint resume on one Ascend 950DT

Run both commands in a dedicated single-device environment. Install this Slime fork and make the public single-card Megatron port available at commit `5958e4276976b5a53dffe051c2cdb64938b6b74f`. The previously measured 16-update run used Python 3.12.14, torch 2.12.0, torch-npu 2.12.0.post2, Ray 2.58.1 and SGLang-Ascend 0.5.22.dev792 with CANN 9.3. Source the CANN environment before launching. Each command starts and shuts down its own local Ray cluster.

```bash
bash examples/ascend_gsm8k/train.sh train20 "$MODEL_DIR" "$GSM8K_DIR" "$MEGATRON_DIR" "$RUN_DIR"
bash examples/ascend_gsm8k/train.sh resume9 "$MODEL_DIR" "$GSM8K_DIR" "$MEGATRON_DIR" "$RUN_DIR"
```

Use the Qwen2.5-0.5B-Instruct HF directory and the original GSM8K message/label Parquet files. The launcher checks both dataset hashes before starting Ray. Use the same output root for both invocations. The first command saves after rollout IDs 9 and 19 and requests a greedy evaluation on all 1,319 questions before and after training. The new process explicitly loads checkpoint 9 from the first command, including its sampler cursor, and requests rollouts 10 through 19. Each stage retains the actual command, training log, sample traces and its own checkpoints. An existing stage directory indicates a previous attempt. Choose a new root for a new trial.

This example uses the independent port's Megatron local backend, native FIA, eager rollout engine, and HF initial weights. The frozen supplier run used graph capture, a different initial checkpoint layout and a different serving memory fraction. The 20-update and resume results require their own target-device measurements.
