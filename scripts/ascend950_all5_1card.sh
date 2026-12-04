#!/bin/bash
# Ascend 950DT single-card (DP=1) all-5 combined Slime GRPO launcher:
#   1. Megatron DistributedOptimizer (use_distributed_optimizer=True)
#   2. torch_dist checkpoint save & fresh-process cold resume
#   3. SGLang decode NPU graph capture (--sglang-cuda-graph-max-bs-decode 32,
#      --sglang-disable-prefill-cuda-graph)
#   4. torch_memory_saver colocated offload (TMS_HOOK_MODE=preload +
#      SLIME_NPU_CPU_WEIGHT_IPC=1 + SGLANG_MEMORY_SAVER_CUDA_GRAPH=false)
#   5. Local varlen THD attention + dynamic batching (--transformer-impl local
#      --qkv-format thd --use-dynamic-batch-size --max-tokens-per-gpu 2048)
#
# Usage:
#   # Continuous 3-rollout run with torch_dist checkpoint save every rollout:
#   HF_CKPT=/path/to/Qwen2.5-0.5B-Instruct \
#   PROMPT_DATA=/path/to/gsm8k_train.parquet \
#   SAVE_DIR=/tmp/slime_ascend950_1card_ckpt \
#   MEGATRON_PATH=/path/to/Megatron-LM \
#   bash scripts/ascend950_all5_1card.sh
#
#   # Fresh-process cold resume from saved torch_dist checkpoint:
#   MODE=resume \
#   HF_CKPT=/path/to/Qwen2.5-0.5B-Instruct \
#   LOAD_DIR=/tmp/slime_ascend950_1card_ckpt \
#   PROMPT_DATA=/path/to/gsm8k_train.parquet \
#   MEGATRON_PATH=/path/to/Megatron-LM \
#   bash scripts/ascend950_all5_1card.sh

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." &>/dev/null && pwd)"

MODE="${MODE:-cont3}" # cont3 | resume
MEGATRON_PATH="${MEGATRON_PATH:-${REPO_ROOT}/../Megatron-LM}"
HF_CKPT="${HF_CKPT:-/path/to/Qwen2.5-0.5B-Instruct}"
REF_LOAD="${REF_LOAD:-${HF_CKPT}}"
PROMPT_DATA="${PROMPT_DATA:-/path/to/train.parquet}"
SAVE_DIR="${SAVE_DIR:-/tmp/slime_ascend950_1card_ckpt}"
LOAD_DIR="${LOAD_DIR:-${SAVE_DIR}}"
NUM_ROLLOUT="${NUM_ROLLOUT:-3}"
START_RAY="${START_RAY:-1}"
RAY_NODE_IP="${RAY_NODE_IP:-127.0.0.1}"

export PYTHONUNBUFFERED=1
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
export ASCEND_USE_FIA="${ASCEND_USE_FIA:-1}"
export TORCH_NPU_DEVICE_CAPABILITY="${TORCH_NPU_DEVICE_CAPABILITY:-8.0}"
export SLIME_NPU_CPU_WEIGHT_IPC="${SLIME_NPU_CPU_WEIGHT_IPC:-1}"
export SGLANG_MEMORY_SAVER_CUDA_GRAPH="${SGLANG_MEMORY_SAVER_CUDA_GRAPH:-false}"
export PYTHONPATH="${REPO_ROOT}:${MEGATRON_PATH}${PYTHONPATH:+:${PYTHONPATH}}"

source "${SCRIPT_DIR}/models/qwen2.5-0.5B.sh"

CKPT_ARGS=(
   --hf-checkpoint "${HF_CKPT}"
   --ref-load "${REF_LOAD}"
)

if [[ "${MODE}" == "cont3" ]]; then
   CKPT_ARGS+=(
      --load "${HF_CKPT}"
      --finetune
      --no-load-optim
      --no-load-rng
      --save "${SAVE_DIR}"
      --save-interval 1
      --check-weight-update-equal
   )
elif [[ "${MODE}" == "resume" ]]; then
   CKPT_ARGS+=(
      --load "${LOAD_DIR}"
   )
else
   echo "Unsupported MODE=${MODE} (expected 'cont3' or 'resume')" >&2
   exit 1
fi

ROLLOUT_ARGS=(
   --prompt-data "${PROMPT_DATA}"
   --input-key messages
   --label-key label
   --apply-chat-template
   --rm-type math
   --num-rollout "${NUM_ROLLOUT}"
   --rollout-batch-size 4
   --n-samples-per-prompt 4
   --num-steps-per-rollout 1
   --global-batch-size 16
   --micro-batch-size 1
   --rollout-max-response-len 512
   --rollout-temperature 1.0
)

PERF_ARGS=(
   --tensor-model-parallel-size 1
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1
   --transformer-impl local
   --qkv-format thd
   --use-dynamic-batch-size
   --max-tokens-per-gpu 2048
)

GRPO_ARGS=(
   --advantage-estimator grpo
   --use-kl-loss
   --kl-loss-coef 0.001
   --kl-loss-type low_var_kl
   --entropy-coef 0.0
   --eps-clip 0.2
   --eps-clip-high 0.2
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.01
   --adam-beta1 0.9
   --adam-beta2 0.999
)

SGLANG_ARGS=(
   --rollout-num-gpus-per-engine 1
   --sglang-mem-fraction-static 0.35
   --sglang-cuda-graph-max-bs-decode 32
   --sglang-disable-prefill-cuda-graph
)

MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --no-persist-layer-norm
   --no-masked-softmax-fusion
   --no-bias-dropout-fusion
   --no-rope-fusion
   --no-gradient-accumulation-fusion
)

if [[ "${START_RAY}" == "1" ]]; then
   ray stop --force >/dev/null 2>&1 || true
   # shellcheck disable=SC2086
   ray start --head --node-ip-address "${RAY_NODE_IP}" --disable-usage-stats ${RAY_START_EXTRA_ARGS:-}
fi

cd "${REPO_ROOT}"
python3 train.py \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node 1 \
   --colocate \
   "${MODEL_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${ROLLOUT_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" \
   "${GRPO_ARGS[@]}" \
   "${PERF_ARGS[@]}" \
   "${SGLANG_ARGS[@]}" \
   "${MISC_ARGS[@]}" \
   "$@"
