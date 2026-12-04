#!/usr/bin/env bash
# Run this inside a dedicated, single-device Ascend environment.
set -euo pipefail

if [[ $# != 5 ]]; then
    echo "Usage: $0 {train20|resume9|bridge2|bridge20|bridge-resume9} MODEL_DIR GSM8K_DIR MEGATRON_DIR RUN_DIR" >&2
    exit 2
fi
stage=$1
case "$stage" in
    train20|resume9|bridge2|bridge20|bridge-resume9) ;;
    *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
model=$(realpath -e -- "$2")
data=$(realpath -e -- "$3")
megatron=$(realpath -e -- "$4")
run=$(realpath -m -- "$5")
example=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
slime=$(realpath "$example/../..")
for input in "$model" "$data" "$megatron" "$slime"; do
    if [[ $run == "$input" || $run == "$input/"* ]]; then
        echo "Choose an output directory outside the inputs and sources." >&2
        exit 2
    fi
done
test -f "$model/config.json"
test -f "$megatron/megatron/core/__init__.py"
(
    cd "$data"
    sha256sum --check --status <<'DIGESTS'
b96ce2c49d3fb021b771eb15b2ea4a6de6debe8c8840d89a9fc12827ac3b6d86  train.parquet
9d52516a0c4beeb4aeaf9d8f1c79546cd4e413d8e386b6ccc519fc8fc43216bd  test.parquet
DIGESTS
)

mode=raw
rollouts=20
eval_args=(--eval-interval 20 --eval-prompt-data gsm8k "$data/test.parquet"
           --n-samples-per-eval-prompt 1 --eval-max-response-len 1024 --eval-top-k 1)
save_args=(--save "$run/$stage/save" --save-interval 10)
if [[ $stage == bridge* ]]; then
    mode=bridge
fi
if [[ $stage == bridge2 || $stage == bridge20 ]]; then
    if [[ -f "$model/latest_checkpointed_iteration.txt" || ${model##*/} =~ ^iter_[0-9]{7}$ ]]; then
        echo "$stage requires a Hugging Face starting directory for Bridge weight import." >&2
        exit 2
    fi
fi
if [[ $stage == bridge2 ]]; then
    rollouts=2
    eval_args=()
    save_args=()
fi
extra=()
load=$model
if [[ $stage == resume9 || $stage == bridge-resume9 ]]; then
    training_stage=train20
    if [[ $stage == bridge-resume9 ]]; then
        training_stage=bridge20
    fi
    load="$run/$training_stage/save"
    test -s "$load/latest_checkpointed_iteration.txt"
    test -d "$load/iter_0000009"
    test -s "$load/rollout/global_dataset_state_dict_9.pt"
    extra+=(--ckpt-step 9)
else
    extra+=(--check-weight-update-equal)
fi
output="$run/$stage"
mkdir -p -- "$run"
mkdir -- "$output"
mkdir -- "$output/traces"
source "$slime/scripts/models/qwen2.5-0.5B.sh"
export PYTHONPATH="$slime:$megatron${PYTHONPATH:+:$PYTHONPATH}"
# The CPU-scheduled rollout manager imports torch-npu during deserialization.
# Keep the dedicated container's one-device visibility in its Ray workers.
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=1 ASCEND_USE_FIA=1
args=(
    "${MODEL_ARGS[@]}"
    --actor-num-nodes 1 --actor-num-gpus-per-node 1 --num-gpus-per-node 1
    --rollout-num-gpus-per-engine 1 --colocate --no-offload-train --no-offload-rollout
    --transformer-impl "${SLIME_TRANSFORMER_IMPL:-local}" --qkv-format bshd --megatron-to-hf-mode "$mode"
    --no-masked-softmax-fusion --no-bias-dropout-fusion --no-gradient-accumulation-fusion
    --no-persist-layer-norm --no-rope-fusion --attention-dropout 0 --hidden-dropout 0
    --attention-softmax-in-fp32 --accumulate-allreduce-grads-in-fp32 --calculate-per-token-loss
    --hf-checkpoint "$model" --load "$load" --ref-load "$model"
    --prompt-data "$data/train.parquet" --input-key messages --label-key label --apply-chat-template
    --rollout-shuffle --rollout-seed 42 --rm-type math --num-rollout "$rollouts"
    --rollout-batch-size 8 --n-samples-per-prompt 4 --num-steps-per-rollout 1
    --global-batch-size 32 --micro-batch-size 1
    --rollout-max-response-len 1024 --rollout-temperature 1
    "${eval_args[@]}"
    --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1
    --advantage-estimator grpo --use-kl-loss --kl-loss-coef 0 --kl-loss-type low_var_kl
    --kl-coef 0 --entropy-coef 0 --eps-clip 0.2 --eps-clip-high 0.28
    --optimizer adam --lr 1e-6 --lr-decay-style constant --adam-beta1 0.9 --adam-beta2 0.98
    --weight-decay 0.1 --bf16 --sglang-mem-fraction-static 0.35 --sglang-disable-cuda-graph
    "${save_args[@]}" --save-debug-rollout-data "$output/traces/rollout-{rollout_id}.pt"
    "${extra[@]}"
)
cd "$slime"
printf '%q ' python "$example/local_ray.py" "${args[@]}" > "$output/command.sh"
printf '\n' >> "$output/command.sh"
python "$example/local_ray.py" "${args[@]}" 2>&1 | tee "$output/train.log"
if [[ $stage == bridge2 ]]; then
    handoff=$(python "$example/check_bridge_handoff.py" "$output")
    printf '%s\n' "$handoff" | tee "$output/handoff.json"
fi
