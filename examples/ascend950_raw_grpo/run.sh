#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
. ./env.sh
case ${1:-} in continuous|resume) arm=$1 ;; *) echo "usage: $0 continuous|resume [--print]" >&2; exit 2 ;; esac
runroot=${SLIME_RESULTS:-runs}
mkdir -p -- "$runroot"
runroot=$(cd "$runroot" && pwd -P)
out=$runroot/$arm
model=${SLIME_MODEL:-/inputs/model}
data=${SLIME_DATA:-/inputs/data}
source runtime/slime/scripts/models/qwen2.5-0.5B.sh
load=(--load "$model")
if [[ $arm == resume ]]; then
    load=(--load "$runroot/continuous/checkpoints" --ckpt-step 9)
fi
args=(runtime/slime/train.py
    --actor-num-nodes 1 --actor-num-gpus-per-node 1 --num-gpus-per-node 1 --rollout-num-gpus-per-engine 1
    --colocate --offload-train --offload-rollout --distributed-backend hccl
    "${MODEL_ARGS[@]}" --bf16 --transformer-impl transformer_engine --megatron-to-hf-mode bridge
    --hf-checkpoint "$model" --ref-load "$model" "${load[@]}" --save "$out/checkpoints" --save-interval 10 --ckpt-format torch_dist
    --prompt-data "$data/train.parquet" --input-key messages --label-key label --apply-chat-template
    --rollout-shuffle --rollout-seed 42 --seed 1234 --rm-type math
    --num-rollout 20 --rollout-batch-size 8 --n-samples-per-prompt 4 --global-batch-size 32
    --rollout-max-response-len 1024 --rollout-temperature 1
    --eval-interval 20 --eval-prompt-data gsm8k "$data/test.parquet" --n-samples-per-eval-prompt 1
    --eval-max-response-len 1024 --eval-top-k 1 --eval-temperature 1
    --advantage-estimator grpo --use-kl-loss --kl-loss-type low_var_kl --kl-loss-coef 0 --kl-coef 0
    --entropy-coef 0 --eps-clip 0.2 --eps-clip-high 0.28 --calculate-per-token-loss
    --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98
    --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1
    --use-dynamic-batch-size --max-tokens-per-gpu 9216 --no-gradient-accumulation-fusion
    --attention-dropout 0 --hidden-dropout 0 --attention-softmax-in-fp32 --accumulate-allreduce-grads-in-fp32
    --sglang-device npu --sglang-attention-backend ascend --sglang-sampling-backend pytorch
    --sglang-cuda-graph-bs-decode 1 2 4 8 16 32 64 128 256 --sglang-mem-fraction-static 0.7
    --save-debug-rollout-data "$out/traces/{rollout_id}.pt")
if [[ ${2:-} == --print ]]; then printf '%q ' "${args[@]}"; printf '\n'; exit 0; fi
[[ ${ASCEND_RT_VISIBLE_DEVICES:-} =~ ^[0-9]+$ ]] || { echo "Expected one parent-admitted visible NPU" >&2; exit 2; }
[[ ${PYTORCH_NPU_ALLOC_CONF:-} != *expandable_segments:True* ]] || { echo "Expandable segments conflict with physical TMS offload" >&2; exit 2; }
mkdir -- "$out"
# Ray UNIX socket names include its session ID below this directory.
export SLIME_RAY_TMPDIR="${SLIME_RAY_TMPDIR:-$(mktemp -d /tmp/slime-ray.XXXXXX)}"
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/cache" TORCH_EXTENSIONS_DIR="$out/extensions"
mkdir -p "$SLIME_RAY_TMPDIR" "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_EXTENSIONS_DIR"
export PYTHONUNBUFFERED=1
python=.venv/bin/python
"$python" check_run.py inputs "$model" "$data" > "$out/inputs.json"
if [[ $arm == resume ]]; then
    "$python" check_run.py own9 "$runroot/continuous/checkpoints" > "$out/own9.json"
    "$python" - "$out/own9.json" "$runroot/continuous/result.json" <<'VERIFY'
import json, sys
with open(sys.argv[1]) as current, open(sys.argv[2]) as producer:
    assert json.load(current) == json.load(producer)["checkpoint_states"]["9"], "changed checkpoint 9"
VERIFY
fi
printf '%q ' "$python" "${args[@]}" > "$out/argv"
date -u '+%FT%TZ' > "$out/start.utc"
"$python" "${args[@]}" 2>&1 | tee "$out/train.log"
date -u '+%FT%TZ' > "$out/end.utc"
"$python" check_run.py result "$arm" "$out" "$model" "$data" | tee "$out/result.json"
