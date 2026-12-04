# Source from install.sh or run.sh after changing to the packet directory.
packet_root=$(pwd -P)
export SLIME_ASCEND_950=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$packet_root/runtime/slime:$packet_root/runtime/mcore:$packet_root/runtime/bridge/src:$packet_root/runtime/te:$packet_root/runtime/adaptor:$packet_root/runtime/mbridge${PYTHONPATH:+:$PYTHONPATH}"
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1 RAY_USAGE_STATS_ENABLED=0
export RAY_DEDUP_LOGS=0 TOKENIZERS_PARALLELISM=false
export ASCEND_COREDUMP_SIGNAL=none TMS_HOOK_MODE=preload
# Use the native CANN fused attention path provided by the 950DT image.
export ASCEND_USE_FIA=1
export SGLANG_MEMORY_SAVER_CUDA_GRAPH=true
