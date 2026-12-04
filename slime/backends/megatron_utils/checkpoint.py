import logging
import os
import re
from pathlib import Path

# TODO: may need to copy those 2 functions and do refactoring.
from megatron.training.checkpointing import load_checkpoint as _load_checkpoint_megatron
from megatron.training.checkpointing import save_checkpoint
from megatron.training.global_vars import get_args

from slime.utils import megatron_bridge_utils

try:
    # Here we patch out the `validate_non_overlapping_shards_metadata` in both functions
    # because it is really slow for large models with many shards.
    # TODO: find a less hacky way to do this.
    import torch.distributed as dist
    import torch.distributed._shard.sharding_spec as shard_spec
    from torch.distributed._shard.sharded_tensor import ShardedTensor
    from torch.distributed._shard.sharded_tensor.metadata import ShardedTensorMetadata
    from torch.distributed._shard.sharded_tensor.shard import Shard
    from torch.distributed._shard.sharded_tensor.utils import _parse_and_validate_remote_device
    from torch.distributed._shard.sharding_spec.api import EnumerableShardingSpec

    def __post_init__(self):
        pass

    EnumerableShardingSpec.__post_init__ = __post_init__

    @classmethod
    def _init_from_local_shards_and_global_metadata(  # type: ignore[override]
        cls,
        local_shards: list[Shard],
        sharded_tensor_metadata: ShardedTensorMetadata,
        process_group=None,
        init_rrefs=False,
        sharding_spec=None,
    ) -> ShardedTensor:
        """
        Initialize a ShardedTensor with local shards and a global
        ShardedTensorMetadata built on each rank.

        Warning: This API is experimental and subject to change. It does
                 not do cross rank validations, and fully rely on the user
                 for the correctness of sharded_tensor_metadata on each rank
        """
        process_group = cls._normalize_pg(process_group)
        current_rank = dist.get_rank()  # intentional to get global rank

        shards_metadata = sharded_tensor_metadata.shards_metadata

        local_shard_metadatas = []

        # collect local shard metadatas from the global sharded_tensor_metadata
        for shard_metadata in shards_metadata:  # type: ignore[attr-defined]
            rank, local_device = _parse_and_validate_remote_device(process_group, shard_metadata.placement)

            if current_rank == rank:
                local_shard_metadatas.append(shard_metadata)

        shards_metadata = sharded_tensor_metadata.shards_metadata
        tensor_properties = sharded_tensor_metadata.tensor_properties

        if sharding_spec is None:
            spec = shard_spec._infer_sharding_spec_from_shards_metadata(shards_metadata)
        else:
            spec = sharding_spec

        sharded_tensor = ShardedTensor.__new__(
            ShardedTensor,
            spec,
            sharded_tensor_metadata.size,
            dtype=tensor_properties.dtype,
            layout=tensor_properties.layout,
            pin_memory=tensor_properties.pin_memory,
            requires_grad=tensor_properties.requires_grad,
        )

        # done validation, add local_shards
        sharded_tensor._local_shards = local_shards
        sharded_tensor._prepare_init(process_group=process_group, init_rrefs=init_rrefs)

        # run post initialization, i.e. map registration, rpc initialization
        sharded_tensor._post_init()
        return sharded_tensor

    ShardedTensor._init_from_local_shards_and_global_metadata = _init_from_local_shards_and_global_metadata

except ImportError:
    pass

logger = logging.getLogger(__name__)

__all__ = ["save_checkpoint"]


def load_checkpoint(ddp_model, optimizer, opt_param_scheduler, checkpointing_context, skip_load_to_model_and_opt):
    # ref: how megatron `load_checkpoint` gets directory
    args = get_args()
    load_path = args.load

    assert Path(load_path).exists() and _is_dir_nonempty(
        load_path
    ), f"{args.load=} does not exist or is an empty directory. Did you specify the wrong folder?"

    if _is_megatron_checkpoint(load_path):
        return _load_checkpoint_megatron(
            ddp_model=ddp_model,
            optimizer=optimizer,
            opt_param_scheduler=opt_param_scheduler,
            checkpointing_context=checkpointing_context,
            skip_load_to_model_and_opt=skip_load_to_model_and_opt,
        )
    else:
        return _load_checkpoint_hf(
            ddp_model=ddp_model,
            optimizer=optimizer,
            args=args,
            load_path=load_path,
        )


def _is_megatron_checkpoint(path: str | Path) -> bool:
    return (Path(path) / "latest_checkpointed_iteration.txt").is_file() or bool(
        re.fullmatch(r"iter_\d{7}", Path(path).name)
    )


def _load_qwen2_hf_direct(ddp_model, args, load_path: str):
    import json
    import torch
    from safetensors.torch import load_file
    from pathlib import Path as _Path

    pdir = _Path(load_path)
    idx_file = pdir / "model.safetensors.index.json"
    if idx_file.is_file():
        files = sorted(set(json.loads(idx_file.read_text())["weight_map"].values()))
    else:
        files = ["model.safetensors"]
    hf = {}
    for fname in files:
        hf.update(load_file(str(pdir / fname), device="cpu"))

    head_dim = args.kv_channels if getattr(args, "kv_channels", None) else args.hidden_size // args.num_attention_heads
    n_gqa = args.num_query_groups
    v_per_g = args.num_attention_heads // n_gqa

    def _copy(dst, src):
        with torch.no_grad():
            dst.copy_(src.to(dtype=dst.dtype, device=dst.device))

    for chunk in ddp_model:
        for name, param in chunk.named_parameters():
            clean = name
            for prefix in ("module.module.", "module."):
                if clean.startswith(prefix):
                    clean = clean[len(prefix):]
            if clean == "embedding.word_embeddings.weight":
                _copy(param, hf["model.embed_tokens.weight"])
            elif clean == "output_layer.weight":
                _copy(param, hf.get("lm_head.weight", hf["model.embed_tokens.weight"]))
            elif clean == "decoder.final_layernorm.weight":
                _copy(param, hf["model.norm.weight"])
            else:
                m = re.match(r"decoder\.layers\.(\d+)\.(.+)", clean)
                if not m:
                    raise ValueError(f"Unmapped Megatron param for direct HF load: {name}")
                i, rest = m.groups()
                if rest in ("input_layernorm.weight", "self_attention.linear_qkv.layer_norm_weight"):
                    _copy(param, hf[f"model.layers.{i}.input_layernorm.weight"])
                elif rest in ("pre_mlp_layernorm.weight", "mlp.linear_fc1.layer_norm_weight"):
                    _copy(param, hf[f"model.layers.{i}.post_attention_layernorm.weight"])
                elif rest == "self_attention.linear_proj.weight":
                    _copy(param, hf[f"model.layers.{i}.self_attn.o_proj.weight"])
                elif rest == "self_attention.linear_qkv.weight":
                    q = hf[f"model.layers.{i}.self_attn.q_proj.weight"].view(n_gqa, v_per_g, head_dim, args.hidden_size)
                    k = hf[f"model.layers.{i}.self_attn.k_proj.weight"].view(n_gqa, 1, head_dim, args.hidden_size)
                    v = hf[f"model.layers.{i}.self_attn.v_proj.weight"].view(n_gqa, 1, head_dim, args.hidden_size)
                    qkv = torch.cat([q, k, v], dim=1).reshape(-1, args.hidden_size)
                    _copy(param, qkv)
                elif rest == "self_attention.linear_qkv.bias":
                    qb = hf[f"model.layers.{i}.self_attn.q_proj.bias"].view(n_gqa, v_per_g * head_dim)
                    kb = hf[f"model.layers.{i}.self_attn.k_proj.bias"].view(n_gqa, head_dim)
                    vb = hf[f"model.layers.{i}.self_attn.v_proj.bias"].view(n_gqa, head_dim)
                    qkvb = torch.cat([qb, kb, vb], dim=1).reshape(-1)
                    _copy(param, qkvb)
                elif rest == "mlp.linear_fc1.weight":
                    gate = hf[f"model.layers.{i}.mlp.gate_proj.weight"]
                    up = hf[f"model.layers.{i}.mlp.up_proj.weight"]
                    _copy(param, torch.cat([gate, up], dim=0))
                elif rest == "mlp.linear_fc2.weight":
                    _copy(param, hf[f"model.layers.{i}.mlp.down_proj.weight"])
                else:
                    raise ValueError(f"Unmapped Megatron layer param for direct HF load: {name}")


def _load_checkpoint_hf(ddp_model, optimizer, args, load_path: str):
    if args.megatron_to_hf_mode == "raw":
        logger.info(f"Direct HF safetensors load into Megatron raw/local model (path={load_path})")
        _load_qwen2_hf_direct(ddp_model, args, load_path)
        if (args.fp16 or args.bf16) and optimizer is not None:
            assert not args.load_main_params_from_ckpt
            optimizer.reload_model_params()
        return 0, 0
    assert args.megatron_to_hf_mode == "bridge", "Only bridge mode is supported for loading HF checkpoint"
    from megatron.bridge import AutoBridge

    import slime_plugins.megatron_bridge  # noqa: F401

    logger.info(f"Load checkpoint from HuggingFace model into Megatron (path={load_path})")

    with megatron_bridge_utils.patch_megatron_model(ddp_model):
        bridge = megatron_bridge_utils.patch_auto_bridge_hf_config(
            AutoBridge.from_hf_pretrained(load_path, trust_remote_code=True)
        )
        bridge.load_hf_weights(ddp_model)

    # Copied from Megatron-core :: load_checkpoint (with simplifications)
    if (args.fp16 or args.bf16) and optimizer is not None:
        assert not args.load_main_params_from_ckpt
        optimizer.reload_model_params()

    # We can see `successfully loaded checkpoint from ... [ t 1/2, p 1/1 ] at iteration 0`
    # when loading Megatron, thus it is 0
    iteration = 0
    num_floating_point_operations_so_far = 0
    return iteration, num_floating_point_operations_so_far


def _is_dir_nonempty(path):
    with os.scandir(path) as it:
        return any(it)
