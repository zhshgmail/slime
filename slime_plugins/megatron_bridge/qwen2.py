from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.param_mapping import ReplicatedMapping
from megatron.bridge.models.qwen.qwen2_bridge import Qwen2Bridge
from megatron.core.models.gpt.gpt_model import GPTModel
from transformers import Qwen2ForCausalLM


@Qwen2Bridge.register_bridge(source=Qwen2ForCausalLM, target=GPTModel)
class SlimeQwen2Bridge(Qwen2Bridge):
    def mapping_registry(self):
        # Local MCore layers own these RMSNorm weights outside the fused linears.
        return MegatronMappingRegistry(
            *super().mapping_registry().get_all_mappings(),
            ReplicatedMapping("decoder.layers.*.input_layernorm.weight", "model.layers.*.input_layernorm.weight"),
            ReplicatedMapping("decoder.layers.*.pre_mlp_layernorm.weight", "model.layers.*.post_attention_layernorm.weight"),
        )
