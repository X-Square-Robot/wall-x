"""Training bridge for the standard-vision Qwen3.5 Flow model."""

import copy
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file

from wall_x.inference.qwen35.runtime import (
    SPECIAL_TOKENS,
    load_flow_weights,
    validate_flow_config,
)
from wall_x.model.registry import register_model
from wall_x.trainer.adapters.vla_model_adapter import VLAdapter


@register_model("qwen3_5")
class Qwen3_5Adapter(VLAdapter):
    MODEL_TYPE = "qwen3_5"

    @classmethod
    def model_class(cls):
        from .modeling_qwen3_5_act import Qwen3_5_VLAForConditionalGeneration

        return Qwen3_5_VLAForConditionalGeneration

    @classmethod
    def config_class(cls):
        from .configuration_qwen3_5 import Qwen3_5Config

        return Qwen3_5Config

    def load_processor(self, action_statistic_dof):
        result = super().load_processor(action_statistic_dof)
        processor = result["processor"]
        processor.tokenizer.padding_side = self.cfg.data.padding_side
        ids = processor.tokenizer.convert_tokens_to_ids(list(SPECIAL_TOKENS))
        if ids != list(range(248077, 248083)):
            raise ValueError(f"Unexpected Qwen3.5 VLA token IDs: {ids}")
        return result

    def build_model_config(self):
        config = super().build_model_config()
        validate_flow_config(config)
        config._attn_implementation = "sdpa"
        config.vision_config._attn_implementation = "sdpa"
        initial = self.cfg.model.pretrained_path
        if not initial or not Path(initial).is_file():
            raise ValueError(
                "Qwen3.5 training requires model.pretrained_path pointing to model.safetensors"
            )
        with safe_open(initial, framework="pt", device="cpu") as weights:
            config.text_config.vocab_size = weights.get_slice(
                "model.language_model.embed_tokens.weight"
            ).get_shape()[0]
        if self.cfg.model.ar_loss_weight != 0:
            raise ValueError(
                "The Qwen3.5 LeRobot bridge supports Flow-only training (ar_loss_weight: 0)"
            )
        return config

    def load_weights(self, model, normalizer_action, normalizer_propri, **kwargs):
        load_flow_weights(
            model, load_file(self.cfg.model.pretrained_path, device="cpu")
        )
        model.set_normalizer(
            copy.deepcopy(normalizer_action), copy.deepcopy(normalizer_propri)
        )
        model.enable_input_require_grads()
        return model

    def load_dataset(self, data_config, processor, rank, world_size, **kwargs):
        from .training_data import build_training_data

        return build_training_data(
            self.cfg,
            processor,
            kwargs["normalizer_action"],
            kwargs["normalizer_propri"],
            rank,
            world_size,
        )

    def get_transformer_layer_cls(self):
        from .modeling_qwen3_5_act import Qwen3_5VLADecoderLayer

        return {Qwen3_5VLADecoderLayer}

    @property
    def default_action_lr_keywords(self):
        return [
            "action_processor",
            "q_proj_action",
            "k_proj_action",
            "v_proj_action",
            "o_proj_action",
            "mlp_action_expert",
            "input_layernorm_action",
            "post_attention_layernorm_action",
            "norm_action",
        ]

    @staticmethod
    def log_attention_implementation(logger, model):
        logger.info(
            "Qwen3.5 training: standard vision, SDPA, Flow-only, preserved checkpoint vocabulary"
        )

    def init_validation(self, *args, **kwargs):
        # This bounded chain test uses training loss; open-loop validation is separate.
        pass
