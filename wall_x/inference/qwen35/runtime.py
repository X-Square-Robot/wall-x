"""Strict, inference-only loading of Qwen3.5 checkpoints."""

import copy
import logging
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoProcessor

from wall_x.model.qact.qwen3_5 import Qwen3_5_VLAForConditionalGeneration, Qwen3_5Config
from wall_x.model.qact.qwen3_5.runtime.action.normalizer import Normalizer

from .flow import FlowMethods

logger = logging.getLogger(__name__)
SPECIAL_TOKENS = ("<|propri|>", "<|action|>", "<point>", "</point>", "<box>", "</box>")


def validate_special_token_ids(tokenizer) -> list[int]:
    """Verify the six VLA special tokens are registered as contiguous valid IDs."""
    token_ids = tokenizer.convert_tokens_to_ids(list(SPECIAL_TOKENS))
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if (
        any(tid is None or tid < 0 or tid == unk_id for tid in token_ids)
        or len(set(token_ids)) != len(SPECIAL_TOKENS)
        or token_ids != list(range(token_ids[0], token_ids[0] + len(SPECIAL_TOKENS)))
    ):
        raise ValueError(f"Unexpected Qwen3.5 special-token IDs: {token_ids}")
    return token_ids


def validate_flow_config(config):
    vla = config.vla_config
    if getattr(vla, "cerebellum", None) or getattr(vla, "physical_dynamics", None):
        raise ValueError(
            "Dual-head checkpoints are not supported by the Qwen3.5 loader"
        )
    if getattr(vla, "refiner", None) and vla.refiner.get("enabled", False):
        raise ValueError(
            "Refiner checkpoints are outside the Qwen3.5 inference contract"
        )
    if config.vision_config.model_type != "qwen3_5":
        raise ValueError("The Qwen3.5 loader requires standard Qwen3.5 vision")


def load_flow_weights(model, weights):
    """Allow only saved normalizers, tied lm_head, and the unused state projection."""
    filtered = {k: v for k, v in weights.items() if ".normalizer_" not in k}
    unused = "model.action_processor.propri_proj.weight"
    if model.config.vla_config.use_state_string_representation:
        filtered.pop(unused, None)
    result = model.load_state_dict(filtered, strict=False)
    allowed_missing = {"lm_head.weight"} if model.config.tie_word_embeddings else set()
    missing = set(result.missing_keys) - allowed_missing
    if missing or result.unexpected_keys:
        raise RuntimeError(
            f"Incompatible Qwen3.5 checkpoint: missing={sorted(missing)}, unexpected={result.unexpected_keys}"
        )
    if "lm_head.weight" in result.missing_keys:
        model.tie_weights()
    return result


class Runtime(FlowMethods):
    def __init__(self, config, *, model_class=Qwen3_5_VLAForConditionalGeneration):
        self.config = config
        self.logger = logger
        self.norm_key = self.norm_dataset_key = config.norm_key
        self.cam_names = config.cam_names
        root = Path(config.checkpoint_path)
        self.normalizer_action = Normalizer.from_ckpt(
            str(root / "normalizer_action.pth")
        )
        self.normalizer_propri = Normalizer.from_ckpt(
            str(root / "normalizer_propri.pth")
        )
        for normalizer in (self.normalizer_action, self.normalizer_propri):
            if self.norm_key not in normalizer.min:
                raise ValueError(
                    f"Unknown normalization key {self.norm_key!r}; choose one of {list(normalizer.min)}"
                )
        self.processor = AutoProcessor.from_pretrained(root, local_files_only=True)
        if type(self.processor).__name__ != "Qwen3VLProcessor":
            raise TypeError(
                f"Expected Qwen3VLProcessor, got {type(self.processor).__name__}"
            )
        self.processor.tokenizer.add_tokens(list(SPECIAL_TOKENS))
        validate_special_token_ids(self.processor.tokenizer)
        self.processor.tokenizer.padding_side = config.data_config.padding_side
        self.tokenizer_mixin = None
        self.action_mapper = None
        mc = Qwen3_5Config.from_json_file(root / "config.json")
        validate_flow_config(mc)
        mc.update_model_config(config.train_config)
        mc._attn_implementation = "sdpa"
        mc.vision_config._attn_implementation = "sdpa"
        weights_path = root / "model.safetensors"
        with safe_open(weights_path, framework="pt", device="cpu") as f:
            shape = f.get_slice("model.language_model.embed_tokens.weight").get_shape()
        # Preserve all checkpoint rows, including unused private AR tokens.
        mc.text_config.vocab_size = shape[0]
        self.model_type = "qwen3_5"
        self.role_start_symbol, self.role_end_symbol = "<|im_start|>", "<|im_end|>"
        self.vision_start_symbol, self.vision_end_symbol = (
            "<|vision_start|>",
            "<|vision_end|>",
        )
        self.image_pad_symbol, self.propri_symbol, self.action_symbol = (
            "<|image_pad|>",
            "<|propri|>",
            "<|action|>",
        )
        self.robot_type_id = None
        logger.info(
            "Constructing Wall-OSS (Qwen3.5): horizon=%s, vocab=%s",
            config.action_horizon,
            shape[0],
        )
        self.model = model_class(mc, self.processor, None)
        weights = load_file(str(weights_path), device="cpu")
        load_flow_weights(self.model, weights)
        del weights
        self.model.set_normalizer(
            copy.deepcopy(self.normalizer_action), copy.deepcopy(self.normalizer_propri)
        )
        self.model.eval().to(config.model_device)
        self.model.to_bfloat16_for_selected_params()
        logger.info("Wall-OSS (Qwen3.5) model ready: %s", config.checkpoint_path)
