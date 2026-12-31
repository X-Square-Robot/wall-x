"""Qwen3.5 dual-head model. Keep operator imports independent of model loading."""


def __getattr__(name):
    if name == "Qwen3_5Config":
        from .configuration_qwen3_5 import Qwen3_5Config

        return Qwen3_5Config
    if name == "Qwen3_5_VLAForConditionalGeneration":
        from .modeling_qwen3_5_act import Qwen3_5_VLAForConditionalGeneration

        return Qwen3_5_VLAForConditionalGeneration
    raise AttributeError(name)
