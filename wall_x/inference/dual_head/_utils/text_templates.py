"""Multimodal text / tokenization helpers shared by wall-x and x2robot_dataset.

Public entry points:
- ``preprocesser_call`` — batched multimodal processor wrapper that runs
  text + image + video through a HF Processor and emits a BatchFeature.
- ``get_prologue_with_embodied_information`` — embodied system prompt
  builder (camera setup, frequency, action space).

Plus ``pad_text_input_to_target_length`` (used internally and exposed
for callers that pre-build their own BatchEncoding).
"""

import logging

import numpy as np
import torch
from transformers import BatchFeature
from transformers.tokenization_utils_base import BatchEncoding

from wall_x.inference.dual_head._utils.constants import (
    CAM_NAME_MAPPING as _CAM_NAME_MAPPING,
)
from wall_x.inference.dual_head._utils.constants import (
    FREQ_MAPPING as _FREQ_MAPPING,
)
from wall_x.inference.dual_head._utils.constants import (
    ROBOT_NAME_MAPPING as _ROBOT_NAME_MAPPING,
)
from wall_x.inference.dual_head._utils.constants import (
    X2ROBOT_ID_TO_NAME as _X2ROBOT_ID_TO_NAME,
)

logger = logging.getLogger(__name__)


def pad_text_input_to_target_length(
    text_inputs, target_length, pad_token_id=151643, padding_side="right"
):
    """Pad or truncate ``text_inputs.input_ids`` / ``attention_mask`` to ``target_length``."""
    bs, current_length = text_inputs.input_ids.shape

    if current_length < target_length:
        padding_size = target_length - current_length
        padding = torch.full(
            (bs, padding_size),
            pad_token_id,
            dtype=text_inputs.input_ids.dtype,
            device=text_inputs.input_ids.device,
        )

        if padding_side == "right":
            text_inputs["input_ids"] = torch.cat(
                [text_inputs["input_ids"], padding], dim=1
            )
        else:
            text_inputs["input_ids"] = torch.cat(
                [padding, text_inputs["input_ids"]], dim=1
            )

        if "attention_mask" in text_inputs:
            attention_padding = torch.zeros(
                (bs, padding_size),
                dtype=text_inputs.attention_mask.dtype,
                device=text_inputs.attention_mask.device,
            )
            if padding_side == "right":
                text_inputs["attention_mask"] = torch.cat(
                    [text_inputs["attention_mask"], attention_padding], dim=1
                )
            else:
                text_inputs["attention_mask"] = torch.cat(
                    [attention_padding, text_inputs["attention_mask"]], dim=1
                )

    elif current_length > target_length:
        if padding_side == "right":
            text_inputs["input_ids"] = text_inputs.input_ids[:, :target_length]
            if "attention_mask" in text_inputs:
                text_inputs["attention_mask"] = text_inputs["attention_mask"][
                    :, :target_length
                ]
        else:
            text_inputs["input_ids"] = text_inputs.input_ids[:, -target_length:]
            if "attention_mask" in text_inputs:
                text_inputs["attention_mask"] = text_inputs["attention_mask"][
                    :, -target_length:
                ]

    return text_inputs


def preprocesser_call(
    processor,
    norm_state=None,
    agent_pos_mask=None,
    images=None,
    prefix_text=None,
    postfix_text=None,
    videos=None,
    padding=False,
    padding_side="left",
    dllm=False,
    truncation=None,
    max_length=None,
    return_tensors="pt",
    pad_prefix_to_same_length=False,
    pad_to_128_multiple=True,
    state_augmentation_ratio=1,
    state_augmentation_prob=0.1,
    state_augmentation_dims=None,
    state_drop_prob=0.0,
    state_bins=256,
    rng=None,
    inference_mode=False,
) -> BatchFeature:
    """Wall-X unified multimodal preprocessor (text + images + videos).

    Produces a BatchFeature with input_ids / attention_mask / pixel_values /
    pixel_values_videos / image_grid_thw / video_grid_thw / labels. See the
    original doc (x2robot_dataset.utils.preprocessing) for detailed semantics.
    """
    batch_size = len(prefix_text)
    if rng is not None:
        np_rng = np.random.default_rng(rng.randint(0, 2**32))
    else:
        np_rng = np.random.default_rng(0)

    if images is not None and len(images) > 0:
        image_inputs = processor.image_processor(
            images=images, return_tensors=return_tensors
        )
        image_grid_thw = image_inputs["image_grid_thw"]
    else:
        image_inputs = {}
        image_grid_thw = None

    if videos is not None:
        videos_inputs = processor.image_processor(
            images=None, videos=videos, return_tensors=return_tensors
        )
        video_grid_thw = videos_inputs["video_grid_thw"]
    else:
        videos_inputs = {}
        video_grid_thw = None

    if not isinstance(prefix_text, list):
        prefix_text = [prefix_text]

    if image_grid_thw is not None:
        merge_length = processor.image_processor.merge_size**2
        index = 0
        for i in range(batch_size):
            while "<|image_pad|>" in prefix_text[i]:
                if index >= len(image_grid_thw):
                    raise Exception(
                        f"More image placeholders than available images in {prefix_text[i]}"
                    )
                prefix_text[i] = prefix_text[i].replace(
                    "<|image_pad|>",
                    "<|placeholder|>" * (image_grid_thw[index].prod() // merge_length),
                    1,
                )
                index += 1
            prefix_text[i] = prefix_text[i].replace("<|placeholder|>", "<|image_pad|>")
    if video_grid_thw is not None:
        merge_length = processor.image_processor.merge_size**2
        index = 0
        for i in range(batch_size):
            while "<|video_pad|>" in prefix_text[i]:
                prefix_text[i] = prefix_text[i].replace(
                    "<|video_pad|>",
                    "<|placeholder|>" * (video_grid_thw[index].prod() // merge_length),
                    1,
                )
                index += 1
            prefix_text[i] = prefix_text[i].replace("<|placeholder|>", "<|video_pad|>")

    if norm_state is not None:
        norm_state = (
            norm_state.cpu().numpy()
            if isinstance(norm_state, torch.Tensor)
            else norm_state
        )
        discretized_state = (
            np.digitize(norm_state, bins=np.linspace(-1, 1, state_bins + 1)[:-1]) - 1
        )
        discretized_state = discretized_state[:, 0, :]

        if np_rng.random() < state_augmentation_ratio:
            if state_augmentation_prob > 0:
                if state_augmentation_dims is not None:
                    random_mask = np.zeros(discretized_state.shape, dtype=bool)
                    dims = [
                        d
                        for d in state_augmentation_dims
                        if d < discretized_state.shape[1]
                    ]
                    if len(dims) > 0:
                        random_mask[:, dims] = (
                            np_rng.random((discretized_state.shape[0], len(dims)))
                            < state_augmentation_prob
                        )
                else:
                    random_mask = (
                        np_rng.random(discretized_state.shape) < state_augmentation_prob
                    )
                discretized_state[random_mask] = -1

        agent_pos_mask = (
            agent_pos_mask[:, 0, :].cpu().numpy().astype(bool)
            if isinstance(agent_pos_mask, torch.Tensor)
            else agent_pos_mask[:, 0, :].astype(bool)
        )

        _state_i = 0
        for i in range(batch_size):
            if "<|propri|>" in prefix_text[i]:
                if state_drop_prob > 0 and np_rng.random() < state_drop_prob:
                    prefix_text[i] = prefix_text[i].replace("<|propri|>", "")
                else:
                    state_str = " ".join(
                        map(str, discretized_state[_state_i, agent_pos_mask[_state_i]])
                    )
                    prefix_text[i] = prefix_text[i].replace("<|propri|>", state_str)
                _state_i += 1

    if not pad_prefix_to_same_length:
        text = [t + pt for t, pt in zip(prefix_text, postfix_text)]
        text_inputs = processor.tokenizer(
            text,
            return_tensors=return_tensors,
            padding=padding,
            padding_side=padding_side,
            truncation=truncation,
            max_length=max_length,
        )
        text_inputs["prefix_length"] = None
    else:
        prefix_text_input = processor.tokenizer(
            prefix_text,
            return_tensors=return_tensors,
            padding=padding,
            padding_side="left",
            truncation=truncation,
            max_length=max_length,
        )
        postfix_text_input = processor.tokenizer(
            postfix_text,
            return_tensors=return_tensors,
            padding=padding,
            padding_side="right",
            truncation=truncation,
            max_length=max_length,
        )

        if postfix_text_input.input_ids.shape[1] == 0:
            text_inputs_data = {
                "input_ids": prefix_text_input.input_ids,
                "attention_mask": prefix_text_input.attention_mask,
                "prefix_length": prefix_text_input.input_ids.shape[1],
            }
        else:
            text_inputs_data = {
                "input_ids": torch.cat(
                    [prefix_text_input.input_ids, postfix_text_input.input_ids], dim=1
                ),
                "attention_mask": torch.cat(
                    [
                        prefix_text_input.attention_mask,
                        postfix_text_input.attention_mask,
                    ],
                    dim=1,
                ),
                "prefix_length": prefix_text_input.input_ids.shape[1],
            }
        text_inputs = BatchEncoding(data=text_inputs_data)

    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = processor.tokenizer.eos_token_id

    if pad_to_128_multiple:
        _max_length = max([len(t) for t in text_inputs.input_ids])
        _target_length = 128 * ((_max_length + 127) // 128)
        text_inputs = pad_text_input_to_target_length(
            text_inputs,
            _target_length,
            pad_token_id=pad_token_id,
            padding_side=padding_side,
        )

    if not inference_mode:
        labels = torch.full_like(text_inputs.input_ids, -100)
        assistant_marker = "<|im_start|>assistant\n"
        im_end_token_id = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
        assistant_tokens = processor.tokenizer(
            "<|im_start|>assistant\n", add_special_tokens=False
        ).input_ids
        ar_first_token = (
            processor.ar_first_token
            if hasattr(processor, "ar_first_token")
            else 9999999
        )
        for i in range(batch_size):
            assistant_region = []
            text = prefix_text[i] + postfix_text[i]
            parts = text.split(assistant_marker)

            num_left_pads = 0
            for token_id in text_inputs.input_ids[i]:
                if token_id == pad_token_id:
                    num_left_pads += 1
                else:
                    break
            current_pos = num_left_pads

            for j, part in enumerate(parts):
                part_tokens = processor.tokenizer(
                    part, add_special_tokens=False
                ).input_ids
                if j == 0:
                    current_pos += len(part_tokens)
                    continue

                ar_is_action = False
                for k in range(current_pos + 1, len(text_inputs.input_ids[i]), 1):
                    if (
                        not ar_is_action
                        and text_inputs.input_ids[i][k] >= ar_first_token
                    ):
                        ar_is_action = True
                    if text_inputs.input_ids[i][k] == im_end_token_id:
                        assistant_region.append(
                            (current_pos + len(assistant_tokens), k + 2, ar_is_action)
                        )
                        break
                current_pos += len(part_tokens) + 3

            for s, e, ar_is_action in assistant_region:
                if ar_is_action and dllm:
                    labels[i][s + 1 : e - 1] = text_inputs.input_ids[i][s : e - 2]
                else:
                    labels[i][s:e] = text_inputs.input_ids[i][s:e]

        labels[labels == processor.tokenizer.encode("<|action|>")[0]] = -100
        labels[labels == processor.tokenizer.encode("<|propri|>")[0]] = -100
        labels[labels == processor.tokenizer.pad_token_id] = -100

        if (labels != -100).any().item():
            text_inputs["labels"] = labels
        else:
            text_inputs["labels"] = None
    else:
        text_inputs["labels"] = None

    return BatchFeature(data={**text_inputs, **image_inputs, **videos_inputs})


def get_prologue_with_embodied_information(
    dataset_name, cam_mapping, robot_id, uid, config
):
    """Build the embodied system prompt header (robot / cameras / frequency / action space)."""
    try:
        role_start_symbol = "<|im_start|>"
        role_end_symbol = "<|im_end|>"

        prologue = (
            f"{role_start_symbol}system\n"
            "You are an embodied vision-language-action (VLA) model "
            "controlling the robot with language instructions."
        )

        if dataset_name in _ROBOT_NAME_MAPPING.keys():
            if dataset_name in ["x2_normal", "ex_normal"]:
                embodiment = _X2ROBOT_ID_TO_NAME.get(robot_id)
                if embodiment is None:
                    embodiment = _ROBOT_NAME_MAPPING[dataset_name]
                    logger.warning(
                        "robot_id %r not found in X2ROBOT_ID_TO_NAME; "
                        "falling back to dataset embodiment %r",
                        robot_id,
                        embodiment,
                    )
                prologue += f"\n Embodiment: {embodiment}"
            else:
                prologue += f"\n Embodiment: {_ROBOT_NAME_MAPPING[dataset_name]}"

        prologue += "\n Camera Setup:"
        for cam_file_name, cam_name in cam_mapping.items():
            prologue += f" {_CAM_NAME_MAPPING[cam_name]},"

        prologue += f"\n Frequency: {_FREQ_MAPPING[dataset_name]}HZ"

        if not hasattr(config, "use_relative_action") or not config.use_relative_action:
            prologue += "\n Action Space: Abs EEF"
        else:
            prologue += "\n Action Space: Rel EEF"

        prologue += f"\n{role_end_symbol}\n"

        return prologue

    except Exception as e:
        raise RuntimeError(
            f"[PrologueError] uid={uid} | dataset={dataset_name} | "
            f"robot_id={robot_id} | error={repr(e)}"
        ) from e


__all__ = [
    "preprocesser_call",
    "get_prologue_with_embodied_information",
    "pad_text_input_to_target_length",
]
