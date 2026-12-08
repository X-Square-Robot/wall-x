import contextlib
from collections.abc import Mapping

import numpy as np
import torch
from PIL import Image
from qwen_vl_utils.vision_process import smart_resize as qwen_smart_resize
from transformers import BatchFeature

from wall_x._vendor.x2robot_utils.text_templates import (
    _PUBLIC_CAMERA_LABELS as _CAM_NAME_MAPPING,
)
from wall_x._vendor.x2robot_utils.text_templates import (
    get_prologue_with_embodied_information,
    preprocesser_call,
)
from wall_x.inference.qwen35.dataset_v2 import (
    InferenceDataConfig,
    dataset_v2_smart_resize,
    inject_dataset_v2_state_strings,
    replace_state_schema_placeholder,
)
from wall_x.inference.qwen35.infer_config import (
    resolve_embodiment_type,
    resolve_prompt_dataset_family,
)
from wall_x.utils.timers import ScopeTimer, timer


def move_to_cuda(obj, device="cuda"):
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    elif isinstance(obj, (dict, BatchFeature)):
        return {k: move_to_cuda(v, device) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [move_to_cuda(v, device) for v in obj]
    elif isinstance(obj, tuple):
        return tuple(move_to_cuda(v, device) for v in obj)
    else:
        return obj


class FlowMethods:
    @timer
    def construct_model_input(
        self, observation, prefix_text, postfix_text, pad_prefix=False
    ):
        batch_size = len(observation)
        dataset_names = [self.norm_dataset_key] * batch_size
        self.logger.debug("[NormDebug] dataset_names=%s", dataset_names)
        is_dataset_v2 = self.config.cfg.data.dataset_type == "x2robot_v2"
        # ``padding_side`` is a real field on the data config, resolved from the
        # checkpoint (see build_inference_data_config); no dataset_type guess.
        padding_side = self.config.data_config.padding_side
        state_bins = getattr(
            self.config.data_config,
            "state_bins",
            self.config.train_config.get("data", {}).get("state_bins", 256),
        )
        use_state_string = getattr(
            self.config.data_config,
            "use_state_string_representation",
            self.config.train_config.get("use_state_string_representation", False),
        )
        state_keep_dims = (
            self.config.data_config.epilogue_params.get(
                "state_string_keep_dims_by_dataset", {}
            )
            if isinstance(self.config.data_config, InferenceDataConfig)
            else {}
        )

        additional_inputs = {}

        # -------- proprioception / masks (batch) --------
        agent_pos_list = []
        agent_pos_mask_list = []
        dof_mask_list = []
        for obs in observation:
            if "robot_state_action_data" in obs:
                robot_state_action_data = obs["robot_state_action_data"]

                agent_pos = torch.from_numpy(robot_state_action_data.agent_pos)
                if agent_pos.dim() == 2:
                    agent_pos = agent_pos.unsqueeze(0)
                agent_pos_list.append(agent_pos)

                agent_pos_mask = torch.from_numpy(
                    robot_state_action_data.agent_pos_mask
                )
                if agent_pos_mask.dim() == 2:
                    agent_pos_mask = agent_pos_mask.unsqueeze(0)
                agent_pos_mask_list.append(agent_pos_mask)

                dof_mask = torch.from_numpy(robot_state_action_data.dof_mask)
                if dof_mask.dim() == 1:
                    dof_mask = dof_mask.unsqueeze(0)
                dof_mask_list.append(dof_mask)

        # cat: [B, T, D] / [B, ...]
        if len(agent_pos_list) > 0:
            agent_pos = torch.cat(agent_pos_list, dim=0)
            agent_pos_mask = torch.cat(agent_pos_mask_list, dim=0)
            dof_mask = torch.cat(dof_mask_list, dim=0)

            if self.normalizer_propri is not None:
                agent_pos = self.normalizer_propri.normalize_data(
                    agent_pos, dataset_names
                )

            additional_inputs["proprioception"] = agent_pos.detach()
            additional_inputs["agent_pos_mask"] = agent_pos_mask
            additional_inputs["dof_mask"] = dof_mask

        # -------- images (flattened, in placeholder scan order) --------
        with ScopeTimer("resize_images"):
            # TODO[KC]: optimize this using batch processing
            image_inputs = []
            all_image_sizes = []
            for obs in observation:
                current_image_inputs = self._observation_images(obs)
                image_inputs.extend(current_image_inputs)
                all_image_sizes.extend(
                    [
                        (
                            image_i.size
                            if isinstance(image_i, Image.Image)
                            else (image_i.shape[1], image_i.shape[0])
                        )
                        for image_i in current_image_inputs
                    ]
                )

        additional_inputs["image_size"] = all_image_sizes

        state_was_injected = bool(
            use_state_string
            and state_keep_dims
            and "proprioception" in additional_inputs
        )
        if state_was_injected:
            prefix_text = inject_dataset_v2_state_strings(
                prefix_text,
                additional_inputs["proprioception"],
                additional_inputs["agent_pos_mask"],
                dataset_names,
                state_bins=state_bins,
                keep_dims_by_dataset=state_keep_dims,
                state_drop=bool(getattr(self.config, "state_drop", False)),
            )

        with ScopeTimer("preprocesser_call"):
            inputs = preprocesser_call(
                processor=self.model.processor,
                prefix_text=prefix_text,
                postfix_text=postfix_text,
                images=image_inputs,
                videos=None,
                padding=True,
                padding_side=padding_side,
                # Right truncation would drop the trailing action tokens.
                truncation=False,
                return_tensors="pt",
                max_length=None,
                pad_to_128_multiple=False,
                pad_prefix_to_same_length=pad_prefix,
                norm_state=(
                    additional_inputs["proprioception"]
                    if "proprioception" in additional_inputs
                    and use_state_string
                    and not state_was_injected
                    else None
                ),
                agent_pos_mask=(
                    additional_inputs["agent_pos_mask"]
                    if "agent_pos_mask" in additional_inputs
                    else None
                ),
                state_augmentation_prob=0.0,
                state_drop_prob=(
                    1.0 if getattr(self.config, "state_drop", False) else 0.0
                ),
                state_augmentation_ratio=0.0,
                state_bins=state_bins,
                inference_mode=True,
            )

        if is_dataset_v2:
            max_seq_length = self.config.data_config.max_seq_length
            sequence_lengths = inputs["attention_mask"].sum(dim=1)
            overlong = sequence_lengths > max_seq_length
            if bool(overlong.any().item()):
                rows = overlong.nonzero(as_tuple=True)[0].tolist()
                details = {row: int(sequence_lengths[row].item()) for row in rows}
                raise ValueError(
                    "Inference input exceeds the training max_seq_length without "
                    "truncation: "
                    f"limit={max_seq_length}, rows={details}, "
                    f"images={len(image_inputs)}, "
                    f"action_horizon={self.config.action_horizon}"
                )

        with ScopeTimer("convert_action_token_id and post "):
            action_token_id = self.model.processor.tokenizer.convert_tokens_to_ids(
                "<|action|>"
            )
            flow_action_mask = inputs["input_ids"] == action_token_id
            additional_inputs["moe_token_types"] = flow_action_mask
            additional_inputs["dataset_names"] = dataset_names

            inputs.update(additional_inputs)
            inputs = move_to_cuda(inputs, self.config.model_device)

        return inputs

    @timer
    def get_text_for_action(self, instruction):
        text_type = getattr(self.config.data_config, "text_processor_type", "")
        text_params = getattr(self.config.data_config, "text_processor_params", {})
        dataset_text_processor = self._get_dataset_v2_text_processor(text_type)
        prologue = self._get_action_prologue(text_params, dataset_text_processor)
        user_request = f"{self.role_start_symbol}user\nObservation:"
        for cam_name in self.cam_names:
            if dataset_text_processor is not None:
                display_name = dataset_text_processor.cam_name_mapping.get(
                    cam_name, cam_name
                )
            else:
                display_name = _CAM_NAME_MAPPING[cam_name]
            user_request += (
                f" {display_name}: {self.vision_start_symbol}"
                f"{self.image_pad_symbol}{self.vision_end_symbol}"
            )
        text_prompt = f"\nPredict the next action in robot action.\nProprioception: {self.propri_symbol}\n"

        if text_type == "wallx_task_instruction":
            if isinstance(instruction, Mapping):
                task = self._sanitize_runtime_instruction(
                    instruction.get("task", ""), text_params
                )
                subtask = self._sanitize_runtime_instruction(
                    instruction.get("subtask", instruction.get("detail", "")),
                    text_params,
                )
            else:
                task = self._sanitize_runtime_instruction(instruction, text_params)
                subtask = ""
            instruction_lines = []
            if task:
                instruction_lines.append(f"Task: {task}")
            if subtask:
                instruction_lines.append(f"Instruction: {subtask}")
            instruction_text = "\n".join(instruction_lines)
            user_message = (
                f"{user_request}\n{instruction_text}{text_prompt}"
                f"{self.role_end_symbol}\n"
            )
        else:
            user_message = (
                f"{user_request}\n{self._instruction_label()}: {instruction}{text_prompt}"
                f"{self.role_end_symbol}\n"
            )
        assistant_message = f"{self.role_start_symbol}assistant\n"
        configured_horizon = int(
            text_params.get("action_chunk_size", self.config.action_horizon)
        )
        if configured_horizon != self.config.action_horizon:
            raise ValueError(
                "text processor action_chunk_size does not match inference "
                f"action_horizon: {configured_horizon} != {self.config.action_horizon}"
            )
        # Dataset V2 strips <|action_ar|><|im_end|> when no ground-truth AR
        # action is present. Online flow inference follows that exact branch.
        flow_action = f"{self.action_symbol * configured_horizon}"

        prefix_text = prologue + user_message + assistant_message
        if isinstance(self.config.data_config, InferenceDataConfig):
            prefix_text = replace_state_schema_placeholder(
                prefix_text, self.config.data_config
            )
        postfix_text = flow_action

        return prefix_text, postfix_text

    def _configured_system_prompt(self):
        return (self.config.train_config.get("data") or {}).get("system_prompt")

    def _instruction_label(self):
        data = self.config.train_config.get("data") or {}
        return data.get("instruction_label") or "Instruction"

    def _get_action_prologue(self, text_params, dataset_text_processor):
        """Build the saved Flow inference system prompt."""
        system_prompt = self._configured_system_prompt()
        if system_prompt:
            return (
                f"{self.role_start_symbol}system\n"
                f"{system_prompt}{self.role_end_symbol}\n"
            )
        use_embodied_ratio = text_params.get(
            "use_embodied_prompt_ratio",
            self.config.train_config["data"].get("use_embodied_system_prompt_ratio", 0),
        )
        if float(use_embodied_ratio) <= 0:
            return (
                f"{self.role_start_symbol}system\n"
                f"You are a helpful assistant.{self.role_end_symbol}\n"
            )

        prompt_dataset_family = resolve_prompt_dataset_family(self.norm_key)
        cam_name_mapping = {cam_name: cam_name for cam_name in self.cam_names}
        if dataset_text_processor is not None:
            embodiment_type = getattr(self.config, "embodiment_type", None)
            if embodiment_type is None:
                embodiment_type = resolve_embodiment_type(
                    getattr(self.config, "robot_type", "desktop"),
                    prompt_dataset_family,
                )
            return dataset_text_processor._build_embodied_prologue(
                prompt_dataset_family,
                cam_name_mapping,
                str(getattr(self.config, "robot_id", "")),
                "",
                embodiment_type=embodiment_type,
            )
        return get_prologue_with_embodied_information(
            dataset_name=prompt_dataset_family,
            cam_mapping=cam_name_mapping,
            robot_id=self.config.robot_id,
            uid="",
            config=self.config.data_config,
        )

    @staticmethod
    def _sanitize_runtime_instruction(value, text_params):
        words = str(value or "").strip().split()
        max_words = int(text_params.get("max_instruction_words", 256))
        if len(words) > max_words:
            raise ValueError(
                "Runtime instruction exceeds the Dataset V2 text processor "
                f"limit: words={len(words)}, max_instruction_words={max_words}"
            )
        return " ".join(words)

    def _get_dataset_v2_text_processor(self, text_type):
        """Public builds have no Dataset V2 text processor; use generic prompts."""
        del text_type
        return None

    def _observation_images(self, observation):
        """Model images of one observation, in prompt placeholder order."""
        return self._resize_camera_images(observation)

    def _resize_camera_images(self, observation):
        # Keep checkpoint-aligned PIL preprocessing independent of the shared
        # launcher's Qwen2.5 fast-preprocessing environment defaults.
        return self._resize_images(observation)

    def _action_prompt(self, observation, instruction):
        """(prefix, postfix) text of a flow-action request for ``observation``."""
        return self.get_text_for_action(instruction)

    @timer
    def _resize_images(self, observation):
        image_inputs = []
        for key in self.cam_names:
            if key not in observation:
                continue
            current_obs = observation[key]
            if isinstance(current_obs, np.ndarray):
                img_pil = Image.fromarray(current_obs)
            elif isinstance(current_obs, Image.Image):
                img_pil = current_obs
            else:
                raise ValueError(f"Unsupported image type: {type(current_obs)}")
            orig_width, orig_height = img_pil.size
            target_size = self.config.data_config.resolution.get(key, -1)
            if target_size != -1:
                if orig_width > orig_height:
                    current_width = target_size
                    current_height = int(target_size * orig_height / orig_width)
                else:
                    current_height = target_size
                    current_width = int(target_size * orig_width / orig_height)
            else:
                current_width, current_height = orig_width, orig_height

            use_dataset_resize = getattr(
                self.config.data_config, "dataset_type", ""
            ) == "x2robot_v2" or getattr(
                self.config.data_config, "vision_processor_type", ""
            ) in (
                "qwen3",
                "qwen3_5",
            )
            resize_fn = (
                dataset_v2_smart_resize if use_dataset_resize else qwen_smart_resize
            )
            resized_height, resized_width = resize_fn(
                current_height,
                current_width,
                factor=self.config.data_config.image_factor,
                min_pixels=self.config.data_config.min_pixels,
                max_pixels=self.config.data_config.max_pixels,
            )
            # Dataset V2 validation performs one resize from the original image
            # using torchvision BICUBIC. PIL's BICUBIC path is equivalent here
            # and avoids the old two-stage interpolation.
            resized_img = img_pil.resize(
                (resized_width, resized_height), Image.Resampling.BICUBIC
            )
            if not self._passes_pil_images():
                resized_img = torch.from_numpy(np.array(resized_img)).to(
                    self.config.model_device
                )
            image_inputs.append(resized_img)

        return image_inputs

    def _passes_pil_images(self):
        if getattr(self.config, "image_resize", "training") == "serving":
            return False
        qwen_types = ("qwen3", "qwen3_5")
        return (
            getattr(self.config.data_config, "vision_processor_type", "") in qwen_types
            or self.config.train_config.get("model_type") in qwen_types
        )

    def infer_flow_action(self, observation, instruction):
        self.logger.info("generating flow action")
        self.logger.info(f"flow action instruction: {instruction}")

        prefix_text, postfix_text = self._action_prompt(observation, instruction)
        model_input = self.construct_model_input(
            [observation], [prefix_text], [postfix_text]
        )

        with ScopeTimer("generate_flow_action"):
            model_output = self._generate_flow_from_model_input(model_input)

        self.logger.info("flow action generated")

        model_output["robot_state_action_data"] = observation["robot_state_action_data"]
        model_output["robot_state_action_data"].save_action_data(
            model_output["predict_action"]
        )
        self.logger.info("saved flow action to robot_state_action_data")
        return model_output

    def _generate_flow_from_model_input(self, model_input, init_noise=None):
        generate_kwargs = {
            "action_horizon": self.config.action_horizon,
            "action_dim": self.config.action_dim,
            "num_inference_timesteps": self.config.num_inference_timesteps,
            **model_input,
        }
        if init_noise is not None:
            generate_kwargs["init_noise"] = init_noise
        if self.model_type != "qwen3_5":
            padding_list = []
            for dataset_name in model_input["dataset_names"]:
                padding_list.append(
                    torch.zeros_like(self.normalizer_action.delta[dataset_name])
                    .unsqueeze(0)
                    .to("cpu")
                )
            padding = torch.cat(padding_list, dim=0)
            generate_kwargs["padding_action"] = self.normalizer_action.normalize_data(
                padding, model_input["dataset_names"]
            ).to(model_input["input_ids"].device)
        with self._inference_autocast():
            return self.model.generate_flow_action(**generate_kwargs)

    def _inference_autocast(self):
        """bf16 autocast for Qwen3.5 on CUDA, as in training.

        The model intentionally keeps selected normalization parameters in
        fp32, so invoking it without autocast produces a bf16/float LayerNorm
        dtype mismatch.
        """
        device_type = str(self.config.model_device).split(":", 1)[0]
        if self.model_type == "qwen3_5" and device_type == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()
