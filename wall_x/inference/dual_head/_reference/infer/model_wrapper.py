import copy
import os
import re
from collections.abc import Mapping

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from transformers import BatchFeature

from wall_x._vendor.harrix.serving._wallx_infer.logger import InferLogger
from wall_x.inference.dual_head._reference.infer.infer_config import (
    InferConfig,
    resolve_embodiment_type,
    resolve_prompt_dataset_family,
)
from wall_x.inference.dual_head._reference.serving import v24_guards
from wall_x.inference.dual_head._reference.utils.dataset_v2 import (
    InferenceDataConfig,
    build_dataset_v2_text_processor,
    inject_dataset_v2_state_strings,
    replace_state_schema_placeholder,
    resize_camera,
    validate_inference_data_semantics,
)
from wall_x.inference.dual_head._utils.constants import (
    CAM_NAME_MAPPING as _CAM_NAME_MAPPING,
)
from wall_x.inference.dual_head._utils.text_templates import (
    get_prologue_with_embodied_information,
    preprocesser_call,
)
from wall_x.model.qact.qwen3_5.runtime.action.normalizer import (
    NORM_KEY_SEP,
    Normalizer,
    make_norm_key,
)
from wall_x.utils.timers import ScopeTimer, timer

_PREPROC_POOL = None


def _preproc_pool():
    """Thread pool for per-camera CPU preprocessing (PIL resize); HARRIX_PARALLEL_PREPROC=0 turns it off."""
    global _PREPROC_POOL
    if os.environ.get("HARRIX_PARALLEL_PREPROC", "1") == "0":
        return None
    if _PREPROC_POOL is None:
        from concurrent.futures import ThreadPoolExecutor

        _PREPROC_POOL = ThreadPoolExecutor(
            max_workers=4,
            thread_name_prefix="wall_x.inference.dual_head._reference-preproc",
        )
    return _PREPROC_POOL


def move_to_cuda(obj, device="cuda"):
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    elif isinstance(obj, (dict, BatchFeature)):
        return {k: move_to_cuda(v, device) for (k, v) in obj.items()}
    elif isinstance(obj, list):
        return [move_to_cuda(v, device) for v in obj]
    elif isinstance(obj, tuple):
        return tuple((move_to_cuda(v, device) for v in obj))
    else:
        return obj


def _normalizer_key_set(normalizer) -> set[str]:
    if normalizer is None:
        return set()
    if hasattr(normalizer, "min") and hasattr(normalizer, "delta"):
        return set(normalizer.min.keys()) & set(normalizer.delta.keys())
    if hasattr(normalizer, "mean") and hasattr(normalizer, "std"):
        return set(normalizer.mean.keys()) & set(normalizer.std.keys())
    return set()


_ALLOWED_PROMPT_DATASET_FAMILIES = ("", "ex_normal")


def _current_serving_settings():
    try:
        from wall_x.inference.dual_head._reference.serving.settings import (
            current_serving_settings,
        )

        return current_serving_settings()
    except ImportError:
        return None


class WallxModelWrapper:
    def __init__(
        self, config: InferConfig, *, training: bool = False, shared_model=None
    ):
        self.training_mode = bool(training)
        self.config = config
        if isinstance(config.data_config, InferenceDataConfig):
            validate_inference_data_semantics(config.data_config, config.action_horizon)
        self.logger = InferLogger.get_model_logger("WallxModelWrapper")
        self.norm_key = self.config.norm_key
        prompt_override = os.environ.get("SERVE_PROMPT_DATASET_FAMILY", "").strip()
        if not prompt_override:
            s = _current_serving_settings()
            prompt_override = (getattr(s, "prompt_dataset_family", None) or "").strip()
        if prompt_override not in _ALLOWED_PROMPT_DATASET_FAMILIES:
            raise ValueError("Unsupported SERVE_PROMPT_DATASET_FAMILY")
        self.prompt_dataset_family = prompt_override or resolve_prompt_dataset_family(
            self.norm_key
        )
        self.logger.info(
            "prompt_dataset_family=%s; normalization remains %s",
            self.prompt_dataset_family,
            self.norm_key,
        )
        self._register_normalizers()
        self.logger.info(
            "Normalizers registered: requested=%s end_effector_type=%s resolved=%s",
            self.norm_key,
            getattr(self.config, "end_effector_type", None),
            self.norm_dataset_key,
        )
        self._load_processor()
        if shared_model is None:
            self._load_model()
            self.load_ckpt()
        else:
            if training or shared_model.training:
                raise ValueError("Only an inference model can be shared")
            self.model = shared_model
            self._normalizer_gate()
            self._init_pd()
        self.logger.info(f"Model {self.config.checkpoint_path} loaded")
        self.robot_type_id = None
        if self.tokenizer_mixin is not None:
            robot_type = getattr(self.config, "robot_type", None)
            if robot_type:
                self.tokenizer_mixin.init_inference(robot_type=robot_type)
                if hasattr(self.tokenizer_mixin, "robot_type_id"):
                    self.robot_type_id = self.tokenizer_mixin.robot_type_id
                    if self.robot_type_id is not None:
                        self.logger.info(
                            f"Initialized robot_type_id: {self.robot_type_id} from robot_type: {robot_type}"
                        )
        self.role_start_symbol = "<|im_start|>"
        self.role_end_symbol = "<|im_end|>"
        self.vision_start_symbol = "<|vision_start|>"
        self.vision_end_symbol = "<|vision_end|>"
        self.image_pad_symbol = "<|image_pad|>"
        self.propri_symbol = "<|propri|>"
        self.action_symbol = "<|action|>"
        self.cam_names = self.config.cam_names

    def _resolve_norm_key(self):
        available_action_keys = _normalizer_key_set(self.normalizer_action)
        available_propri_keys = _normalizer_key_set(self.normalizer_propri)
        available_keys = sorted(available_action_keys & available_propri_keys)
        self.norm_dataset_key = self.norm_key
        if not available_keys:
            raise ValueError("No common action and proprioception normalizer scope")
        eet = getattr(self.config, "end_effector_type", None)
        if eet:
            composite = make_norm_key(self.norm_key, eet)
            if composite in available_keys:
                self.norm_dataset_key = composite
                return
            raise RuntimeError(
                f"Explicit end_effector_type requires an exact composite normalizer key, but {composite!r} is unavailable. available_keys={available_keys}"
            )
        if self.norm_key in available_keys:
            self.norm_dataset_key = self.norm_key
            return
        composite_matches = [
            k for k in available_keys if k.startswith(f"{self.norm_key}{NORM_KEY_SEP}")
        ]
        if len(composite_matches) == 1:
            self.norm_dataset_key = composite_matches[0]
            return
        if len(composite_matches) > 1:
            raise RuntimeError(
                f"norm_key={self.norm_key!r} matches multiple end_effector_types {composite_matches}; set InferConfig.end_effector_type (e.g. --model-config.end-effector-type <ee>) to disambiguate."
            )
        prefix_matches = [
            k for k in available_keys if k.startswith(f"{self.norm_key}_")
        ]
        if len(prefix_matches) == 1:
            self.norm_dataset_key = prefix_matches[0]
            return
        if len(available_keys) == 1:
            self.norm_dataset_key = available_keys[0]
            return
        self.logger.warning(
            "[NormDebug] norm_key=%s not found in normalizer. available_keys=%s",
            self.norm_key,
            available_keys,
        )

    def _load_processor(self):
        from transformers import AutoProcessor

        self.processor = AutoProcessor.from_pretrained(
            self.config.cfg.model.processor_path, use_fast=True, local_files_only=True
        )
        self.processor.tokenizer.padding_side = "left"
        required = ["<|propri|>", "<|action|>"] + (
            self.config.train_config.get("new_special_tokens") or []
        )
        if any((x not in self.processor.tokenizer.get_vocab() for x in required)):
            raise ValueError("Checkpoint processor is missing required tokens")
        self.action_mapper = None
        self.tokenizer_mixin = None

    def _load_model(self):
        from wall_x.model.qact.qwen3_5.modeling_qwen3_5_act import (
            Qwen3_5_VLAForConditionalGeneration,
        )

        self.ModelClass = Qwen3_5_VLAForConditionalGeneration
        self.model_type = "qwen3_5"
        self.logger.info("Building Qwen3.5 dual-head model")
        from transformers.initialization import no_init_weights

        # All parameters are checked and loaded below; avoid randomizing weights.
        with no_init_weights():
            self.model = self.ModelClass(self.config.model_config, self.processor, None)
        self.model.tie_weights()
        if self.training_mode:
            self.model.float()
        else:
            self.model.to_bfloat16_for_selected_params()

    def load_ckpt(self, checkpoint_path=None):
        path = checkpoint_path or self.config.checkpoint_path
        self.logger.info("Loading dual-head weights from %s", path)
        state = load_file(os.path.join(path, "model.safetensors"), device="cpu")
        normalizer_prefixes = (
            "model.action_processor.normalizer_action.",
            "model.action_processor.normalizer_propri.",
        )
        # The saved vocabulary includes padded/action tokens beyond the base config.
        embedding_key = "model.language_model.embed_tokens.weight"
        vocab_size = state[embedding_key].shape[0]
        if vocab_size < len(self.processor.tokenizer):
            raise ValueError(
                "Checkpoint vocabulary is smaller than the serving tokenizer"
            )
        self.model.resize_token_embeddings(vocab_size, mean_resizing=False)
        if "lm_head.weight" not in state:
            if (
                self.model.lm_head.weight
                is not self.model.get_input_embeddings().weight
            ):
                raise ValueError(
                    "Missing lm_head.weight is only valid for tied embeddings"
                )
            state["lm_head.weight"] = state[embedding_key]
        state = {
            k: v
            for (k, v) in state.items()
            if not any((k.startswith(p) for p in normalizer_prefixes))
        }
        own = self.model.state_dict()
        missing = sorted(set(own) - set(state))
        unexpected = sorted(set(state) - set(own))
        shapes = [k for k in set(own) & set(state) if own[k].shape != state[k].shape]
        if missing or unexpected or shapes:
            raise ValueError(
                f"Checkpoint mismatch: missing={missing[:10]}, unexpected={unexpected[:10]}, shapes={shapes[:10]}"
            )
        self.model.load_state_dict(state, strict=True)
        del state
        self.model.set_normalizer(
            copy.deepcopy(self.normalizer_action), copy.deepcopy(self.normalizer_propri)
        )
        self._normalizer_gate()
        self.model.train(self.training_mode)
        if not self.training_mode:
            self.model.to_bfloat16_for_selected_params()
        self.model.to(self.config.model_device)
        self._init_pd()

    def _init_pd(self):
        """Bind the shared model to this wrapper's request-local preprocessing."""
        from wall_x.inference.dual_head._reference.infer.physical_dynamics.serving import (
            PdServing,
        )

        self.pd = PdServing(
            self.model,
            self.config.train_config["data"]["dataset_config_path"],
            nfe=self.config.num_inference_timesteps,
            H=self.config.action_horizon,
        )
        if (
            self.pd.hook.normalizer_for(self.norm_key, self.config.end_effector_type)
            is None
        ):
            raise ValueError("Missing physical dynamics statistics for this embodiment")
        self._load_control_context()
        self.logger.info(
            "Dual-head checkpoint loaded; strict tensor and normalizer checks passed"
        )

    def _load_control_context(self):
        """SERVE_CONTROL_CONTEXT_FILE (wall_x.inference.dual_head._reference/serving/control_context.py, off by default): the robot's master-follow
        parameters for Physical Dynamics G[20:34]. Any inconsistency (embodiment, robot id, codes) stops the server.
        """
        try:
            from wall_x.inference.dual_head._reference.serving import (
                control_context as _cc,
            )
        except ImportError:
            return
        if not _cc.enabled():
            if self.pd is None:
                self.control_context = None
            return
        if self.pd is None:
            if bool(_cc.configured_path()) or os.environ.get(_cc.ENV_CLIENT) == "1":
                raise ValueError(
                    f"{_cc.ENV_FILE} / {_cc.ENV_CLIENT} are only defined for 2612-2B (Physical Dynamics) models"
                )
            self.control_context = None
            return
        ctx = _cc.from_env(
            getattr(self.config, "embodiment_type", None),
            getattr(self.config, "robot_id", None),
        )
        hook_cfg = getattr(getattr(self.pd, "hook", None), "config", None)
        table = _cc.check_training_table(
            ctx,
            (
                None
                if hook_cfg is None
                else hook_cfg.get("ctrl_params") or {"enabled": False}
            ),
        )
        self.pd.control_context = ctx
        if ctx is None:
            self.logger.info(
                "[ControlContext] no file; client overrides %s",
                "accepted" if _cc.client_override_enabled() else "off",
            )
        else:
            info = ctx.info()
            self.logger.info(
                "[ControlContext] %s sha256 %s robot %s %s: left %s right %s (%d G[20:34] slots, client override %s; %s)",
                info["file"],
                info["sha256"],
                info["robot_id"],
                info["embodiment"],
                info["left"],
                info["right"],
                info["slots_set"],
                _cc.client_override_enabled(),
                table,
            )
        rec = _cc.write_startup_record(ctx)
        if rec:
            self.logger.info("[ControlContext] startup record %s", rec)

    def _normalizer_gate(self):
        for kind in ("action", "propri"):
            ref = torch.load(
                os.path.join(self.config.checkpoint_path, f"normalizer_{kind}.pth"),
                map_location="cpu",
                weights_only=True,
            )
            ref = {k: v for (k, v) in ref.items() if torch.is_tensor(v)}
            used = getattr(
                self.model.action_preprocessor, f"normalizer_{kind}"
            ).state_dict()
            if set(ref) != set(used) or any(
                (not torch.equal(ref[k], used[k].cpu()) for k in ref)
            ):
                raise ValueError(f"{kind} normalizer does not match checkpoint")

    def _register_normalizers(self):
        self.normalizer_action = Normalizer.from_ckpt(
            self.config.normalizer_action_path
        )
        self.normalizer_propri = Normalizer.from_ckpt(
            self.config.normalizer_propri_path
        )
        self._resolve_norm_key()
        if self.norm_key == "libero_panda":
            if self.norm_dataset_key != "libero_panda/gripper":
                raise ValueError("Expected dedicated LIBERO gripper statistics")
        elif self.norm_dataset_key != "ex_normal/gripper-G":
            raise ValueError(
                "Only ex_normal/gripper-G is validated for desktop serving"
            )

    @timer
    def construct_model_input(
        self, observation, prefix_text, postfix_text, pad_prefix=False
    ):
        dataset_names = [self.norm_dataset_key] * len(observation)
        is_dataset_v2 = self.config.cfg.data.dataset_type == "x2robot_v2"
        padding_side = (
            getattr(self.config.data_config, "padding_side", "right")
            if is_dataset_v2
            else "left"
        )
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
        with ScopeTimer("resize_images"):
            image_inputs = [
                image
                for obs in observation
                for image in self.resize_observation_images(obs)
            ]
        additional_inputs["image_size"] = [image.size for image in image_inputs]
        state_was_injected = bool(
            use_state_string
            and state_keep_dims
            and ("proprioception" in additional_inputs)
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
                truncation=not is_dataset_v2,
                return_tensors="pt",
                max_length=None if is_dataset_v2 else 1000,
                pad_to_128_multiple=False,
                pad_prefix_to_same_length=pad_prefix,
                norm_state=(
                    additional_inputs["proprioception"]
                    if "proprioception" in additional_inputs
                    and use_state_string
                    and (not state_was_injected)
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
                    f"Inference input exceeds the training max_seq_length without truncation: limit={max_seq_length}, rows={details}, images={len(image_inputs)}, action_horizon={self.config.action_horizon}"
                )
        with ScopeTimer("convert_action_token_id and post "):
            action_token_id = self.model.processor.tokenizer.convert_tokens_to_ids(
                "<|action|>"
            )
            flow_action_mask = inputs["input_ids"] == action_token_id
            additional_inputs["moe_token_types"] = flow_action_mask
            additional_inputs["dataset_names"] = dataset_names
            inputs.update(additional_inputs)
        return move_to_cuda(inputs, self.config.model_device)

    @timer
    def _warn_think_unmasked(self):
        """T1 (user 09-28): with visible_predict_ar_ratio 0 training labels the empty think block as ar_predict, i.e.
        hides it from every flow token and rewinds the flow RoPE by its length.  Serving that injects it must give
        matching masks or no injected think block (SERVE_PER_TURN_THINK=0);
        otherwise the action tokens see the think block 4 positions late -- say so once instead of silently.
        """
        if getattr(self, "_think_warned", False):
            return
        self._think_warned = True
        ep = getattr(self.config.data_config, "epilogue_params", None) or {}
        if float(ep.get("visible_predict_ar_ratio", 0.0)) != 0.0:
            return
        pd = getattr(self, "pd", None)
        if pd is not None and getattr(pd, "think_mask", False):
            return
        self.logger.warning(
            "[THINK] per_turn_think injects an empty think block, but training hides it from the action tokens (visible_predict_ar_ratio 0) and this path builds no ar_predict mask: actions see it at +4 RoPE positions.  Production: SERVE_PER_TURN_THINK=0 (T1); PD path also supports PD_THINK_AR_MASK=1."
        )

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
            user_request += f" {display_name}: {self.vision_start_symbol}{self.image_pad_symbol}{self.vision_end_symbol}"
        text_prompt = f"\nPredict the next action in robot action.\nProprioception: {self.propri_symbol}\n"
        if text_type == "wallx_task_instruction":
            auto_cap = self._auto_capitalize_instruction_enabled()
            if isinstance(instruction, Mapping):
                task = self._sanitize_runtime_instruction(
                    instruction.get("task", ""), text_params, auto_capitalize=auto_cap
                )
                subtask = self._sanitize_runtime_instruction(
                    instruction.get("subtask", instruction.get("detail", "")),
                    text_params,
                    auto_capitalize=auto_cap,
                )
            else:
                (task, subtask) = self._split_runtime_instruction(instruction)
                task = self._sanitize_runtime_instruction(
                    task, text_params, auto_capitalize=auto_cap
                )
                subtask = self._sanitize_runtime_instruction(
                    subtask, text_params, auto_capitalize=auto_cap
                )
            instruction_lines = []
            if task:
                instruction_lines.append(f"Task: {task}")
            elif not subtask:
                instruction_lines.append("Task:")
            if subtask:
                instruction_lines.append(f"Instruction: {subtask}")
            instruction_text = "\n".join(instruction_lines)
            user_message = f"{user_request}\n{instruction_text}{text_prompt}{self.role_end_symbol}\n"
        else:
            user_message = f"{user_request}\nInstruction: {instruction}{text_prompt}{self.role_end_symbol}\n"
        assistant_message = f"{self.role_start_symbol}assistant\n"
        think_env = os.environ.get("SERVE_PER_TURN_THINK")
        if think_env is not None and think_env.strip() != "":
            inject_think = think_env.strip().lower() not in ("0", "false", "no", "off")
        else:
            s_think = getattr(_current_serving_settings(), "per_turn_think", None)
            if s_think is not None:
                inject_think = bool(s_think)
            elif getattr(self, "pd", None) is not None:
                ep = getattr(self.config.data_config, "epilogue_params", None) or {}
                inject_think = float(ep.get("visible_predict_ar_ratio", 0.0)) != 0.0
            else:
                inject_think = True
        if bool(text_params.get("per_turn_think", False)) and inject_think:
            assistant_message += "<think>\n\n</think>\n\n"
            self._warn_think_unmasked()
        configured_horizon = int(
            text_params.get("action_chunk_size", self.config.action_horizon)
        )
        native_pd = getattr(self, "pd", None)
        if configured_horizon != self.config.action_horizon and (
            not (native_pd is not None and native_pd.H == self.config.action_horizon)
        ):
            raise ValueError(
                f"text processor action_chunk_size does not match inference action_horizon: {configured_horizon} != {self.config.action_horizon}"
            )
        flow_action = f"{self.action_symbol * configured_horizon}"
        prefix_text = prologue + user_message + assistant_message
        if isinstance(self.config.data_config, InferenceDataConfig):
            prefix_text = replace_state_schema_placeholder(
                prefix_text, self.config.data_config
            )
        postfix_text = flow_action
        return (prefix_text, postfix_text)

    def _get_action_prologue(self, text_params, dataset_text_processor):
        """Build the shared flow/AR/RTC/DLLM inference system prompt."""
        use_embodied_ratio = text_params.get(
            "use_embodied_prompt_ratio",
            self.config.train_config["data"].get("use_embodied_system_prompt_ratio", 0),
        )
        if float(use_embodied_ratio) <= 0:
            return f"{self.role_start_symbol}system\nYou are a helpful assistant.{self.role_end_symbol}\n"
        prompt_dataset_family = getattr(
            self, "prompt_dataset_family", None
        ) or resolve_prompt_dataset_family(self.norm_key)
        cam_name_mapping = {cam_name: cam_name for cam_name in self.cam_names}
        if dataset_text_processor is not None:
            embodiment_type = getattr(self.config, "embodiment_type", None)
            if prompt_dataset_family != resolve_prompt_dataset_family(self.norm_key):
                embodiment_type = None
            if embodiment_type is None:
                embodiment_type = resolve_embodiment_type(
                    getattr(self.config, "robot_type", "desktop"), prompt_dataset_family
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

    def _split_runtime_instruction(self, instruction):
        """Normalise the raw client instruction into (task, subtask).

        Real-robot clients send the instruction as a 1-element ndarray/list
        (np.array(["..."])); str() of that would put "['...']" into the prompt.
        Clients may also send the text with a "Task: <task>" prefix (optionally a
        "Instruction: <subtask>" line) while the Dataset V2 template adds the
        "Task:"/"Instruction:" labels itself. Unwrap the sequence and strip such
        prefixes so both plain instructions and prefixed ones produce the same
        prompt as training.
        """
        if isinstance(instruction, np.ndarray):
            instruction = (
                instruction.reshape(-1).tolist()
                if instruction.ndim > 0
                else instruction.item()
            )
        if isinstance(instruction, (list, tuple)):
            items = [str(x) for x in instruction if x is not None and str(x).strip()]
            instruction = items[0] if len(items) == 1 else " ".join(items)
            if not getattr(self, "_instr_unwrap_logged", False):
                self._instr_unwrap_logged = True
                self.logger.warning(
                    "[prompt] instruction arrived as a sequence; unwrapped to %r",
                    str(instruction)[:80],
                )
        raw = str(instruction or "").strip()
        m_task = re.search("(?im)^\\s*task\\s*[::]\\s*", raw)
        m_sub = re.search("(?im)^\\s*instruction\\s*[::]\\s*", raw)
        if not m_task and (not m_sub):
            return (raw, "")
        t_start = m_task.end() if m_task else 0
        t_end = (
            m_sub.start()
            if m_sub and (not m_task or m_sub.start() >= t_start)
            else len(raw)
        )
        task = " ".join(raw[t_start:t_end].split())
        s_end = (
            m_task.start()
            if m_sub and m_task and (m_task.start() > m_sub.start())
            else len(raw)
        )
        subtask = " ".join(raw[m_sub.end() : s_end].split()) if m_sub else ""
        if not getattr(self, "_instr_prefix_logged", False):
            self._instr_prefix_logged = True
            self.logger.warning(
                "[prompt] stripped 'Task:'/'Instruction:' prefix from client instruction -> task=%r subtask=%r",
                task[:60],
                subtask[:60],
            )
        return (task, subtask)

    def _auto_capitalize_instruction_enabled(self) -> bool:
        raw = os.environ.get("SERVE_AUTO_CAPITALIZE_INSTRUCTION")
        if raw is not None and raw.strip() != "":
            return raw.strip().lower() not in ("0", "false", "no", "off")
        s = _current_serving_settings()
        if getattr(s, "auto_capitalize_instruction", None) is not None:
            return bool(s.auto_capitalize_instruction)
        return getattr(self, "pd", None) is not None

    @staticmethod
    def _sanitize_runtime_instruction(
        value, text_params, auto_capitalize: bool = False
    ):
        words = str(value or "").strip().split()
        max_words = int(text_params.get("max_instruction_words", 256))
        if len(words) > max_words:
            raise ValueError(
                f"Runtime instruction exceeds the Dataset V2 text processor limit: words={len(words)}, max_instruction_words={max_words}"
            )
        out = " ".join(words)
        if auto_capitalize and out and out[0].isascii() and out[0].islower():
            out = out[0].upper() + out[1:]
        return out

    def _get_dataset_v2_text_processor(self, text_type):
        if text_type not in ("wallx", "wallx_task_instruction"):
            return None
        cached = getattr(self, "_dataset_v2_text_processor", None)
        if cached is not None:
            return cached
        try:
            processor = build_dataset_v2_text_processor(self.config.data_config)
        except ImportError as exc:
            raise RuntimeError(
                "Dataset V2 inference requires wall_x.inference.dual_head._dataset to reproduce the checkpoint text template and embodiment mappings"
            ) from exc
        self._dataset_v2_text_processor = processor
        return processor

    def resize_observation_images(self, observation):
        """Preserve configured camera order when resizing RGB frames in parallel."""
        keys = [key for key in self.cam_names if key in observation]

        def resize(key):
            image = observation[key]
            if isinstance(image, np.ndarray):
                image = Image.fromarray(image)
            if not isinstance(image, Image.Image):
                raise ValueError(f"Unsupported image type: {type(image)}")
            return resize_camera(image, key, self.config.data_config)

        pool = _preproc_pool()
        if pool is not None and len(keys) > 1:
            return list(pool.map(resize, keys))
        return [resize(key) for key in keys]

    def _serve_init_noise(self, model_input):
        """Generate host noise when a request does not supply fixed initial noise."""
        bs = int(model_input["input_ids"].shape[0])
        g = torch.Generator(device="cpu")
        if os.environ.get("SERVE_NOISE_SEED"):
            g.manual_seed(int(os.environ["SERVE_NOISE_SEED"]))
        else:
            g.seed()
        return torch.randn(
            (bs, self.config.action_horizon, self.config.action_dim),
            generator=g,
            dtype=torch.float32,
        ).to(model_input["input_ids"].device)

    @torch.inference_mode()
    def infer_flow_pd(
        self,
        observation,
        instruction,
        hist_follow=None,
        hist_cmd=None,
        ctrl_id=None,
        control_context=None,
        *,
        noise=None,
        rtc_prefix=None,
        return_plan=False,
    ):

        L = 0 if hist_follow is None else len(hist_follow)
        (prefix, postfix) = self.get_text_for_action(instruction)
        (prefix, postfix) = self.pd.expand_prompt(
            prefix, postfix, L, has_hist_cmd=hist_cmd is not None
        )
        rsad = observation["robot_state_action_data"]
        model_input = self.construct_model_input([observation], [prefix], [postfix])
        state = np.asarray(rsad.agent_pos, dtype=np.float64).reshape(-1, 26)[-1]
        dof = np.asarray(rsad.dof_mask).reshape(-1, 26)[0]
        pd_tensors = self.pd.build(
            state,
            self.norm_dataset_key,
            dof,
            hist_follow,
            hist_cmd,
            ctrl_id=ctrl_id,
            control_context=control_context,
            **(rtc_prefix or {}),
        )
        model_input["positional_masks"] = self.pd.training_positional_masks(
            model_input["input_ids"],
            self.processor.tokenizer,
            self.model.action_token_id_set["action_token_id"],
        )
        init_noise = (
            self._explicit_flow_noise(noise, model_input)
            if noise is not None
            else self._serve_init_noise(model_input)
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model_output = self.pd.generate(
                model_input,
                pd_tensors,
                init_noise,
                26,
                self.config.action_horizon,
                return_plan=return_plan,
            )
        if return_plan:
            from .physical_dynamics.serving import absolute_follow

            model_output["_pd_follow_abs"] = absolute_follow(
                state, model_output.pop("_pd_follow_body")[0], self.pd.hook.grip_repr
            )
        if (
            getattr(
                self,
                "_zero_ex_vy_enabled",
                lambda: os.environ.get("SERVE_ZERO_EX_VY", "1") != "0",
            )()
            and str(model_input["dataset_names"][0]).split("/")[0] == "ex_normal"
        ):
            model_output["predict_action"][:, :, 21] = 0.0
        for _o in (0, 10):
            if not np.asarray(dof[_o : _o + 10], dtype=bool).any():
                _pa = model_output["predict_action"]
                _id10 = _pa.new_tensor(
                    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
                )
                _pa[:, :, _o : _o + 10] = _id10
        _eff_ds = str(model_input["dataset_names"][0])
        _follow_abs = model_output.get("_pd_follow_abs")
        if v24_guards.gripper_g_clamp_active(_eff_ds):
            v24_guards.clamp_gripper_g_tensor_inplace(
                model_output["predict_action"], cols=(9, 19)
            )
            if isinstance(_follow_abs, np.ndarray):
                v24_guards.clamp_gripper_g_np_inplace(
                    _follow_abs, cols=(9, 19), row_slice=slice(1, None)
                )
        v24_guards.apply_tail_antidrift_guard(
            model_output["predict_action"],
            state,
            dof,
            dataset_key=_eff_ds,
            follow_abs=_follow_abs,
        )
        v24_guards.apply_base_onset_shift_guard(
            model_output["predict_action"],
            state,
            dof,
            dataset_key=_eff_ds,
            follow_abs=_follow_abs,
        )
        self.logger.info(
            "Physical Dynamics generation complete (L=%d, valid_rows=%s)",
            L,
            model_output["valid_rows"].tolist(),
        )
        pd_pred_meta = {
            "native_horizon": self.pd.H,
            "history_rows": L,
            "flow_rows": self.pd.rows(L),
            "action_tokens": self.pd.action_tokens(
                L, has_hist_cmd=hist_cmd is not None
            ),
            "main_noise_shape": list(init_noise.shape),
            "valid_master_rows": int(model_output["valid_rows"][0]),
            "output_truncated": False,
        }
        model_output["pd_prediction"] = pd_pred_meta
        model_output["robot_state_action_data"] = observation["robot_state_action_data"]
        model_output["robot_state_action_data"].save_action_data(
            model_output["predict_action"]
        )
        return model_output

    def _explicit_flow_noise(self, noise, model_input):
        noise = torch.as_tensor(
            noise, dtype=torch.float32, device=model_input["input_ids"].device
        ).clone()
        expected = (
            int(model_input["input_ids"].shape[0]),
            self.config.action_horizon,
            self.config.action_dim,
        )
        if tuple(noise.shape) != expected:
            raise ValueError(
                f"Explicit flow noise must have shape {expected}, got {tuple(noise.shape)}"
            )
        if not torch.isfinite(noise).all():
            raise ValueError("Explicit flow noise must be finite")
        return noise
