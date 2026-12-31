import logging
import os
from typing import Any

from wall_x.embodiments import get_embodiment
from wall_x.inference.dual_head._reference.utils.dataset_v2 import (
    InferenceDataConfig,
    build_inference_data_config,
    normalize_dataset_config_for_inference,
)
from wall_x.robot_types import QUANTA, TELETWIN

logger = logging.getLogger(__name__)
_ROBOT_CONTEXT = {
    (profile.internal_robot_type, profile.dataset_family): (
        profile.default_robot_id,
        {label},
        prompt,
    )
    for profile, label, prompt in (
        (get_embodiment("quanta_x1"), "X2 FX001 Desktop", "FX001_DESKTOP"),
        (get_embodiment(QUANTA), "X2 EX001", "EX001"),
        (get_embodiment(TELETWIN), "X2 ex001_desktop", "DESKTOP"),
    )
}
_NATIVE_ROBOTS = {key[0] for key in _ROBOT_CONTEXT}
_NATIVE_X2_IDENTITY_DATASETS = frozenset(key[1] for key in _ROBOT_CONTEXT)
_PROMPT_FAMILY_STRIP_DATASETS = _NATIVE_X2_IDENTITY_DATASETS


def resolve_prompt_dataset_family(norm_key: str) -> str:
    """Return the Dataset V2 family encoded by a normalizer key.

    Known internal embodiment families strip ``/<ee_type>`` suffixes while external
    dataset names with ``/`` (for example ``physical-intelligence/libero``) stay intact.
    """
    for dataset_family in _PROMPT_FAMILY_STRIP_DATASETS:
        if norm_key == dataset_family or norm_key.startswith(f"{dataset_family}/"):
            return dataset_family
    return norm_key


def resolve_embodiment_type(robot_type: str, norm_key: str) -> str | None:
    """Resolve Dataset V2's raw embodiment type from runtime context."""
    dataset_family = resolve_prompt_dataset_family(norm_key)
    if dataset_family not in _NATIVE_X2_IDENTITY_DATASETS:
        return None
    context = _ROBOT_CONTEXT.get((robot_type, dataset_family))
    if context is None:
        raise ValueError(
            f"Unsupported native X2 inference combination: robot_type={robot_type!r}, norm_key={norm_key!r}"
        )
    return context[2]


def validate_as_desktop_config(
    robot_type: str,
    turtle_as_desktop: bool,
    ex001_as_desktop: bool,
    fixed_head_pos,
    fixed_car_pose,
    fixed_base_velocity,
) -> tuple[tuple[float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Validate and normalize fixed-target configuration for mobile robots."""
    if turtle_as_desktop and robot_type != "turtle":
        raise ValueError("turtle_as_desktop requires robot_type='turtle'")
    if ex001_as_desktop and robot_type != "ex001":
        raise ValueError("ex001_as_desktop requires robot_type='ex001'")
    if len(fixed_head_pos) != 2:
        raise ValueError("fixed_head_pos must contain [yaw, pitch]")
    if len(fixed_car_pose) != 3:
        raise ValueError("fixed_car_pose must contain [x, y, yaw]")
    if len(fixed_base_velocity) != 3:
        raise ValueError("fixed_base_velocity must contain [vx, vy, angular_velocity]")
    return (
        tuple((float(v) for v in fixed_head_pos)),
        tuple((float(v) for v in fixed_car_pose)),
        tuple((float(v) for v in fixed_base_velocity)),
    )


def validate_robot_identity(
    robot_type: str, robot_id: str | int | None, norm_key: str
) -> str | None:
    """Validate that runtime control and physical robot identities agree.

    ``robot_type`` selects the action preprocessor/tokenizer path, while
    ``robot_id`` identifies the concrete physical robot. Dataset V2 prompt
    embodiment is resolved separately from ``robot_type`` and the norm key.

    External datasets derive embodiment metadata from their dataset name, so
    they neither default nor retain an internal X2 robot ID.
    """
    if robot_type == "libero_panda":
        if norm_key != robot_type or robot_id not in (None, robot_type):
            raise ValueError("Invalid LIBERO scope or prompt ID")
        return None
    if robot_type not in _NATIVE_ROBOTS:
        supported = ", ".join(sorted(_NATIVE_ROBOTS))
        raise ValueError(
            f"Unsupported robot_type={robot_type!r}; expected one of: {supported}"
        )
    dataset_family = resolve_prompt_dataset_family(norm_key)
    if dataset_family not in _NATIVE_X2_IDENTITY_DATASETS:
        if robot_id is not None:
            logger.info(
                "Ignoring robot_id=%s for external dataset norm_key=%s; its embodied prompt identity comes from dataset metadata",
                robot_id,
                norm_key,
            )
        return None
    identity = _ROBOT_CONTEXT.get((robot_type, dataset_family))
    if identity is None:
        raise ValueError(
            f"Unsupported native X2 inference combination: robot_type={robot_type!r}, norm_key={norm_key!r}"
        )
    (default_robot_id, expected, embodiment_type) = identity
    if robot_id is None:
        robot_id = default_robot_id
        logger.info(
            "robot_id was not specified; using robot_id=%s for robot_type=%s, norm_key=%s",
            robot_id,
            robot_type,
            norm_key,
        )
    else:
        robot_id = str(robot_id)
    from wall_x.inference.dual_head._utils.constants import X2ROBOT_ID_TO_NAME

    embodiment = X2ROBOT_ID_TO_NAME.get(robot_id)
    if embodiment is None:
        raise ValueError(
            f"robot_id={robot_id!r} is not present in the X2 robot type map. Use the matching prompt ID from the model package."
        )
    if embodiment not in expected:
        raise ValueError(
            f"Inconsistent inference robot identity: robot_type={robot_type!r}, norm_key={norm_key!r}, but robot_id={robot_id!r} maps to {embodiment!r}. Set robot_id to the actual robot number matching robot_type and norm_key."
        )
    logger.info(
        "Validated inference robot identity: robot_type=%s, robot_id=%s, embodiment_type=%s",
        robot_type,
        robot_id,
        embodiment_type,
    )
    return robot_id


class InferConfig:
    def __init__(
        self,
        checkpoint_path: str | None = None,
        train_config_path: str | None = None,
        robot_host: str = "0.0.0.0",
        robot_port: int = 41776,
        robot_type: str = "desktop",
        robot_action_start_ratio: float = 0,
        robot_action_end_ratio: float = 0.8,
        robot_action_interpolate_multiplier: int = 10,
        robot_use_joint_angle_control: bool = False,
        turtle_as_desktop: bool = False,
        ex001_as_desktop: bool = False,
        fixed_head_pos: tuple[float, float] = (0.0, -1.0),
        fixed_lift: float = 0.4,
        fixed_car_pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
        fixed_base_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0),
        action_horizon: int | None = None,
        action_dim: int | None = None,
        ar_action_dim: int | None = None,
        model_device: str = "cuda:0",
        num_inference_timesteps: int = 10,
        norm_key: str = "x2_normal",
        end_effector_type: str | None = None,
        normalizer_stats_path: str | None = None,
        state_drop: bool = False,
        cam_names: list[str] = ["face_view", "left_wrist_view", "right_wrist_view"],
        save_video_dir: str = "./videos",
        robot_id: str | None = None,
        model_type: str = "wallx",
        artifact_path_remaps: dict[str, str] | None = None,
        enable_experimental_engine: bool | None = None,
        enable_cuda_graph: bool | None = None,
        _shared_config: "InferConfig | None" = None,
    ):
        assert checkpoint_path is not None
        self._checkpoint_path = checkpoint_path
        if os.path.exists(os.path.join(checkpoint_path, "normalizer_action.pth")):
            self.normalizer_action_path = os.path.join(
                checkpoint_path, "normalizer_action.pth"
            )
        if os.path.exists(os.path.join(checkpoint_path, "normalizer_propri.pth")):
            self.normalizer_propri_path = os.path.join(
                checkpoint_path, "normalizer_propri.pth"
            )
        self.robot_host = robot_host
        self.robot_port = robot_port
        self.robot_type = robot_type
        self.robot_action_start_ratio = robot_action_start_ratio
        self.robot_action_end_ratio = robot_action_end_ratio
        self.robot_action_interpolate_multiplier = robot_action_interpolate_multiplier
        self.robot_use_joint_angle_control = robot_use_joint_angle_control
        self.turtle_as_desktop = turtle_as_desktop
        self.ex001_as_desktop = ex001_as_desktop
        (self.fixed_head_pos, self.fixed_car_pose, self.fixed_base_velocity) = (
            validate_as_desktop_config(
                robot_type,
                turtle_as_desktop,
                ex001_as_desktop,
                fixed_head_pos,
                fixed_car_pose,
                fixed_base_velocity,
            )
        )
        self.fixed_lift = float(fixed_lift)
        self.robot_id = robot_id
        self._action_horizon = action_horizon
        self._action_dim = action_dim
        self.ar_action_dim = ar_action_dim
        self.model_device = model_device
        self.num_inference_timesteps = num_inference_timesteps
        self.save_video_dir = save_video_dir
        self.model_type = model_type
        self.artifact_path_remaps = dict(artifact_path_remaps or {})
        self.enable_experimental_engine = enable_experimental_engine
        self.enable_cuda_graph = enable_cuda_graph
        self.cfg = None
        self.train_config: dict = {}
        self.model_config = None
        self.data_config = None
        self.dataset_config_source = "legacy"
        self._dataset_processors: dict[str, Any] = {}
        self.norm_key = norm_key
        self.end_effector_type = end_effector_type
        self.normalizer_stats_path = normalizer_stats_path
        self.state_drop = bool(state_drop)
        self.cam_names = (
            ["face_view", "right_wrist_view"]
            if robot_type == "libero_panda"
            else list(cam_names)
        )
        self.robot_id = validate_robot_identity(
            self.robot_type, self.robot_id, self.norm_key
        )
        self.embodiment_type = resolve_embodiment_type(self.robot_type, self.norm_key)
        self._verified_root = (
            _shared_config._verified_root if _shared_config is not None else None
        )
        self._load_all_configs(train_config_path)

    @property
    def checkpoint_path(self) -> str | None:
        return self._checkpoint_path

    @checkpoint_path.setter
    def checkpoint_path(self, value: str | None):
        """Reload all configs when checkpoint_path is updated."""
        if self._checkpoint_path != value:
            self._checkpoint_path = value
            self._load_all_configs()

    @property
    def action_horizon(self) -> int:
        return self._action_horizon

    @action_horizon.setter
    def action_horizon(self, value: int):
        self._action_horizon = value

    @property
    def action_dim(self) -> int | None:
        return self._action_dim

    @action_dim.setter
    def action_dim(self, value: int | None):
        self._action_dim = value

    @property
    def ar_action_dim(self) -> int | None:
        return self._ar_action_dim

    @ar_action_dim.setter
    def ar_action_dim(self, value: int | None):
        self._ar_action_dim = value

    def _load_all_configs(self, train_config_path=None):
        """Unified entry point for loading all configs."""
        self._load_train_config(train_config_path)
        if self.model_type != "vga":
            self._load_model_config_for_wallx()
        self._load_data_config()
        if self._action_horizon is None:
            data = self.train_config.get("data", {})
            self._action_horizon = data.get(
                "action_horizon_flow", self.train_config.get("action_horizon_flow", 32)
            )
        assert self._action_horizon is not None and self._action_horizon > 0
        if self._action_dim is None:
            dof_config = self.train_config.get("dof_config") or self.train_config.get(
                "data", {}
            ).get("dof_config", {})
            self._action_dim = sum(dof_config.values())
        if self._ar_action_dim is None:
            self._ar_action_dim = sum((self.cfg.task.ar_dof_config or {}).values())

    def _load_train_config(self, train_config_path):
        import copy
        from pathlib import Path
        from types import SimpleNamespace

        import yaml

        from wall_x.inference.oss10.bundle import verify_release

        checkpoint = Path(self.checkpoint_path).resolve()

        if train_config_path:
            raise ValueError(
                "WALL-OSS-1.0 uses only the configuration in its model directory"
            )
        if self._verified_root != checkpoint:
            verify_release(checkpoint)
            self._verified_root = checkpoint
        raw = yaml.safe_load((checkpoint / "config.yml").read_text())
        raw["model"]["config_path"] = str(checkpoint / "config.json")
        raw["model"]["processor_path"] = str(checkpoint / "processor")
        if raw["model"].get("action_tokenizer_config_dir"):
            raw["model"]["action_tokenizer_config_dir"] = str(
                checkpoint / "action_tokenizer/configs"
            )
        raw["data"]["dataset_config_path"] = str(checkpoint / "data_config.yml")
        raw["data"]["normalizer_config"]["customized_action_statistic_dof"] = str(
            checkpoint / "stats/flat.json"
        )
        if raw.get("model_type") != "qwen3_5":
            raise ValueError("Dual-head inference requires model_type=qwen3_5")

        self.train_config = copy.deepcopy(raw)
        self.cfg = SimpleNamespace(
            model=SimpleNamespace(**raw["model"]),
            task=SimpleNamespace(**raw["task"]),
            data=SimpleNamespace(**raw["data"]),
            model_type="qwen3_5",
        )
        self.train_config.update(raw["task"])
        self._normalize_refactor_train_config_for_inference()

    def _normalize_refactor_train_config_for_inference(self) -> None:
        """Expose refactor-schema fields expected by the legacy infer stack."""
        model = self.train_config.get("model") or {}
        for key in (
            "processor_path",
            "pretrained_path",
            "action_tokenizer_type",
            "action_tokenizer_path",
            "action_tokenizer_checkpoint_path",
            "action_tokenizer_config_dir",
            "attn_deterministic",
            "flow_loss_weight",
            "use_ema",
        ):
            if key in model and self.train_config.get(key) is None:
                self.train_config[key] = model[key]
        if (
            self.train_config.get("qwen_vl_act_config_path") is None
            and model.get("config_path") is not None
        ):
            self.train_config["qwen_vl_act_config_path"] = model["config_path"]
        self._resolve_model_artifact_paths()
        data = self.train_config.setdefault("data", {})
        for key in (
            "dof_config",
            "agent_pos_config",
            "action_horizon",
            "action_horizon_flow",
            "ar_dof_config",
            "use_state_string_representation",
        ):
            value = self.train_config.get(key)
            if value is not None:
                data.setdefault(key, value)
        self._normalize_dataset_config_for_inference(data)

    def _normalize_dataset_config_for_inference(self, data: dict[str, Any]) -> None:
        (self._dataset_processors, self.dataset_config_source) = (
            normalize_dataset_config_for_inference(self.train_config)
        )
        logger.info(
            "[InferConfig] Dataset processors loaded from %s: text=%s vision=%s epilogue=%s",
            self.dataset_config_source,
            (self._dataset_processors.get("text") or {}).get("type"),
            (self._dataset_processors.get("vision") or {}).get("type"),
            (self._dataset_processors.get("epilogue") or {}).get("type"),
        )

    def _resolve_model_artifact_paths(self) -> None:
        """Relocate stale training-machine paths without changing valid paths."""
        model = self.train_config.get("model") or {}
        for key in (
            "action_tokenizer_path",
            "action_tokenizer_checkpoint_path",
            "action_tokenizer_config_dir",
        ):
            original = self.train_config.get(key) or model.get(key)
            if not original or os.path.exists(original):
                continue
            resolved = None
            for old_prefix, new_prefix in self.artifact_path_remaps.items():
                if original == old_prefix or original.startswith(old_prefix + "/"):
                    candidate = new_prefix + original[len(old_prefix) :]
                    if os.path.exists(candidate):
                        resolved = candidate
                        break
            if resolved is None:
                continue
            logger.warning(
                "[InferConfig] Relocated %s from %s to %s", key, original, resolved
            )
            self.train_config[key] = resolved
            model[key] = resolved
            if hasattr(self.cfg.model, key):
                setattr(self.cfg.model, key, resolved)
        from wall_x.inference.dual_head._reference.serving.reference_assets_loader import (
            heal_missing_infer_config_paths,
        )

        heal_missing_infer_config_paths(
            self.train_config,
            self.cfg,
            checkpoint_path=getattr(self, "_checkpoint_path", None)
            or getattr(self, "checkpoint_path", None),
        )

    def _load_model_config_for_wallx(self):
        from wall_x.model.qact.qwen3_5.configuration_qwen3_5 import Qwen3_5Config

        self.model_config = Qwen3_5Config.from_json_file(
            os.path.join(self.checkpoint_path, "config.json")
        )
        self.model_config.update_model_config(self.train_config)
        self.model_config._attn_implementation = "sdpa"
        self.model_config.vision_config._attn_implementation = "flash_attention_2"
        text = self.model_config.text_config
        vla = self.model_config.vla_config
        expected = (2048, 24, 1024)
        if (
            text.hidden_size,
            text.num_hidden_layers,
            vla.action_hidden_size,
        ) != expected:
            raise ValueError(
                f"Unexpected Qwen3.5 model dimensions, expected {expected}"
            )

    def _load_data_config(self):
        self.data_config = self._build_inference_data_config()
        self._ensure_predict_action_keys()

    def _ensure_predict_action_keys(self) -> None:
        dof_keys = list((self.train_config.get("dof_config") or {}).keys())
        obs_keys = list((self.train_config.get("agent_pos_config") or {}).keys())
        if isinstance(self.data_config, InferenceDataConfig):
            if not self.data_config.predict_action_keys:
                self.data_config.predict_action_keys = dof_keys
            if not self.data_config.obs_action_keys:
                self.data_config.obs_action_keys = obs_keys
        elif isinstance(self.data_config, dict):
            self.data_config.setdefault("predict_action_keys", dof_keys)
            self.data_config.setdefault("obs_action_keys", obs_keys)

    def _build_inference_data_config(self) -> InferenceDataConfig:
        return build_inference_data_config(
            self.train_config, self._dataset_processors, self.dataset_config_source
        )


if __name__ == "__main__":
    config = InferConfig()
    logger.info("%s", config.train_config)
