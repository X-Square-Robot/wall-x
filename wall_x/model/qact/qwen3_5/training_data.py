"""Episode-separated multi-source LeRobot input with the Qwen3.5 serving contract."""

import copy
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, DistributedSampler

from wall_x.data.backends.lerobot.loader import (
    RELATIVE_KEYWORD,
    RELATIVE_SKIP_KEYS,
    ROTATION_KEYWORD,
    _compute_delta_from_state_and_abs_rot,
)
from wall_x.inference.qwen35.dataset_v2 import (
    build_inference_data_config,
    normalize_dataset_config_for_inference,
    validate_inference_data_semantics,
)
from wall_x.inference.qwen35.flow import FlowMethods
from wall_x.inference.qwen35.infer_config import InferConfig

logger = logging.getLogger(__name__)

# Body channels unavailable on desktop-only dual-arm datasets.
_DESKTOP_MASKED_BODY_KEYS = frozenset({"velocity_decomposed", "height", "head_actions"})


def convert_actions_to_relative(
    action: np.ndarray,
    agent_pos: np.ndarray,
    dof_config: dict[str, int],
) -> np.ndarray:
    """Convert an absolute action chunk to deltas relative to current agent_pos."""
    action = np.asarray(action, dtype=np.float64)
    agent_pos = np.asarray(agent_pos, dtype=np.float64)
    if action.ndim == 1:
        action = action[np.newaxis, :]
    if agent_pos.ndim > 1:
        agent_pos = agent_pos.reshape(-1)

    parts = []
    cur = 0
    for key, dim in dof_config.items():
        if key in RELATIVE_SKIP_KEYS:
            continue
        dim = int(dim)
        action_clip = action[:, cur : cur + dim]
        agent_pos_clip = agent_pos[cur : cur + dim]
        if RELATIVE_KEYWORD not in key:
            parts.append(action_clip)
        elif ROTATION_KEYWORD in key:
            parts.append(
                _compute_delta_from_state_and_abs_rot(
                    action_clip.astype(np.float64),
                    agent_pos_clip.astype(np.float64),
                )
            )
        else:
            parts.append(action_clip - agent_pos_clip[np.newaxis, :])
        cur += dim

    if not parts:
        return action.astype(np.float32)
    return np.concatenate(parts, axis=1).astype(np.float32)


def build_desktop_active_mask(layout_config: dict[str, int]) -> np.ndarray:
    """Return boolean channel mask (True for arm channels, False for desktop-masked body channels)."""
    mask_parts = []
    for key, dim in layout_config.items():
        active = key not in _DESKTOP_MASKED_BODY_KEYS
        mask_parts.append(np.full(int(dim), active, dtype=bool))
    if not mask_parts:
        raise ValueError("Channel layout config must not be empty")
    return np.concatenate(mask_parts, axis=0)


def split_episodes(episodes, ratio, seed):
    episodes = np.asarray(episodes, dtype=np.int64)
    if len(episodes) == 0 or len(np.unique(episodes)) != len(episodes):
        raise ValueError("Each source needs distinct episodes")
    if not (0.0 < ratio <= 1.0):
        raise ValueError("train_test_split must be in (0.0, 1.0]")
    order = np.random.default_rng(seed).permutation(episodes)
    if ratio == 1.0:
        return order.tolist(), []
    if len(episodes) < 2:
        raise ValueError(
            "Splitting into train and validation requires at least two episodes"
        )
    split = int(len(order) * ratio)
    if not 0 < split < len(order):
        raise ValueError("Episode split must leave nonempty train and validation sets")
    return order[:split].tolist(), order[split:].tolist()


class FlowCollator:
    """Reuse inference images, state strings and prompt; add normalized targets."""

    def __init__(self, cfg, processor, normalizer_action, normalizer_propri):
        root = Path(cfg.model.pretrained_path).parent
        config = InferConfig(
            root,
            model_device="cpu",
            action_horizon=cfg.task.action_horizon_flow,
            norm_key=cfg.data.lerobot_config["repo_id"],
        )
        if list(config.train_config["dof_config"].items()) != list(
            cfg.task.dof_config.items()
        ):
            raise ValueError("Training action layout must match the Qwen3.5 checkpoint")
        if list(config.train_config["agent_pos_config"].items()) != list(
            cfg.task.agent_pos_config.items()
        ):
            raise ValueError("Training state layout must match the Qwen3.5 checkpoint")
        if cfg.task.action_horizon != cfg.task.action_horizon_flow:
            raise ValueError("Data and Flow horizons must match")
        if not cfg.task.use_state_string_representation:
            raise ValueError("Qwen3.5 requires state-string representation")
        raw = {
            "model_type": "qwen3_5",
            "model": {"processor_path": str(root)},
            "dof_config": cfg.task.dof_config,
            "agent_pos_config": cfg.task.agent_pos_config,
            "data": copy.deepcopy(cfg._raw_data),
        }
        processors, source = normalize_dataset_config_for_inference(raw)
        config.data_config = build_inference_data_config(raw, processors, source)
        validate_inference_data_semantics(
            config.data_config, cfg.task.action_horizon_flow
        )
        config.train_config = raw
        config.cfg.data.dataset_type = "lerobot"
        self.flow = FlowMethods()
        self.flow.config = config
        self.flow.logger = logger
        self.flow.normalizer_action = normalizer_action
        self.flow.normalizer_propri = normalizer_propri
        self.flow.norm_key = self.flow.norm_dataset_key = config.norm_key
        self.flow.cam_names = config.cam_names
        self.flow.model = SimpleNamespace(processor=processor)
        for name, value in {
            "role_start_symbol": "<|im_start|>",
            "role_end_symbol": "<|im_end|>",
            "vision_start_symbol": "<|vision_start|>",
            "vision_end_symbol": "<|vision_end|>",
            "image_pad_symbol": "<|image_pad|>",
            "propri_symbol": "<|propri|>",
            "action_symbol": "<|action|>",
        }.items():
            setattr(self.flow, name, value)
        self.dof_config = dict(cfg.task.dof_config)
        self.agent_pos_config = dict(cfg.task.agent_pos_config)
        self.action_dim = sum(int(d) for d in self.dof_config.values())
        self.state_dim = sum(int(d) for d in self.agent_pos_config.values())
        self.active_action_mask = build_desktop_active_mask(self.dof_config)
        self.active_state_mask = build_desktop_active_mask(self.agent_pos_config)
        self.camera_keys = cfg.data.key_mappings["camera"]
        self.state_key = cfg.data.key_mappings["state"]
        self.action_key = cfg.data.key_mappings["action"]
        self.instruction = cfg._raw_data.get("instruction")
        self.horizon = cfg.task.action_horizon_flow
        self.noise = cfg.data.noise_scheduler or {}
        self.normalizer_action = normalizer_action

    def __call__(self, samples):
        observations, prefixes, postfixes, targets, masks = [], [], [], [], []
        for sample in samples:
            state = np.asarray(sample[self.state_key], dtype=np.float32).reshape(
                1, self.state_dim
            )
            action = np.asarray(sample[self.action_key], dtype=np.float32)
            if (
                action.shape != (self.horizon, self.action_dim)
                or not np.isfinite(state[:, self.active_state_mask]).all()
                or not np.isfinite(action[:, self.active_action_mask]).all()
            ):
                raise ValueError(
                    f"Expected {self.state_dim}D state and {self.horizon}x{self.action_dim} "
                    "actions with finite active arm channels"
                )
            # Converted desktop datasets use NaN for unavailable body actions.
            # Fill only masked body fields; invalid arm measurements remain errors.
            state, action = state.copy(), action.copy()
            state[:, ~self.active_state_mask] = 0.0
            action[:, ~self.active_action_mask] = 0.0
            target = convert_actions_to_relative(action, state, self.dof_config)
            target[:, ~self.active_action_mask] = 0.0
            state_mask = np.zeros((1, self.state_dim), dtype=np.float32)
            state_mask[:, self.active_state_mask] = 1.0
            mask = np.zeros((self.horizon, self.action_dim), dtype=np.float32)
            mask[:, self.active_action_mask] = 1.0
            # Padding repeats boundary actions; do not train on those repetitions.
            padding = sample.get(self.action_key + "_is_pad")
            if padding is not None:
                mask[np.asarray(padding, dtype=bool)] = 0.0
            observation = {
                "robot_state_action_data": SimpleNamespace(
                    agent_pos=state,
                    agent_pos_mask=state_mask,
                    dof_mask=mask,
                )
            }
            for source, dest in self.camera_keys.items():
                frame = sample[source]
                if not torch.is_tensor(frame) or frame.ndim != 3:
                    raise ValueError(f"Expected CHW LeRobot image: {source}")
                observation[dest] = (
                    (frame.permute(1, 2, 0).clamp(0, 1) * 255).to(torch.uint8).numpy()
                )
            prefix, postfix = self.flow.get_text_for_action(
                self.instruction or sample["task"]
            )
            observations.append(observation)
            prefixes.append(prefix)
            postfixes.append(postfix)
            targets.append(torch.from_numpy(target))
            masks.append(torch.from_numpy(mask))
        batch = self.flow.construct_model_input(observations, prefixes, postfixes)
        if (
            batch["attention_mask"].sum(dim=1)
            > self.flow.config.data_config.max_seq_length
        ).any():
            raise ValueError(
                "Training input exceeds max_seq_length; do not truncate action tokens"
            )
        names = batch["dataset_names"]
        batch["action_chunk"] = self.normalizer_action.normalize_data(
            torch.stack(targets), names
        )
        batch["dof_mask"] = torch.stack(masks)
        alpha, beta = (
            self.noise.get("beta_alpha", 1.5),
            self.noise.get("beta_beta", 1.0),
        )
        tau = 1 - torch.distributions.Beta(alpha, beta).sample((len(samples),))
        shift = self.noise.get("time_shift", 1.0)
        tau = shift * tau / (1 + (shift - 1) * tau)
        batch["sample_time"] = tau * self.noise.get("s", 0.999)
        batch["labels"] = torch.full_like(batch["input_ids"], -100)
        return batch


class TrainingData:
    def __init__(self, train, val, collator, cfg, rank, world_size):
        self.sampler = DistributedSampler(
            train,
            num_replicas=world_size,
            rank=rank,
            seed=cfg.hyperparams.seed,
        )
        self.train_loader = DataLoader(
            train,
            batch_size=cfg.hyperparams.batch_size_per_gpu,
            sampler=self.sampler,
            num_workers=cfg.data.num_workers,
            collate_fn=collator,
            pin_memory=True,
            drop_last=True,
        )
        # Keep held-out episodes separate for subsequent open-loop evaluation.
        self.validation_dataset = val
        self.global_train_iters = SimpleNamespace(value=len(self.train_loader))
        self.global_val_iters = SimpleNamespace(value=0)

    def get_train_dataloader(self):
        return self.train_loader

    def get_val_dataloader(self):
        return None

    def set_epoch(self, epoch):
        self.sampler.set_epoch(epoch)

    def __len__(self):
        return len(self.train_loader.dataset)


def build_training_data(
    cfg, processor, normalizer_action, normalizer_propri, rank, world_size
):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    sources = cfg.data.lerobot_config.get("sources")
    if not sources:
        raise ValueError("Qwen3.5 training requires data.lerobot_config.sources")
    train_sets, val_sets = [], []
    for source in sources:
        root_path = Path(source["root"]).resolve()
        root = str(root_path)
        local_repo_id = root_path.name
        metadata = LeRobotDatasetMetadata(repo_id=local_repo_id, root=root)
        episodes = source.get("episodes", list(range(metadata.total_episodes)))
        train_eps, val_eps = split_episodes(
            episodes, cfg.data.train_test_split, cfg.hyperparams.seed
        )
        logger.info(
            "Qwen3.5 dataset %s: train episodes=%s; held-out episodes=%s",
            root,
            train_eps,
            val_eps,
        )
        deltas = {
            cfg.data.key_mappings["action"]: [
                i / metadata.fps for i in range(cfg.task.action_horizon_flow)
            ]
        }
        # LeRobot opens video targets lazily. Source datasets are never rewritten.
        train_sets.append(
            LeRobotDataset(
                repo_id=local_repo_id,
                root=root,
                episodes=train_eps,
                delta_timestamps=deltas,
                video_backend="pyav",
            )
        )
        if val_eps:
            val_sets.append(
                LeRobotDataset(
                    repo_id=local_repo_id,
                    root=root,
                    episodes=val_eps,
                    delta_timestamps=deltas,
                    video_backend="pyav",
                )
            )
    collator = FlowCollator(cfg, processor, normalizer_action, normalizer_propri)
    val_dataset = ConcatDataset(val_sets) if val_sets else None
    data = TrainingData(
        ConcatDataset(train_sets),
        val_dataset,
        collator,
        cfg,
        rank,
        world_size,
    )
    return data, data.train_loader, len(data.train_loader)
