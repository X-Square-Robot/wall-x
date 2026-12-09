"""Episode-separated multi-source LeRobot input with the Qwen3.5 serving contract."""

import copy
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, DistributedSampler

from wall_x.data.backends.lerobot.loader import PreprocessedDataset
from wall_x.inference.qwen35.dataset_v2 import (
    build_inference_data_config,
    normalize_dataset_config_for_inference,
    validate_inference_data_semantics,
)
from wall_x.inference.qwen35.flow import FlowMethods
from wall_x.inference.qwen35.infer_config import InferConfig

logger = logging.getLogger(__name__)


def split_episodes(episodes, ratio, seed):
    episodes = np.asarray(episodes, dtype=np.int64)
    if len(episodes) < 2 or len(np.unique(episodes)) != len(episodes):
        raise ValueError("Each source needs at least two distinct episodes")
    order = np.random.default_rng(seed).permutation(episodes)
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
        self.relative = object.__new__(PreprocessedDataset)
        self.relative._dof_config = cfg.task.dof_config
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
            state = np.asarray(sample[self.state_key], dtype=np.float32).reshape(1, 26)
            action = np.asarray(sample[self.action_key], dtype=np.float32)
            if (
                action.shape != (self.horizon, 26)
                or not np.isfinite(state[:, :20]).all()
                or not np.isfinite(action[:, :20]).all()
            ):
                raise ValueError(
                    "Expected 26D state and horizon x 26 actions with finite first 20 arm channels"
                )
            # Converted desktop datasets use NaN for unavailable body actions.
            # Fill only masked body fields; invalid arm measurements remain errors.
            state, action = state.copy(), action.copy()
            state[:, 20:] = 0
            action[:, 20:] = 0
            target = self.relative._to_relative_action(action, state)
            state_mask = np.ones_like(state)
            state_mask[:, 20:] = 0  # Desktop arms only: no base/lift/head observation.
            mask = np.ones((self.horizon, 26), dtype=np.float32)
            mask[:, 20:] = 0
            # Padding repeats boundary actions; do not train on those repetitions.
            padding = sample.get(self.action_key + "_is_pad")
            if padding is not None:
                mask[np.asarray(padding, dtype=bool)] = 0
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
        root = str(Path(source["root"]).resolve())
        metadata = LeRobotDatasetMetadata(repo_id=root, root=root)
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
        for destination, indices in ((train_sets, train_eps), (val_sets, val_eps)):
            destination.append(
                LeRobotDataset(
                    repo_id=root,
                    root=root,
                    episodes=indices,
                    delta_timestamps=deltas,
                    video_backend="pyav",
                )
            )
    collator = FlowCollator(cfg, processor, normalizer_action, normalizer_propri)
    data = TrainingData(
        ConcatDataset(train_sets),
        ConcatDataset(val_sets),
        collator,
        cfg,
        rank,
        world_size,
    )
    return data, data.train_loader, len(data.train_loader)
