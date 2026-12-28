"""Construct native Task-B training samples from aligned dual-arm episodes."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch
from torch.utils.data import Dataset

from wall_x.inference.dual_head._dataset.physical_dynamics.blocks import (
    PhysicalDynamicsBlockConfig,
)
from wall_x.inference.dual_head._dataset.physical_dynamics.collate import (
    collate_physical_dynamics,
)
from wall_x.inference.dual_head._dataset.physical_dynamics.pipeline import (
    sample_payload,
)

from .data import CAMERAS, EX001_BODY_MASK

CAMERA_VIEWS = dict(
    zip(CAMERAS, ("face_view", "left_wrist_view", "right_wrist_view"), strict=True)
)


class DualArmDataset(Dataset, ABC):
    """Frame-uniform sampling over both sources; IDs are globally namespaced."""

    def __init__(self, data, norm, vision, seed=20261208, split="train"):
        self.data, self.norm, self.seed = data, norm, seed
        self.vision = vision
        self.epoch = 0
        self.ids = data.train_ids if split == "train" else data.val_ids
        self.ends = np.cumsum(
            [max(0, data.episodes[i]["length"] - 8) for i in self.ids]
        )
        self.cfg = PhysicalDynamicsBlockConfig(
            n_b_blocks=1,
            n_aux_blocks=0,
            horizons=(8, 16, 32),
            hist_lens=(0, 2, 4),
            hist_probs=(0.35, 0.25, 0.40),
            # Use recorded identity on every synchronous block, including validation.
            ctrl_unknown_prob=0.0,
            H_max=32,
            L_max=4,
            rtc_prob=0.0,
        )

    def __len__(self):
        return int(self.ends[-1]) if len(self.ends) else 0

    def locate(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        j = int(np.searchsorted(self.ends, index, side="right"))
        frame = index - (int(self.ends[j - 1]) if j else 0)
        return self.ids[j], frame

    @abstractmethod
    def window(self, episode, frame):
        """Return aligned model timestamps and labels."""

    @abstractmethod
    def images(self, episode, frame):
        """Return camera inputs in serving order."""

    def __getitem__(self, index):
        # Workers may outlive an epoch. Never infer the epoch from their local copy.
        epoch, index, *layout = (
            index if isinstance(index, tuple) else (self.epoch, index)
        )
        cfg = self.cfg
        if layout:
            from dataclasses import replace

            horizon, history = layout
            cfg = replace(
                cfg,
                horizons=(horizon,),
                horizon_probs=(1.0,),
                hist_lens=(history,),
                hist_probs=(1.0,),
            )
        episode, frame = self.locate(index)
        info = self.data.episodes[episode]
        payload = sample_payload(
            *self.window(episode, frame),
            None,
            info["ctrl_id"],
            self.cfg,
            self.norm,
            grip_repr="s_abs_r_abs",
            r_repr="master",
            master_rows="per_arm",
        )
        pd = collate_physical_dynamics(
            [payload],
            self.norm,
            cfg,
            np.random.default_rng(self.seed + index + epoch * len(self)),
        )
        if not pd["pd_block_task"].eq(1).all():
            raise AssertionError("Expected Task B with real master supervision")
        supervised = (
            (pd["pd_role"] == 2).unsqueeze(-1) & pd["pd_dim_valid"] & pd["pd_label"]
        )
        if not all(supervised[..., field, :20].any() for field in (0, 1)):
            raise AssertionError("Both S and R require supervised target rows")
        if getattr(self.data, "robot_type", "desktop") == "ex001":
            active = supervised[..., 0, 20:].any(dim=(0, 1))
            if (
                not torch.equal(active, torch.tensor(EX001_BODY_MASK))
                or pd["pd_dim_valid"][..., 1, 20:].any()
                or pd["pd_dim_valid"][..., 0, 21].any()
            ):
                raise AssertionError("Expected EX001 body supervision on S only")
        elif pd["pd_dim_valid"][..., 20:].any():
            raise AssertionError("Inactive desktop tail must be masked")
        images = self.images(episode, frame)
        return {
            "pd": pd,
            "payload": payload,
            "images": images,
            "instruction": info["instruction"],
            "episode": episode,
            "frame": frame,
            "source": info["source"],
            "source_episode": info["source_episode"],
        }


def move_to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device, non_blocking=value.is_pinned())
    if isinstance(value, dict):
        return {k: move_to_device(v, device) for k, v in value.items()}
    return value
