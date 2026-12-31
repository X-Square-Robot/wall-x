"""Construct native Task-B training samples from aligned dual-arm episodes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import replace

import numpy as np
import torch
from torch.utils.data import Dataset

from wall_x.inference.dual_head._dataset.physical_dynamics.blocks import (
    PhysicalDynamicsBlockConfig,
    sample_blocks,
    sample_tau,
)
from wall_x.inference.dual_head._dataset.physical_dynamics.collate import (
    collate_physical_dynamics,
)
from wall_x.inference.dual_head._dataset.physical_dynamics.pipeline import (
    sample_payload,
)

from .data import CAMERAS, EX001_BODY_MASK
from .lerobot import sampling_options

CAMERA_VIEWS = dict(
    zip(CAMERAS, ("face_view", "left_wrist_view", "right_wrist_view"), strict=True)
)


class DualArmDataset(Dataset, ABC):
    """Frame-uniform sampling over both sources; IDs are globally namespaced."""

    def __init__(self, data, norm, vision, seed=42, split="train", sampling=None):
        self.data, self.norm, self.seed = data, norm, seed
        self.vision = vision
        self.epoch = 0
        self.ids = data.train_ids if split == "train" else data.val_ids
        options = sampling_options(sampling)
        # R[0] needs a previous command. Exclude the initial placeholder from
        # all sampled windows, including any explicit history.
        self.panda = getattr(data, "robot_type", None) == "libero_panda"
        self.ends = np.cumsum(
            [
                max(
                    0,
                    data.episodes[i]["length"]
                    - int(self.panda)
                    - min(options["horizons"]),
                )
                for i in self.ids
            ]
        )
        self.cfg = PhysicalDynamicsBlockConfig(
            n_b_blocks=1,
            n_aux_blocks=0,
            ctrl_unknown_prob=0.0,
            H_max=max(options["horizons"]),
            L_max=max(options["hist_lens"]),
            **options,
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
            horizon, history = layout[:2]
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
        if self.panda:
            from wall_x.embodiments.libero import mask_payload

            mask_payload(payload, self.norm)
        rng = np.random.default_rng(self.seed + index + epoch * len(self))
        fixed = None
        if len(layout) == 3:
            # All items in the microbatch share the RTC delay, pin and prefix
            # layout, but each sample keeps an independent flow time.
            tau = float(sample_tau(rng, cfg, 1)[0])
            rng = np.random.default_rng([self.seed, epoch, layout[2], 2])
            n_r = int(payload["r_ok"][cfg.L_max :].cumprod().sum())
            specs = sample_blocks(rng, cfg, payload["n_hist"], payload["n_fut"], n_r)
            fixed = [[replace(spec, tau=tau) for spec in specs]]
        pd = collate_physical_dynamics(
            [payload], self.norm, cfg, rng, fixed_specs=fixed, specs_are_eval=False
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
