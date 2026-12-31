"""Sample recorded dual-arm episodes on the WALL-OSS-1.0 action clock."""

from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from wall_x.inference.dual_head._dataset.physical_dynamics.fetch import MODEL_DT_SEC
from wall_x.trainer.dual_head.samples import CAMERA_VIEWS, DualArmDataset

# Flange to fingertip, in meters, in the Gripper-G tool frame.
# Robosuite Panda XML: fingertip midpoint relative to the OSC grip_site, in metres.
PANDA_TCP = (0.0, 0.0, 0.0524 + 0.056 - 0.097)
GRIPPER_G_TCP = (0.2141, 0.0, -0.0059)


def row_pin_delay(pd):
    """Measure actual complete future S/R pins in this CPU training sample."""
    from wall_x.inference.dual_head._dataset.physical_dynamics.blocks import PIN_ROW

    delays = pd["pd_block_d"][pd["pd_block_pin"] == PIN_ROW]
    return max(0, int(delays.max()) - 1) if delays.numel() else 0


def model_window(arms, frame, fps, cfg):
    """Keep the observed image anchor exact. Never extrapolate at either end."""
    length = len(arms["left"]["pS"])
    ticks = np.arange(-cfg.L_max, cfg.H_max + 1)
    times = frame + ticks * (MODEL_DT_SEC * fps)
    keep = (times >= 0) & (times <= length - 1)
    target = times[keep]
    anchor = int(np.count_nonzero(ticks[keep] < 0))
    lo, hi = int(np.floor(target[0])), int(np.ceil(target[-1]))
    src = np.arange(lo, hi + 1)
    window = {}
    for side in ("left", "right"):
        out = window[side] = {}
        for stream in ("S", "M"):
            pos, rot, grip = (
                arms[side][k + stream][lo : hi + 1] for k in ("p", "R", "g")
            )
            out["p" + stream] = np.column_stack(
                [np.interp(target, src, col) for col in pos.T]
            )
            out["g" + stream] = np.interp(target, src, grip)
            out["R" + stream] = Slerp(src, Rotation.from_matrix(rot))(
                target
            ).as_matrix()
            out["R" + stream][anchor] = rot[frame - lo]
    if "tail" in arms:
        tail = arms["tail"]
        window["tail"] = dict(
            val=np.column_stack(
                [np.interp(target, src, col) for col in tail["val"][lo : hi + 1].T]
            ),
            ok=tail["ok"][np.floor(target).astype(int)]
            & tail["ok"][np.ceil(target).astype(int)],
        )
    # Both master arms are required at every frame.
    window["_master_ok"] = np.ones((len(target), 4), dtype=bool)
    return window, np.arange(len(target)), anchor


def arm_scales(norm, cfg):
    """Invert both normalizers at the endpoints used by the fingertip loss."""
    offsets = np.arange(-cfg.L_max, cfg.H_max + 1)

    def physical(value):
        x = np.full((len(offsets), 26), value, dtype=np.float64)
        return np.stack(
            [fn(x, offsets)[:, :20] for fn in (norm.unnormalize_S, norm.unnormalize_R)],
            axis=1,
        )

    lo = physical(-1)
    return tuple(
        torch.tensor(v, dtype=torch.float32)
        for v in (lo, np.maximum(physical(1) - lo, 1e-5))
    )


class CompactDataset(DualArmDataset):
    def __init__(self, data, norm, vision, seed, split="train", sampling=None):
        super().__init__(data, norm, vision, seed, split, sampling)
        self.cfg.use_g_row = False
        self.cfg.compact_sr_tokens = True
        self.lo, self.span = arm_scales(norm, self.cfg)

    def window(self, episode, frame):
        if self.panda:
            from wall_x.trainer.dual_head.data import to_arms

            # Keep exact source ticks. Never interpolate binary R targets.
            follow, master = self.data.arrays(episode)
            a = frame + 1
            start = max(1, a - self.cfg.L_max)
            end = min(len(follow), a + self.cfg.H_max + 1)
            return (
                to_arms(follow[start:end], master[start:end]),
                np.arange(end - start),
                a - start,
            )
        return model_window(self.data.arms(episode), frame, self.data.fps, self.cfg)

    def images(self, episode, frame):
        # The serving processor resizes the original RGB frames exactly once.
        if self.panda:
            return [
                self.data.image(episode, frame + 1, key)
                for key in ("faceImg", "rightImg")
            ]
        return [self.data.image(episode, frame, key) for key in CAMERA_VIEWS]

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        if self.panda:
            sample["panda"] = True
            sample["frame"] += 1
        pd = sample["pd"]
        base = pd["pd_offset"].long() + self.cfg.L_max
        pd.update(
            pd_v22_d_tcp=torch.tensor(
                [PANDA_TCP if self.panda else GRIPPER_G_TCP], dtype=torch.float32
            ),
            pd_v22_arm_lo=self.lo[base],
            pd_v22_arm_span=self.span[base],
            pd_v22_r_is_pose=torch.tensor([True]),
        )
        if getattr(self.data, "robot_type", "desktop") == "ex001":
            follow, _ = self.data.arrays(sample["episode"])
            sample["body"] = follow[sample["frame"], 20:]
        return sample


def _example(sample, wrapper):
    """Reuse serving text, image preprocessing and state quantization for training."""
    pd = sample["pd"]
    count = pd["pd_tok_valid"].shape[1]
    if not pd["pd_tok_valid"].all() or count != int(pd["pd_role"].ne(0).sum()):
        raise ValueError("Expected one token per present S/R field")
    state = np.zeros((1, 26), dtype=np.float64)
    state[0, :20] = sample["payload"]["G"][:20]
    mask = np.zeros_like(state)
    mask[0, :20] = 1
    dof = mask[0].copy()
    if "body" in sample:
        from wall_x.trainer.dual_head.data import EX001_BODY_MASK

        # G[20:] holds controller context, never the measured body state.
        state[0, 20:] = sample["body"]
        mask[0, 20:] = 1
        dof[20:] = EX001_BODY_MASK
    views = CAMERA_VIEWS.values()
    if sample.get("panda"):
        mask[:, :10] = 0
        state[:, :10] = 0
        dof[:10] = 0
        views = ("face_view", "right_wrist_view")
    obs = dict(zip(views, sample["images"], strict=True))
    obs["robot_state_action_data"] = SimpleNamespace(
        agent_pos=state, agent_pos_mask=mask, dof_mask=dof
    )
    prefix, postfix = wrapper.get_text_for_action(sample["instruction"])
    prefix, postfix = wrapper.pd.expand_prompt(
        prefix, postfix, int(pd["pd_block_L"].item()), token_count=count
    )
    return obs, prefix, postfix


def compact_batch(sample, wrapper):
    """Batch the processor once; never pad missing physical action tokens."""
    samples = sample if isinstance(sample, list) else [sample]
    examples = [_example(s, wrapper) for s in samples]
    fields = [s["pd"] for s in samples]
    first = fields[0]
    for item in fields[1:]:
        for key in (
            "pd_block_H",
            "pd_block_L",
            "pd_tok_row",
            "pd_tok_field",
            "pd_role",
            "pd_dim_valid",
        ):
            if not torch.equal(first[key], item[key]):
                raise ValueError(f"Incompatible physical layout: {key}")
    pd = (
        first
        if len(fields) == 1
        else {key: torch.cat([d[key] for d in fields]) for key in first}
    )
    count = pd["pd_tok_valid"].shape[1]
    inputs = wrapper.construct_model_input(*map(list, zip(*examples)))
    ids = inputs["input_ids"]
    if not inputs["moe_token_types"].sum(-1).eq(count).all():
        raise ValueError("Action placeholders do not match compact S/R tokens")
    batch = {
        k: inputs[k]
        for k in (
            "input_ids",
            "attention_mask",
            "image_grid_thw",
            "pixel_values",
            "dataset_names",
        )
    }
    batch.update(pd)
    batch["labels"] = torch.full_like(ids, -100)
    batch["positional_masks"] = {"padding_positions": inputs["attention_mask"] == 0}
    batch["use_cache"] = False
    return batch
