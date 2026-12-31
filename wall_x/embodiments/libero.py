"""LIBERO Panda OSC_POSE in world coordinates. No simulator imports."""

import numpy as np
from scipy.spatial.transform import Rotation

from wall_x.inference.dual_head._dataset.physical_dynamics.se3 import (
    R_to_row6d,
    row6d_to_R,
)

PANDA = "libero_panda"
POS_SCALE = 0.05
ROT_SCALE = 0.5


def _checked(value, width):
    x = np.asarray(value, dtype=np.float64)
    if x.ndim not in (1, 2) or x.shape[-1] != width or not np.isfinite(x).all():
        raise ValueError(f"Expected finite vectors of width {width}")
    return x


def observation(obs):
    return np.r_[
        obs["robot0_eef_pos"],
        Rotation.from_quat(obs["robot0_eef_quat"]).as_rotvec(),
        obs["robot0_gripper_qpos"],
    ]


def encode(state, action):
    """Return measured S[t] and commanded R[t+1] in the ten right-arm channels."""
    x, u = _checked(state, 8), _checked(action, 7)
    if x.shape[:-1] != u.shape[:-1] or not np.isin(u[..., 6], [-1, 1]).all():
        raise ValueError("Expected paired observations and binary OSC gripper actions")
    rot = Rotation.from_rotvec(x[..., 3:6]).as_matrix()
    cmd = (
        Rotation.from_rotvec(np.clip(u[..., 3:6], -1, 1) * ROT_SCALE).as_matrix() @ rot
    )
    return (
        np.concatenate([x[..., :3], R_to_row6d(rot), x[..., 6:7] - x[..., 7:8]], -1),
        np.concatenate(
            [
                x[..., :3] + POS_SCALE * np.clip(u[..., :3], -1, 1),
                R_to_row6d(cmd),
                (1 - u[..., 6:7]) / 2,
            ],
            -1,
        ),
    )


def align(state, action):
    """Place command t at row t+1. R[0] is unavailable, never a training target."""
    s, r = encode(state, action)
    follow = np.zeros((len(s), 20))
    follow[:, [3, 7]] = 1
    follow[:, 10:] = s
    master = follow.copy()
    master[1:, 10:] = r[:-1]
    return follow, master


def decode(state, target):
    """Recompute bounded OSC deltas from the current observation on every tick."""
    x, y = _checked(state, 8), _checked(target, 10)
    rot, valid = row6d_to_R(y[..., 3:9])
    if not np.all(valid):
        raise ValueError("Degenerate OSC orientation")
    current = Rotation.from_rotvec(x[..., 3:6]).inv()
    delta = (Rotation.from_matrix(rot) * current).as_rotvec()
    return np.concatenate(
        [
            np.clip((y[..., :3] - x[..., :3]) / POS_SCALE, -1, 1),
            np.clip(delta / ROT_SCALE, -1, 1),
            np.where(y[..., 9:10] >= 0.5, -1.0, 1.0),
        ],
        -1,
    )


def mask_payload(payload, norm):
    """Apply the same control clock and active channels before train/serve collation."""
    # The simulator has no left arm. Carry the same finite neutral transform as
    # the cache under the inactive mask, including during inference.
    payload["anchor"][0] = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0]
    payload["G"][38] = 0.05
    payload["G"][:10] = 0
    payload["G_mask"][:10] = False
    payload["G_n"] = np.where(payload["G_mask"], norm.normalize_G(payload["G"]), 0.0)
    for k in ("r_dim_ok", "s_dim_ok"):
        payload[k][:, :10] = False
        payload[k][:, 20:] = False
    for k in ("S", "R", "S_n", "R_n"):
        payload[k][:, :10] = 0
        payload[k][:, 20:] = 0
