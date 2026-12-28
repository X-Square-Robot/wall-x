"""Build per-sample Physical Dynamics base arrays from full-episode follow/master arrays.

Base arrays cover signed offsets -L_max..H_max on the valid-frame axis:
    base row b  <->  offset o = b - L_max  <->  frame valid_frames[i + o]
Rows whose frame does not exist are marked invalid (never inputs, never labels).
"""

import os
import re

import numpy as np

from wall_x.inference.dual_head._dataset.common.lru_memo import WorkerLRUMemo
from wall_x.inference.dual_head._dataset.physical_dynamics.codec import (
    TAIL_SLICE,
    follow_delta,
    grip_flags,
    pack_arms,
    residual,
)
from wall_x.inference.dual_head._dataset.physical_dynamics.se3 import R_to_row6d

CTRL_IDS = {"unknown": 0, "cartesian": 1, "rl_tele": 2}
MODEL_DT_SEC = 0.0337
G_DIM = 39

_CONTROLLER_MEMO: WorkerLRUMemo[str, int] = WorkerLRUMemo(
    max_items=4096, max_bytes=4 * 1024 * 1024, max_item_bytes=4096
)


def _read_episode_controller(episode_dir: str) -> int:
    p = os.path.join(episode_dir, "diagnostics.json")
    if not os.path.exists(p):
        return CTRL_IDS["unknown"]
    try:
        with open(p) as f:
            s = f.read()
    except OSError:
        return CTRL_IDS["unknown"]

    def active(name):
        return (
            re.search(
                r'"key":\s*"%s\.state",\s*"value":\s*"active"' % re.escape(name), s
            )
            is not None
        )

    rl, ca = active("left_rl_tele_controller"), active("left_arm_cartesian_controller")
    if rl and not ca:
        return CTRL_IDS["rl_tele"]
    if ca and not rl:
        return CTRL_IDS["cartesian"]
    return CTRL_IDS["unknown"]


def episode_controller(episode_dir: str) -> int:
    """Slave-arm controller of an episode from diagnostics.json (~1 Hz states).

    rl_tele if only left_rl_tele_controller.state was ever "active";
    cartesian if only left_arm_cartesian_controller.state was; else unknown.
    """
    return _CONTROLLER_MEMO.get_or_load(
        episode_dir, lambda: _read_episode_controller(episode_dir)
    )


episode_controller.cache_clear = _CONTROLLER_MEMO.clear  # type: ignore[attr-defined]


# channel order of a [T, 4] master_ok and of the per-channel validity below
CHANNELS = (("left", "pose"), ("left", "grip"), ("right", "pose"), ("right", "grip"))
CHANNEL_DIMS = {
    ("left", "pose"): slice(0, 9),
    ("left", "grip"): slice(9, 10),
    ("right", "pose"): slice(10, 19),
    ("right", "grip"): slice(19, 20),
}


def build_base_arrays(
    arms, valid_frames, i, L_max, H_max, master_ok=None, grip_repr="delta"
):
    """Raw (physical) ΔS / R base arrays for one sample."""
    n_rows = L_max + 1 + H_max
    idx = i + np.arange(-L_max, H_max + 1)
    in_range = (idx >= 0) & (idx < len(valid_frames))
    frames = np.full(n_rows, -1, dtype=np.int64)
    frames[in_range] = np.asarray(valid_frames)[idx[in_range]]
    a = int(valid_frames[i])
    f = np.where(in_range, frames, a)  # safe gather index; invalid rows masked below
    s_abs, r_abs = grip_flags(grip_repr)
    S_arms, R_arms = [], []
    for side in ("left", "right"):
        x = arms[side]
        S_arms.append(
            follow_delta(
                x["pS"][a],
                x["RS"][a],
                x["gS"][a],
                x["pS"][f],
                x["RS"][f],
                x["gS"][f],
                grip_abs=s_abs,
            )
        )
        R_arms.append(
            residual(
                x["pS"][f],
                x["RS"][f],
                x["gS"][f],
                x["pM"][f],
                x["RM"][f],
                x["gM"][f],
                grip_abs=r_abs,
            )
        )
    S = pack_arms(S_arms[0], S_arms[1])
    R = pack_arms(R_arms[0], R_arms[1])
    mo = None
    if master_ok is not None:
        mo = np.asarray(master_ok, dtype=bool)
        if mo.ndim == 1:
            mo = np.repeat(mo[:, None], len(CHANNELS), axis=1)
    s_dim_ok = np.zeros(S.shape, dtype=bool)
    r_fin = np.zeros(S.shape, dtype=bool)
    for c, ch in enumerate(CHANNELS):
        sl = CHANNEL_DIMS[ch]
        s_dim_ok[:, sl] = (in_range & np.isfinite(S[:, sl]).all(-1))[:, None]
        rc = in_range & np.isfinite(R[:, sl]).all(-1)
        if mo is not None:
            rc &= mo[f, c]
        r_fin[:, sl] = rc[:, None]
    tail = arms.get("tail")
    if tail is not None:
        tk = np.asarray(tail["ok"], dtype=bool)[f] & in_range[:, None]
        S[:, TAIL_SLICE] = np.where(
            tk, np.asarray(tail["val"], dtype=np.float64)[f], 0.0
        )
        s_dim_ok[:, TAIL_SLICE] = tk
    row_valid = s_dim_ok[:, :20].any(-1)
    r_dim_ok = r_fin & row_valid[:, None]
    s_pose = np.stack(
        [s_dim_ok[:, CHANNEL_DIMS[(sd, "pose")]].all(-1) for sd in ("left", "right")], 1
    )
    r_pose = np.stack(
        [r_dim_ok[:, CHANNEL_DIMS[(sd, "pose")]].all(-1) for sd in ("left", "right")], 1
    )
    r_ok = row_valid & (r_pose | ~s_pose).all(1) & r_pose.any(1)
    S[~s_dim_ok] = 0.0
    R[~r_dim_ok] = 0.0
    n_hist = int(row_valid[:L_max][::-1].cumprod().sum())  # contiguous valid history
    n_fut = int(row_valid[L_max + 1 :].cumprod().sum())
    return dict(
        S=S,
        R=R,
        row_valid=row_valid,
        r_ok=r_ok,
        s_dim_ok=s_dim_ok,
        r_dim_ok=r_dim_ok,
        n_hist=n_hist,
        n_fut=n_fut,
        frames=frames,
    )


def build_g(arms, anchor_frame, ctrl_id):
    """G context values [39] (physical) and mask [39].

    0:10 left anchor (pos3, rot6 rows, grip1) | 10:20 right anchor |
    20:38 dual-arm relation + base extrinsic / ctrl_params |
    38 model_dt (s).
    """
    g = np.zeros(G_DIM, dtype=np.float64)
    m = np.zeros(G_DIM, dtype=bool)
    for k, side in enumerate(("left", "right")):
        x = arms[side]
        s = slice(10 * k, 10 * k + 10)
        g[s] = np.concatenate(
            [
                x["pS"][anchor_frame],
                R_to_row6d(x["RS"][anchor_frame]),
                [x["gS"][anchor_frame]],
            ]
        )
        m[s] = np.isfinite(g[s]).all()
    g[38] = MODEL_DT_SEC
    m[38] = True
    g[~m] = 0.0
    return g, m, int(ctrl_id)


def arms_from_action_data(
    action_data_obs, action_data, obs_keys, pred_keys, rot_from_6d
):
    """Assemble per-arm absolute arrays from the processor dictionaries."""
    arms = {}
    for side in ("left", "right"):
        po, ro, go = obs_keys[side]
        pm, rm, gm = pred_keys[side]
        arms[side] = dict(
            pS=np.asarray(action_data_obs[po], dtype=np.float64),
            RS=rot_from_6d(np.asarray(action_data_obs[ro], dtype=np.float64)),
            gS=np.asarray(action_data_obs[go], dtype=np.float64).reshape(-1),
            pM=np.asarray(action_data[pm], dtype=np.float64),
            RM=rot_from_6d(np.asarray(action_data[rm], dtype=np.float64)),
            gM=np.asarray(action_data[gm], dtype=np.float64).reshape(-1),
        )
    return arms
