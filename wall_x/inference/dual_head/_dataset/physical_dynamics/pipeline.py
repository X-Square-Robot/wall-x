"""Glue between the dataset_v2 ActionProcessor and the Physical Dynamics data modules."""

import numpy as np

from wall_x.inference.dual_head._dataset.physical_dynamics.blocks import (
    PIN_NONE,
    TASK_B,
    PhysicalDynamicsBlockConfig,
)
from wall_x.inference.dual_head._dataset.physical_dynamics.codec import (
    ARM_SLICES,
    R_REPRS,
    master_fields,
)
from wall_x.inference.dual_head._dataset.physical_dynamics.collate import (
    collate_cerebellum,
    collate_physical_dynamics,
    eval_block_spec,
)
from wall_x.inference.dual_head._dataset.physical_dynamics.fetch import (
    CHANNELS,
    build_base_arrays,
    build_g,
)
from wall_x.inference.dual_head._dataset.physical_dynamics.se3 import (
    R_to_row6d,
    euler_zyx_to_R,
    row6d_to_R,
)

SIDES = ("left", "right")


def block_config_from_dict(d, top_level=None):
    merged = {}
    if top_level:
        if "l_max" in top_level:
            merged["L_max"] = int(top_level["l_max"])
        if "h_max" in top_level:
            merged["H_max"] = int(top_level["h_max"])
        if "L_max" in top_level:
            merged["L_max"] = int(top_level["L_max"])
        if "H_max" in top_level:
            merged["H_max"] = int(top_level["H_max"])
    raw = dict(d or {})
    if "l_max" in raw and "L_max" not in raw:
        raw["L_max"] = int(raw["l_max"])
    if "h_max" in raw and "H_max" not in raw:
        raw["H_max"] = int(raw["h_max"])
    merged.update(raw)
    fields = PhysicalDynamicsBlockConfig.__dataclass_fields__
    kw = {
        k: (tuple(v) if isinstance(v, list) else v)
        for k, v in merged.items()
        if k in fields
    }
    return PhysicalDynamicsBlockConfig(**kw)


def _find(keys, side, *needles):
    for k in keys:
        if side in k and all(n in k for n in needles):
            return k
    raise KeyError(f"no key for {side} {needles} in {list(keys)}")


def arm_key_map(pred_keys, obs_keys):
    """{side: (pos, rot, grip)} for predict (master) and obs (follow) model keys."""
    pred, obs = {}, {}
    for side in SIDES:
        pred[side] = (
            _find(pred_keys, side, "cartesian_pos"),
            _find(pred_keys, side, "rotation"),
            _find(pred_keys, side, "gripper"),
        )
        obs[side] = (
            _find(obs_keys, side, "cartesian_pos"),
            _find(obs_keys, side, "rotation"),
            _find(obs_keys, side, "gripper"),
        )
    return pred, obs


def rotation_matrices(x):
    """[T, 3] euler (ZYX, [roll, pitch, yaw]) or [T, 6] row-6D -> [T, 3, 3]; NaN rows stay NaN."""
    x = np.asarray(x, dtype=np.float64)
    out = np.full(x.shape[:-1] + (3, 3), np.nan)
    ok = np.isfinite(x).all(-1)
    if x.shape[-1] == 3:
        out[ok] = euler_zyx_to_R(x[ok])
    elif x.shape[-1] == 6:
        R, valid = row6d_to_R(x[ok])
        R[~valid] = np.nan
        out[ok] = R
    else:
        raise ValueError(
            f"rotation width {x.shape[-1]} is neither euler (3) nor row-6D (6)"
        )
    return out


def _col(a, T):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if a.shape[0] < T:
        a = np.concatenate(
            [a, np.full((T - a.shape[0],) + a.shape[1:], np.nan)], axis=0
        )
    return a[:T]


def is_genuine_master(raw_key):
    return isinstance(raw_key, str) and raw_key.startswith("master_")


def grip_unit_mismatch(g_master, g_follow, min_follow_span=1.5, max_ratio=0.5):
    """True when the master gripper cannot be compared with the follow gripper."""
    gm = np.asarray(g_master, dtype=np.float64).reshape(-1)
    gs = np.asarray(g_follow, dtype=np.float64).reshape(-1)
    gm, gs = gm[np.isfinite(gm)], gs[np.isfinite(gs)]
    if gm.size < 2 or gs.size < 2:
        return False
    s_lo, s_hi = np.percentile(gs, [1, 99])
    if s_hi - s_lo < min_follow_span:
        return False
    return bool(np.percentile(gm, 99) <= max_ratio * s_hi)


def prepare_episode_arms(
    action_data_pred,
    action_data_obs,
    pred_keys,
    obs_keys,
    resolved_raw_keys,
    pose_cmd=None,
    model_mask=None,
    residual_excluded=False,
    tail=None,
    grip_off=None,
):
    """Absolute per-frame arrays of both arms plus the per-channel ``master_ok`` [T, 4]."""
    pmap, omap = arm_key_map(pred_keys, obs_keys)
    T = min(len(np.asarray(action_data_obs[omap[s][0]])) for s in SIDES)
    arms = {}
    ok = np.zeros((T, len(CHANNELS)), dtype=bool)
    mm = np.zeros(T, bool) if model_mask is None else np.asarray(model_mask, bool)[:T]
    for side in SIDES:
        po, ro, go = omap[side]
        pm, rm, gm = pmap[side]
        pM = _col(action_data_pred[pm], T)
        RM = rotation_matrices(_col(action_data_pred[rm], T))
        pose_master = is_genuine_master(
            resolved_raw_keys.get(pm)
        ) and is_genuine_master(resolved_raw_keys.get(rm))
        pose_ok = np.full(T, pose_master) & ~mm
        cmd = None if pose_cmd is None else pose_cmd.get(side)
        if cmd is not None:
            cmd = _col(cmd, T)
            has = np.isfinite(cmd).all(-1) & (np.abs(cmd[:, :3]).sum(-1) > 0)
            if has.any():
                pM = np.where(has[:, None], cmd[:, :3], pM)
                Rc = rotation_matrices(np.where(has[:, None], cmd[:, 3:6], 0.0))
                RM = np.where(has[:, None, None], Rc, RM)
                pose_ok |= has
        grip_ok = np.full(T, is_genuine_master(resolved_raw_keys.get(gm))) & ~mm
        if grip_off and grip_off.get(side):
            grip_ok[:] = False
        c_pose = CHANNELS.index((side, "pose"))
        c_grip = CHANNELS.index((side, "grip"))
        ok[:, c_pose] = pose_ok
        ok[:, c_grip] = grip_ok
        arms[side] = dict(
            pS=_col(action_data_obs[po], T),
            RS=rotation_matrices(_col(action_data_obs[ro], T)),
            gS=_col(action_data_obs[go], T)[:, 0],
            pM=pM,
            RM=RM,
            gM=_col(action_data_pred[gm], T)[:, 0],
        )
    if residual_excluded:
        ok[:] = False
    arms["_master_ok"] = ok
    if tail is not None:
        arms["tail"] = {
            "val": np.asarray(tail[0])[:T],
            "ok": np.asarray(tail[1], dtype=bool)[:T],
        }
    return arms


def sample_payload(
    arms,
    valid_frames,
    i,
    fut_limit,
    ctrl_id,
    cfg: PhysicalDynamicsBlockConfig,
    normalizer=None,
    grip_repr="delta",
    r_repr="residual",
    master_rows="legacy",
    rest_hist=None,
):
    """Per-sample raw & normalized payload; rows past ``fut_limit`` future rows are invalid."""
    if master_rows not in ("legacy", "per_arm"):
        raise ValueError(
            f"master_rows must be 'legacy' or 'per_arm', got {master_rows!r}"
        )
    parts = {s: arms[s] for s in SIDES}
    if "tail" in arms:
        parts["tail"] = arms["tail"]
    base = build_base_arrays(
        parts,
        valid_frames,
        i,
        cfg.L_max,
        cfg.H_max,
        master_ok=arms.get("_master_ok"),
        grip_repr=grip_repr,
    )
    if fut_limit is not None and fut_limit < cfg.H_max:
        cut = cfg.L_max + 1 + max(int(fut_limit), 0)
        for k in ("row_valid", "r_ok", "s_dim_ok", "r_dim_ok"):
            base[k][cut:] = False
        base["S"][cut:] = 0.0
        base["R"][cut:] = 0.0
        base["n_fut"] = min(base["n_fut"], int(fut_limit))
    a = int(valid_frames[i])
    G, G_mask, ctrl = build_g({s: arms[s] for s in SIDES}, a, ctrl_id)
    anchor = np.stack(
        [
            np.concatenate(
                [arms[s]["pS"][a], R_to_row6d(arms[s]["RS"][a]), [arms[s]["gS"][a]]]
            )
            for s in SIDES
        ]
    ).astype(np.float32)
    if r_repr == "master":
        rows = (
            base["r_ok"] & base["row_valid"]
            if master_rows == "legacy"
            else base["row_valid"]
        )
        base["R"] = master_fields(base["S"], base["R"], rows, anchor[:, 9], grip_repr)
        m_ok = base["r_dim_ok"] & base["s_dim_ok"]
        m_ok[:, 20:] = False
        base["r_dim_ok"] = m_ok
        base["R"] = np.where(m_ok, base["R"], 0.0)
    elif r_repr == "master_only":
        ok = base["r_ok"] & base["row_valid"]
        M = master_fields(base["S"], base["R"], ok, anchor[:, 9], grip_repr)
        m_ok = base["r_dim_ok"] & base["s_dim_ok"] & ok[:, None]
        m_ok[:, 20:] = False
        S = base["S"].copy()
        S[:, :20] = np.where(m_ok[:, :20], M[:, :20], 0.0)
        s_ok = base["s_dim_ok"] & ok[:, None]
        s_ok[:, :20] = m_ok[:, :20]
        base["S"], base["s_dim_ok"] = S, s_ok
        base["R"] = np.zeros_like(base["R"])
        base["r_dim_ok"] = np.zeros_like(base["r_dim_ok"])
        base["row_valid"] = ok.copy()
        base["r_ok"] = ok.copy()
    elif r_repr != "residual":
        raise ValueError(f"r_repr must be one of {R_REPRS}, got {r_repr!r}")
    if rest_hist is not None:
        if r_repr != "master":
            raise ValueError("history_rest_aug needs r_repr master")
        sc = float(rest_hist)
        if not 0.0 <= sc <= 1.0:
            raise ValueError(f"rest_hist scale must be in [0, 1], got {rest_hist!r}")
        a0 = cfg.L_max
        if base["row_valid"][a0]:
            h = slice(0, a0)
            S, R = base["S"], base["R"]
            s_ok, m_ok = base["s_dim_ok"][h, :20], base["r_dim_ok"][h, :20]
            s0 = S[a0, :20]
            s_rest = s0 + sc * (S[h, :20] - s0)
            m_rest = s0.copy()
            for side in ("left", "right"):
                c = ARM_SLICES[side].start
                rot, ok = row6d_to_R(s_rest[:, c + 3 : c + 9])
                s_rest[:, c + 3 : c + 9] = np.where(
                    ok[:, None], R_to_row6d(rot), s0[c + 3 : c + 9]
                )
                if base["r_dim_ok"][a0, c + 9]:
                    m_rest[c + 9] = R[a0, c + 9]
            S[h, :20] = np.where(s_ok, s_rest, S[h, :20])
            R[h, :20] = np.where(m_ok, m_rest, R[h, :20])
    out = dict(
        S=base["S"],
        R=base["R"],
        row_valid=base["row_valid"],
        r_ok=base["r_ok"],
        s_dim_ok=base["s_dim_ok"],
        r_dim_ok=base["r_dim_ok"],
        n_hist=base["n_hist"],
        n_fut=base["n_fut"],
        G=G,
        G_mask=G_mask,
        ctrl_id=ctrl,
        anchor=anchor,
    )
    if r_repr == "master_only":
        out["drop_residual"] = True
    if normalizer is not None:
        has = getattr(normalizer, "S_has_stats", None)
        if has is not None and not has.all():
            out["s_dim_ok"] = out["s_dim_ok"] & has[None, :]
            out["S"] = np.where(out["s_dim_ok"], out["S"], 0.0)
        offsets = np.arange(-cfg.L_max, cfg.H_max + 1)
        out["S_n"] = normalizer.normalize_S(out["S"], offsets)
        out["R_n"] = (
            normalizer.normalize_R(out["R"], offsets)
            if getattr(normalizer, "r_master", False)
            else normalizer.normalize_R(out["R"])
        )
        has = getattr(normalizer, "G_has_stats", None)
        if has is not None:
            out["G_mask"] = G_mask = G_mask & has
        out["G_n"] = np.where(G_mask, normalizer.normalize_G(G), 0.0)
    return out


def empty_payload(cfg: PhysicalDynamicsBlockConfig):
    """A payload without usable rows: keeps the payload list aligned with the action rows."""
    B = cfg.base_rows
    z26 = np.zeros((B, 26))
    no = np.zeros(B, dtype=bool)
    return dict(
        S=z26,
        R=z26.copy(),
        row_valid=no,
        r_ok=no.copy(),
        s_dim_ok=np.zeros((B, 26), dtype=bool),
        r_dim_ok=np.zeros((B, 26), dtype=bool),
        n_hist=0,
        n_fut=0,
        G=np.zeros(39),
        G_mask=np.zeros(39, dtype=bool),
        ctrl_id=0,
        anchor=np.zeros((2, 10), dtype=np.float32),
        S_n=z26.copy(),
        R_n=z26.copy(),
        G_n=np.zeros(39),
    )


def batch_payload(
    payloads,
    normalizer,
    cfg: PhysicalDynamicsBlockConfig,
    rng,
    dof_mask=None,
    is_train=True,
    eval_H=16,
    eval_d=0,
    eval_pin=PIN_NONE,
    *,
    key_prefix: str = "pd_",
):
    """``pd_*`` (or ``cb_*``) tensors for a batch."""
    s_dim_valid = None
    if dof_mask is not None:
        dm = np.asarray(dof_mask)
        s_dim_valid = dm[:, 0, :].astype(bool) if dm.ndim == 3 else dm.astype(bool)
    fixed = None
    if not is_train:
        fixed = [
            eval_block_spec(cfg, p, task=TASK_B, H=eval_H, d=eval_d, pin=eval_pin)
            for p in payloads
        ]
    if key_prefix == "cb_":
        return collate_cerebellum(
            payloads, normalizer, cfg, rng, s_dim_valid=s_dim_valid, fixed_specs=fixed
        )
    return collate_physical_dynamics(
        payloads,
        normalizer,
        cfg,
        rng,
        s_dim_valid=s_dim_valid,
        fixed_specs=fixed,
        key_prefix=key_prefix,
    )
