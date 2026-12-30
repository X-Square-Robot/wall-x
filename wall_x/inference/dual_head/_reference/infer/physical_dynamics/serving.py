"""Physical Dynamics Module (PD) serving path for dual-head Wall-X models.

Assembles a mini-episode (history rows, row 0 = observed state, H placeholder future rows) and runs the
Dataset V2 PD pipeline: ``prepare_episode_arms -> sample_payload -> mask_g_context -> eval_block_spec -> collate``.
Sampling, noise, and main-space decoding share one code path with open-loop evaluation via ``PdGen``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from wall_x.inference.dual_head._reference.infer.physical_dynamics.compat import (
    block_h_max,
    block_l_max,
    collate_pd,
    get_pd_processor_cfg,
    import_dataset_pd_submodule,
    mask_g_context,
    pd_env,
    pd_env_bool,
    resolve_pd_vla_config,
    to_pd_dict,
    validate_pd_vla_field_dim,
)

ACTION_TOKEN = "<|action|>"
SIDES = ("left", "right")
OBS_KEYS = [
    f"follow_{s}_{k}"
    for s in SIDES
    for k in ("ee_cartesian_pos", "ee_rotation_6D", "gripper")
]
PRED_KEYS = [
    f"master_{s}_{k}"
    for s in SIDES
    for k in ("ee_cartesian_pos", "ee_rotation_6D", "gripper")
]
WIDTH = {"ee_cartesian_pos": 3, "ee_rotation_6D": 6, "gripper": 1}
USE_SERVER_CONTEXT = object()

_PROTOCOL_DIR = Path(__file__).resolve().parents[2] / "serving" / "protocol"
DEFAULT_ANTI_WINDUP_BOUNDS_PATH = _PROTOCOL_DIR / "pd_anti_windup_bounds.json"
LEGACY_ANTI_WINDUP_BOUNDS_PATH = _PROTOCOL_DIR / "cb_anti_windup_bounds.json"
_FALLBACK_ANTI_WINDUP_BOUNDS: Tuple[float, float] = (0.035, 0.15)
_ANTI_WINDUP_CONFIG_CACHE: Dict[str, Tuple[int, Dict[str, Any]]] = {}


def _default_anti_windup_path() -> Path:
    if DEFAULT_ANTI_WINDUP_BOUNDS_PATH.is_file():
        return DEFAULT_ANTI_WINDUP_BOUNDS_PATH
    if LEGACY_ANTI_WINDUP_BOUNDS_PATH.is_file():
        return LEGACY_ANTI_WINDUP_BOUNDS_PATH
    return DEFAULT_ANTI_WINDUP_BOUNDS_PATH


def load_anti_windup_bounds_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load per-embodiment master-follower norm upper-bound config (cached by path + mtime_ns)."""
    env_cfg = pd_env(
        "SERVE_PD_ANTI_WINDUP_CONFIG_FILE", "SERVE_CB_ANTI_WINDUP_CONFIG_FILE"
    )
    raw_path = config_path or env_cfg or str(_default_anti_windup_path())
    path = Path(raw_path).expanduser().resolve()
    key = str(path)
    st = path.stat()
    cached = _ANTI_WINDUP_CONFIG_CACHE.get(key)
    if cached is not None and cached[0] == st.st_mtime_ns:
        return cached[1]
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"pd anti-windup config {key} must be a JSON object")
    _ANTI_WINDUP_CONFIG_CACHE[key] = (st.st_mtime_ns, payload)
    return payload


def resolve_anti_windup_bounds(
    dataset_name: Optional[str] = None,
    config_path: Optional[str] = None,
    *,
    apply_env: bool = True,
) -> Tuple[float, float]:
    """Resolve (max_pos_m, max_rot_rad) for a dataset/embodiment from config + optional env overrides."""
    max_pos, max_rot = _FALLBACK_ANTI_WINDUP_BOUNDS
    settings = None
    if apply_env:
        try:
            from wall_x.inference.dual_head._reference.serving.settings import (
                current_serving_settings,
            )

            settings = current_serving_settings()
        except ImportError:
            settings = None
    env_cfg = pd_env(
        "SERVE_PD_ANTI_WINDUP_CONFIG_FILE", "SERVE_CB_ANTI_WINDUP_CONFIG_FILE"
    )
    effective_cfg_path = (
        config_path or env_cfg or getattr(settings, "pd_anti_windup_config_file", None)
    )
    try:
        cfg = load_anti_windup_bounds_config(effective_cfg_path)
        default_entry = cfg.get("default") or {}
        max_pos = float(default_entry.get("max_pos_m", max_pos))
        max_rot = float(default_entry.get("max_rot_rad", max_rot))
        embodiments = cfg.get("embodiments") or {}
        if dataset_name and isinstance(embodiments, dict):
            name = str(dataset_name).strip()
            family = name.split("/", 1)[0]
            entry = embodiments.get(name)
            if entry is None:
                entry = embodiments.get(family)
            if isinstance(entry, dict):
                max_pos = float(entry.get("max_pos_m", max_pos))
                max_rot = float(entry.get("max_rot_rad", max_rot))
    except FileNotFoundError:
        if effective_cfg_path:
            raise
    if apply_env:
        env_pos = pd_env("SERVE_PD_ANTI_WINDUP_POS_M", "SERVE_CB_ANTI_WINDUP_POS_M")
        if env_pos not in (None, ""):
            max_pos = float(env_pos)
        elif getattr(settings, "pd_anti_windup_pos_m", None) is not None:
            max_pos = float(settings.pd_anti_windup_pos_m)
        env_rot = pd_env("SERVE_PD_ANTI_WINDUP_ROT_RAD", "SERVE_CB_ANTI_WINDUP_ROT_RAD")
        if env_rot not in (None, ""):
            max_rot = float(env_rot)
        elif getattr(settings, "pd_anti_windup_rot_rad", None) is not None:
            max_rot = float(settings.pd_anti_windup_rot_rad)
    return max_pos, max_rot


def absolute_follow(state, body, grip_repr):
    """Decode S in the observation frame before storing a session plan."""
    codec = import_dataset_pd_submodule("codec")
    poses = np.zeros_like(body)
    for start in (0, 10):
        xyz = slice(start, start + 3)
        rot = slice(start + 3, start + 9)
        grip = start + 9
        origin, valid = codec.row6d_to_R(state[rot])
        if not bool(valid):
            raise ValueError("Invalid observed rotation")
        position, rotation, opening, valid = codec.master_absolute(
            state[xyz], origin, state[grip], body[:, start : start + 10], grip_repr
        )
        if not valid.all():
            raise ValueError("Invalid predicted follow rotation")
        poses[:, xyz] = position
        poses[:, rot] = codec.R_to_row6d(rotation)
        poses[:, grip] = opening
    poses[1:, 20:] = body[1:, 20:]
    poses[0] = state
    return poses


class PdServing:
    """Serving builder & sampler wrapper for the Physical Dynamics Module."""

    _tensor_key_prefix: str = "pd_"
    control_context = None
    anti_windup_config_path: Optional[str] = None
    anti_windup_pos_m: Optional[float] = None
    anti_windup_rot_rad: Optional[float] = None

    def __init__(self, model, data_config_path: str, nfe: int = 10, H: int = 32):
        import yaml

        from wall_x.inference.dual_head._reference.infer.physical_dynamics.gen import (
            PdGen,
        )

        model_cfg = getattr(model, "config", None) if model is not None else None
        self.pd_vla_cfg = resolve_pd_vla_config(
            model_cfg if model_cfg is not None else model
        )
        validate_pd_vla_field_dim(self.pd_vla_cfg)
        try:
            from wall_x.inference.dual_head._reference.serving.reference_assets_loader import (
                resolve_portable_data_config_path,
            )

            data_config_path = resolve_portable_data_config_path(
                data_config_path,
                checkpoint_path=getattr(model_cfg, "_name_or_path", None),
            )
        except ImportError:
            pass
        self.gen = PdGen(model, data_config_path, nfe=nfe)
        self.hook = self.gen.hook
        self.cfg = self.hook.block_cfg
        if (
            self.cfg.compact_sr_tokens != model.action_preprocessor.pd_compact_sr_tokens
            or (self.cfg.compact_sr_tokens and self.cfg.use_g_row)
        ):
            raise ValueError("Model and dataset disagree on PD Clean layout")
        self.H = int(H)
        if self.H not in self.cfg.horizons or self.H > block_h_max(self.cfg):
            raise ValueError(
                f"native H={self.H} is outside trained horizons {self.cfg.horizons}"
            )
        self.rtc_future_delay_max = self.H - 2
        ds = yaml.safe_load(open(data_config_path, encoding="utf-8"))["dataset"]
        ep = ds["processors"]["epilogue"]["params"]
        pd_ep = get_pd_processor_cfg(ep)
        default_layout = "dual" if "physical_dynamics" in ep else "shared"
        layout = str(pd_ep.get("token_layout") or default_layout)
        self.T = {"shared": 1, "dual": 2}[layout]
        settings = None
        try:
            from wall_x.inference.dual_head._reference.serving.settings import (
                current_serving_settings,
            )

            settings = current_serving_settings()
        except ImportError:
            settings = None
        raw_ctrl = pd_env("SERVE_PD_CTRL_ID", "SERVE_CB_CTRL_ID")
        if raw_ctrl not in (None, ""):
            self.ctrl_id = int(raw_ctrl)
        elif getattr(settings, "pd_ctrl_id", None) is not None:
            self.ctrl_id = int(settings.pd_ctrl_id)
        else:
            self.ctrl_id = 1
        raw_task = (
            pd_env("SERVE_PD_TASK", "SERVE_CB_TASK")
            or getattr(settings, "pd_task", None)
            or "B"
        )
        self.task_name = str(raw_task).strip().upper()
        if self.task_name not in ("A", "B"):
            raise ValueError("SERVE_PD_TASK must be A (follow-only) or B (joint)")
        self.task_id = {"A": 0, "B": 1}[self.task_name]
        raw_rtc = pd_env("SERVE_PD_RTC", "SERVE_CB_RTC")
        rtc_requested = (
            pd_env_bool("SERVE_PD_RTC", "SERVE_CB_RTC", default=False)
            if raw_rtc not in (None, "")
            else bool(getattr(settings, "pd_rtc", False))
        )
        if self.task_name == "A" and rtc_requested:
            raise ValueError(
                "Task A is synchronous follow-only; SERVE_PD_RTC must be 0"
            )
        self.visible_ar = float(ep.get("visible_predict_ar_ratio", 0.0))
        self.think_mask = pd_env_bool(
            "PD_THINK_AR_MASK", "CB_THINK_AR_MASK", default=True
        )
        self.anti_windup_config_path = (
            pd_env(
                "SERVE_PD_ANTI_WINDUP_CONFIG_FILE", "SERVE_CB_ANTI_WINDUP_CONFIG_FILE"
            )
            or None
        )
        self.anti_windup_pos_m = None
        self.anti_windup_rot_rad = None

    # ---------------------------------------------------------------- prompt
    THINK_BLOCK = "<think>\n\n</think>\n\n"
    _THINK_IDS_CACHE: Dict[Tuple[int, str], torch.Tensor] = {}

    def training_positional_masks(
        self,
        input_ids: torch.Tensor,
        tokenizer,
        action_token_id: int,
        host_ids: Optional[torch.Tensor] = None,
    ):
        """Build training-equivalent ``positional_masks`` hiding an injected empty ``<think>`` block from PD flow rows."""
        if not self.think_mask:
            return None
        ids = input_ids
        pad = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )
        masks = {"padding_positions": ids == pad}
        if self.visible_ar != 0.0:
            return masks
        cache = getattr(self, "_THINK_IDS_CACHE", PdServing._THINK_IDS_CACHE)
        cache_key = (id(tokenizer), self.THINK_BLOCK)
        think_cpu = cache.get(cache_key)
        if think_cpu is None:
            think_cpu = torch.as_tensor(
                tokenizer(self.THINK_BLOCK, add_special_tokens=False)["input_ids"],
                dtype=torch.long,
            )
            cache[cache_key] = think_cpu
        h_ids = (
            host_ids
            if (
                host_ids is not None
                and not host_ids.is_cuda
                and host_ids.shape == ids.shape
            )
            else ids.detach().cpu()
        )
        am_cpu = h_ids == int(action_token_id)
        ar_cpu = torch.zeros_like(am_cpu)
        k = int(think_cpu.numel())
        any_ar = False
        for b in range(h_ids.shape[0]):
            nz = am_cpu[b].nonzero(as_tuple=False)
            if nz.numel() == 0:
                continue
            e = int(nz[0, 0])
            non_pad = (h_ids[b, :e] != pad).nonzero(as_tuple=False)
            e = int(non_pad[-1, 0]) + 1 if non_pad.numel() > 0 else 0
            if e >= k and torch.equal(h_ids[b, e - k : e], think_cpu):
                ar_cpu[b, e - k : e] = True
                any_ar = True
        if any_ar:
            masks["ar_predict_token_positions"] = (
                ar_cpu.pin_memory().to(device=ids.device, non_blocking=True)
                if ids.is_cuda
                else ar_cpu
            )
        return masks

    def rows(self, L: int) -> int:
        blocks_mod = import_dataset_pd_submodule("blocks")
        return blocks_mod.block_rows(self.cfg, self.H, L)

    def action_tokens(self, L: int, *, has_hist_cmd: bool = True) -> int:
        rows = self.rows(L)
        if not self.cfg.compact_sr_tokens:
            return self.T * rows
        # Task B has no terminal command or invented command history.
        return 2 * rows - 1 - (0 if has_hist_cmd else L)

    def expand_prompt(
        self, prefix: str, postfix: str, L: int, *, has_hist_cmd=True, token_count=None
    ) -> Tuple[str, str]:
        """Reserve exactly one placeholder for each action token."""
        n = (prefix or "").count(ACTION_TOKEN) + (postfix or "").count(ACTION_TOKEN)
        if n == 0:
            raise RuntimeError(
                "pd serving: the action prompt carries no <|action|> tokens"
            )
        base, expanded = (
            ACTION_TOKEN * n,
            ACTION_TOKEN
            * (
                self.action_tokens(L, has_hist_cmd=has_hist_cmd)
                if token_count is None
                else token_count
            ),
        )
        if postfix and base in postfix:
            return prefix, postfix.replace(base, expanded, 1)
        if prefix and base in prefix:
            return prefix.replace(base, expanded, 1), postfix
        raise RuntimeError(
            "pd serving: the <|action|> tokens are not one contiguous block"
        )

    # ---------------------------------------------------------------- anti-windup
    def _resolve_leash_bounds(
        self, dataset_name: Optional[str] = None
    ) -> Tuple[float, float]:
        cfg_pos, cfg_rot = resolve_anti_windup_bounds(
            dataset_name=dataset_name,
            config_path=getattr(self, "anti_windup_config_path", None),
            apply_env=False,
        )
        inst_pos = getattr(self, "anti_windup_pos_m", None)
        inst_rot = getattr(self, "anti_windup_rot_rad", None)
        max_pos = cfg_pos if inst_pos is None else float(inst_pos)
        max_rot = cfg_rot if inst_rot is None else float(inst_rot)
        env_pos = pd_env("SERVE_PD_ANTI_WINDUP_POS_M", "SERVE_CB_ANTI_WINDUP_POS_M")
        if env_pos not in (None, ""):
            max_pos = float(env_pos)
        env_rot = pd_env("SERVE_PD_ANTI_WINDUP_ROT_RAD", "SERVE_CB_ANTI_WINDUP_ROT_RAD")
        if env_rot not in (None, ""):
            max_rot = float(env_rot)
        return max_pos, max_rot

    def _apply_anti_windup_leash(
        self,
        st_arr: np.ndarray,
        follow: np.ndarray,
        cmd: np.ndarray,
        L: int,
        d: int,
        dataset_name: Optional[str] = None,
    ) -> None:
        """Bound command-to-follower windup on history (0..L-1) and RTC committed prefix (L..L+d-1)."""
        max_pos, max_rot = self._resolve_leash_bounds(dataset_name=dataset_name)
        if (L <= 0 and d <= 0) or (max_pos <= 0.0 and max_rot <= 0.0):
            return
        pos_sq_thresh = max_pos * max_pos
        cos_thresh = float(np.cos(max_rot)) if max_rot > 0.0 else -2.0
        r6d_sq_lb = 1.95 * (1.0 - cos_thresh) if max_rot > 0.0 else 1e9

        for side_idx in range(len(SIDES)):
            o = 10 * side_idx
            if L > 0:
                f_hist = follow[:L, o : o + 9]
                c_hist = cmd[:L, o : o + 9]
                if np.isfinite(f_hist).all() and np.isfinite(c_hist).all():
                    if max_pos > 0.0:
                        dp = c_hist[:, :3] - f_hist[:, :3]
                        dist_sq = np.einsum("ij,ij->i", dp, dp)
                        if np.any(dist_sq > pos_sq_thresh):
                            for idx in np.flatnonzero(dist_sq > pos_sq_thresh):
                                dist = float(np.sqrt(dist_sq[idx]))
                                if dist > max_pos and dist > 1e-9:
                                    cmd[idx, o : o + 3] = f_hist[idx, :3] + dp[idx] * (
                                        max_pos / dist
                                    )
                    if max_rot > 0.0:
                        dr6 = c_hist[:, 3:9] - f_hist[:, 3:9]
                        if np.any(np.einsum("ij,ij->i", dr6, dr6) > r6d_sq_lb):
                            from scipy.spatial.transform import Rotation

                            codec = import_dataset_pd_submodule("codec")
                            f_mat, f_ok = codec.row6d_to_R(f_hist[:, 3:9])
                            c_mat, c_ok = codec.row6d_to_R(c_hist[:, 3:9])
                            if f_ok.all() and c_ok.all():
                                tr = np.einsum("nij,nij->n", f_mat, c_mat)
                                over_r = 0.5 * (tr - 1.0) < cos_thresh
                                if np.any(over_r):
                                    for idx in np.flatnonzero(over_r):
                                        r_f = Rotation.from_matrix(f_mat[idx])
                                        r_c = Rotation.from_matrix(c_mat[idx])
                                        r_diff = r_f.inv() * r_c
                                        mag = float(r_diff.magnitude())
                                        if mag > max_rot and mag > 1e-9:
                                            r_new = r_f * Rotation.from_rotvec(
                                                r_diff.as_rotvec() * (max_rot / mag)
                                            )
                                            cmd[idx, o + 3 : o + 9] = codec.R_to_row6d(
                                                r_new.as_matrix()[None]
                                            )[0]
            if d > 0:
                st_arm = st_arr[o : o + 9]
                c_pref = cmd[L : L + d, o : o + 9]
                if np.isfinite(st_arm).all() and np.isfinite(c_pref).all():
                    if max_pos > 0.0:
                        dp0 = c_pref[0, :3] - st_arm[:3]
                        dist0_sq = float(np.dot(dp0, dp0))
                        if dist0_sq > pos_sq_thresh:
                            dist0 = float(np.sqrt(dist0_sq))
                            excess_pos = dp0 * (1.0 - max_pos / dist0)
                            cmd[L : L + d, o : o + 3] -= excess_pos[None, :]
                        if (
                            d > 1
                            and np.isfinite(follow[L + 1 : L + d, o : o + 3]).all()
                        ):
                            df0 = follow[L + 1, o : o + 3] - st_arm[:3]
                            fdist0_sq = float(np.dot(df0, df0))
                            if fdist0_sq > pos_sq_thresh:
                                fdist0 = float(np.sqrt(fdist0_sq))
                                follow[L + 1 : L + d, o : o + 3] -= (
                                    df0 * (1.0 - max_pos / fdist0)
                                )[None, :]
                    if max_rot > 0.0:
                        dr0 = c_pref[0, 3:9] - st_arm[3:9]
                        if float(np.dot(dr0, dr0)) > r6d_sq_lb:
                            from scipy.spatial.transform import Rotation

                            codec = import_dataset_pd_submodule("codec")
                            st_mat, st_ok = codec.row6d_to_R(st_arm[3:9][None])
                            c0_mat, c0_ok = codec.row6d_to_R(c_pref[0, 3:9][None])
                            if st_ok[0] and c0_ok[0]:
                                cos_th0 = 0.5 * (
                                    float(np.sum(st_mat[0] * c0_mat[0])) - 1.0
                                )
                                if cos_th0 < cos_thresh:
                                    c_mat, c_ok = codec.row6d_to_R(c_pref[:, 3:9])
                                    if c_ok.all():
                                        r_st = Rotation.from_matrix(st_mat[0])
                                        r_c0 = Rotation.from_matrix(c0_mat[0])
                                        r_diff0 = r_st.inv() * r_c0
                                        mag0 = float(r_diff0.magnitude())
                                        if mag0 > max_rot and mag0 > 1e-9:
                                            r_pull = (
                                                r_st
                                                * Rotation.from_rotvec(
                                                    r_diff0.as_rotvec()
                                                    * (max_rot / mag0)
                                                )
                                                * r_c0.inv()
                                            )
                                            r_new = r_pull * Rotation.from_matrix(c_mat)
                                            cmd[L : L + d, o + 3 : o + 9] = (
                                                codec.R_to_row6d(r_new.as_matrix())
                                            )

    def build(
        self,
        state26: np.ndarray,
        dataset_name: str,
        dof_mask: Optional[np.ndarray],
        hist_follow: Optional[np.ndarray] = None,
        hist_cmd: Optional[np.ndarray] = None,
        ctrl_id: Optional[int] = None,
        d: int = 0,
        pin: Optional[int] = None,
        prefix_follow=None,
        prefix_cmd=None,
        control_context=USE_SERVER_CONTEXT,
        pd_dataset_key: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """Build collated PD tensors (``pd_*`` on ``PdServing``, ``cb_*`` on legacy ``CbServing``) for one sample."""
        blocks_mod = import_dataset_pd_submodule("blocks")
        collate_mod = import_dataset_pd_submodule("collate")
        pipeline_mod = import_dataset_pd_submodule("pipeline")
        PIN_NONE = blocks_mod.PIN_NONE
        PIN_ROW = blocks_mod.PIN_ROW
        eval_block_spec = collate_mod.eval_block_spec
        prepare_episode_arms = pipeline_mod.prepare_episode_arms
        sample_payload = pipeline_mod.sample_payload

        name = str(pd_dataset_key or dataset_name)
        episode_type, eet = (name.split("/", 1) + [None])[:2]
        norm = self.hook.normalizer_for(episode_type, eet)
        if norm is None:
            raise RuntimeError(
                f"pd serving: no Physical Dynamics statistics for {episode_type!r} / {eet!r}"
            )
        L = 0 if hist_follow is None else int(len(hist_follow))
        task_name = getattr(self, "task_name", "B")
        if task_name == "A" and (
            L
            or int(d)
            or pin not in (None, PIN_NONE)
            or prefix_follow is not None
            or prefix_cmd is not None
        ):
            raise ValueError("Task A deployment requires L=0, d=0 and no RTC prefix")
        l_max = block_l_max(self.cfg)
        if L > l_max:
            raise ValueError(
                f"pd serving: {L} history rows, the model was trained with at most {l_max}"
            )
        if L:
            hf = np.asarray(hist_follow, np.float64)
            if hf.ndim != 2 or hf.shape[1] < 20 or not np.isfinite(hf[:, :20]).all():
                raise ValueError(
                    f"pd serving: hist_follow must be [L, >=20] finite arm values, got {hf.shape}"
                )
            if hist_cmd is not None:
                hc = np.asarray(hist_cmd, np.float64)
                if (
                    hc.shape[0] != L
                    or hc.ndim != 2
                    or hc.shape[1] < 20
                    or not np.isfinite(hc[:, :20]).all()
                ):
                    raise ValueError(
                        f"pd serving: hist_cmd must be [{L}, >=20] finite arm values, got {hc.shape}"
                    )
        ctrl = self.ctrl_id if ctrl_id is None else int(ctrl_id)
        n = L + 1 + self.H
        st_arr = np.asarray(state26, np.float64).reshape(-1)
        follow = np.repeat(st_arr[None, :20], n, axis=0)
        cmd = follow.copy()
        if L:
            follow[:L] = np.asarray(hist_follow, np.float64)[:, :20]
            cmd[:L] = (
                np.asarray(hist_cmd, np.float64)[:, :20]
                if hist_cmd is not None
                else np.nan
            )
        has_prefix = prefix_follow is not None or prefix_cmd is not None
        if has_prefix:
            ps, pm = (
                np.asarray(prefix_follow, np.float64),
                np.asarray(prefix_cmd, np.float64),
            )
            rtc_max = getattr(self, "rtc_future_delay_max", self.H - 2)
            if (
                not 1 <= int(d) <= rtc_max + 1
                or pin != PIN_ROW
                or ps.shape != (int(d), 26)
                or pm.shape != (int(d), 26)
                or not np.isfinite(ps[:, :20]).all()
                or not np.isfinite(pm[:, :20]).all()
            ):
                raise ValueError(
                    "pd prefix requires finite [d,26] physical S/M and supported row-pin d"
                )
            follow[L + 1 : L + int(d)] = ps[1:, :20]
            cmd[L : L + int(d)] = pm[:, :20]
        self._apply_anti_windup_leash(
            st_arr,
            follow,
            cmd,
            L,
            int(d) if has_prefix else 0,
            dataset_name=name,
        )
        try:
            from wall_x.inference.dual_head._reference.serving import (
                v24_guards as _v24_guards,
            )

            _v24_guards.apply_pd_build_gripper_guards(
                follow=follow,
                cmd=cmd,
                st_arr=st_arr,
                L=L,
                d=int(d) if has_prefix else 0,
                has_prefix=has_prefix,
                dataset_name=name,
                pd_norm=norm,
            )
        except ImportError:
            pass
        tail_arg = None
        if st_arr.shape[0] >= 26:
            tail_val = np.repeat(st_arr[None, 20:26], n, axis=0)
            if L and np.asarray(hist_follow).shape[1] >= 26:
                tail_val[:L] = np.asarray(hist_follow, np.float64)[:, 20:26]
            if prefix_follow is not None and np.asarray(prefix_follow).shape[1] >= 26:
                ps_tail = np.asarray(prefix_follow, np.float64)[1:, 20:26]
                tail_val[L + 1 : L + int(d)] = ps_tail
                # [v24.2] Pin stationary RTC prefix waist/head (`S[:, 23:26]`) to measured `S[0, 23:26]` (`st_arr[23:26]`)
                # so open-loop boundary feedback cannot accumulate downward waist/head drift on tabletop/stationary tasks.
                dm_tail = (
                    np.asarray(dof_mask, dtype=bool).reshape(-1)[20:26]
                    if (dof_mask is not None and np.asarray(dof_mask).size >= 26)
                    else np.ones(6, dtype=bool)
                )
                base_static = (not dm_tail[:3].any()) or (
                    np.nanmax(np.abs(st_arr[[20, 22]])) < 0.025
                    and (
                        ps_tail.shape[0] == 0
                        or np.nanmax(np.abs(ps_tail[:, [0, 2]])) < 0.025
                    )
                )
                if (
                    base_static
                    and ps_tail.shape[0] > 0
                    and np.isfinite(st_arr[23:26]).all()
                ):
                    if (not dm_tail[3]) or np.nanmax(
                        np.abs(ps_tail[:, 3] - st_arr[23])
                    ) < 0.018:
                        tail_val[L + 1 : L + int(d), 3] = st_arr[23]
                    if (not dm_tail[4:6].any()) or np.nanmax(
                        np.abs(ps_tail[:, 4:6] - st_arr[24:26])
                    ) < 0.035:
                        tail_val[L + 1 : L + int(d), 4:6] = st_arr[None, 24:26]
                try:
                    from wall_x.inference.dual_head._reference.serving import (
                        v24_guards as _v24_guards,
                    )

                    _v24_guards.apply_tail_rtc_leash_np(
                        tail_val=tail_val,
                        st_arr=st_arr,
                        L=L,
                        d=int(d) if has_prefix else 0,
                        has_prefix=has_prefix,
                    )
                except ImportError:
                    pass
            if dof_mask is not None:
                tail_ok = np.repeat(
                    np.asarray(dof_mask, dtype=bool).reshape(1, -1)[:, 20:26], n, axis=0
                ) & np.isfinite(tail_val)
            else:
                tail_ok = np.isfinite(tail_val)
            mir = getattr(self.hook, "_mirror", {}).get(episode_type)
            if mir is not None:
                m_dims, _ = mir
                m_mask = np.asarray(m_dims, dtype=bool)
                tail_ok[:, m_mask] = False
                tail_val[:, m_mask] = 0.0
            tail_arg = (tail_val, tail_ok)
        if dof_mask is not None:
            _dm_arm = np.asarray(dof_mask, dtype=bool).reshape(-1)
            for _j in range(len(SIDES)):
                _o = 10 * _j
                if _dm_arm.shape[0] >= _o + 10 and not _dm_arm[_o : _o + 10].any():
                    follow[:, _o : _o + 10] = np.nan
                    cmd[:, _o : _o + 10] = np.nan
        data = {}
        for j, side in enumerate(SIDES):
            o = 10 * j
            for k, sl in (
                ("ee_cartesian_pos", slice(o, o + 3)),
                ("ee_rotation_6D", slice(o + 3, o + 9)),
                ("gripper", slice(o + 9, o + 10)),
            ):
                data[f"follow_{side}_{k}"] = follow[:, sl]
                data[f"master_{side}_{k}"] = cmd[:, sl]
        resolved = {k: k for k in PRED_KEYS}
        arms = prepare_episode_arms(
            data,
            data,
            PRED_KEYS,
            OBS_KEYS,
            resolved,
            pose_cmd=None,
            model_mask=None,
            residual_excluded=False,
            tail=tail_arg,
            grip_off=None,
        )
        master_rows = (
            "per_arm"
            if self.hook.outliers and self.hook.outliers.get("master_label_fix")
            else "legacy"
        )
        payload = sample_payload(
            arms,
            np.arange(n),
            L,
            None,
            ctrl,
            self.cfg,
            normalizer=norm,
            grip_repr=self.hook.grip_repr,
            r_repr=self.hook.r_repr,
            master_rows=master_rows,
        )
        if episode_type == "libero_panda":
            from wall_x.embodiments.libero import mask_payload

            mask_payload(payload, norm)
        ctx = (
            getattr(self, "control_context", None)
            if control_context is USE_SERVER_CONTEXT
            else control_context
        )
        if ctx is not None:
            try:
                from wall_x.inference.dual_head._reference.serving.control_context import (
                    apply_to_payload,
                )
            except ImportError:
                vals, mask = ctx.arrays()
                if mask.any():
                    for k in ("G", "G_n"):
                        g = np.array(payload[k], dtype=np.float64, copy=True)
                        g[20:34] = np.where(mask, vals, 0.0)
                        payload[k] = g
                    gm = np.array(payload["G_mask"], dtype=bool, copy=True)
                    gm[20:34] = mask
                    payload["G_mask"] = gm
            else:
                apply_to_payload(payload, ctx)
        # Match the dataset processor hook: hide configured absolute G state
        # while keeping raw anchors for body-relative action reconstruction.
        mask_g_context(
            payload,
            (getattr(self.hook, "g_keep_dims_by_dataset", None) or {}).get(
                episode_type
            ),
        )
        task_id = getattr(self, "task_id", 1)
        spec = eval_block_spec(
            self.cfg,
            payload,
            task=task_id,
            H=self.H,
            L=L,
            d=int(d),
            pin=PIN_NONE if pin is None else int(pin),
        )
        sdv = (
            None
            if dof_mask is None
            else np.asarray(dof_mask, dtype=bool).reshape(1, -1)[:, :26]
        )
        pfx = getattr(self, "_tensor_key_prefix", "pd_")
        collated = collate_pd(
            [payload],
            None,
            self.cfg,
            np.random.default_rng(0),
            prefix=pfx,
            s_dim_valid=sdv,
            fixed_specs=[spec],
            specs_are_eval=True,
        )
        out = {
            k: (v if torch.is_tensor(v) else torch.as_tensor(np.asarray(v)))
            for k, v in collated.items()
        }
        if self.cfg.compact_sr_tokens:
            expected = self.action_tokens(L, has_hist_cmd=hist_cmd is not None)
            # Check the single Task B sequence once on CPU, before GPU indexing.
            roles = out[f"{pfx}role"][0]
            row, field = (roles != blocks_mod.ROLE_ABSENT).nonzero(as_tuple=True)
            if (
                row.numel() != expected
                or not out[f"{pfx}tok_valid"].all()
                or not torch.equal(row, out[f"{pfx}tok_row"][0])
                or not torch.equal(field, out[f"{pfx}tok_field"][0])
            ):
                raise ValueError("Compact action layout does not match the prompt")
        bid_key = f"{pfx}block_id"
        if int(out[bid_key].shape[1]) != self.rows(L):
            raise RuntimeError(
                f"pd serving: collated {int(out[bid_key].shape[1])} rows, prompt has {self.rows(L)}"
            )
        return out

    # ---------------------------------------------------------------- sample + decode
    @torch.no_grad()
    def generate(
        self,
        model_input: Dict[str, Any],
        pd_tensors: Dict[str, torch.Tensor],
        init_noise: torch.Tensor,
        action_dim: int,
        action_horizon: int,
        early=None,
        init_noise_host=None,
        return_plan=False,
        pd_dataset_names: Optional[List[str]] = None,
    ) -> Dict[str, torch.Tensor]:
        dev = model_input["input_ids"].device
        pd_canon = to_pd_dict(pd_tensors)
        batch = {
            k: v
            for k, v in model_input.items()
            if k not in ("action_dim", "action_horizon")
        }
        if early is None:
            batch.update({k: v.to(dev) for k, v in pd_canon.items()})
        else:
            batch.update(
                {
                    k: v.pin_memory().to(dev, non_blocking=True)
                    for k, v in pd_canon.items()
                }
            )
            batch.update(
                _pd_early=early,
                _pd_host=dict(pd_canon),
                _init_noise_host=init_noise_host,
            )
        names = batch.pop("dataset_names")
        if return_plan:
            batch["_pd_return_plan"] = True
        out = self.gen(
            action_dim=action_dim,
            action_horizon=action_horizon,
            init_noise=init_noise,
            dataset_names=names,
            pd_dataset_names=pd_dataset_names,
            action_chunk=None,
            **batch,
        )
        out["valid_rows"] = out.pop("pred_valid_rows")
        return out


class CbServing(PdServing):
    """Backward-compatible ``cb_*`` tensor-key wrapper around :class:`PdServing`."""

    _tensor_key_prefix: str = "cb_"
