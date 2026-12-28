"""Physical Dynamics Module (PD) open-loop & serving decoder."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml

from wall_x.inference.dual_head._reference.infer.physical_dynamics.compat import (
    KIND_G,
    ROLE_GEN,
    build_hook_from_data_config,
    get_pd_processor_cfg,
    pd_env,
    pd_env_bool,
    pd_env_int,
    resolve_pd_vla_config,
    to_pd_dict,
    validate_pd_vla_field_dim,
    wallx_sample,
)

ARM_COLS = (0, 10)
POS_TOL_M = 0.0002
ROT6D_TOL = 0.002
GRIP_TOL = 0.002


def pd_enabled_data_config(path: str) -> bool:
    ds = yaml.safe_load(open(path, encoding="utf-8"))["dataset"]
    ep = ((ds.get("processors") or {}).get("epilogue") or {}).get("params") or {}
    act = ((ds.get("processors") or {}).get("action") or {}).get("params") or {}
    return bool(get_pd_processor_cfg(ep).get("enabled")) and bool(
        get_pd_processor_cfg(act).get("enabled")
    )


cb_enabled_data_config = pd_enabled_data_config


def eval_grid() -> Dict[str, Any]:
    L = pd_env("PD_EVAL_L", "CB_EVAL_L", default="") or ""
    return dict(
        L=None if L == "" else int(L),
        d=pd_env_int("PD_EVAL_D", "CB_EVAL_D", default=0),
        pin=pd_env_int("PD_EVAL_PIN", "CB_EVAL_PIN", default=0),
    )


def pd_openloop_overrides(H: int = 32) -> Dict[str, Any]:
    g = eval_grid()
    pdo = {"eval_H": int(H), "eval_d": g["d"], "eval_pin": g["pin"]}
    if g["L"] is not None:
        pdo["eval_L"] = g["L"]
    return {
        "processors": {
            "epilogue": {"params": {"physical_dynamics": pdo, "cerebellum": dict(pdo)}}
        }
    }


cb_openloop_overrides = pd_openloop_overrides


def _frame_seed(row: torch.Tensor) -> int:
    return int(
        hashlib.sha1(row.detach().float().cpu().numpy().tobytes()).hexdigest()[:15], 16
    )


class PdGen:
    """``gen_fn`` drop-in for Physical Dynamics checkpoints."""

    def __init__(self, model, data_config_path: str, nfe: int = 10):
        self.model = model
        self.nfe = int(nfe)
        model_cfg = getattr(model, "config", None) if model is not None else None
        self.pd_vla_cfg = resolve_pd_vla_config(
            model_cfg if model_cfg is not None else model
        )
        validate_pd_vla_field_dim(self.pd_vla_cfg)
        ds = yaml.safe_load(open(data_config_path, encoding="utf-8"))["dataset"]
        act_params = ds["processors"]["action"]["params"]
        pdc = get_pd_processor_cfg(act_params)
        default_r_repr = "master" if "physical_dynamics" in act_params else "residual"
        self.r_repr = pdc.get("r_repr", default_r_repr)
        if self.r_repr != "master":
            raise NotImplementedError(
                f"pd open-loop decoding implemented for r_repr master only (got {self.r_repr})"
            )
        self.hook = build_hook_from_data_config(
            data_config_path, pd_vla_cfg=self.pd_vla_cfg
        )
        self.na = model.action_preprocessor.normalizer_action
        self.check = {
            "calls": 0,
            "rows": 0,
            "tail_rows": 0,
            "tail_max": 0.0,
            "skipped_saturated": 0,
            "no_block": 0,
        }

    def _norm(self, name: str, eet: Optional[str]):
        bare = str(name).split("/")[0]
        if not eet and "/" in str(name):
            eet = str(name).split("/", 1)[1]
        nb = self.hook.normalizer_for(bare, eet or None)
        if nb is None:
            raise RuntimeError(
                f"pd open-loop: no physical_dynamics statistics for {name!r} / {eet!r}"
            )
        return nb

    @staticmethod
    def _rows(pdn: Dict[str, np.ndarray], b: int):
        r = np.nonzero(
            (pdn["pd_block_id"][b] == 0)
            & (pdn["pd_kind"][b] != KIND_G)
            & pdn["pd_row_valid"][b]
        )[0]
        return (r, pdn["pd_offset"][b][r].astype(np.int64))

    def _decode(self, z: np.ndarray, nb, off: np.ndarray):
        S = nb.unnormalize_S(np.asarray(z[:, 0], dtype=np.float64), off)
        z_m = np.asarray(z[:, 1], dtype=np.float64)
        M = (
            nb.unnormalize_R(z_m, off)
            if getattr(nb, "r_master", False)
            else nb.unnormalize_R(z_m)
        )
        return (S, M)

    def _to_main(self, S, M, dv, off, T, D, *, follow_only=False):
        out = np.full((T, D), np.nan, dtype=np.float64)
        src = np.zeros((T, D), dtype=np.int8)
        for i, o in enumerate(off):
            k = int(o) - 1
            if k < 0 or k >= T:
                continue
            if o < off.max() or follow_only:
                for c in ARM_COLS:
                    (pose, g) = (slice(c, c + 9), c + 9)
                    if dv[i, 1, pose].all():
                        (out[k, pose], src[k, pose]) = (M[i, pose], 1)
                        if dv[i, 1, g]:
                            (out[k, g], src[k, g]) = (M[i, g], 1)
                    elif dv[i, 0, pose].all():
                        (out[k, pose], src[k, pose]) = (S[i, pose], 2)
                        if dv[i, 0, g]:
                            (out[k, g], src[k, g]) = (S[i, g], 2)
            if D > 20:
                tv = dv[i, 0, 20:D]
                out[k, 20:D] = np.where(tv, S[i, 20:D], np.nan)
                src[k, 20:D] = np.where(tv, 3, 0)
        return (out, src)

    def _to_main_vec(self, S, M, dv, off, T, D, *, follow_only=False):
        off = np.asarray(off, dtype=np.int64)
        k = off - 1
        ok = (k >= 0) & (k < T)
        if len(np.unique(k[ok])) != int(ok.sum()):
            return self._to_main(S, M, dv, off, T, D, follow_only=follow_only)
        out = np.full((T, D), np.nan, dtype=np.float64)
        src = np.zeros((T, D), dtype=np.int8)
        omax = off.max() if off.size else 0
        cmd = ok & ((off < omax) | follow_only)
        for c in ARM_COLS:
            (pose, g) = (slice(c, c + 9), c + 9)
            use_m = cmd & dv[:, 1, pose].all(axis=1)
            use_s = cmd & ~use_m & dv[:, 0, pose].all(axis=1)
            for use, X, code, field in ((use_m, M, 1, 1), (use_s, S, 2, 0)):
                if use.any():
                    kk = k[use]
                    out[kk, pose] = X[use][:, pose]
                    src[kk, pose] = code
                    gg = use & dv[:, field, g]
                    if gg.any():
                        out[k[gg], g] = X[gg][:, g]
                        src[k[gg], g] = code
        if D > 20 and ok.any():
            kk = k[ok]
            tv = dv[ok, 0, 20:D]
            out[kk, 20:D] = np.where(tv, S[ok, 20:D], np.nan)
            src[kk, 20:D] = np.where(tv, 3, 0)
        return (out, src)

    def _na_host(self):
        na = getattr(self, "_na_cpu", None)
        if na is None:
            import copy

            na = self._na_cpu = copy.deepcopy(self.na).to("cpu")
        return na

    def _noise(
        self, init_noise: torch.Tensor, pdn: Dict[str, np.ndarray], shape
    ) -> torch.Tensor:
        (B, R, F, C) = shape
        out = np.stack(
            [
                torch.randn(
                    (R, F, C),
                    generator=torch.Generator().manual_seed(_frame_seed(init_noise[b])),
                ).numpy()
                for b in range(B)
            ]
        )
        main = init_noise.detach().float().cpu().numpy()
        T = main.shape[1]
        for b in range(B):
            (r, off) = self._rows(pdn, b)
            for i, o in zip(r, off):
                if 1 <= o <= T:
                    out[b, i, 1, :20] = main[b, o - 1, :20]
        return torch.as_tensor(out, dtype=torch.float32)

    def _decode_main(self, z: np.ndarray, pdn, names, eets, T: int, D: int):
        B = z.shape[0]
        pred = np.full((B, T, D), np.nan, dtype=np.float64)
        valid = np.zeros(B, dtype=np.int64)
        for b in range(B):
            (r, off) = self._rows(pdn, b)
            if r.size == 0:
                continue
            nb = self._norm(names[b], eets[b] if b < len(eets) else None)
            (S, M) = self._decode(z[b][r], nb, off)
            follow_only = bool(np.all(pdn["pd_task"][b][r] == 0))
            (pred[b], _) = self._to_main(
                S,
                M,
                np.asarray(pdn["pd_dim_valid"][b][r], dtype=bool),
                off,
                T,
                D,
                follow_only=follow_only,
            )
            valid[b] = int(min(T, max(int(off.max()) - (0 if follow_only else 1), 0)))
        return (pred, valid)

    @torch.no_grad()
    def xhat_main(
        self,
        batch: Dict[str, Any],
        init_noise: torch.Tensor,
        t0: float,
        T: int,
        D: int,
        s_end: float,
    ):
        dev = batch["input_ids"].device
        names = list(batch.get("pd_dataset_names") or batch.get("dataset_names") or [])
        eets = batch.get("end_effector_types") or [None] * len(names)
        pd_t = to_pd_dict(batch)
        pdn = {
            k: v.detach().cpu().numpy() for (k, v) in pd_t.items() if torch.is_tensor(v)
        }
        x = pd_t["pd_values"].float()
        eps = self._noise(init_noise, pdn, tuple(x.shape)).to(dev)
        zt = t0 * x + (1.0 - t0) * eps
        with _one_step_times(self.model.action_preprocessor, t0, s_end):
            z1 = wallx_sample(self.model, dict(batch), nfe=1, noise=zt).float()
        xh = zt + (z1 - zt) * (1.0 - t0) / (s_end - t0)
        gen = (pd_t["pd_role"].to(dev).long() == ROLE_GEN).unsqueeze(-1)
        xh = torch.where(gen, xh, x).cpu().numpy()
        (pred, valid) = self._decode_main(xh, pdn, names, eets, T, D)
        for b in range(pred.shape[0]):
            pred[b, valid[b] :] = np.nan
        return pred

    @torch.no_grad()
    def __call__(
        self,
        action_dim: int,
        action_horizon: int,
        init_noise: Optional[torch.Tensor] = None,
        dataset_names=None,
        action_chunk: Optional[torch.Tensor] = None,
        pd_dataset_names=None,
        **batch,
    ):
        return_plan = bool(
            batch.pop("_pd_return_plan", batch.pop("_cb_return_plan", False))
        )
        dev = batch["input_ids"].device
        B = int(batch["input_ids"].shape[0])
        (T, D) = (int(action_horizon), int(action_dim))
        names = list(dataset_names) if dataset_names is not None else ["x2_normal"] * B
        pd_names = list(pd_dataset_names) if pd_dataset_names is not None else names
        eets = batch.get("end_effector_types") or [None] * B
        pd_tensors = to_pd_dict(batch)
        if "pd_values" not in pd_tensors:
            raise KeyError("PdGen expected pd_values (or cb_values) in batch")
        pd_vals = pd_tensors["pd_values"]
        if int(pd_vals.shape[0]) != B:
            raise RuntimeError(
                f"pd open-loop: {pd_vals.shape[0]} pd samples for {B} batch rows"
            )
        pd_host = batch.pop("_pd_host", batch.pop("_cb_host", None))
        init_noise_host = batch.pop("_init_noise_host", None)
        if pd_host is not None:
            pd_host_norm = to_pd_dict(pd_host)
            pdn = {
                k: v.detach().numpy()
                for (k, v) in pd_host_norm.items()
                if torch.is_tensor(v)
            }
            noise = (
                self._noise(init_noise_host, pdn, tuple(pd_vals.shape))
                .pin_memory()
                .to(dev, non_blocking=True)
            )
        else:
            pdn = {
                k: v.detach().cpu().numpy()
                for (k, v) in pd_tensors.items()
                if torch.is_tensor(v)
            }
            noise = self._noise(init_noise, pdn, tuple(pd_vals.shape)).to(dev)
        sample_fn = wallx_sample
        full = dict(batch, dataset_names=names)
        _chk = pd_env("PD_NATIVE_CHECK", "CB_NATIVE_CHECK")
        from wall_x.utils.timers import ScopeTimer as _ST

        post_host = (
            pd_env_bool("PD_POST_HOST", "CB_POST_HOST", default=False)
            and action_chunk is None
        )
        if post_host and (not getattr(self, "_post_host_logged", False)):
            self._post_host_logged = True
            import logging as _logging

            _logging.getLogger(__name__).info(
                "[M1] PD_POST_HOST=1: vectorized main-space decode + host normalize / unnormalize used"
            )
        with _ST("pd_sample"):
            z = sample_fn(self.model, full, nfe=self.nfe, noise=noise).float()
            z = z.cpu().numpy()
        gt_main = None
        if action_chunk is not None:
            gt_main = (
                self.na.unnormalize_data(action_chunk.float(), names)
                .double()
                .cpu()
                .numpy()
            )
        pred = np.full((B, T, D), np.nan, dtype=np.float64)
        valid = np.zeros(B, dtype=np.int64)
        follow_plan = (
            np.full((B, T + 1, D), np.nan, dtype=np.float64) if return_plan else None
        )
        for b in range(B):
            (r, off) = self._rows(pdn, b)
            if r.size == 0:
                self.check["no_block"] += 1
                continue
            nb = self._norm(pd_names[b], eets[b] if b < len(eets) else None)
            dv = np.asarray(pdn["pd_dim_valid"][b][r], dtype=bool)
            (S, M) = self._decode(z[b][r], nb, off)
            if follow_plan is not None:
                keep = (off >= 0) & (off <= T)
                follow_plan[b, off[keep]] = S[keep]
            follow_only = bool(np.all(pdn["pd_task"][b][r] == 0))
            (pred[b], _) = (self._to_main_vec if post_host else self._to_main)(
                S, M, dv, off, T, D, follow_only=follow_only
            )
            valid[b] = int(min(T, max(int(off.max()) - (0 if follow_only else 1), 0)))
            if gt_main is not None:
                (gS, gM) = self._decode(pdn["pd_values"][b][r], nb, off)
                (gcmd, src) = self._to_main(
                    gS, gM, dv, off, T, D, follow_only=follow_only
                )
                self._check(
                    gcmd,
                    src,
                    gt_main[b],
                    valid[b],
                    batch,
                    b,
                    action_chunk[b].detach().float().cpu().numpy(),
                )
        self.check["calls"] += 1
        for b in range(B):
            n = int(valid[b])
            if 0 < n < T:
                pred[b, n:] = pred[b, n - 1]
        if post_host:
            na_h = self._na_host()
            pred_n = na_h.normalize_data(
                torch.as_tensor(pred, dtype=torch.float32), names
            )
            out = {
                "predict_action": na_h.unnormalize_data(pred_n, names),
                "predict_action_norm": pred_n,
                "pred_valid_rows": torch.as_tensor(valid),
            }
        else:
            pred_n = self.na.normalize_data(
                torch.as_tensor(pred, dtype=torch.float32, device=dev), names
            )
            out = {
                "predict_action": self.na.unnormalize_data(pred_n, names),
                "predict_action_norm": pred_n,
                "pred_valid_rows": torch.as_tensor(valid),
            }
        d = eval_grid()["d"]
        if d > 1:
            out["pred_valid_from"] = torch.full((B,), d - 1, dtype=torch.long)
        if follow_plan is not None:
            out["_pd_follow_body"] = follow_plan
        self._dump(batch, names, init_noise, noise, z, pred_n, valid)
        if action_chunk is not None:
            out["gt_action_norm"] = action_chunk
            out["gt_action"] = self.na.unnormalize_data(action_chunk.float(), names)
        return out

    def _dump(self, batch, names, init_noise, noise, z, pred_n, valid) -> None:
        dd = pd_env("PD_DUMP_DIR", "CB_DUMP_DIR")
        limit = pd_env_int("PD_DUMP_MAX_CALLS", "CB_DUMP_MAX_CALLS", default=0)
        if not dd or (limit > 0 and int(self.check.get("dumped", 0)) >= limit):
            return
        dd = os.path.join(dd, f"rank{os.environ.get('RANK', '0')}")
        os.makedirs(dd, exist_ok=True)
        k = int(self.check.get("dumped", 0))
        keep_px = pd_env_bool("PD_DUMP_PIXELS", "CB_DUMP_PIXELS", default=False)
        arr = {
            kk: (
                v.detach().float().cpu().numpy()
                if v.is_floating_point()
                else v.detach().cpu().numpy()
            )
            for (kk, v) in batch.items()
            if torch.is_tensor(v) and (keep_px or kk != "pixel_values")
        }
        arr.update(
            init_noise=(
                init_noise.detach().float().cpu().numpy()
                if init_noise is not None
                else np.zeros(0)
            ),
            pd_noise=noise.detach().float().cpu().numpy(),
            cb_noise=noise.detach().float().cpu().numpy(),
            z=np.asarray(z),
            pred_n=pred_n.detach().float().cpu().numpy(),
            pred_valid_rows=np.asarray(valid),
        )
        np.savez_compressed(os.path.join(dd, f"pd_{k:04d}.npz"), **arr)
        with open(os.path.join(dd, f"pd_{k:04d}.json"), "w") as f:
            json.dump(
                {
                    "dataset_names": list(names),
                    "end_effector_types": list(batch.get("end_effector_types") or []),
                    "grid": eval_grid(),
                },
                f,
            )
        self.check["dumped"] = k + 1

    def _check(
        self,
        gcmd: np.ndarray,
        src: np.ndarray,
        gmain: np.ndarray,
        n: int,
        batch,
        b: int,
        an: np.ndarray,
    ) -> None:
        dm = batch.get("dof_mask")
        dm = (
            dm[b].detach().cpu().numpy().astype(bool)
            if torch.is_tensor(dm)
            else np.ones_like(gmain, dtype=bool)
        )
        if dm.ndim == 1:
            dm = np.broadcast_to(dm, gmain.shape)
        fl = batch.get("flow_loss_mask")
        rows_ok = (
            fl[b].detach().cpu().numpy().astype(bool)
            if torch.is_tensor(fl)
            else np.ones(gmain.shape[0], bool)
        )
        k = (np.arange(gmain.shape[0]) < n) & rows_ok
        base = (
            k[:, None]
            & dm
            & np.isfinite(gcmd)
            & np.isfinite(gmain)
            & (np.abs(an) < 0.999)
        )
        self.check["skipped_saturated"] += int(
            (k[:, None] & dm & (np.abs(an) >= 0.999)).sum()
        )
        d = np.abs(gcmd - gmain)
        for c in ARM_COLS:
            for name, sl in (
                ("pos", slice(c, c + 3)),
                ("rot6d", slice(c + 3, c + 9)),
                ("grip", slice(c + 9, c + 10)),
            ):
                for code, tag in ((1, "M"), (2, "S")):
                    m = base[:, sl] & (src[:, sl] == code)
                    if m.any():
                        key = f"{tag}_{name}_max"
                        self.check[key] = max(
                            self.check.get(key, 0.0), float(d[:, sl][m].max())
                        )
                        self.check[f"{tag}_{name}_n"] = self.check.get(
                            f"{tag}_{name}_n", 0
                        ) + int(m.sum())
        m = base[:, 20:] & (src[:, 20:] == 3)
        if m.any():
            self.check["tail_max"] = max(
                self.check["tail_max"], float(d[:, 20:][m].max())
            )
            self.check["tail_rows"] += int(m.any(1).sum())
        self.check["rows"] += int(k.sum())
        if (
            self.check.get("M_pos_max", 0) > POS_TOL_M
            or self.check.get("M_rot6d_max", 0) > ROT6D_TOL
            or self.check.get("M_grip_max", 0) > GRIP_TOL
        ):
            raise RuntimeError(
                f"pd open-loop: decoded pd GT command (M) != main chunk GT ({self.summary()})"
            )

    def summary(self) -> Dict[str, Any]:
        return dict(self.check)

    def dump(self, save_path: str, rank: int = 0) -> None:
        try:
            with open(
                os.path.join(save_path, f"pd_gt_check_rank{rank}.json"), "w"
            ) as f:
                json.dump(self.summary(), f, indent=1)
        except OSError:
            pass


CbGen = PdGen


@contextlib.contextmanager
def _one_step_times(ap, t0: float, s_end: float):
    had = "get_inference_times" in vars(ap)
    orig = ap.get_inference_times
    ap.get_inference_times = lambda n, dev, dtype: torch.tensor(
        [t0, s_end], device=dev, dtype=dtype
    )
    try:
        yield
    finally:
        if had:
            ap.get_inference_times = orig
        else:
            del ap.get_inference_times


class FixedTau:
    """Fixed-tau single-step x-prediction error in the main normalized space, supporting Schema-1 & Schema-2 normalizers."""

    def __init__(self, model, pd_gen: Optional[PdGen], taus=(0.0, 0.5), rows: int = 31):
        (self.model, self.pd, self.taus, self.rows) = (
            model,
            pd_gen,
            tuple((float(t) for t in taus)),
            int(rows),
        )
        self.cb = self.pd
        self.ap = model.action_preprocessor
        self.na = self.ap.normalizer_action
        self.s_end = float(
            self.ap.get_inference_times(1, torch.device("cpu"), torch.float32)[-1]
        )
        self.reset()

    def reset(self):
        self.acc = {}

    def _norm_unclamped(self, x: torch.Tensor, names) -> torch.Tensor:
        out = []
        T = int(x.shape[1])
        for xi, n in zip(x, names):
            if hasattr(self.na, "min") and hasattr(self.na, "delta"):
                mn = self.na.min[n].to(xi.device)
                dt = self.na.delta[n].to(xi.device)
                if mn.ndim == 2 and mn.shape[0] != T:
                    mn = mn[:T] if mn.shape[0] >= T else mn[:1]
                    dt = dt[:T] if dt.shape[0] >= T else dt[:1]
                out.append((xi - mn) / dt * 2 - 1)
            elif hasattr(self.na, "mean") and hasattr(self.na, "std"):
                mu = self.na.mean[n].to(xi.device)
                sd = self.na.std[n].to(xi.device)
                if mu.ndim == 2 and mu.shape[0] != T:
                    mu = mu[:T] if mu.shape[0] >= T else mu[:1]
                    sd = sd[:T] if sd.shape[0] >= T else sd[:1]
                out.append((xi - mu) / sd.clamp_min(1e-08))
            else:
                out.append(self.na.normalize_data(xi.unsqueeze(0), [n]).squeeze(0))
        return torch.stack(out)

    @torch.no_grad()
    def add(
        self,
        gen_fn,
        batch: Dict[str, Any],
        init_noise: torch.Tensor,
        action_horizon: int,
        action_dim: int,
    ):
        gt = batch["action_chunk"].float()
        (B, T, D) = gt.shape
        dev = gt.device
        names = list(batch["dataset_names"])
        dm = batch.get("dof_mask")
        dm = dm.bool() if torch.is_tensor(dm) else torch.ones_like(gt, dtype=torch.bool)
        if dm.dim() == 2:
            dm = dm[:, None, :].expand(B, T, D)
        fl = batch.get("flow_loss_mask")
        rows = (torch.arange(T, device=dev) < self.rows)[None, :].expand(B, T)
        if torch.is_tensor(fl):
            rows = rows & fl.bool()
        noise = init_noise.to(dev).float()
        is_minmax = hasattr(self.na, "min") and hasattr(self.na, "delta")
        for t0 in self.taus:
            if self.pd is not None:
                phys = torch.as_tensor(
                    self.pd.xhat_main(batch, init_noise, t0, T, D, self.s_end),
                    dtype=torch.float32,
                    device=dev,
                )
                xh = self._norm_unclamped(phys, names)
            else:
                zt = t0 * gt + (1.0 - t0) * noise
                with _one_step_times(self.ap, t0, self.s_end):
                    out = gen_fn(
                        action_dim=action_dim,
                        action_horizon=action_horizon,
                        init_noise=zt,
                        num_inference_timesteps=1,
                        **batch,
                    )
                p = out["predict_action_norm"].float()
                xh = zt + (p - zt) * (1.0 - t0) / (self.s_end - t0)
            if is_minmax:
                xh = torch.clamp(xh, -1.0, 1.0)
            m = rows[:, :, None] & dm & torch.isfinite(xh)
            e = torch.where(m, (xh - gt) ** 2, torch.zeros_like(gt))
            a = self.acc.setdefault(str(t0), {"sse": np.zeros(D), "n": np.zeros(D)})
            a["sse"] += e.sum((0, 1)).double().cpu().numpy()
            a["n"] += m.sum((0, 1)).double().cpu().numpy()

    def pop(self) -> Dict[str, Any]:
        r = {
            t: {"sse": [float(x) for x in a["sse"]], "n": [int(x) for x in a["n"]]}
            for (t, a) in self.acc.items()
        }
        r["_protocol"] = {
            "taus": list(self.taus),
            "rows": self.rows,
            "space": "main normalizer, prediction clamped to [-1, 1] for minmax",
        }
        self.reset()
        return r
