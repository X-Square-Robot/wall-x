"""Local SDK backend for a dedicated LIBERO checkpoint. No hardware transport."""

import numpy as np
import torch

from wall_x.embodiments import get_embodiment
from wall_x.embodiments.libero import PANDA, encode
from wall_x.inference.dual_head._dataset.physical_dynamics.codec import master_absolute
from wall_x.inference.dual_head._dataset.physical_dynamics.se3 import (
    R_to_row6d,
    row6d_to_R,
)
from wall_x.inference.dual_head.engine import DualHeadEngine

from .bundle import identity, model_directory, read_manifest
from .form2 import VIEWS, decode_views


class PandaEngine(DualHeadEngine):
    robot_type = PANDA
    profile = get_embodiment(PANDA)

    def __init__(self, checkpoint_path, device="cuda:0", num_inference_timesteps=10):
        base = model_directory(checkpoint_path)
        manifest = read_manifest(base)
        if (
            manifest.get("embodiment") != self.profile.name
            or manifest.get("row_dt_s") != self.profile.row_dt_s
        ):
            raise ValueError("Expected a fine-tuned LIBERO package")
        self.package = identity(base)
        super().__init__(base, device, num_inference_timesteps=num_inference_timesteps)
        if self.horizon != self.profile.valid_rows + 1 or self.wrapper.pd.task_id != 1:
            raise ValueError("Expected 32-row Task B")

    @property
    def metadata(self):
        return dict(
            **self.package,
            robot_type=PANDA,
            embodiment=self.profile.name,
            valid_rows=self.profile.valid_rows,
            row_dt_s=self.profile.row_dt_s,
            output_source="master",
            action_frame="world",
        )

    @torch.inference_mode()
    def infer(self, request):
        from wall_x.inference.dual_head._reference.infer.base_dataclass import (
            RobotStateActionData,
        )

        with self._lock:
            obs = request["observation"]
            instruction = request["instruction"]
            if (
                not isinstance(instruction, str)
                or not instruction.strip()
                or set(obs["images"]) != set(self.profile.views)
            ):
                raise ValueError("Expected a task, front and right_wrist")
            if (
                request.get("embodiment") != self.profile.name
                or "history" in request
                or request.get("return_body")
            ):
                raise ValueError("Expected synchronous Panda inputs without history")
            anchor, _ = encode(obs["state"], [0] * 6 + [-1])
            images = dict(views=dict(obs["images"]))
            decode_views(images)
            data = {VIEWS[k]: v[:, :, ::-1].copy() for k, v in images["views"].items()}
            robot = RobotStateActionData(
                config=self.config,
                dof_mask=np.array(self.profile.dof_mask, dtype=float),
            )
            for field, values in zip(
                ("ee_cartesian_pos", "ee_rotation_6D", "gripper"),
                (anchor[:3], anchor[3:9], anchor[9:]),
            ):
                robot.data["state_right_" + field] = values[None]
            data["robot_state_action_data"] = robot
            noise = None
            if "_sampling" in request:
                seed = int(request["_sampling"]["seed"])
                noise = torch.randn(
                    (1, self.horizon, 26), generator=torch.Generator().manual_seed(seed)
                )
            output = self.wrapper.infer_flow_pd(
                data, instruction, ctrl_id=0, noise=noise
            )
            n = int(output["valid_rows"][0])
            if n != self.profile.valid_rows:
                raise ValueError("Incomplete Panda horizon")
            relative = output["predict_action"][0, :n, 10:20].float().cpu().numpy()
            pos, rot, grip, valid = master_absolute(
                anchor[:3],
                row6d_to_R(anchor[3:9])[0],
                anchor[9],
                relative,
                "s_abs_r_abs",
            )
            if not valid.all() or not np.isfinite(relative).all():
                raise ValueError("Invalid predicted command")
            targets = np.column_stack(
                [pos, R_to_row6d(rot), np.where(grip >= 0.5, 1.0, 0.0)]
            )
            return dict(**self.metadata, actions={"right_ee": targets})
