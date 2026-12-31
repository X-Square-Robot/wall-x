"""Dual-field sampling interface for the desktop WALL-OSS-1.0 model."""

from typing import Optional

import torch


class Qwen3_5VLAInferenceMixin:
    @torch.no_grad()
    def predict_physical_dynamics(
        self,
        batch: dict,
        nfe: int = 10,
        generator: Optional[torch.Generator] = None,
        last_step_xhat: Optional[bool] = None,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Sample dual-field Physical Dynamics rows ``[n_action_rows, R_max, 2, D]``."""
        from wall_x.model.physical_dynamics.sample import sample as _pd_sample

        return _pd_sample(
            self,
            batch,
            nfe=nfe,
            generator=generator,
            last_step_xhat=last_step_xhat,
            noise=noise,
        )
