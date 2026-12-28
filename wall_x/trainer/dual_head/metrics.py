"""Element-weighted PD diagnostics, independent of the optimizer objective."""

import torch
import torch.distributed as dist

# Every rank reduces the same slots, including absent optional geometry terms.
_CHANNELS = {
    "loss_S": "flow_S",
    "loss_R": "flow_R",
    "loss_S_position": "position_S_flow",
    "loss_R_position": "position_R_flow",
    "loss_S_rotation": "rotation_S_flow",
    "loss_R_rotation": "rotation_R_flow",
    "loss_S_gripper": "grip_only_S_flow",
    "loss_R_gripper": "grip_only_R_flow",
    "loss_tip": "tip_loss_flow",
    "tip_err_mm": "tip_err_mm_flow",
}
_PARTS = ("position", "rotation", "gripper")


class LossBreakdown:
    """Accumulate raw sums and counts across microsteps and distributed ranks."""

    def __init__(self, device):
        self.totals = torch.zeros(
            (2, len(_CHANNELS)), device=device, dtype=torch.float64
        )
        self.zero = self.totals.new_zeros(())

    @torch.no_grad()
    def add(self, result):
        for row, channels in zip(
            self.totals, (result.channel_loss_dict, result.channel_loss_count_dict)
        ):
            values = [
                channels.get(f"physical_dynamics/{key}", self.zero)
                for key in _CHANNELS.values()
            ]
            row.add_(torch.stack(values))

    def reduce_and_reset(self):
        if dist.is_initialized():
            dist.all_reduce(self.totals)
        sums, counts = self.totals.tolist()
        self.totals.zero_()
        pairs = dict(zip(_CHANNELS, zip(sums, counts)))
        for part in _PARTS:
            s, r = pairs[f"loss_S_{part}"], pairs[f"loss_R_{part}"]
            pairs[f"loss_{part}"] = (s[0] + r[0], s[1] + r[1])
        return {name: total / n for name, (total, n) in pairs.items() if n > 0}
