"""Data-only declarations shared by serving, training and SDKs."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class EmbodimentProfile:
    name: str
    aliases: tuple[str, ...]
    internal_robot_type: str
    dataset_family: str
    end_effector: str
    default_robot_id: str
    task: str
    output_source: str
    views: tuple[str, ...]
    arms: str
    body: str
    dof_mask: tuple[bool, ...]
    gripper_range: tuple[float, float]
    valid_rows: int
    row_dt_s: float
    default_fps: float
    nominal_gripper_range: tuple[float, float] | None = None
    gripper_zero_tolerance: float = 0.0
    gripper_unit: str = "rad"
    ctrl_id: int = 1
    yam_grasp_frame: bool = False

    def __post_init__(self):
        for key in ("aliases", "views", "dof_mask", "gripper_range"):
            value = getattr(self, key)
            if not isinstance(value, (list, tuple)):
                raise ValueError(f"Expected a sequence for {key}")
            object.__setattr__(self, key, tuple(value))
        if (
            self.gripper_unit not in ("rad", "normalized")
            or not isinstance(self.ctrl_id, int)
            or isinstance(self.ctrl_id, bool)
            or self.ctrl_id not in (0, 1)
            or not isinstance(self.yam_grasp_frame, bool)
        ):
            raise ValueError("Invalid tool unit, controller or frame mode")
        if self.nominal_gripper_range is not None:
            lo, hi = self.nominal_gripper_range
            if not self.gripper_range[0] <= lo < hi <= self.gripper_range[1]:
                raise ValueError("Nominal travel exceeds the validation envelope")
            object.__setattr__(self, "nominal_gripper_range", (lo, hi))
        names = (self.name, *self.aliases)
        for text in (
            *names,
            *self.views,
            self.dataset_family,
            self.end_effector,
            self.internal_robot_type,
            self.default_robot_id,
        ):
            if not isinstance(text, str) or not text.strip() or text.strip() != text:
                raise ValueError("Expected nonempty profile identifiers")
        if (
            self.name.count("/") != 1
            or not all(self.name.split("/"))
            or len(set(names)) != len(names)
        ):
            raise ValueError("Expected a unique robot/tool name and aliases")
        if (self.task, self.output_source) not in (("A", "follow"), ("B", "master")):
            raise ValueError("Expected Task A/follow or B/master")
        if self.arms not in ("both", "right") or self.body not in (
            "none",
            "optional",
            "full",
        ):
            raise ValueError("Invalid arm or body layout")
        if not 1 <= len(self.views) <= 3 or len(set(self.views)) != len(self.views):
            raise ValueError("Expected one to three distinct views")
        if (
            len(self.dof_mask) != 26
            or not all(isinstance(v, bool) for v in self.dof_mask)
            or not any(self.dof_mask)
        ):
            raise ValueError("Expected a nonempty 26-channel boolean dof_mask")
        if (self.arms == "right" and any(self.dof_mask[:10])) or (
            self.body == "none" and any(self.dof_mask[20:])
        ):
            raise ValueError("Mask enables absent degrees of freedom")
        if any(
            isinstance(x, bool) or not isinstance(x, (int, float)) or not isfinite(x)
            for x in (
                *self.gripper_range,
                self.gripper_zero_tolerance,
                self.row_dt_s,
                self.default_fps,
            )
        ):
            raise ValueError("Expected finite physical limits and timing")
        if (
            len(self.gripper_range) != 2
            or self.gripper_range[0] >= self.gripper_range[1]
        ):
            raise ValueError("Invalid gripper range")
        if self.gripper_zero_tolerance < 0:
            raise ValueError("Invalid gripper zero tolerance")
        if (
            not isinstance(self.valid_rows, int)
            or isinstance(self.valid_rows, bool)
            or self.valid_rows < 1
            or min(self.row_dt_s, self.default_fps) <= 0
        ):
            raise ValueError("Invalid row count or timing")

    @property
    def robot_type(self):
        return self.name.split("/")[0]

    @property
    def scope(self):
        return self.dataset_family, self.end_effector

    def require_scope(self, family, tool):
        if self.scope != (family, tool):
            raise ValueError(
                f"{self.name} requires exact normalizer scope {self.scope}"
            )
