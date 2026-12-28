"""Desktop checkpoint prompt and camera names."""

from ._utils.constants import CAM_NAME_MAPPING as CAM_NAMES
from ._utils.constants import ROBOT_NAME_MAPPING as ROBOT_NAMES

EMBODIMENT_NAMES = {"DESKTOP": "X2 EX001 Desktop"}


class CheckpointTextPrompt:
    ROLE_START = "<|im_start|>"
    ROLE_END = "<|im_end|>"
    STATE_SCHEMA = "<|state_schema|>"

    def __init__(self, params):
        self.cam_name_mapping = params.get("cam_name_mapping", CAM_NAMES)
        self.robot_name_mapping = params.get("robot_name_mapping", ROBOT_NAMES)
        self.freq_mapping = params.get("freq_mapping", {})
        self.embodiment_type_to_name = params.get(
            "embodiment_type_to_name", EMBODIMENT_NAMES
        )
        self.use_relative_action = params.get("use_relative_action", False)
        self.enable_state_schema_prompt = params.get(
            "enable_state_schema_prompt", False
        )

    def _build_embodied_prologue(
        self,
        dataset_name: str,
        cam_mapping: dict[str, str],
        robot_id: str,
        uid: str,
        embodiment_type: str | None = None,
    ) -> str:
        """Build system prompt with embodied info -- matches wall-x exactly."""
        prologue = (
            f"{self.ROLE_START}system\n"
            "You are an embodied vision-language-action (VLA) model "
            "controlling the robot with language instructions."
        )

        # The canonical dataset name controls processing; the preserved raw
        # embodiment type controls the physical robot name shown in the prompt.
        if dataset_name in self.robot_name_mapping:
            if dataset_name == "ex_normal":
                robot_display = self.embodiment_type_to_name.get(
                    embodiment_type or "",
                    self.robot_name_mapping[dataset_name],
                )
                prologue += f"\n Embodiment: {robot_display}"
            else:
                prologue += f"\n Embodiment: {self.robot_name_mapping[dataset_name]}"

        # Camera setup
        prologue += "\n Camera Setup:"
        for cam_name in cam_mapping.values():
            display = self.cam_name_mapping.get(cam_name, cam_name)
            prologue += f" {display},"

        # Frequency
        freq = self.freq_mapping.get(dataset_name)
        if freq is not None:
            prologue += f"\n Frequency: {freq}HZ"

        # Action space
        if not self.use_relative_action:
            prologue += "\n Action Space: Abs EEF"
        else:
            prologue += "\n Action Space: Rel EEF"
        if self.enable_state_schema_prompt:
            prologue += f"\n Robot State Schema: {self.STATE_SCHEMA}"

        prologue += f"\n{self.ROLE_END}\n"
        return prologue
