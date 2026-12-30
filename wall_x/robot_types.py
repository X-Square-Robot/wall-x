"""Translate public robot names at the boundary of frozen runtime contracts."""

from wall_x.embodiments import get_embodiment

TELETWIN = "teletwin_desktop"
QUANTA = "quanta_x1_pro"
PUBLIC_ROBOTS = (TELETWIN, QUANTA)


def _released(name):
    profile = get_embodiment(name)
    if (
        profile.robot_type not in (*PUBLIC_ROBOTS, "libero_panda")
        or profile.name != get_embodiment(profile.robot_type).name
    ):
        raise ValueError(f"Unsupported robot type: {name}")
    return profile


def internal_robot_type(name: str) -> str:
    """Also accept the values stored in existing checkpoints and fixtures."""
    return _released(name).internal_robot_type


def public_robot_type(name: str) -> str:
    return _released(name).robot_type
