"""Translate public robot names at the boundary of frozen runtime contracts."""

TELETWIN = "teletwin_desktop"
QUANTA = "quanta_x1_pro"
PUBLIC_ROBOTS = (TELETWIN, QUANTA)
_INTERNAL = {TELETWIN: "desktop", QUANTA: "ex001"}
_PUBLIC = {value: key for key, value in _INTERNAL.items()}


def internal_robot_type(name: str) -> str:
    """Also accept the values stored in existing checkpoints and fixtures."""
    if isinstance(name, str):
        if name in _PUBLIC:
            return name
        if name in _INTERNAL:
            return _INTERNAL[name]
    raise ValueError(f"Expected robot type {TELETWIN} or {QUANTA}")


def public_robot_type(name: str) -> str:
    return _PUBLIC[internal_robot_type(name)]
