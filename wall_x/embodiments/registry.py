"""Register profiles explicitly. Registration does not grant model support."""

from importlib.resources import files
from threading import RLock

import yaml

from .profile import EmbodimentProfile

_profiles = {}
_lookup = {}
_lock = RLock()


def register_embodiment(profile: EmbodimentProfile):
    if not isinstance(profile, EmbodimentProfile):
        raise TypeError("Expected an EmbodimentProfile")
    keys = (profile.name, *profile.aliases)
    with _lock:
        for key in keys:
            if key in _lookup:
                raise ValueError(f"Embodiment name or alias already registered: {key}")
        _profiles[profile.name] = profile
        _lookup.update(dict.fromkeys(keys, profile))


def get_embodiment(name: str) -> EmbodimentProfile:
    with _lock:
        if not isinstance(name, str) or name not in _lookup:
            raise ValueError(f"Unknown embodiment: {name!r}")
        return _lookup[name]


def list_embodiments() -> tuple[str, ...]:
    with _lock:
        return tuple(sorted(_profiles))


for path in files(__package__).joinpath("profiles").iterdir():
    if path.name.endswith(".yaml"):
        register_embodiment(
            EmbodimentProfile(**yaml.safe_load(path.read_text(encoding="utf8")))
        )
