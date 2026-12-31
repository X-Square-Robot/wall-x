"""Embodiment contracts. Model and data adapters must opt into each layout."""

from .profile import EmbodimentProfile
from .registry import get_embodiment, list_embodiments, register_embodiment

__all__ = [
    "EmbodimentProfile",
    "get_embodiment",
    "list_embodiments",
    "register_embodiment",
]
