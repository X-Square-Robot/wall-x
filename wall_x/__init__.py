"""Public model API. Importing this package never initializes a backend."""

__all__ = ["WallOSSPolicy", "PolicyOutput"]


def __getattr__(name):
    if name in __all__:
        from . import api

        return getattr(api, name)
    raise AttributeError(name)
