"""Qwen3.5 operators share backend selection with the Wall-X core."""

from wall_x.model.core.ops.base import OpsProxy as CoreOpsProxy


class OpsProxy(CoreOpsProxy):
    """Empty expert streams must not be sent to CUDA kernels."""

    def __call__(self, *args, **kwargs):
        if args and hasattr(args[0], "numel") and args[0].numel() == 0:
            return self._pytorch_fallback(*args, **kwargs)
        return super().__call__(*args, **kwargs)
