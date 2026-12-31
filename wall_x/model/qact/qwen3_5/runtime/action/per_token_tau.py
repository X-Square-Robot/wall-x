"""Guard that makes ``vla_config.use_per_token_tau`` actually enforce per-token flow times.

Whether flow matching uses one time per token or one per sample is decided by the
shape of ``sample_time`` produced by the data epilogue ([B, T] vs [B]); the config
flag itself was written into ``vla_config`` but never read. With adaptive flow
sampling off, K=1 and no RTC prefix, training silently falls back to per-sample
times even when the config says ``use_per_token_tau: true``. Both 2609 pretraining
and midtrain require per-token times in training, so a mismatch fails loudly.

Inference is not checked: the sampler integrates with a per-sample time.
"""

from typing import Any, Optional


def require_per_token_sample_time(
    vla_config: Any, sample_time: Optional[Any], training: bool
) -> None:
    """Raise if training with ``use_per_token_tau`` enabled but ``sample_time`` is not [B, T]."""
    if (
        not training
        or sample_time is None
        or not getattr(vla_config, "use_per_token_tau", False)
    ):
        return
    if sample_time.ndim != 2:
        raise ValueError(
            "use_per_token_tau=True requires a per-token `sample_time` of shape [B, T] in training, "
            f"got shape {tuple(sample_time.shape)}. The data epilogue produced per-sample flow times "
            "(e.g. adaptive flow sampling off, num_flow_samples=1 and no RTC prefix); fix the data "
            "config, or set use_per_token_tau: false if per-sample times are intended."
        )
