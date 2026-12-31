"""Relative end-effector pose helpers.

The training pipeline supports two conventions for a future pose
``(R_future, p_future)`` anchored at the current pose ``(R_state, p_state)``:

``base``
    Translation and rotation deltas are expressed in the robot base frame.

``body``
    Translation and rotation deltas are expressed in the current end-effector
    frame (the body frame).  Every element in an action chunk uses the same
    current-state anchor; the chunk is not chained step by step.

Rotations use the row-layout 6D representation defined in :mod:`rotation`.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from wall_x.inference.dual_head._dataset.processors.action.rotation import (
    RotationConverter,
    compute_relative_rotation_6d,
)

_VALID_RELATIVE_ACTION_FRAMES = frozenset({"base", "body"})


def validate_relative_action_frame(frame: str) -> str:
    """Validate and return a relative-action frame name."""
    if frame not in _VALID_RELATIVE_ACTION_FRAMES:
        raise ValueError(
            "relative_action_frame must be one of "
            f"{sorted(_VALID_RELATIVE_ACTION_FRAMES)}, got {frame!r}"
        )
    return frame


def _single_rotation_matrix(state_rotation_6d: np.ndarray) -> np.ndarray:
    state_rotation_6d = np.asarray(state_rotation_6d)
    matrices = RotationConverter.rotation_6d_to_matrix(state_rotation_6d)
    if matrices.shape[0] != 1:
        raise ValueError(
            "Relative-pose computation requires exactly one fixed state "
            f"rotation anchor, got shape {state_rotation_6d.shape}"
        )
    return matrices[0]


def compute_relative_position(
    abs_position: np.ndarray,
    state_position: np.ndarray,
    state_rotation_6d: Optional[np.ndarray] = None,
    *,
    frame: str = "base",
) -> np.ndarray:
    """Compute a future position relative to one fixed current-state anchor.

    Parameters
    ----------
    abs_position:
        Future positions with shape ``(..., 3)``.
    state_position:
        One current position with shape ``(3,)`` or ``(1, 3)``.
    state_rotation_6d:
        Current row-layout 6D rotation. Required for ``frame="body"``.
    frame:
        ``"base"`` returns ``p_future - p_state``. ``"body"`` returns
        ``R_state.T @ (p_future - p_state)``.
    """
    frame = validate_relative_action_frame(frame)
    abs_position = np.asarray(abs_position)
    state_position = np.asarray(state_position)
    if abs_position.shape[-1] != 3 or state_position.shape[-1] != 3:
        raise ValueError(
            "Relative position expects final dimension 3, got "
            f"abs_position={abs_position.shape}, state_position={state_position.shape}"
        )

    delta = abs_position - state_position
    if frame == "base":
        # Keep the legacy operation exactly for numerical compatibility.
        return delta

    if state_rotation_6d is None:
        raise ValueError("state_rotation_6d is required for body-frame position")
    state_rotation = _single_rotation_matrix(state_rotation_6d)
    # Row-vector form of R_state.T @ delta_column.
    return delta @ state_rotation


def compute_relative_rotation_6d_in_frame(
    abs_6d: np.ndarray,
    state_6d: np.ndarray,
    *,
    frame: str = "base",
) -> np.ndarray:
    """Compute a relative row-layout 6D rotation in ``base`` or ``body``.

    ``base`` delegates to the existing helper verbatim:
    ``R_rel = R_future @ R_state.T``.

    ``body`` uses the current end-effector coordinate system:
    ``R_rel = R_state.T @ R_future``.
    """
    frame = validate_relative_action_frame(frame)
    if frame == "base":
        return compute_relative_rotation_6d(abs_6d, state_6d)

    abs_rotation = RotationConverter.rotation_6d_to_matrix(np.asarray(abs_6d))
    state_rotation = _single_rotation_matrix(state_6d)
    relative_rotation = np.einsum("ij,njk->nik", state_rotation.T, abs_rotation)
    return relative_rotation[:, :2, :].reshape(-1, 6)


def _rotation_matrix_from_state(state_rotation: np.ndarray) -> np.ndarray:
    """Convert one Euler/row-6D state rotation into a 3x3 matrix."""
    state_rotation = np.asarray(state_rotation)
    if state_rotation.shape[-1] == 6:
        matrices = RotationConverter.rotation_6d_to_matrix(state_rotation)
    elif state_rotation.shape[-1] == 3:
        matrices = RotationConverter.euler_to_rotation_matrix(state_rotation)
    else:
        raise ValueError(
            "State rotation must use Euler-3 or row-layout rotation-6D, "
            f"got shape {state_rotation.shape}"
        )
    if matrices.shape[0] != 1:
        raise ValueError(
            "Body-frame decoding requires exactly one fixed state rotation "
            f"anchor, got shape {state_rotation.shape}"
        )
    return matrices[0]


def compose_state_and_body_delta_to_abs_pos(
    delta_body: np.ndarray,
    state_position: np.ndarray,
    state_rotation: np.ndarray,
) -> np.ndarray:
    """Decode body-frame Cartesian deltas with one fixed current-state anchor.

    This is the inverse of :func:`compute_relative_position` with
    ``frame="body"``: ``p_abs = p_state + R_state @ delta_body``.
    """
    delta_body = np.asarray(delta_body)
    state_position = np.asarray(state_position)
    if delta_body.shape[-1] != 3 or state_position.shape[-1] != 3:
        raise ValueError(
            "Body-frame position decoding expects final dimension 3, got "
            f"delta={delta_body.shape}, state={state_position.shape}"
        )
    if state_position.ndim == 2:
        if state_position.shape[0] != 1:
            raise ValueError(
                "Body-frame decoding requires exactly one fixed state position "
                f"anchor, got shape {state_position.shape}"
            )
        state_position = state_position[0]
    state_matrix = _rotation_matrix_from_state(state_rotation)
    # Row-vector form of p_state + R_state @ delta_column.
    return delta_body @ state_matrix.T + state_position


def compose_state_and_body_delta_to_abs_rpy(
    delta: np.ndarray, state: np.ndarray
) -> np.ndarray:
    """Decode body-frame Euler/6D rotation deltas into absolute ZYX Euler."""
    delta = np.asarray(delta)
    if delta.shape[-1] == 3:
        delta_matrix = RotationConverter.euler_to_rotation_matrix(delta)
    elif delta.shape[-1] == 6:
        delta_matrix = RotationConverter.rotation_6d_to_matrix(delta)
    else:
        raise ValueError(
            f"Body rotation delta must use Euler-3 or rotation-6D, got {delta.shape}"
        )
    state_matrix = _rotation_matrix_from_state(state)
    absolute_matrix = np.einsum("ij,njk->nik", state_matrix, delta_matrix)
    return RotationConverter.rotation_matrix_to_euler(absolute_matrix)


def compose_state_and_body_delta_to_abs_6d(
    delta: np.ndarray, state: np.ndarray
) -> np.ndarray:
    """Decode body-frame row-6D deltas: ``R_abs = R_state @ R_delta``."""
    delta = np.asarray(delta)
    if delta.shape[-1] != 6:
        raise ValueError(f"Body rotation-6D delta must end in 6, got {delta.shape}")
    delta_matrix = RotationConverter.rotation_6d_to_matrix(delta)
    state_matrix = _rotation_matrix_from_state(state)
    absolute_matrix = np.einsum("ij,njk->nik", state_matrix, delta_matrix)
    return absolute_matrix[:, :2, :].reshape(-1, 6)


__all__ = [
    "compose_state_and_body_delta_to_abs_6d",
    "compose_state_and_body_delta_to_abs_pos",
    "compose_state_and_body_delta_to_abs_rpy",
    "compute_relative_position",
    "compute_relative_rotation_6d_in_frame",
    "validate_relative_action_frame",
]
