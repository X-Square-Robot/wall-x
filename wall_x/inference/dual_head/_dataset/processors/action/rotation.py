"""Rotation representation utilities for robot action data.

Supported representations
-------------------------
``euler``
    ZYX convention: ``[roll, pitch, yaw]``, shape ``(..., 3)``.
``quaternion``
    Scalar-last: ``[x, y, z, w]``, shape ``(..., 4)``.
``rotation_6d``
    First two rows of the rotation matrix, flattened:
    ``[r00, r01, r02, r10, r11, r12]``, shape ``(..., 6)``.
    Continuous, no gimbal lock.  See Zhou et al., CVPR 2019.
``axis_angle``
    Direction × angle: ``[ax, ay, az]``, shape ``(..., 3)``.

Usage
-----
.. code-block:: python

    from wall_x.inference.dual_head._dataset.processors.action.rotation import (
        RotationConverter,
        compute_relative_rotation_6d,
    )

    r6d = RotationConverter.euler_to_6d(np.array([[0.1, 0.2, 0.3]]))
    euler_back = RotationConverter.rotation_6d_to_euler(r6d)

    # Generic dispatcher
    out = RotationConverter.convert(data, from_repr="euler", to_repr="rotation_6d")
"""

from __future__ import annotations

import numpy as np

# ======================================================================
# Rotation converter
# ======================================================================


class RotationConverter:
    """Rotation representation conversions.

    All methods are static and operate on NumPy arrays.  Batch dimension
    ``N`` is always the first axis; scalar inputs are promoted automatically.
    """

    @staticmethod
    def euler_to_rotation_matrix(euler: np.ndarray) -> np.ndarray:
        """ZYX euler angles (N, 3) -> rotation matrices (N, 3, 3)."""
        if euler.ndim == 1:
            euler = euler[np.newaxis, :]
        roll, pitch, yaw = euler[:, 0], euler[:, 1], euler[:, 2]
        cy, sy = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cr, sr = np.cos(roll), np.sin(roll)
        N = len(euler)
        R = np.empty((N, 3, 3), dtype=np.float64)
        R[:, 0, 0] = cy * cp
        R[:, 0, 1] = cy * sp * sr - sy * cr
        R[:, 0, 2] = cy * sp * cr + sy * sr
        R[:, 1, 0] = sy * cp
        R[:, 1, 1] = sy * sp * sr + cy * cr
        R[:, 1, 2] = sy * sp * cr - cy * sr
        R[:, 2, 0] = -sp
        R[:, 2, 1] = cp * sr
        R[:, 2, 2] = cp * cr
        return R

    @staticmethod
    def rotation_matrix_to_euler(R: np.ndarray) -> np.ndarray:
        """Rotation matrices (N, 3, 3) -> ZYX euler angles (N, 3)."""
        if R.ndim == 2:
            R = R[np.newaxis, :, :]
        sp = np.clip(-R[:, 2, 0], -1.0, 1.0)
        pitch = np.arcsin(sp)
        roll = np.arctan2(R[:, 2, 1], R[:, 2, 2])
        yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
        return np.column_stack([roll, pitch, yaw])

    @staticmethod
    def euler_to_6d(euler: np.ndarray) -> np.ndarray:
        """ZYX euler angles (N, 3) -> 6D rotation (N, 6).

        Vectorized direct computation — skips the full (N, 3, 3) matrix.
        The 6D representation is the first two rows of the rotation matrix,
        flattened as ``[r00, r01, r02, r10, r11, r12]``.
        """
        if euler.ndim == 1:
            euler = euler[np.newaxis, :]
        roll, pitch, yaw = euler[:, 0], euler[:, 1], euler[:, 2]
        cy, sy = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cr, sr = np.cos(roll), np.sin(roll)
        return np.column_stack(
            [
                cy * cp,
                cy * sp * sr - sy * cr,
                cy * sp * cr + sy * sr,
                sy * cp,
                sy * sp * sr + cy * cr,
                sy * sp * cr - cy * sr,
            ]
        )

    @staticmethod
    def rotation_6d_to_euler(r6d: np.ndarray) -> np.ndarray:
        """6D rotation (N, 6) -> ZYX euler angles (N, 3)."""
        R = RotationConverter.rotation_6d_to_matrix(r6d)
        return RotationConverter.rotation_matrix_to_euler(R)

    @staticmethod
    def rotation_6d_to_matrix(r6d: np.ndarray) -> np.ndarray:
        """6D rotation (N, 6) -> rotation matrices (N, 3, 3).

        Uses Gram-Schmidt orthogonalization on the first two rows.
        """
        if r6d.ndim == 1:
            r6d = r6d[np.newaxis, :]
        eps = 1e-12
        r1 = r6d[:, :3].copy()
        r2 = r6d[:, 3:6].copy()
        r1 /= np.linalg.norm(r1, axis=1, keepdims=True) + eps
        dot = np.sum(r1 * r2, axis=1, keepdims=True)
        r2 -= dot * r1
        r2 /= np.linalg.norm(r2, axis=1, keepdims=True) + eps
        r3 = np.cross(r1, r2)
        return np.stack([r1, r2, r3], axis=1)  # (N, 3, 3)

    @staticmethod
    def rotation_6d_col_to_matrix(r6d: np.ndarray) -> np.ndarray:
        """**Column-convention** 6D rotation (N, 6) -> rotation matrices (N, 3, 3).

        Some upstream data pipelines (Zhou et al. / pytorch3d style) store the 6D
        as the first two **columns** of the rotation matrix, interleaved row-major
        as ``[R00, R01, R10, R11, R20, R21]`` — NOT the first two rows that the rest
        of this module assumes. Decoding such data with ``rotation_6d_to_matrix``
        (rows) silently produces a wrong, scrambled rotation. This helper decodes
        the column layout correctly; convert to the row representation via
        ``RotationConverter.convert(x, "rotation_6d_col", "rotation_6d")``.

        Uses Gram-Schmidt orthogonalization on the first two columns.
        """
        if r6d.ndim == 1:
            r6d = r6d[np.newaxis, :]
        eps = 1e-12
        M = r6d.reshape(-1, 3, 2)  # [[R00,R01],[R10,R11],[R20,R21]]
        c1 = M[:, :, 0].copy()  # first column  (R00,R10,R20)
        c2 = M[:, :, 1].copy()  # second column (R01,R11,R21)
        c1 /= np.linalg.norm(c1, axis=1, keepdims=True) + eps
        dot = np.sum(c1 * c2, axis=1, keepdims=True)
        c2 -= dot * c1
        c2 /= np.linalg.norm(c2, axis=1, keepdims=True) + eps
        c3 = np.cross(c1, c2)
        return np.stack([c1, c2, c3], axis=2)  # (N, 3, 3), stacked as columns

    @staticmethod
    def euler_to_quaternion(euler: np.ndarray) -> np.ndarray:
        """ZYX euler (N, 3) -> quaternion (N, 4) in [x, y, z, w] order."""
        if euler.ndim == 1:
            euler = euler[np.newaxis, :]
        half = euler * 0.5
        cr, sr = np.cos(half[:, 0]), np.sin(half[:, 0])
        cp, sp = np.cos(half[:, 1]), np.sin(half[:, 1])
        cy, sy = np.cos(half[:, 2]), np.sin(half[:, 2])
        return np.column_stack(
            [
                sr * cp * cy - cr * sp * sy,  # x
                cr * sp * cy + sr * cp * sy,  # y
                cr * cp * sy - sr * sp * cy,  # z
                cr * cp * cy + sr * sp * sy,  # w
            ]
        )

    @staticmethod
    def quaternion_to_euler(quat: np.ndarray) -> np.ndarray:
        """Quaternion (N, 4) [x, y, z, w] -> ZYX euler (N, 3)."""
        if quat.ndim == 1:
            quat = quat[np.newaxis, :]
        x, y, z, w = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        return np.column_stack([roll, pitch, yaw])

    @staticmethod
    def euler_to_quaternion_wxyz(euler: np.ndarray) -> np.ndarray:
        """ZYX euler (N, 3) -> scalar-first quaternion (N, 4) in [w, x, y, z] order."""
        xyzw = RotationConverter.euler_to_quaternion(euler)
        return np.column_stack([xyzw[:, 3], xyzw[:, 0], xyzw[:, 1], xyzw[:, 2]])

    @staticmethod
    def quaternion_wxyz_to_euler(quat: np.ndarray) -> np.ndarray:
        """Scalar-first quaternion (N, 4) [w, x, y, z] -> ZYX euler (N, 3)."""
        if quat.ndim == 1:
            quat = quat[np.newaxis, :]
        xyzw = np.column_stack([quat[:, 1], quat[:, 2], quat[:, 3], quat[:, 0]])
        return RotationConverter.quaternion_to_euler(xyzw)

    @staticmethod
    def euler_to_axis_angle(euler: np.ndarray) -> np.ndarray:
        """ZYX euler (N, 3) -> axis-angle (N, 3)."""
        R = RotationConverter.euler_to_rotation_matrix(euler)
        return RotationConverter.rotation_matrix_to_axis_angle(R)

    @staticmethod
    def axis_angle_to_euler(axis_angle: np.ndarray) -> np.ndarray:
        """Axis-angle (N, 3) -> ZYX euler (N, 3)."""
        R = RotationConverter.axis_angle_to_rotation_matrix(axis_angle)
        return RotationConverter.rotation_matrix_to_euler(R)

    @staticmethod
    def rotation_matrix_to_axis_angle(R: np.ndarray) -> np.ndarray:
        """Rotation matrices (N, 3, 3) -> axis-angle (N, 3)."""
        if R.ndim == 2:
            R = R[np.newaxis, :, :]
        trace = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
        theta = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
        safe_denom = np.where(theta > 1e-10, 2.0 * np.sin(theta), 1.0)
        scale = np.where(theta > 1e-10, theta / safe_denom, 0.0)
        return np.column_stack(
            [
                (R[:, 2, 1] - R[:, 1, 2]) * scale,
                (R[:, 0, 2] - R[:, 2, 0]) * scale,
                (R[:, 1, 0] - R[:, 0, 1]) * scale,
            ]
        )

    @staticmethod
    def axis_angle_to_rotation_matrix(aa: np.ndarray) -> np.ndarray:
        """Axis-angle (N, 3) -> rotation matrices (N, 3, 3)."""
        if aa.ndim == 1:
            aa = aa[np.newaxis, :]
        theta = np.linalg.norm(aa, axis=1, keepdims=True)  # (N, 1)
        safe_theta = np.where(theta > 1e-10, theta, 1.0)
        k = aa / safe_theta  # (N, 3) unit axis
        K = np.zeros((len(aa), 3, 3), dtype=np.float64)
        K[:, 0, 1] = -k[:, 2]
        K[:, 0, 2] = k[:, 1]
        K[:, 1, 0] = k[:, 2]
        K[:, 1, 2] = -k[:, 0]
        K[:, 2, 0] = -k[:, 1]
        K[:, 2, 1] = k[:, 0]
        sin_t = np.sin(theta)[:, :, np.newaxis]  # (N, 1, 1)
        cos_t = np.cos(theta)[:, :, np.newaxis]
        identity = np.eye(3)[np.newaxis, :, :]
        K2 = np.einsum("nij,njk->nik", K, K)
        return np.where(
            theta[:, :, np.newaxis] > 1e-10,
            identity + sin_t * K + (1 - cos_t) * K2,
            identity,
        )

    @staticmethod
    def convert(
        data: np.ndarray,
        from_repr: str,
        to_repr: str,
    ) -> np.ndarray:
        """Generic conversion dispatcher between rotation representations.

        Parameters
        ----------
        data : np.ndarray
            Input rotation data.
        from_repr : str
            ``"euler"`` | ``"quaternion"`` | ``"rotation_6d"`` | ``"axis_angle"``
        to_repr : str
            Same options as *from_repr*.

        Returns
        -------
        np.ndarray
            Converted rotation data, same batch size as input.
        """
        if from_repr == to_repr:
            return data.copy()
        to_matrix = {
            "euler": RotationConverter.euler_to_rotation_matrix,
            "quaternion": lambda q: RotationConverter.euler_to_rotation_matrix(
                RotationConverter.quaternion_to_euler(q)
            ),
            "quaternion_wxyz": lambda q: RotationConverter.euler_to_rotation_matrix(
                RotationConverter.quaternion_wxyz_to_euler(q)
            ),
            "rotation_6d": RotationConverter.rotation_6d_to_matrix,
            "rotation_6d_col": RotationConverter.rotation_6d_col_to_matrix,
            "axis_angle": RotationConverter.axis_angle_to_rotation_matrix,
        }
        from_matrix = {
            "euler": RotationConverter.rotation_matrix_to_euler,
            "quaternion": lambda R: RotationConverter.euler_to_quaternion(
                RotationConverter.rotation_matrix_to_euler(R)
            ),
            "quaternion_wxyz": lambda R: RotationConverter.euler_to_quaternion_wxyz(
                RotationConverter.rotation_matrix_to_euler(R)
            ),
            "rotation_6d": lambda R: R[:, :2, :].reshape(-1, 6),
            # column layout: first two columns, interleaved row-major
            "rotation_6d_col": lambda R: R[:, :, :2].reshape(-1, 6),
            "axis_angle": RotationConverter.rotation_matrix_to_axis_angle,
        }
        shortcuts = {
            ("euler", "rotation_6d"): RotationConverter.euler_to_6d,
            ("rotation_6d", "euler"): RotationConverter.rotation_6d_to_euler,
            ("euler", "quaternion"): RotationConverter.euler_to_quaternion,
            ("quaternion", "euler"): RotationConverter.quaternion_to_euler,
            ("euler", "quaternion_wxyz"): RotationConverter.euler_to_quaternion_wxyz,
            ("quaternion_wxyz", "euler"): RotationConverter.quaternion_wxyz_to_euler,
            ("euler", "axis_angle"): RotationConverter.euler_to_axis_angle,
            ("axis_angle", "euler"): RotationConverter.axis_angle_to_euler,
        }
        fn = shortcuts.get((from_repr, to_repr))
        if fn is not None:
            return fn(data)
        mat = to_matrix[from_repr](data)
        return from_matrix[to_repr](mat)


# ======================================================================
# Module-level helpers
# ======================================================================


def compute_relative_rotation_6d(
    abs_6d: np.ndarray,
    state_6d: np.ndarray,
) -> np.ndarray:
    """Compute relative rotation in 6D: ``R_rel = R_abs @ R_state^T``.

    Matches V1's ``compute_delta_from_state_and_abs_rot`` — proper SO(3)
    relative rotation instead of element-wise subtraction.

    Parameters
    ----------
    abs_6d : np.ndarray
        Shape ``(N, 6)``, absolute rotation in 6D representation.
    state_6d : np.ndarray
        Shape ``(1, 6)`` or ``(6,)``, reference state rotation.

    Returns
    -------
    np.ndarray
        Shape ``(N, 6)``, relative rotation in 6D representation.
    """
    R_abs = RotationConverter.rotation_6d_to_matrix(abs_6d)  # (N, 3, 3)
    if state_6d.ndim == 1:
        state_6d = state_6d[np.newaxis, :]
    R_state = RotationConverter.rotation_6d_to_matrix(state_6d)  # (1, 3, 3)
    R_state_T = R_state[0].T  # (3, 3)
    N = R_abs.shape[0]
    R_rel = np.empty((N, 3, 3), dtype=np.float64)
    for i in range(N):
        R_rel[i] = R_abs[i] @ R_state_T
    return R_rel[:, :2, :].reshape(-1, 6)


# Backward-compat alias: old code that imported _RotationConverter still works
_RotationConverter = RotationConverter

__all__ = [
    "RotationConverter",
    "compute_relative_rotation_6d",
    "_RotationConverter",  # backward-compat alias
]
