"""Rotation helpers for the Physical Dynamics codec (numpy, float64, vectorized over leading dims).

The Euler / row-6D conventions below are bit-identical to dataset_v2's ``RotationConverter``
(euler ZYX -> first two rows):

* Euler input is [roll, pitch, yaw] and R = Rz(yaw) @ Ry(pitch) @ Rx(roll)
  (``euler_to_matrix_zyx_batch_nb``).
* rotation-6D is the first two ROWS of R flattened:
  [r00, r01, r02, r10, r11, r12] (``euler_to_matrix_zyx_6d_nb``);
  the identity rotation encodes to [1, 0, 0, 0, 1, 0].
"""

import numpy as np

IDENTITY_ROW6D = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])


def euler_zyx_to_R(euler):
    """[..., 3] euler [roll, pitch, yaw] -> [..., 3, 3] rotation matrix."""
    euler = np.asarray(euler, dtype=np.float64)
    r, p, y = euler[..., 0], euler[..., 1], euler[..., 2]
    cy, sy = np.cos(y), np.sin(y)
    cp, sp = np.cos(p), np.sin(p)
    cr, sr = np.cos(r), np.sin(r)
    R = np.empty(euler.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = cy * cp
    R[..., 0, 1] = cy * sp * sr - sy * cr
    R[..., 0, 2] = cy * sp * cr + sy * sr
    R[..., 1, 0] = sy * cp
    R[..., 1, 1] = sy * sp * sr + cy * cr
    R[..., 1, 2] = sy * sp * cr - cy * sr
    R[..., 2, 0] = -sp
    R[..., 2, 1] = cp * sr
    R[..., 2, 2] = cp * cr
    return R


def R_to_row6d(R):
    """[..., 3, 3] -> [..., 6] first two rows flattened."""
    return np.concatenate([R[..., 0, :], R[..., 1, :]], axis=-1)


def row6d_to_R(x, eps=1e-6):
    """[..., 6] row-6D -> ([..., 3, 3] rotation, [...] valid).

    Gram-Schmidt on the two rows; the third row is r0 x r1 (right-handed).
    ``valid`` is False where the first row is (near) zero or the second row
    is (near) parallel to the first - such inputs have no well-defined
    rotation and must not be silently decoded.
    """
    x = np.asarray(x, dtype=np.float64)
    a = x[..., 0:3]
    b = x[..., 3:6]
    na = np.linalg.norm(a, axis=-1, keepdims=True)
    r0 = a / np.maximum(na, eps)
    b_perp = b - np.sum(r0 * b, axis=-1, keepdims=True) * r0
    nb = np.linalg.norm(b_perp, axis=-1, keepdims=True)
    r1 = b_perp / np.maximum(nb, eps)
    r2 = np.cross(r0, r1)
    R = np.stack([r0, r1, r2], axis=-2)
    valid = (na[..., 0] > eps) & (nb[..., 0] > eps)
    return R, valid


def transpose(R):
    return np.swapaxes(R, -1, -2)


def rotation_angle_deg(R):
    """Geodesic angle of rotation matrices in degrees."""
    tr = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(tr))
