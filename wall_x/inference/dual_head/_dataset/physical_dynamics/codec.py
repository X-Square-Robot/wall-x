"""Physical Dynamics field codec: Follow motion ΔS and same-time Residual R (or Master M).

Per arm, each field has ARM_DIM = 10 values: [pos(3), rot6d(6), grip(1)].

    ΔS_i = T_S0^-1 T_Si   (body frame of the anchor follow pose S_0 = S(t))
        dp = R_S0^T (p_Si - p_S0)
        dR = R_S0^T R_Si            -> row-6D
        dg = g_Si - g_S0

    R_i  = T_Si^-1 T_Mi   (tool frame of the follow pose at the same time)
        rp = R_Si^T (p_Mi - p_Si)
        rR = R_Si^T R_Mi            -> row-6D
        rg = g_Mi - g_Si

Master reconstruction is exact (T_Mi = T_S0 ΔT_Si T_Ri):

    R_Mi = R_S0 dR rR
    p_Mi = p_S0 + R_S0 dp + R_S0 dR rp
    g_Mi = g_S0 + dg + rg

Gripper representation (config ``grip_repr``; pose dims are never affected):

    "delta"        dg = g_Si - g_S0   rg = g_Mi - g_Si   g_Mi = g_S0 + dg + rg
    "s_abs_r_res"  dg = g_Si          rg = g_Mi - g_Si   g_Mi = dg + rg
    "s_abs_r_abs"  dg = g_Si          rg = g_Mi          g_Mi = rg

Both fields use the 26-dim action container layout (``dof_config`` order):
left pos | left rot6 | left grip | right pos | right rot6 | right grip | tail
(velocity_decomposed 3, height 1, head_actions 2). The tail is never produced
here: callers mark it unavailable instead of inventing zero labels.
"""

import numpy as np

from wall_x.inference.dual_head._dataset.physical_dynamics.se3 import (
    R_to_row6d,
    row6d_to_R,
    transpose,
)

ARM_DIM = 10
FIELD_DIM = 26
ARM_SLICES = {"left": slice(0, 10), "right": slice(10, 20)}
TAIL_SLICE = slice(20, 26)
GRIP_REPRS = ("delta", "s_abs_r_res", "s_abs_r_abs")


def grip_flags(grip_repr="delta"):
    """(S gripper absolute?, R gripper absolute?) for a gripper representation."""
    if grip_repr not in GRIP_REPRS:
        raise ValueError(
            f"physical_dynamics grip_repr must be one of {GRIP_REPRS}, got {grip_repr!r}"
        )
    return grip_repr != "delta", grip_repr == "s_abs_r_abs"


def _matvec_T(R, v):
    """R^T v for [..., 3, 3] and [..., 3]."""
    return np.einsum("...ji,...j->...i", R, v)


def _matvec(R, v):
    return np.einsum("...ij,...j->...i", R, v)


def follow_delta(p0, R0, g0, p, R, g, grip_abs=False):
    """ΔS for one arm.

    p0 [..., 3], R0 [..., 3, 3], g0 [...]: anchor follow pose (broadcastable).
    p [..., N, 3], R [..., N, 3, 3], g [..., N]: follow poses of the rows.
    grip_abs: gripper column is the absolute follow width g (else g - g0).
    Returns [..., N, 10].
    """
    p0 = np.asarray(p0, dtype=np.float64)[..., None, :]
    R0 = np.asarray(R0, dtype=np.float64)[..., None, :, :]
    g0 = np.asarray(g0, dtype=np.float64)[..., None]
    dp = _matvec_T(R0, np.asarray(p, dtype=np.float64) - p0)
    dR = np.matmul(transpose(R0), R)
    dg = np.asarray(g, dtype=np.float64) - (0.0 if grip_abs else g0)
    return np.concatenate([dp, R_to_row6d(dR), dg[..., None]], axis=-1)


def residual(pS, RS, gS, pM, RM, gM, grip_abs=False):
    """Same-time residual R for one arm; all inputs share leading dims [..., N].

    grip_abs: gripper column is the absolute master command gM (else gM - gS).
    """
    rp = _matvec_T(
        RS, np.asarray(pM, dtype=np.float64) - np.asarray(pS, dtype=np.float64)
    )
    rR = np.matmul(transpose(RS), RM)
    rg = np.asarray(gM, dtype=np.float64) - (
        0.0 if grip_abs else np.asarray(gS, dtype=np.float64)
    )
    return np.concatenate([rp, R_to_row6d(rR), rg[..., None]], axis=-1)


def compose_master(p0, R0, g0, dS, R, grip_repr="delta"):
    """Absolute master pose of one arm from the anchor and the two fields.

    p0 [..., 3], R0 [..., 3, 3], g0 [...]; dS, R [..., N, 10]; grip_repr: see module doc.
    Returns (pM [..., N, 3], RM [..., N, 3, 3], gM [..., N], valid [..., N]);
    ``valid`` is False where a row-6D block is degenerate.
    """
    p0 = np.asarray(p0, dtype=np.float64)[..., None, :]
    R0 = np.asarray(R0, dtype=np.float64)[..., None, :, :]
    g0 = np.asarray(g0, dtype=np.float64)[..., None]
    dR, v1 = row6d_to_R(dS[..., 3:9])
    rR, v2 = row6d_to_R(R[..., 3:9])
    RS = np.matmul(R0, dR)
    pS = p0 + _matvec(R0, dS[..., 0:3])
    RM = np.matmul(RS, rR)
    pM = pS + _matvec(RS, R[..., 0:3])
    s_abs, r_abs = grip_flags(grip_repr)
    if r_abs:
        gM = np.array(R[..., 9], dtype=np.float64)
    elif s_abs:
        gM = dS[..., 9] + R[..., 9]
    else:
        gM = g0 + dS[..., 9] + R[..., 9]
    return pM, RM, gM, v1 & v2


def legacy_master_relative(p0, R0, pM, RM, gM):
    """Base-frame target for one arm: [..., N, 10] = (pM - p0, row6d(RM R0^T), gM)."""
    p0 = np.asarray(p0, dtype=np.float64)[..., None, :]
    R0 = np.asarray(R0, dtype=np.float64)[..., None, :, :]
    rel_R = np.matmul(RM, transpose(R0))
    return np.concatenate(
        [pM - p0, R_to_row6d(rel_R), np.asarray(gM)[..., None]], axis=-1
    )


def legacy_master_relative_body(p0, R0, pM, RM, gM):
    """Body-frame target for one arm: (R0^T (pM - p0), row6d(R0^T RM), gM).

    Same as dataset_v2 ``compute_relative_position(frame="body")`` and
    ``compute_relative_rotation_6d_in_frame(frame="body")`` with the anchor follow pose.
    """
    p0 = np.asarray(p0, dtype=np.float64)[..., None, :]
    R0 = np.asarray(R0, dtype=np.float64)[..., None, :, :]
    pos = _matvec_T(R0, np.asarray(pM, dtype=np.float64) - p0)
    rel_R = np.matmul(transpose(R0), RM)
    return np.concatenate([pos, R_to_row6d(rel_R), np.asarray(gM)[..., None]], axis=-1)


R_REPRS = ("residual", "master", "master_only")


def master_fields(S, R, ok, g0, grip_repr="delta"):
    """r_repr=master (dualM): the second field carries the master pose in the anchor follow frame,
    M_i = T_S0^-1 T_Mi = dS_i (+) R_i (exact composition): pos dp + dR rp, rot dR rR (row-6D),
    gripper = the master width in the S field's gripper semantics (absolute for s_abs_*, relative
    to the anchor follow width g0[arm] for delta). S, R [n, 26] fields; ok [n] rows with a master
    label; g0 [2] (left, right). Rows without a label and the tail (dims 20..25) stay 0.
    """
    S = np.asarray(S, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    ok = np.asarray(ok, dtype=bool)
    M = np.zeros_like(R)
    s_abs, r_abs = grip_flags(grip_repr)
    for a, side in enumerate(("left", "right")):
        c = ARM_SLICES[side].start
        dR, _ = row6d_to_R(S[ok, c + 3 : c + 9])
        rR, _ = row6d_to_R(R[ok, c + 3 : c + 9])
        M[ok, c : c + 3] = S[ok, c : c + 3] + _matvec(dR, R[ok, c : c + 3])
        M[ok, c + 3 : c + 9] = R_to_row6d(np.matmul(dR, rR))
        if r_abs:
            gM = R[ok, c + 9]
        elif s_abs:
            gM = S[ok, c + 9] + R[ok, c + 9]
        else:
            gM = g0[a] + S[ok, c + 9] + R[ok, c + 9]
        M[ok, c + 9] = gM if s_abs else gM - g0[a]
    return M


def master_absolute(p0, R0, g0, M, grip_repr="delta"):
    """Inverse of master_fields for one arm: absolute (pM, RM, gM, valid) from the anchor and M [..., N, 10]."""
    p0 = np.asarray(p0, dtype=np.float64)[..., None, :]
    R0 = np.asarray(R0, dtype=np.float64)[..., None, :, :]
    g0 = np.asarray(g0, dtype=np.float64)[..., None]
    mR, valid = row6d_to_R(M[..., 3:9])
    s_abs, _ = grip_flags(grip_repr)
    gM = np.array(M[..., 9], dtype=np.float64) + (0.0 if s_abs else g0)
    return p0 + _matvec(R0, M[..., 0:3]), np.matmul(R0, mR), gM, valid


def pack_arms(left, right, tail=None):
    """[..., N, 10] x 2 -> [..., N, 26]; tail defaults to 0 (callers mask it)."""
    shape = left.shape[:-1] + (FIELD_DIM,)
    out = np.zeros(shape, dtype=np.float64)
    out[..., ARM_SLICES["left"]] = left
    out[..., ARM_SLICES["right"]] = right
    if tail is not None:
        out[..., TAIL_SLICE] = tail
    return out
