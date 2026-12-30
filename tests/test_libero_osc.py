import numpy as np
from scipy.spatial.transform import Rotation

from wall_x.embodiments import get_embodiment
from wall_x.embodiments.libero import align, decode, encode


def test_panda_osc_clock_and_rotation():
    p = get_embodiment("libero_panda")
    assert p.views == ("front", "right_wrist") and p.row_dt_s == 0.05
    assert np.flatnonzero(p.dof_mask).tolist() == list(range(10, 20))
    x = np.array([[i, 0, 0, 1, 0.1, 0.3, 0.02, -0.01] for i in range(4)])
    u = np.array([[0.4, 0, 0, 0, 0.5, 0, (-1) ** i] for i in range(4)])
    s, r = align(x, u)
    np.testing.assert_allclose(s[:, 10], x[:, 0])
    np.testing.assert_allclose(s[:, 19], 0.03)
    np.testing.assert_allclose(r[1:, 10], x[:-1, 0] + 0.02)
    expected = Rotation.from_rotvec([0, 0.25, 0]) * Rotation.from_rotvec(x[0, 3:6])
    np.testing.assert_allclose(r[1, 13:19], expected.as_matrix()[:2].flatten())
    np.testing.assert_array_equal(r[1:, 19], [0, 1, 0])
    np.testing.assert_allclose(decode(x[:-1], r[1:, 10:]), u[:-1], atol=1e-12)
    assert decode(x[1], r[1, 10:])[0] == -1
    with np.testing.assert_raises(ValueError):
        encode(x[0], np.zeros(7))
