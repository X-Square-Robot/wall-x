"""The LIBERO control clock, active axes and normalization are a single contract."""

import numpy as np
import pytest

from wall_x.embodiments import get_embodiment
from wall_x.embodiments.libero import align, mask_payload
from wall_x.trainer.dual_head.lerobot import Layout
from wall_x.trainer.oss10.panda import fit
from wall_x.trainer.oss10.samples import PANDA_TCP


def test_video_clock_matches_control_clock():
    info = dict(
        fps=20,
        features={
            "observation.images." + k: {"dtype": "video"} for k in ["image", "image2"]
        },
    )
    with pytest.raises(ValueError, match="20 Hz"):
        Layout(dict(info, fps=10), {"embodiment": "libero_panda"})
    with pytest.raises(ValueError, match="20 Hz"):
        Layout(info, {"embodiment": "libero_panda", "fps": 10})
    layout = Layout(info, {"embodiment": "libero_panda"})
    u = np.tile([0, 0, 0, 0, 0, 0, 1.0], (5, 1))
    u[::2, 6] = -1
    x = np.zeros((5, 8))
    _, r = layout.align(x, u, np.arange(5) * 0.05)
    np.testing.assert_array_equal(r[1:, 19], [1, 0, 1, 0])
    with pytest.raises(ValueError, match="timestamps"):
        layout.align(x, u, np.arange(5) * 0.1)
    assert PANDA_TCP[2] == pytest.approx(0.0114)


def test_panda_active_dims():
    from types import SimpleNamespace

    profile = get_embodiment("libero_panda")
    with pytest.raises(ValueError):
        profile.require_scope("ex_normal", "gripper-G")
    data = dict(
        anchor=np.full((2, 10), np.nan), G=np.ones(39), G_mask=np.ones(39, dtype=bool)
    )
    for key in ("r_dim_ok", "s_dim_ok", "S", "R", "S_n", "R_n"):
        data[key] = np.ones((3, 26))
    mask_payload(data, SimpleNamespace(normalize_G=lambda x: x))
    assert np.isfinite(data["anchor"][0]).all()
    assert data["G_n"][38] == 0.05
    for key in ("r_dim_ok", "s_dim_ok", "S", "R", "S_n", "R_n"):
        np.testing.assert_array_equal(data[key], np.tile(profile.dof_mask, (3, 1)))


def test_validation_does_not_affect_fit(monkeypatch):
    from types import SimpleNamespace

    from wall_x.trainer.dual_head import prepare

    x = np.zeros((50, 8))
    u = np.tile([0, 0, 0, 0, 0, 0, 1.0], (50, 1))
    source = SimpleNamespace(layout=SimpleNamespace(instruction="test"), train={0})
    episodes = [(0, None, *align(x, u))]
    monkeypatch.setattr(prepare, "read_episodes", lambda *_: episodes)
    expected = fit([source])
    x[:, 0] = 1e6
    episodes.append((1, None, *align(x, u)))
    assert fit([source]) == expected
