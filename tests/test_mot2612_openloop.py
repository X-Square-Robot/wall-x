"""Alignment contract for the desktop R open-loop client."""

import json
import sys

import numpy as np
import pytest

from scripts import draw_openloop_plot as evaluator


def test_offsets_and_partial_tail():
    windows = list(evaluator.replay_windows(65, 0, 31, None))
    assert windows == [(0, slice(1, 32)), (31, slice(32, 63)), (62, slice(63, 65))]
    assert list(evaluator.replay_windows(100, 0.25, 5, 1)) == [(25, slice(26, 31))]
    with pytest.raises(ValueError):
        list(evaluator.replay_windows(100, 0, 32, None))
    with pytest.raises(ValueError):
        list(evaluator.replay_windows(100, 0.99, 31, None))


def test_arm_layout():
    left = [1, 2, 3, 0, -1, 0, 1, 0, 0, 0.3]
    right = [4, 5, 6, 1, 0, 0, 0, 1, 0, 0.7]
    state = evaluator.arm_rows(np.array([left + right]))[0]
    np.testing.assert_allclose(
        state, [1, 2, 3, 0, 0, np.pi / 2, 0.3, 4, 5, 6, 0, 0, 0, 0.7], atol=1e-6
    )


def test_shared_report_keeps_valid_row_l1_and_plots(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        evaluator,
        "plot_openloop",
        lambda p, g, path, **kw: calls.append((p.shape, path.name)),
    )
    pred = np.zeros((4, 14), np.float32)
    gt = np.zeros_like(pred)
    pred[0, 3] = np.nan
    pred[1, 0] = 1
    evaluator.save_episode_report(
        tmp_path, dict(episode_index=5, instruction="test"), pred, gt, True
    )
    report = json.loads((tmp_path / "ep5_summary.json").read_text())
    assert report["mean_l1"] == pytest.approx(1 / (3 * 14))
    assert calls == [((4, 14), "ep5"), ((4, 12), "ep5_rot6d")]


def test_cli_sources(monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["eval", "--dataset-root", "data", "--train-config", "train.yml"]
    )
    assert evaluator.parse_args().mot2612_cache is None
    monkeypatch.setattr(sys, "argv", ["eval", "--mot2612-cache", "cache"])
    assert evaluator.parse_args().dataset_root is None
    monkeypatch.setattr(sys, "argv", ["eval", "--dataset-root", "data"])
    with pytest.raises(SystemExit):
        evaluator.parse_args()
