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
    assert evaluator.parse_args().oss10_cache is None
    monkeypatch.setattr(sys, "argv", ["eval", "--oss10-cache", "cache"])
    assert evaluator.parse_args().dataset_root is None
    monkeypatch.setattr(sys, "argv", ["eval", "--dataset-root", "data"])
    with pytest.raises(SystemExit):
        evaluator.parse_args()


def test_report_excludes_nonfinite_prediction_and_target_rows(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        evaluator,
        "plot_openloop",
        lambda p, g, path, **kw: calls.append((p.copy(), g.copy(), kw["action_l1"])),
    )
    pred = np.zeros((4, 14), np.float32)
    gt = np.zeros_like(pred)
    pred[0, 3] = np.nan
    pred[1, 0] = np.inf
    gt[2, 0] = -np.inf
    pred[3, 0] = 7
    evaluator.save_episode_report(
        tmp_path, dict(episode_index=6, instruction="test"), pred, gt, False
    )
    report = json.loads((tmp_path / "ep6_summary.json").read_text())
    assert report["mean_l1"] == pytest.approx(0.5)
    assert report["evaluated_finite_rows"] == 1
    assert report["excluded_nonfinite_rows"] == 3
    assert calls[0][2] == pytest.approx(0.5)


def test_report_with_no_finite_pairs_is_strict_json(tmp_path):
    pred = np.array([[np.nan, 0], [0, 0]], np.float32)
    gt = np.array([[0, 0], [0, np.inf]], np.float32)
    evaluator.save_episode_report(
        tmp_path, dict(episode_index=7, instruction="test"), pred, gt, False
    )

    def reject_constant(value):
        raise ValueError(f"Non-standard JSON constant: {value}")

    report = json.loads(
        (tmp_path / "ep7_summary.json").read_text(), parse_constant=reject_constant
    )
    assert report["mean_l1"] is None
    assert report["evaluated_finite_rows"] == 0
    assert report["excluded_nonfinite_rows"] == 2


def test_rotation_metric_uses_same_finite_row_mask(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        evaluator,
        "plot_openloop",
        lambda p, g, path, **kw: calls.append((p.copy(), g.copy(), kw["action_l1"])),
    )
    pred = np.zeros((4, 14), np.float32)
    gt = np.zeros_like(pred)
    pred[0, 3] = np.nan
    gt[1, 0] = np.inf
    pred[2, 5] = np.pi / 2
    evaluator.save_episode_report(
        tmp_path, dict(episode_index=8, instruction="test"), pred, gt, True
    )
    expected_pred = evaluator.follow_pos_14d_to_rotation_6d(pred[2:])
    expected_gt = evaluator.follow_pos_14d_to_rotation_6d(gt[2:])
    assert len(calls) == 2
    assert calls[1][2] == pytest.approx(np.abs(expected_pred - expected_gt).mean())
    assert np.isnan(calls[1][0][:2]).all()
    assert np.isnan(calls[1][1][:2]).all()
    np.testing.assert_allclose(calls[1][0][2:], expected_pred)
    np.testing.assert_allclose(calls[1][1][2:], expected_gt)


def test_rotation_report_with_all_invalid_rows(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        evaluator,
        "plot_openloop",
        lambda p, g, path, **kw: calls.append((p.copy(), g.copy(), kw["action_l1"])),
    )
    pred = np.full((3, 14), np.nan, np.float32)
    gt = np.zeros_like(pred)
    evaluator.save_episode_report(
        tmp_path, dict(episode_index=9, instruction="test"), pred, gt, True
    )
    assert len(calls) == 2
    assert calls[0][2] is None and calls[1][2] is None
    assert calls[1][0].shape == calls[1][1].shape == (3, 12)
    assert np.isnan(calls[1][0]).all() and np.isnan(calls[1][1]).all()
