import base64
import io
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from wall_x import PolicyOutput, WallOSSPolicy
from wall_x.api.policy import _checkpoint
from wall_x.inference.oss10 import form2


def test_light_import():
    subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "import sys; from wall_x import PolicyOutput, WallOSSPolicy; assert not {'torch','transformers','numpy'} & sys.modules.keys()",
        ],
        check=True,
    )


def test_hub_snapshot_offline(tmp_path, monkeypatch):
    blob = tmp_path / "blobs/blob"
    blob.parent.mkdir()
    blob.write_text("test")
    root = tmp_path / "snapshots/rev"
    model = root / "model"
    model.mkdir(parents=True)
    (model / "mot.json").symlink_to(blob)

    def download(**kw):
        assert kw == dict(repo_id="owner/name", revision="abc", local_files_only=True)
        return root

    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    path, tmp = _checkpoint("owner/name", "abc", True)
    with tmp:
        assert not (path / "mot.json").is_symlink()
        assert (path / "mot.json").read_text() == "test"
    (model / "forbidden").symlink_to(__file__)
    with pytest.raises(ValueError):
        _checkpoint("owner/name", "abc", True)


@pytest.mark.parametrize("robot", ["teletwin_desktop", "quanta_x1_pro"])
@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("fmt", ["numpy", "pil", "jpeg", "base64", "uri"])
def test_policy(tmp_path, monkeypatch, robot, dual, fmt):
    pixels = np.full((9, 7, 3), [235, 12, 23], dtype=np.uint8)
    img = Image.fromarray(pixels)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    jpeg = buf.getvalue()
    encoded = base64.b64encode(jpeg).decode()
    frame = dict(
        numpy=pixels,
        pil=img,
        jpeg=jpeg,
        base64=encoded,
        uri="data:image/jpeg;base64," + encoded,
    )[fmt]

    def factory(cfg, image_passing_mode, **opts):
        assert opts["dual"] is dual and cfg.num_inference_timesteps == 5
        assert cfg.model_device == "cpu" and image_passing_mode == "numpy"

        def infer(request):
            if dual:
                assert request["_sampling"] == dict(seed=7)
                obs = dict(views=request["observation"]["images"])
                form2.decode_views(obs)
                rgb = obs["views"]["front"][:, :, ::-1]
            else:
                rgb = request["views"]["face_view"]
            np.testing.assert_allclose(
                rgb, pixels, atol=0 if fmt in ("numpy", "pil") else 3
            )
            if dual:
                return dict(
                    valid_rows=31,
                    row_dt_s=0.0337,
                    output_source="master",
                    actions={"left_ee": {"position": list(range(32))}},
                )
            return dict(
                follow1_pos=list(range(33 if robot == "teletwin_desktop" else 32))
            )

        return SimpleNamespace(infer=infer, metadata={"ok": True})

    monkeypatch.setattr(
        "wall_x.inference.routing.is_oss10_checkpoint", lambda path: dual
    )
    monkeypatch.setattr(
        "wall_x._vendor.harrix.serving.launch_serving.get_wallx_policy", factory
    )
    policy = WallOSSPolicy.from_pretrained(
        tmp_path, robot_type=robot, num_inference_timesteps=5, device="cpu"
    )
    out = policy.predict("task", {"front": frame}, {}, seed=7 if dual else None)
    assert isinstance(out, PolicyOutput) and out.robot_type == robot
    assert out.metadata["ok"] and out.valid_rows == (31 if dual else 32)
    if dual:
        assert len(out.raw["actions"]["left_ee"]["position"]) == 32
        assert out.actions["left_ee"]["position"] == list(range(31))
    else:
        assert out.actions["follow1_pos"][0] == int(robot == "teletwin_desktop")


def test_sdk_rtc_contract(tmp_path, monkeypatch):
    def factory(cfg, **kwargs):
        assert cfg.enable_rtc and cfg.max_inference_delay == 6
        assert cfg.accelerate == "cached"

        def infer(obs):
            assert obs["use_rtc"] and obs["inference_delay"] == 2
            assert (
                obs["session_id"] == "session"
                and obs["executed_trajectory"] == trajectory
            )
            return dict(
                actions={}, valid_rows=31, row_dt_s=0.0337, output_source="master"
            )

        return SimpleNamespace(infer=infer, metadata={})

    monkeypatch.setattr("wall_x.inference.routing.is_oss10_checkpoint", lambda _: True)
    monkeypatch.setattr(
        "wall_x._vendor.harrix.serving.launch_serving.get_wallx_policy", factory
    )
    policy = WallOSSPolicy.from_pretrained(
        tmp_path, accelerate="cached", enable_rtc=True, max_inference_delay=6
    )
    trajectory = [[0.1] * 14] * 2
    policy.predict(
        "task",
        {"front": b"image"},
        {},
        session_id="session",
        use_rtc=True,
        inference_delay=2,
        executed_trajectory=trajectory,
    )


def test_read_only_hub_and_failed_policy_cleanup(tmp_path, monkeypatch):
    import errno
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from wall_x.api import policy
    from wall_x.inference import routing

    root = tmp_path / "snapshots/rev"
    root.mkdir(parents=True)
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    (blobs / "manifest").write_text("copied")
    (root / "mot.json").symlink_to(blobs / "manifest")
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **kw: str(root))
    pending = []

    def temp(**kw):
        if "dir" in kw:
            raise PermissionError()
        handle = TemporaryDirectory(**kw)
        pending.append(handle)
        return handle

    def cross_device(*args):
        raise OSError(errno.EXDEV, "cross-device")

    def reject(path):
        assert (path / "mot.json").read_text() == "copied"
        raise ValueError("bad manifest")

    monkeypatch.setattr(policy, "TemporaryDirectory", temp)
    monkeypatch.setattr(Path, "hardlink_to", cross_device)
    monkeypatch.setattr(routing, "is_oss10_checkpoint", reject)
    with pytest.raises(ValueError, match="bad manifest"):
        WallOSSPolicy.from_pretrained("test/model", local_files_only=True)
    assert not Path(pending[0].name).exists()
    assert (blobs / "manifest").read_text() == "copied"
