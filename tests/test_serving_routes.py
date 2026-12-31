"""Exercise the public shell/tyro boundary without importing GPU models."""

import json
import shlex
import subprocess
from pathlib import Path

import pytest
import tyro

from wall_x._vendor.harrix.serving import launch_serving as serving
from wall_x._vendor.harrix.utils.train_config import load_train_config_with_ckpt_overlay
from wall_x.inference.oss10 import bundle, engine
from wall_x.inference.routing import is_oss10_checkpoint


def parse(root, *extra, env=None):
    shell = Path(__file__).resolve().parents[1] / "scripts/run_serving.sh"
    output = subprocess.check_output(
        ["bash", str(shell), "--dry-run", "--checkpoint-path", str(root), *extra],
        text=True,
        env={"PATH": "/usr/bin:/bin", **(env or {})},
    )
    command = shlex.split(output.splitlines()[-1])
    assert command[:3] == ["python", "-m", serving.__name__]
    return tyro.cli(serving.Args, args=command[3:])


@pytest.fixture
def dual(tmp_path, monkeypatch):
    root = tmp_path / "model directory"
    root.mkdir()
    cfg = {
        "model_type": "qwen3_5",
        "vla_config": {"physical_dynamics": {"enabled": True, "token_layout": "dual"}},
    }
    (root / "config.json").write_text(json.dumps(cfg))
    raw = json.dumps(
        {
            "format": 2,
            "model_id": bundle.MODEL_ID,
            "step": 24,
            "files": {"model.safetensors": "a" * 64, "config.json": "b" * 64},
        }
    ).encode()
    (root / "mot.json").write_bytes(raw)
    return root


def test_dual_uses_engine_and_checks_before_returning(dual, monkeypatch):
    args = parse(dual, "--selfcheck", "golden", "--robot-id", "14574")
    calls = []
    monkeypatch.setattr(
        engine, "OSS10Engine", lambda *a, **kw: (*a, kw["num_inference_timesteps"])
    )
    monkeypatch.setattr(engine, "run_selfcheck", lambda *a: calls.append(a))
    policy = serving.create_policy(args)
    assert args.serialize_actions
    assert policy == (str(dual), "cuda", "14574", "desktop", "x2robot_sync", "auto", 10)
    assert calls == [(policy, "golden")]


@pytest.mark.parametrize(
    "extra",
    [
        ["--robot-type", "turtle"],
        ["--raw-actions"],
        ["--enable-cuda-graph"],
        ["--max-batch-size", "2"],
        ["--action-horizon", "16"],
        ["--train-config-path", "legacy.yml"],
    ],
)
def test_dual_rejects_incompatible_overrides(dual, extra):
    with pytest.raises(ValueError, match="WALL-OSS-1.0"):
        serving.create_policy(parse(dual, *extra))


def test_reject_single_head_and_incomplete_packages(dual):
    config = dual / "config.json"
    config.unlink()
    with pytest.raises(ValueError, match="inconsistent"):
        is_oss10_checkpoint(dual)
    config.write_text('{"model_type":"qwen3_5"}')
    with pytest.raises(ValueError, match="single-head"):
        is_oss10_checkpoint(dual)


def test_reject_legacy_sibling_assets(dual):
    (dual / "mot.json").unlink()
    (dual.parent / "assets").mkdir()
    with pytest.raises(ValueError, match="Missing"):
        is_oss10_checkpoint(dual)


def test_dynamic_model_metadata(dual, monkeypatch):
    marker = dual / "mot.json"
    marker.write_text(marker.read_text().replace("2b-api", "4b-api") + " ")
    assert is_oss10_checkpoint(dual)
    monkeypatch.setattr(
        engine, "OSS10Engine", lambda *a, **kw: (a[1], kw["num_inference_timesteps"])
    )
    assert serving.create_policy(
        parse(dual, "--model-device", "cuda:2", "--num-inference-timesteps", "6")
    ) == ("cuda:2", 6)
    marker.write_text(marker.read_text().replace("24", "-1"))
    with pytest.raises(ValueError, match="step"):
        is_oss10_checkpoint(dual)


@pytest.mark.parametrize("serialize", [False, True])
def test_walloss05_preserves_shell_defaults_and_flags(tmp_path, monkeypatch, serialize):
    (tmp_path / "config.json").write_text('{"model_type":"qwen2_5_vl"}')
    extra = ["--serialize-actions"] if serialize else []
    args = parse(tmp_path, "--train-config-path", "train.yml", *extra)
    with pytest.raises(ValueError, match="WALL-OSS-1.0"):
        serving.create_policy(parse(tmp_path, "--selfcheck", "golden"))
    monkeypatch.setattr(
        serving,
        "get_wallx_policy",
        lambda cfg, mode, flag, *, dual: (cfg.train_config_path, flag, dual),
    )
    assert serving.create_policy(args) == ("train.yml", serialize, False)


@pytest.mark.parametrize("name", ["processor_config.json", "preprocessor_config.json"])
def test_portable_walloss05_processor(tmp_path, name):
    path = tmp_path / "config.yml"
    path.write_text("model:\n  processor_path: ../assets/processor\n")
    (tmp_path / name).write_text("{}")
    (tmp_path / "tokenizer.json").write_text("{}")
    cfg = load_train_config_with_ckpt_overlay(str(path), str(tmp_path))
    assert cfg["processor_path"] == str(tmp_path)


def test_qwen35_exposes_dual_field_sampling_only():
    from wall_x.model.qact.qwen3_5.qwen3_5_inference_mixin import (
        Qwen3_5VLAInferenceMixin,
    )

    assert callable(Qwen3_5VLAInferenceMixin.predict_physical_dynamics)
    assert not hasattr(Qwen3_5VLAInferenceMixin, "generate_flow_action")
    assert not hasattr(Qwen3_5VLAInferenceMixin, "generate_ar_action")


@pytest.mark.parametrize("name", ["quanta_x1_pro", "ex001"])
def test_full_body_service(dual, monkeypatch, name):
    args = parse(dual, "--robot-type", name)
    assert args.model_config.robot_type == "quanta_x1_pro"
    monkeypatch.setattr(
        engine, "OSS10Engine", lambda *a, **kw: (*a, kw["num_inference_timesteps"])
    )
    assert serving.create_policy(args) == (
        str(dual),
        "cuda",
        None,
        "ex001",
        "x2robot_sync",
        "auto",
        10,
    )


def test_server_defaults_and_host_override(tmp_path):
    args = parse(tmp_path)
    assert args.host == serving.Args.host == "127.0.0.1"
    assert args.port == serving.Args.port == 32195
    assert args.model_config.robot_action_interpolate_multiplier == 1
    assert parse(tmp_path, "--host", "192.0.2.1").host == "192.0.2.1"
    with pytest.raises(ValueError, match="checkpoint-path"):
        serving.create_policy(serving.Args())


def test_shell_ignores_compiler_target_and_honors_host_precedence(tmp_path):
    env = {"HOST": "x86_64-conda-linux-gnu"}
    assert parse(tmp_path, env=env).host == "127.0.0.1"
    env["WALLX_HOST"] = "192.0.2.5"
    assert parse(tmp_path, env=env).host == "192.0.2.5"
    assert parse(tmp_path, "--host", "127.0.0.1", env=env).host == "127.0.0.1"


@pytest.mark.parametrize("port", ["0", "-1", "65536", "abc"])
def test_shell_rejects_invalid_port_before_launch(tmp_path, port):
    with pytest.raises(subprocess.CalledProcessError) as exc:
        parse(tmp_path, "--port", port)
    assert exc.value.returncode == 2


def test_walloss05_unrelated_manifest_keeps_routing(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type":"qwen2_5_vl"}')
    (tmp_path / "manifest.json").write_text('{"format":"wall-x.other.v1"}')
    assert not is_oss10_checkpoint(tmp_path)


def test_legacy_desktop_manifest_does_not_fall_back_to_oss05(tmp_path):
    (tmp_path / "manifest.json").write_text('{"format":"wall-x.old.desktop.v1"}')
    with pytest.raises(ValueError, match="Unsupported legacy dual-arm"):
        is_oss10_checkpoint(tmp_path)


def test_hub_routing_and_oss05_precedence(dual, monkeypatch):
    root = dual.parent
    inner = dual.rename(root / "model")
    (root / "README.md").touch()
    assert is_oss10_checkpoint(root)
    assert is_oss10_checkpoint(inner)

    def fake_init(self, path, *_, **kw):
        self.selected = path
        self.wrapper = object()

    monkeypatch.setattr(engine.DualHeadEngine, "__init__", fake_init)
    policy = serving.create_policy(parse(root))
    assert policy.selected == inner
    assert policy.supported == ()
    (root / "config.json").write_text('{"model_type":"qwen2_5_vl"}')
    assert not is_oss10_checkpoint(root)
    (root / "config.json").unlink()
    renamed = inner.rename(root / "linked")
    inner.symlink_to(renamed, target_is_directory=True)
    for folder in (root, inner):
        with pytest.raises(ValueError, match="linked"):
            is_oss10_checkpoint(folder)


@pytest.mark.parametrize(
    "name,internal",
    [
        ("teletwin_desktop", "desktop"),
        ("quanta_x1_pro", "ex001"),
        ("turtle", "turtle"),
        ("desktop", "desktop"),
        ("ex001", "ex001"),
    ],
)
def test_oss05_infer_config_boundary(tmp_path, name, internal):
    cfg = parse(tmp_path, "--robot-type", name).model_config
    assert serving._server_model_config_to_infer_kwargs(cfg)["robot_type"] == internal


def test_robot_type_shell_default(tmp_path):
    assert parse(tmp_path).model_config.robot_type == "teletwin_desktop"
    with pytest.raises(subprocess.CalledProcessError):
        parse(tmp_path, "--robot-type", "invalid")


def test_standard_profile(dual):
    args = parse(dual, "--response-profile", "standard", "--control-mode=arms_only")
    assert args.model_config.control_mode == "arms_only"
    assert args.model_config.response_profile == "standard"


@pytest.mark.parametrize("mode", ["none", "cached", "cuda_graph"])
def test_acceleration_modes(dual, monkeypatch, mode):
    monkeypatch.setattr(engine, "OSS10Engine", lambda *args, **kw: kw["accelerate"])
    assert serving.create_policy(parse(dual, "--accelerate", mode)) == mode


def test_rtc_options(dual, monkeypatch):
    monkeypatch.setattr(
        engine,
        "OSS10Engine",
        lambda *args, **kw: (kw["enable_rtc"], kw["max_inference_delay"]),
    )
    assert serving.create_policy(parse(dual)) == (False, 4)
    assert serving.create_policy(
        parse(dual, "--enable-rtc", "--max-inference-delay", "6")
    ) == (True, 6)


@pytest.mark.parametrize("kind", ["step", "output"])
def test_training_path_guidance(tmp_path, kind):
    from wall_x import WallOSSPolicy

    run = tmp_path / "training run"
    step = run / "step_000042"
    (step / "distributed").mkdir(parents=True)
    (step / "trainer.json").touch()
    (step / "_SUCCESS").touch()
    (run / "train_config.yml").touch()
    selected = step if kind == "step" else run
    with pytest.raises(ValueError, match="training") as exc:
        bundle.read_manifest(selected)
    assert shlex.split(str(exc.value).splitlines()[-1]) == [
        "python",
        "-m",
        "wall_x.trainer.oss10.export",
        "--step",
        str(step),
    ]
    for package in (run / "final", run / "inference" / step.name):
        package.mkdir(parents=True)
        (package / "mot.json").touch()
    for load in (
        bundle.read_manifest,
        is_oss10_checkpoint,
        lambda p: serving.create_policy(parse(p)),
        lambda p: WallOSSPolicy.from_pretrained(
            p, robot_type="libero_panda", local_files_only=True
        ),
    ):
        with pytest.raises(ValueError, match="training") as exc:
            load(selected)
        message = str(exc.value)
        assert str(run / "final") in message
        assert str(run / "inference" / step.name) in message
        assert "python -m wall_x.trainer.oss10.export --step" in message
    (run / "config.json").write_text('{"model_type":"qwen2_5_vl"}')
    assert not is_oss10_checkpoint(run)


def test_only_final_and_hub_precedence(tmp_path):
    (tmp_path / "final").mkdir()
    (tmp_path / "final/mot.json").touch()
    with pytest.raises(ValueError, match="training output directory"):
        bundle.model_directory(tmp_path)
    (tmp_path / "model").mkdir()
    (tmp_path / "model/mot.json").touch()
    assert bundle.model_directory(tmp_path) == tmp_path / "model"


@pytest.mark.parametrize(
    "device", [("--model-device", "cuda:2"), ("--model-device=cuda:2",)]
)
def test_device_does_not_reset_nfe(dual, device):
    cfg = parse(dual, "--num-inference-timesteps", "6", *device).model_config
    assert (cfg.model_device, cfg.num_inference_timesteps) == ("cuda:2", 6)


@pytest.mark.parametrize(
    "extra",
    [
        ("--num-inference-timesteps",),
        ("--num-inference-timesteps=",),
        ("--num-inference-timesteps", "--model-device", "cuda"),
    ],
)
def test_missing_nfe(dual, extra):
    with pytest.raises(subprocess.CalledProcessError):
        parse(dual, *extra)


def test_libero_is_not_a_robot_websocket(dual):
    with pytest.raises(ValueError, match="WallOSSPolicy"):
        engine.OSS10Engine(dual, robot_type="libero_panda")
    config = serving.ServerModelConfig(
        checkpoint_path=str(dual), robot_type="libero_panda"
    )
    with pytest.raises(ValueError, match="eval_libero_oss10"):
        serving.get_wallx_policy(config, None)
