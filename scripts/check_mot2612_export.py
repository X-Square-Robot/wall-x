#!/usr/bin/env python3
"""Compare a standalone export against a fresh, model-shaped DCP restore."""

import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed.checkpoint as dcp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from safetensors import safe_open

from wall_x.inference.dual_head.selfcheck import capture, capture_fixture, compare
from wall_x.robot_types import TELETWIN, internal_robot_type, public_robot_type


def restore(engine, step, package, tensor_count):
    # Request the live model's entire schema, independently of the export code.
    model = engine.wrapper.model
    state = model.state_dict()
    reader = dcp.FileSystemReader(str(step / "distributed"))
    metadata = reader.read_metadata().state_dict_metadata
    if {"model." + k for k in state} != {k for k in metadata if k.startswith("model.")}:
        raise ValueError("DCP keys differ from the live model")
    cpu = {
        k: torch.empty(
            v.shape, dtype=metadata["model." + k].properties.dtype, device="cpu"
        )
        for k, v in state.items()
    }
    dcp.load({"model": cpu}, storage_reader=reader, no_dist=True)
    # BF16 inference can hide small FP32 differences. Check all exported tensors too.
    with safe_open(package / "model.safetensors", framework="pt") as exported:
        if len(exported.keys()) != tensor_count:
            raise AssertionError("Unexpected exported tensor count")
        for name in exported.keys():
            tensor = exported.get_tensor(name)
            if tensor.dtype != cpu[name].dtype or not torch.equal(tensor, cpu[name]):
                raise AssertionError(f"FP32 tensor mismatch: {name}")
    model.load_state_dict(cpu, strict=True)
    engine.wrapper._normalizer_gate()
    return len(cpu)


def replay(engine, requests):
    if getattr(engine, "robot_type", "desktop") == "ex001":
        if any("seed" not in row.get("_sampling", {}) for row in requests):
            raise ValueError("Fixed sampling seed required")
        return capture_fixture(engine, requests)
    values = {}
    if getattr(engine, "robot_type", None) == "libero_panda":
        for i, request in enumerate(requests):
            with capture(engine.wrapper, values, i):
                out = engine.infer(request)
            values[f"case{i}.right_ee"] = out["actions"]["right_ee"]
        return values
    for i, request in enumerate(requests):
        block = request["cerebellum"]
        block.pop("ctrl_id", None)
        if "init_noise" not in block:
            raise ValueError("Fixed noise required")
        with capture(engine.wrapper, values, i):
            out = engine.infer(request)
        for key in ("follow1_pos", "follow2_pos", "action_pred"):
            values[f"case{i}.{key}"] = np.asarray(out[key])
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "step", "package", "fixture", "report"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--cuda-id", type=int, default=0)
    args = parser.parse_args()
    from wall_x.inference.mot2612.bundle import model_directory

    args.base = model_directory(args.base)
    args.package = model_directory(args.package)
    manifest = json.loads((args.fixture / "manifest.json").read_text())
    raw = (args.fixture / "requests.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if (
        manifest["schema_version"] != 2
        or manifest["image_color_space"] != "RGB"
        or digest != manifest["sha256"]["requests.json"]
    ):
        raise ValueError("Expected intact RGB v2 requests")
    requests = json.loads(raw)
    cfg = json.loads((args.step / "trainer.json").read_text())["contract"]["config"]
    device = f"cuda:{args.cuda_id}"
    robot = internal_robot_type(cfg.get("dataset", {}).get("embodiment", TELETWIN))
    cases = 6 if robot == "ex001" else 4
    if len(requests) != cases or len(requests) != manifest["cases"]:
        raise ValueError(f"Expected all {cases} {robot} regression cases")
    engine_options = {"robot_type": robot}
    from wall_x.inference.dual_head.bundle import NORMALIZERS, SCOPES
    from wall_x.inference.mot2612.bundle import read_manifest
    from wall_x.inference.mot2612.engine import MoT2612Engine, run_selfcheck

    if robot == "libero_panda":
        from wall_x.inference.mot2612.panda import PandaEngine

        engine_cls = PandaEngine
        SCOPES = (robot, robot + "/gripper")
        engine_options = {}
    else:
        engine_cls = MoT2612Engine
        engine_options["robot_id"] = cfg["prompt_robot_id"]
    prefixes = tuple(f"model.action_processor.{key}." for key in NORMALIZERS)
    with safe_open(args.base / "model.safetensors", framework="pt") as base:
        expected_keys = {
            key
            for key in base.keys()
            if not key.startswith(prefixes) or key.rsplit(".", 1)[-1] in SCOPES
        }
    with safe_open(args.package / "model.safetensors", framework="pt") as package:
        if set(package.keys()) != expected_keys:
            raise AssertionError("Exported model keys differ from expected projection")
    tensor_count = len(expected_keys)
    reference = engine_cls(args.base, device, **engine_options)
    golden = (
        run_selfcheck(reference, args.fixture)
        if robot != "libero_panda" and "finetune_step" not in read_manifest(args.base)
        else None
    )
    keys = restore(reference, args.step, args.package, tensor_count)
    expected = replay(reference, requests)
    del reference
    gc.collect()
    torch.cuda.empty_cache()
    candidate = engine_cls(args.package, device, **engine_options)
    trainer = json.loads((args.step / "trainer.json").read_text())
    if candidate.metadata.get("finetune_step") != trainer["step"]:
        raise AssertionError("Exported training step differs")
    actual = replay(candidate, json.loads(raw))
    errors = compare(expected, actual, atol=0, rtol=0)
    report = dict(
        robot_type=public_robot_type(robot),
        fp32_tensors_exact=tensor_count,
        step=args.step.name,
        model_keys=keys,
        cases=len(requests),
        arrays=len(actual),
        denoising_arrays=sum(".step" in k for k in errors),
        requests_sha256=digest,
        package_manifest_sha256=hashlib.sha256(
            (args.package / "mot.json").read_bytes()
        ).hexdigest(),
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(args.cuda_id),
        max_abs_error=max(errors.values()),
    )
    report["base_selfcheck"] = (
        None
        if golden is None
        else {k: golden[k] for k in ("cases", "arrays", "max_abs_error")}
    )
    print(json.dumps(report))
    args.report.write_text(json.dumps(dict(report, errors=errors), indent=2) + "\n")


if __name__ == "__main__":
    main()
