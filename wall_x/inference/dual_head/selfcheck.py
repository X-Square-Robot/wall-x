"""Numerical regression checks against a separately generated WALL-OSS-1.0 reference."""

import hashlib
import importlib
import json
import logging
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from wall_x.robot_types import internal_robot_type, public_robot_type

LOG = logging.getLogger(__name__)


def as_numpy(value):
    value = value.detach()
    if value.dtype == torch.bfloat16:
        value = value.float()
    return value.cpu().numpy()


@contextmanager
def capture(wrapper, results, case):
    """Capture the reference interface. Use only before accepting requests."""
    gen = importlib.import_module(
        "wall_x.inference.dual_head._reference.infer.physical_dynamics.gen"
    )
    sample = importlib.import_module("wall_x.model.physical_dynamics.sample")
    original_sample, original_heads = gen.wallx_sample, sample.output_heads
    original_infer = wrapper.infer_flow_pd
    step = 0
    prefix = f"case{case}."

    def add(key, value):
        if torch.is_tensor(value):
            results[prefix + "input." + key] = as_numpy(value)
        elif isinstance(value, dict):
            for subkey, subvalue in value.items():
                add(key + "." + subkey, subvalue)

    def sampled(model, batch, **kwargs):
        for key, value in batch.items():
            add(key, value)
        add("field_noise", kwargs["noise"])
        output = original_sample(model, batch, **kwargs)
        results[prefix + "final_fields"] = as_numpy(output.float())
        return output

    def heads(ap, hidden, **kwargs):
        nonlocal step
        state, command = original_heads(ap, hidden, **kwargs)
        results[prefix + f"step{step}.S"] = as_numpy(state.float())
        results[prefix + f"step{step}.R"] = as_numpy(command.float())
        step += 1
        return state, command

    def inferred(observation, instruction, **kwargs):
        before, after = wrapper.get_text_for_action(instruction)
        results[prefix + "prompt"] = np.asarray(before + after)
        output = original_infer(observation, instruction, **kwargs)
        for key in ("predict_action", "predict_action_norm", "valid_rows"):
            results[prefix + key] = as_numpy(output[key])
        return output

    gen.wallx_sample, sample.output_heads = sampled, heads
    wrapper.infer_flow_pd = inferred
    try:
        yield
        if step != 10:
            raise AssertionError(f"Expected 10 denoising steps, got {step}")
    finally:
        gen.wallx_sample, sample.output_heads = original_sample, original_heads
        del wrapper.infer_flow_pd


def compare(expected, actual, *, atol=1e-5, rtol=1e-5):
    """Compare complete arrays; categorical/mask/token values must be exact."""
    if set(expected) != set(actual):
        raise AssertionError(
            f"Fixture keys differ: missing={set(expected) - set(actual)}, extra={set(actual) - set(expected)}"
        )
    report = {}
    for key in expected:
        a, b = np.asarray(expected[key]), np.asarray(actual[key])
        if a.shape != b.shape or a.dtype.kind != b.dtype.kind:
            raise AssertionError(
                f"{key}: shape/type mismatch {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}"
            )
        if ".input." in key:
            if not np.array_equal(a, b):
                raise AssertionError(f"{key}: exact preprocessing comparison failed")
            report[key] = 0.0
            continue
        if a.dtype.kind in "fc":
            finite = np.isfinite(a) & np.isfinite(b)
            if not finite.all():
                # The reference decoder leaves inactive mobile channels as NaN.
                # Permit those placeholders only in decoded/normalized actions,
                # with identical NaN locations and a false recorded DOF mask.
                is_action = key.endswith((".predict_action", ".predict_action_norm"))
                mask_key = key.split(".")[0] + ".input.dof_mask"
                if not is_action or mask_key not in expected:
                    raise AssertionError(f"{key}: nonfinite values")
                dof = np.asarray(expected[mask_key], dtype=bool)
                if dof.ndim == 2:
                    dof = dof[:, None, :]
                inactive = ~np.broadcast_to(dof, a.shape)
                if (
                    np.isinf(a).any()
                    or np.isinf(b).any()
                    or not np.array_equal(np.isnan(a), np.isnan(b))
                    or np.any(~finite & ~inactive)
                ):
                    raise AssertionError(
                        f"{key}: nonfinite active channels or mismatched inactive placeholders"
                    )
            av, bv = a[finite].astype(np.float64), b[finite].astype(np.float64)
            error = float(np.max(np.abs(av - bv), initial=0))
            report[key] = error
            if not np.allclose(av, bv, atol=atol, rtol=rtol):
                raise AssertionError(
                    f"{key}: max_abs_error={error:g} exceeds atol={atol}, rtol={rtol}"
                )
        else:
            if not np.array_equal(a, b):
                raise AssertionError(f"{key}: exact comparison failed")
            report[key] = 0.0
    return report


def capture_fixture(engine, requests, *, prefix_errors=None):
    """Capture trusted local Golden cases for base and export comparisons."""
    from wall_x.inference.oss10 import form2

    from ._reference.serving import v24_guards

    mobile = internal_robot_type(getattr(engine, "robot_type", "desktop")) == "ex001"
    actual = {}
    for case, request in enumerate(requests):
        # Only trusted, local reference cases may bypass online guards.
        request = request.copy()
        raw = mobile and request.pop("_selfcheck", False) is True
        with (
            v24_guards.selfcheck_guard_scope(raw),
            capture(engine.wrapper, actual, case),
        ):
            output = (
                engine.standard_response(request) if mobile else engine.infer(request)
            )
        standard = output if mobile else form2.response(form2.TELETWIN_GRIPPER, output)
        sync = form2.profiled_reply(standard, "x2robot_sync")
        for name, values in standard["actions"].items():
            trimmed = sync["actions"][name]
            pairs = (
                [(rows, trimmed[field]) for field, rows in values.items()]
                if isinstance(values, dict)
                else [(values, trimmed)]
            )
            for full, short in pairs:
                expected = np.asarray(full[: form2.VALID])
                np.testing.assert_array_equal(short, expected)
                if prefix_errors is not None:
                    prefix_errors.append(
                        float(np.max(np.abs(expected - np.asarray(short))))
                    )
        if mobile:
            for name, values in output["actions"].items():
                if isinstance(values, dict):
                    for field, data in values.items():
                        actual[f"case{case}.{name}.{field}"] = np.asarray(data)
                else:
                    actual[f"case{case}.{name}"] = np.asarray(values)
        else:
            for key in ("follow1_pos", "follow2_pos"):
                actual[f"case{case}.{key}"] = np.asarray(output[key])
        LOG.info("Selfcheck case %d complete", case)
    return actual


def run_selfcheck(engine, fixture_path, *, model_id, bundle_sha256):
    """Run fixed requests with fixed main noise and compare all denoising steps."""
    fixture = Path(fixture_path)
    manifest = json.loads((fixture / "manifest.json").read_text())
    if (
        manifest.get("model") != model_id
        or manifest.get("reference_backend") != "pytorch"
    ):
        raise ValueError(f"Expected a {model_id} PyTorch reference fixture")
    robot_type = public_robot_type(getattr(engine, "robot_type", "desktop"))
    if public_robot_type(manifest.get("robot_type", "desktop")) != robot_type:
        raise ValueError("Golden fixture belongs to a different robot type")
    if manifest.get("bundle_sha256") != bundle_sha256:
        raise ValueError("Golden fixture belongs to a different checkpoint")
    if (
        manifest.get("schema_version") != 2
        or manifest.get("image_color_space") != "RGB"
    ):
        raise ValueError("Expected RGB fixture v2 generated by the reference service")
    for filename in ("requests.json", "reference.npz"):
        actual_hash = hashlib.sha256((fixture / filename).read_bytes()).hexdigest()
        if actual_hash != manifest.get("sha256", {}).get(filename):
            raise ValueError(f"Fixture checksum mismatch: {filename}")
    requests = json.loads((fixture / "requests.json").read_text())
    if not requests or len(requests) != manifest.get("cases"):
        raise ValueError("Invalid reference fixture case count")
    prefix_errors = []
    actual = capture_fixture(engine, requests, prefix_errors=prefix_errors)
    with np.load(fixture / "reference.npz", allow_pickle=False) as expected:
        errors = compare(expected, actual)
    report = {
        "model": model_id,
        "robot_type": robot_type,
        "cases": len(requests),
        "arrays": len(actual),
        "sync_prefix_max_abs_error": max(prefix_errors),
        "sync_channels_checked": len(prefix_errors),
        "terminal_repeat_verified": True,
        "max_abs_error": max(errors.values(), default=0),
        "errors": errors,
        "reference_backend": "pytorch",
        "fixture_version": manifest["schema_version"],
        "fixture_sha256": manifest["sha256"],
    }
    LOG.info(
        "Dual-head numerical selfcheck passed: %s",
        {k: v for k, v in report.items() if k != "errors"},
    )
    return report
