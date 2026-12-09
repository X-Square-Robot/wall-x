#!/usr/bin/env python3
"""Offline Qwen3.5 parity check. Never connects to a robot or executes actions."""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint-path", required=True)
parser.add_argument("--output", required=True)
parser.add_argument(
    "--reference-repo", help="Optional reference checkout for parity comparison"
)
parser.add_argument("--compare", help="NPZ produced by the reference model")
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--cases", type=int, default=3)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
if args.reference_repo:
    sys.path.insert(0, args.reference_repo)
    import wall_x

    wall_x.__path__.append(str(root / "wall_x"))
    import wall_x.model.qact.qwen3_5 as qwen35

    qwen35.__path__.append(str(root / "wall_x/model/qact/qwen3_5"))
else:
    sys.path.insert(0, str(root))

from wall_x.inference.qwen35.infer_config import InferConfig  # noqa: E402
from wall_x.inference.qwen35.robot import DesktopRobotPreprocessor  # noqa: E402
from wall_x.inference.qwen35.runtime import Runtime  # noqa: E402

logging.basicConfig(level=logging.INFO)
torch.set_num_threads(8)
torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
config = InferConfig(
    args.checkpoint_path, model_device=args.device, norm_key="ex_normal"
)
runtime = Runtime(config)
robot = DesktopRobotPreprocessor(config)
arrays = {}
with torch.inference_mode():
    for index in range(args.cases):
        rng = np.random.default_rng(42 + index)
        views = {
            name: rng.integers(0, 256, (1, 224, 320, 3), dtype=np.uint8)
            for name in ("camera_front", "camera_left", "camera_right")
        }
        state = {
            "follow1_pos": [0.3 + index * 0.01, 0.15, 0.25, 0.1, -0.2, 0.3, 0.4],
            "follow2_pos": [0.32, -0.15, 0.24, -0.1, 0.2, -0.3, 0.3],
        }
        observation = robot.get_observation(state, views)
        prefix, postfix = runtime._action_prompt(
            observation, "Place the balls into the tube."
        )
        batch = runtime.construct_model_input([observation], [prefix], [postfix])
        for key in (
            "input_ids",
            "pixel_values",
            "image_grid_thw",
            "proprioception",
            "agent_pos_mask",
            "dof_mask",
            "moe_token_types",
        ):
            if torch.is_tensor(batch.get(key)):
                arrays[f"case{index}/{key}"] = batch[key].float().cpu().numpy()
        noise = torch.randn(
            (1, 32, 26), generator=torch.Generator().manual_seed(100 + index)
        ).to(args.device)
        output = runtime._generate_flow_from_model_input(batch, noise)
        action = output["predict_action"]
        if action.shape != (1, 32, 26) or not torch.isfinite(action).all():
            raise AssertionError(f"Invalid actions: {action.shape}")
        arrays[f"case{index}/actions"] = action.float().cpu().numpy()
        observation["robot_state_action_data"].save_action_data(action)
        serialized = robot.get_serialized_actions(
            {
                "predict_action": action,
                "robot_state_action_data": observation["robot_state_action_data"],
            }
        )
        for key, value in serialized.items():
            arrays[f"case{index}/serialized/{key}"] = np.asarray(value)
        print(f"CASE_OK {index}", flush=True)
out = Path(args.output)
out.parent.mkdir(parents=True, exist_ok=True)
for key, value in arrays.items():
    if not np.isfinite(value).all():
        raise AssertionError(f"Non-finite output: {key}")
np.savez(out, **arrays)
report = {
    "cases": args.cases,
    "arrays": len(arrays),
    "reference_repo": args.reference_repo,
    "checkpoint": args.checkpoint_path,
    "device": args.device,
    "finite": True,
}
if args.compare:
    ref = np.load(args.compare)
    if set(ref.files) != set(arrays):
        raise AssertionError("Reference and candidate array keys differ")
    errors = {}
    for key, value in arrays.items():
        np.testing.assert_allclose(value, ref[key], rtol=0, atol=1e-5, err_msg=key)
        errors[key] = float(np.max(np.abs(value - ref[key]))) if value.size else 0.0
    report["max_abs_error"] = max(errors.values())
    report["errors"] = errors
out.with_suffix(".json").write_text(json.dumps(report, indent=2))
print(json.dumps(report), flush=True)
