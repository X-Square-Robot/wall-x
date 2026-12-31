#!/usr/bin/env python3
"""Evaluate a local WALL-OSS-1.0 Panda policy in a separate LIBERO interpreter."""
import argparse
import base64
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
LIMITS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}


def send(stream, **values):
    stream.write(json.dumps(values, allow_nan=False).encode() + b"\n")
    stream.flush()


def episode(env, initial, instruction, args, stream):
    from wall_x.embodiments.libero import decode, observation

    env.reset()
    obs = env.set_init_state(initial)
    for _ in range(10):
        obs, *_ = env.step([0.0] * 6 + [-1.0])
    actions = []
    times = []
    pending = []
    done = False
    success = False
    for _ in range(args.max_steps or LIMITS[args.suite]):
        now = observation(obs)
        if not pending:
            images = {}
            for key, name in [
                ("front", "agentview_image"),
                ("right_wrist", "robot0_eye_in_hand_image"),
            ]:
                rgb = obs[name][::-1, ::-1]
                if rgb.shape != (256, 256, 3) or rgb.dtype != np.uint8:
                    raise ValueError("Expected 256x256 RGB images")
                images[key] = base64.b64encode(rgb.tobytes()).decode("ascii")
            send(stream, instruction=instruction, images=images, state=now.tolist())
            response = json.loads(stream.readline())
            times.append(response["infer_ms"])
            pending = response["targets"][: args.replan]
        command = decode(now, pending.pop(0))
        if (
            command.shape != (7,)
            or not np.isfinite(command).all()
            or np.abs(command).max() > 1
        ):
            raise ValueError("Invalid OSC command")
        obs, _, done, _ = env.step(command.tolist())
        actions.append(command.tolist())
        success = bool(env.check_success())
        if success or done:
            break
    return dict(
        success=success,
        steps=len(actions),
        end="success" if success else "done" if done else "timeout",
        commands=actions,
        action_min=np.min(actions, axis=0).tolist(),
        action_max=np.max(actions, axis=0).tolist(),
        finite_and_bounded=True,
        infer_ms=times,
    )


def simulate(args, stream):
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()[args.suite](task_order_index=0)
    results = []
    for index in range(suite.n_tasks) if args.all_tasks else [args.task]:
        if index >= suite.n_tasks:
            raise ValueError("Task index outside the selected suite")
        task = suite.get_task(index)
        starts = suite.get_task_init_states(index)
        if not 1 <= args.episodes <= len(starts):
            raise ValueError("Episode count exceeds available initial states")
        env = OffScreenRenderEnv(
            bddl_file_name=suite.get_task_bddl_file_path(index),
            camera_heights=256,
            camera_widths=256,
            control_freq=20,
        )
        try:
            env.seed(args.seed)
            for i in range(args.episodes):
                trial = episode(env, starts[i], task.language, args, stream)
                trial.update(task=task.name, init=i)
                results.append(trial)
                print(task.name, i, trial["steps"], trial["end"], flush=True)
            report = dict(
                suite=args.suite,
                trials=results,
                success_rate=sum(t["success"] for t in results) / len(results),
                seed=args.seed,
                replan=args.replan,
                checkpoint=str(args.checkpoint_path),
                sim_numpy=np.__version__,
                control_hz=20,
                limit=args.max_steps or LIMITS[args.suite],
                instruction_source="benchmark",
            )
            args.report.parent.mkdir(parents=True, exist_ok=True)
            partial = args.report.with_name(args.report.name + ".tmp")
            partial.write_text(json.dumps(report, allow_nan=False))
            partial.replace(args.report)
        finally:
            env.close()


def evaluate(args):
    from wall_x import WallOSSPolicy

    policy = WallOSSPolicy.from_pretrained(
        args.checkpoint_path,
        robot_type="libero_panda",
        device=args.device,
        local_files_only=True,
    )
    # Private inherited socket. No TCP listener, shared Python packages or pickle.
    host, client = socket.socketpair()
    with host, client:
        fd = client.fileno()
        cmd = [
            args.sim_python,
            str(Path(__file__).resolve()),
            *sys.argv[1:],
            "--sim-fd",
            str(fd),
        ]
        with subprocess.Popen(cmd, pass_fds=(fd,)) as process:
            client.close()
            with host.makefile("rwb") as stream:
                try:
                    for i, line in enumerate(stream):
                        request = json.loads(line)
                        images = {
                            k: np.frombuffer(base64.b64decode(v), dtype=np.uint8)
                            .reshape(256, 256, 3)
                            .copy()
                            for k, v in request["images"].items()
                        }
                        start = time.perf_counter()
                        output = policy.predict(
                            request["instruction"],
                            images,
                            request["state"],
                            seed=args.seed + i,
                        )
                        targets = np.asarray(output.actions["right_ee"])
                        if targets.shape != (31, 10) or not np.isfinite(targets).all():
                            raise ValueError("Expected 31 finite right-arm targets")
                        send(
                            stream,
                            targets=targets.tolist(),
                            infer_ms=1000 * (time.perf_counter() - start),
                        )
                finally:
                    host.shutdown(socket.SHUT_WR)
            if process.wait():
                raise RuntimeError("LIBERO simulator exited with an error")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-path", type=Path, required=True)
    parser.add_argument("--sim-python", default=sys.executable)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--suite", choices=LIMITS, default="libero_spatial")
    tasks = parser.add_mutually_exclusive_group()
    tasks.add_argument("--task", type=int, default=0)
    tasks.add_argument("--all-tasks", action="store_true")
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--replan", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--sim-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (
        not 1 <= args.replan <= 31
        or args.task < 0
        or (args.max_steps is not None and args.max_steps <= 0)
    ):
        parser.error("Invalid task, replan interval or episode length")
    if args.sim_fd is not None:
        with (
            socket.socket(fileno=args.sim_fd) as client,
            client.makefile("rwb") as stream,
        ):
            simulate(args, stream)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
