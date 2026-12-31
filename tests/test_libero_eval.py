import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from wall_x.embodiments.libero import encode


def test_online_delta_uses_new_pose_even_without_replanning():
    path = Path(__file__).resolve().parents[1] / "scripts/eval_libero_oss10.py"
    spec = importlib.util.spec_from_file_location("eval_panda", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _, target = encode(np.zeros(8), [0.4, 0, 0, 0, 0, 0, -1])
    calls = []
    frame = np.zeros((256, 256, 3), np.uint8)
    frame[-1, -1] = [255, 0, 1]
    obs = dict(
        robot0_eef_pos=np.zeros(3),
        robot0_eef_quat=[0, 0, 0, 1],
        robot0_gripper_qpos=[0.01, -0.01],
        agentview_image=frame,
        robot0_eye_in_hand_image=frame,
    )

    def step(command):
        calls.append(command)
        if len(calls) > 10:
            obs["robot0_eef_pos"][0] += 0.01
        return obs, 0, False, {}

    env = SimpleNamespace(
        reset=lambda: None,
        set_init_state=lambda _: obs,
        step=step,
        check_success=lambda: len(calls) >= 12,
    )
    requests = []
    stream = SimpleNamespace(
        write=requests.append,
        flush=lambda: None,
        readline=lambda: module.json.dumps(
            dict(infer_ms=10, targets=[target.tolist()] * 2)
        ),
    )
    trial = module.episode(
        env,
        None,
        "test",
        SimpleNamespace(max_steps=3, suite="libero_goal", replan=2),
        stream,
    )
    assert trial["success"] and trial["steps"] == 2 and len(requests) == 1
    np.testing.assert_allclose(np.array(trial["commands"])[:, 0], [0.4, 0.2])
    image = module.json.loads(requests[0])["images"]["front"]
    assert module.base64.b64decode(image)[:3] == bytes([255, 0, 1])
