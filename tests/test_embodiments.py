from dataclasses import replace

import pytest

from wall_x.embodiments import get_embodiment, list_embodiments, register_embodiment
from wall_x.robot_types import internal_robot_type


@pytest.mark.parametrize(
    "robot,legacy,identity,dofs",
    [
        ("teletwin_desktop", "desktop", "14574", 20),
        ("quanta_x1_pro", "ex001", "10231", 25),
    ],
)
def test_released(robot, legacy, identity, dofs):
    p = get_embodiment(robot)
    assert p.name in list_embodiments()
    assert get_embodiment(legacy) is get_embodiment(p.name) is p
    assert p.default_robot_id == identity and sum(p.dof_mask) == dofs
    assert p.scope == ("ex_normal", "gripper-G")
    assert internal_robot_type(p.name) == legacy
    with pytest.raises(ValueError, match="exact"):
        p.require_scope("ex_normal", "gripper-H")


def test_extension_is_not_an_implicit_model_fallback(monkeypatch):
    from wall_x.embodiments import registry

    for key in ("_profiles", "_lookup"):
        monkeypatch.setattr(registry, key, getattr(registry, key).copy())
    base = get_embodiment("desktop")
    p = replace(
        base,
        name="example/gripper",
        aliases=("example",),
        views=("front", "right_wrist"),
        dataset_family="example",
        internal_robot_type="example",
    )
    register_embodiment(p)
    assert get_embodiment("example") is p
    with pytest.raises(ValueError):
        register_embodiment(replace(p, name="other/gripper"))
    with pytest.raises(ValueError):
        internal_robot_type("example")
    with pytest.raises(ValueError):
        replace(p, views=("front", "front"))
