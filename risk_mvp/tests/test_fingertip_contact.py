"""不启动仿真，检查百件抓取的接触参数与作用范围。"""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from risk_mvp.frontend import dataset100 as D
from ur7e_xhand_sim.build_assets import FINGERS


class Scene:
    def __init__(self, rigid_options):
        self.options = rigid_options
        self.rigid_solver = Mock(n_geoms=12)
        for kind in ("torsional", "rolling"):
            setter = getattr(self.rigid_solver, "set_geoms_friction_" + kind)
            getter = getattr(self.rigid_solver, "get_geoms_friction_" + kind)
            getter.side_effect = lambda setter=setter: torch.as_tensor(setter.call_args.args[0])


class Base:
    def __init__(self, oid):
        self.E = 2
        self.scene = Scene(rigid_options=SimpleNamespace(noslip_iterations=5))
        self.obj, self.robot = Mock(), Mock()
        links = {
            name: SimpleNamespace(geoms=[SimpleNamespace(idx=i)])
            for i, name in enumerate(FINGERS.values(), 2)
        }
        for name, link in links.items():
            link.name = name
            link.set_friction = Mock()
        self.robot.links = [
            *links.values(),
            SimpleNamespace(name="right_hand_link", set_friction=Mock()),
            SimpleNamespace(name="wrist_3_link", set_friction=Mock()),
        ]
        self.robot.get_link.side_effect = links.__getitem__


@pytest.mark.parametrize("enabled", [False, True])
def test_finger_contact(enabled):
    original = Scene.__init__
    cls = D.fingertip_scene_class(
        Base, SimpleNamespace(Scene=Scene), D.catalog(), angular=enabled, match_hand_to_object=True
    )
    sim = cls(D.EGG)
    assert Scene.__init__ is original
    options = sim.scene.options
    assert options.enable_torsional_friction is enabled
    assert options.enable_rolling_friction is enabled
    assert options.noslip_iterations == 5
    solver = sim.scene.rigid_solver
    tips = np.zeros(12)
    tips[2:7] = int(enabled)
    for mu in (0.28, 0.174, 2.037):
        sim.set_friction([mu, mu])
        for body in (sim.robot, sim.obj):
            body.set_friction.assert_called_with(mu)
            body.set_friction_ratio.assert_not_called()
    for key, value in [("torsional", 0.005), ("rolling", 0.0001)]:
        setter = getattr(solver, "set_geoms_friction_" + key)
        setter.assert_called_once()
        np.testing.assert_allclose(setter.call_args.args[0], tips * value)
    with pytest.raises(ValueError, match="共用"):
        sim.set_friction([0.2, 0.9])


def test_scheme_a_defaults():
    items = D.catalog()
    cls = D.fingertip_scene_class(Base, SimpleNamespace(Scene=Scene), items)
    sim = cls(D.EGG)
    assert sim.scene.options.enable_torsional_friction is False
    assert sim.scene.options.enable_rolling_friction is False
    for kind in ("torsional", "rolling"):
        setter = getattr(sim.scene.rigid_solver, "set_geoms_friction_" + kind)
        np.testing.assert_array_equal(setter.call_args.args[0], np.zeros(12))
    for entry in items.values():
        mu = entry["mu"]
        sim.set_friction([mu, mu])
        sim.obj.set_friction.assert_called_with(mu)
    for link in sim.robot.links[:-1]:
        link.set_friction.assert_called_once_with(1.0)
    sim.robot.links[-1].set_friction.assert_not_called()
    sim.robot.set_friction.assert_not_called()
    sim.robot.set_friction_ratio.assert_not_called()
    sim.obj.set_friction_ratio.assert_not_called()
