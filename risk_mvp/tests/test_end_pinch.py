"""仅核对静态坐标与接触几何，不读取测试集的抓取结果。"""
from contextlib import nullcontext
from itertools import product
from unittest.mock import Mock

import numpy as np
import pytest

from risk_mvp.frontend import api, dataset99, harness, kin
from risk_mvp.frontend.policies import end_pinch as E


def plate(yaw, length=0.070, width=0.038, z=0.253):
    xyz = np.array(list(product([-0.5, 0.5], repeat=3))) * [length, width, 0.006]
    return dict(points=xyz @ api.yaw_mat(yaw).T, center=np.array([0.0, 0.0, z]), height=0.006)


@pytest.mark.parametrize("yaw", [0, 37, 90, 133])
def test_axis(yaw):
    frame, c, size = E.footprint(plate(yaw))
    assert abs(frame[:, 0] @ api.yaw_mat(yaw)[:, 0]) > 0.999
    np.testing.assert_allclose(size, [0.070, 0.038, 0.006], atol=1e-6)


def test_normal_object_and_scene_scope(monkeypatch):
    base = Mock()
    monkeypatch.setattr(harness, "load_policy", lambda path: base)
    monkeypatch.setattr(dataset99.D, "scene_assets", lambda *args: nullcontext())
    with dataset99.scene_assets(None, {}):
        policy = harness.load_policy("frozen.py")
        assert isinstance(policy, E.EndPinchPolicy)
        assert policy.candidates(plate(40, z=0.203)) is base.candidates.return_value
        assert policy.candidates(plate(40, width=0.069)) is base.candidates.return_value
    assert harness.load_policy("frozen.py") is base


def test_support_block():
    hand = Mock()
    hand.body_points.return_value = {"tip": np.array([[0.01, 0.0, 0.01]])}
    probe = E.SupportCheck(
        hand, dict(offset=np.zeros(3), quat=[1, 0, 0, 0]), dict(center=np.zeros(3)), np.zeros(3), 0.05
    )
    probe.body_points(None)
    assert probe.blocked


@pytest.mark.parametrize("yaw", [0, 37, 90, 133])
def test_opposite_end_contacts(yaw):
    hand = kin.model()
    if not all((hand.mesh_dir / f).exists() for f, _ in hand.collision.values()):
        pytest.skip("需要 XHand 碰撞网格")
    obs = plate(yaw)
    base = Mock()
    options = E.candidates(obs, base, 0.2, (0.0, 0.0), 0.05)
    base.candidates.assert_not_called()
    assert len(options) == 8
    plan, score = min(options, key=lambda x: x[1])
    assert np.isfinite(score) and api.validate(plan)[1] is None
    check = E.SupportCheck(hand, plan, obs, np.array([0.0, 0.0, 0.225]), 0.05)
    r = kin.check(obs, plan, hand=check, table_z=0.2)
    assert not check.blocked and r["predicted"] == "ok"
    assert set(r["touch"]) == {"thumb", "index"}
    x = sorted((np.array(v["point"]) - obs["center"]) @ api.yaw_mat(yaw)[:, 0] for v in r["touch"].values())
    assert x[0] < -0.031 and x[1] > 0.031
