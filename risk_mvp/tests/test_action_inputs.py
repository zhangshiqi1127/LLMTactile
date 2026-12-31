"""用临时文件核对请求内容，不调用模型或启动仿真。"""
import json
from unittest.mock import Mock

import numpy as np
import pytest

from risk_mvp.frontend import action_inputs as I
from risk_mvp.frontend.action_inputs import D, H, K, L, W, data


def test_frozen_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "ROOT", tmp_path)
    oid = "ph_apple"
    grams = 1000 * data.catalog()[oid]["mass_kg"]
    photo = dict(name="苹果", grams=grams, mu=0.5)
    attrs = {"材质": "果蔬", **dict.fromkeys(I.censor_s.FLAGS, "否")}
    prediction = dict(grade=3, confidence=0.98)
    L.J.save(tmp_path / "prepare.json", {oid: dict(extent_m=[0.07, 0.065, 0.08], damage_N=[4, 12])})
    L.J.save(tmp_path / "grades5.json", {oid: prediction})
    L.J.save(tmp_path / "attributes.json", {oid: attrs})
    L.J.save(
        tmp_path / "vision.json",
        {name: K.digest(tmp_path / name) for name in ("grades5.json", "attributes.json")},
    )
    L.J.save(tmp_path / "pose.json", dict(selected="hundred_K", sha256="pose"))
    L.J.save(
        tmp_path / "protocol.json",
        dict(
            split=K.digest(data.SPLIT),
            table=K.digest(D.TABLE),
            meshes=K.digest(tmp_path / "prepare.json"),
            vision=K.digest(tmp_path / "vision.json"),
            pose="pose",
            seeds=L.SEEDS,
        ),
    )
    get_views = Mock(return_value=({oid: photo}, {oid: "digest"}, {oid: "original.png"}))
    monkeypatch.setattr(I.oneshot_inputs, "views", get_views)
    cards, hashes, images = I.views([oid])
    assert cards[oid] == dict(
        name="苹果", grams=grams, size_mm_desc=[80, 70, 65], **prediction, attributes=attrs
    )
    assert hashes[oid] == "digest" and images[oid] == "original.png"
    photo["grams"] += 1
    with pytest.raises(ValueError, match="质量"):
        I.views([oid])
    L.J.save(tmp_path / "grades5.json", {oid: dict(grade=4, confidence=0.98)})
    with pytest.raises(ValueError, match="视觉输入"):
        I.views([oid])


@pytest.mark.parametrize("selected", ["hundred_K", "hundred_E"])
def test_matched_observations(tmp_path, monkeypatch, selected):
    monkeypatch.setattr(L, "ROOT", tmp_path)
    L.J.save(tmp_path / "pose.json", dict(selected=selected))
    oid, seed = "h_big_cookie", L.SEEDS["test"]
    item = data.catalog()[oid]
    stand = dict(box=True, posts=[(0.0, 0.0, 0.04, 0.02)])
    monkeypatch.setitem(D.objects.CATALOG, oid, dict(stand=stand))
    box = L.jobs.bounds(stand)
    monkeypatch.setattr(W, "geometry", lambda *args: (np.eye(3) * 0.01, np.array([-0.5, -0.1, 0.25])))
    lays = [dict(layout=i, shift_xy=[0.0, 0.0], yaw_deg=i, threshold_N=1.5) for i in range(L.N)]
    monkeypatch.setattr(data, "layouts", lambda *args: lambda *args: lays)
    obs = [dict(center=[-0.5, -0.1, 0.25], points=[[0.00556, 0, 0]], height=0.01, attempt=0) for _ in lays]
    monkeypatch.setattr(H, "first_observations", lambda *args: obs)
    plans = [{"secret": "old plan"}] * L.N
    measured = W.digest(obs)
    path = L.plan_path(oid, seed)
    ref = dict(
        observed=measured, plans=plans, support_box=box, key=W.digest([oid, seed, lays, measured, plans])
    )
    L.J.save(path, ref)
    _, actual = I.observations(oid, item, None, L.N, seed)
    assert len(actual) == L.N and W.digest(obs) == measured
    card = dict(
        name="大饼干",
        grams=30,
        size_mm_desc=[70, 65, 10],
        grade=2,
        confidence=0.8,
        attributes={"材质": "烘焙或脆片", **dict.fromkeys(I.censor_s.FLAGS, "否")},
    )
    prompt = I.astra_action.prompt(actual[0], card)
    assert "old plan" not in prompt and "threshold_N" not in prompt
    state = json.loads(prompt.splitlines()[-1])
    assert state["points_mm"][0][0] == pytest.approx(5.56)
    if selected == "hundred_K":
        np.testing.assert_allclose(state["support_box_mm"], np.asarray(box) * 1000)
    else:
        assert "support_box_mm" not in state
    for mismatch in (dict(observed="wrong"), dict(support_box=None), dict(key="wrong")):
        L.J.save(path, dict(ref, **mismatch))
        with pytest.raises(ValueError, match="与 L 不一致"):
            I.observations(oid, item, None, L.N, seed)
