"""只用静态数据与替身核对 E 的独立测试，绝不启动训练或仿真。"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
from risk_mvp.frontend import hundred_i as I


@pytest.fixture
def root(monkeypatch, tmp_path):
    monkeypatch.setattr(I, "ROOT", tmp_path)
    monkeypatch.setenv("FRONTEND_HOLDOUT", "1")
    return tmp_path


def test_holdout_only(root, monkeypatch):
    assert I.SHA == "cac266ec9327ac27065fd3981440027bde02c204c80ee58dd1d9be960b3593d9"
    ids = I.targets()
    assert len(ids) == len(set(ids)) == 39 and I.N == 24 and I.SEED == 8002
    assert not set(ids) & set(I.split98.split()["train"])
    assert {"h_egg", "h_big_cookie"} <= set(ids)
    for oid in ["h_small_cookie", "h_ss_webcam", "g_porcelain_coupe", I.split98.BOWL]:
        with pytest.raises(ValueError, match="39"):
            I.inputs(oid)
    monkeypatch.delenv("FRONTEND_HOLDOUT")
    with pytest.raises(ValueError, match="HOLDOUT"):
        I.plan(ids[0])


def test_5090_only(root, monkeypatch):
    monkeypatch.setattr("sys.argv", ["hundred_i", "run"])
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    with pytest.raises(SystemExit, match="5090"):
        I.main()


def dummy_rows(oid):
    return [
        dict(
            object=oid,
            layout=i,
            n_attempts=1,
            first="held",
            final="held",
            attempts=[dict(outcome="held")],
            hold_check=dict(frames=120, hz=60, trace=[{}] * 120, held=(i != 0)),
        )
        for i in range(I.N)
    ]


@pytest.mark.parametrize("oid", ["h_egg", "h_big_cookie"])
def test_measurement_and_k8(root, monkeypatch, oid):
    items = {oid: {"mu": 0.42}}
    monkeypatch.setattr(I, "inputs", lambda name: (items, None))
    monkeypatch.setattr(I.archive, "parent", lambda: None)
    monkeypatch.setattr(I.D.P, "require_5090", lambda: None)
    monkeypatch.setattr(I.H, "threshold_range", lambda o: (8, 20))
    monkeypatch.setattr(I.W, "geometry", lambda *args: (np.eye(3), np.array([-0.5, -0.1333, 0.254])))
    monkeypatch.setattr(
        I.H,
        "load_policy",
        lambda p: NS(
            candidates=lambda obs: [
                (dict(finger_set="pinch", quat=[1, 0, 0, 0], offset=[0, 0.01, 0.111 + i * 0.001]), v)
                for i, v in enumerate([2.0, 1.0, 3.0, 4.0])
            ]
        ),
    )
    monkeypatch.setattr(I.split98, "scene_assets", lambda *args: nullcontext())
    monkeypatch.setattr(I.J.T, "check_scene", Mock())
    check_cube = Mock()
    monkeypatch.setattr(I.J.C, "check_cookie", check_cube)
    old = I.K.read
    monkeypatch.setattr(I.K, "read", lambda p: {} if p.name == "tactile_layout.json" else old(p))

    def runner(o, lays, **kwargs):
        assert kwargs == dict(backend="gpu", hold="sufficient", hold_k=8, damage=False)
        centers = I.W.centers(np.array([-0.5, -0.1333, 0.254]), lays)
        if o == "h_big_cookie":
            np.testing.assert_array_equal(centers[:, :2], np.tile(I.scene.OBJECT_XY, (24, 1)))
        if o == I.D.EGG:
            centers = np.asarray(
                [
                    I.D.egg_stand.poses((*I.scene.OBJECT_XY, I.scene.TABLE_TOP_Z))[1]["pos"]
                    + np.r_[l["shift_xy"], 0.0]
                    for l in lays
                ]
            )
        return NS(sc=NS(scene=Mock()), hull=np.eye(3), centers=centers)

    monkeypatch.setattr(I.H, "SimRunner", runner)
    monkeypatch.setattr(I.hold, "record_hold", nullcontext)

    def read_only(o, fixed, lays, runner, seed):
        assert I.H.MAX_ATTEMPTS == 1 and I.H.hold_forces is I.J.pose_force
        assert seed == 8002 and len(lays) == 24
        assert all(fixed.plan(None)["offset"][2] == pytest.approx(0.112) for _ in lays)
        return dummy_rows(o)

    monkeypatch.setattr(I.hold.F, "_evaluate_object", read_only)
    I.plan(oid)
    I.simulate(oid)
    assert len(I.read(oid)) == 24 and check_cube.call_count == int(oid == "h_big_cookie")
    output = root / oid / "results.json"
    result = I.K.read(output)
    result["k"] = 4
    I.J.save(output, result)
    with pytest.raises(ValueError, match="协议"):
        I.read(oid)


def test_dispatch_resume_and_groups(root, monkeypatch):
    ids = I.targets()
    (root / ids[0]).mkdir()
    (root / ids[0] / "results.json").touch()
    (root / ids[1]).mkdir()
    (root / ids[1] / "plans.json").touch()
    planned, executed = [], []
    monkeypatch.setattr(
        I, "ProcessPoolExecutor", lambda max_workers, mp_context: ThreadPoolExecutor(max_workers)
    )
    monkeypatch.setattr(I.scene, "build", Mock())
    monkeypatch.setattr(I.scene, "build_platform", Mock())

    def plan(oid):
        planned.append(oid)
        return oid

    def simulate(oid):
        executed.append(oid)
        (root / oid).mkdir(exist_ok=True)
        (root / oid / "results.json").touch()

    monkeypatch.setattr(I, "plan", plan)
    monkeypatch.setattr(I, "simulate", simulate)
    I.evaluate(4, 2)
    I.evaluate(4, 2)
    assert sorted(planned) == sorted(ids[2:])
    assert sorted(executed) == sorted(ids[1:])
    assert I.scene.build.call_count == 1
    monkeypatch.setattr(I, "read", dummy_rows)
    I.report()
    summary = I.K.read(root / "metrics.json")
    assert len(summary["objects"]) == 39
    assert [v["n"] for v in summary["groups"].values()] == [936, 264, 672]
    assert summary["groups"]["测试组"]["held"] == 936
    assert summary["groups"]["测试组"]["clear_held"] == 897


def test_reject_incomplete_and_force_module(root):
    oid = I.targets()[0]
    rows = dummy_rows(oid)
    with pytest.raises(ValueError, match="缺失"):
        I.check(rows[:-1], oid)
    rows[0]["attempts"][0]["force_module"] = {}
    with pytest.raises(ValueError, match="ForceBelief"):
        I.check(rows, oid)
    rows[0]["hold_check"]["trace"].pop()
    with pytest.raises(ValueError, match="不全"):
        I.check(rows, oid)


def test_prepare_frozen_inputs_without_genesis(root, monkeypatch):
    import sys
    from pathlib import Path

    source = root / "E"
    source.mkdir()
    cache = root / "D"
    cache.mkdir()
    monkeypatch.setattr(I.archive, "PARENT", source)
    monkeypatch.setattr(I.J, "ROOT", cache)
    monkeypatch.setattr(I.archive.E.X, "verify", Mock())
    monkeypatch.setitem(sys.modules, "genesis", NS(__version__="test"))
    monkeypatch.setattr(I, "inputs", Mock())
    policy = source / "frozen.py"
    policy.write_text("# placeholder")
    sha = I.K.digest(policy)
    monkeypatch.setattr(I.archive, "PARENT_SHA", sha)
    monkeypatch.setattr(I, "SHA", sha)
    I.K.save(source / "pose.json", dict(sha256=sha, round=5, train=I.W.train()))
    for p in ("prepare.json", "protocol.json"):
        (cache / p).write_text("{}")
    I.K.save(
        source / "protocol.json",
        dict(
            engine="test",
            k=8,
            damage=False,
            attempts=1,
            per_seed=24,
            inputs=I.K.digest(cache / "protocol.json"),
            meshes=I.K.digest(cache / "prepare.json"),
            files={"hundred_e_jobs.py": I.K.digest(Path(I.W.__file__))},
        ),
    )
    I.prepare()
    assert [c.args[0] for c in I.inputs.call_args_list] == I.targets()
    assert I.K.read(root / "protocol.json")["objects"] == I.targets()
    policy.write_text("# changed")
    with pytest.raises(ValueError, match="冻结"):
        I.prepare()


def test_only_reuse_unaffected_results(root, monkeypatch):
    new = root / "centered"
    new.mkdir()
    monkeypatch.setattr(I, "ROOT", new)
    ids = ["h_big_cookie", "h_small_cookie", "ph_crisps", "h_egg"]
    stamp = dict(objects=ids, seed=I.SEED, files={"hold.py": "same"})
    for oid in ids:
        (root / oid).mkdir()
        for file in ("plans.json", "results.json"):
            (root / oid / file).touch()
    I.K.save(root / "protocol.json", dict(stamp, files={**stamp["files"], **I.ORIGINAL_FILES}))
    I.reuse_unchanged(stamp)
    assert (new / "h_egg").resolve() == root / "h_egg"
    assert not any((new / oid).exists() for oid in I.split98.CENTERED)
    with pytest.raises(ValueError, match="历史"):
        I.reuse_unchanged(dict(stamp, seed=1))
