"""hundred-D 离线检查。仅使用临时文件、接口替身及已归档输入，不运行抓取和训练。"""
import json
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from risk_mvp.frontend import gentle99 as X
from risk_mvp.frontend import gentle99_jobs as J

K = X.K


@pytest.fixture
def root(tmp_path, monkeypatch):
    for mod in (X, J):
        monkeypatch.setattr(mod, "ROOT", tmp_path)
        monkeypatch.setattr(mod, "FROZEN", tmp_path / "frozen.py")
        monkeypatch.setattr(mod, "WORK", tmp_path / "pose_dev" / "policy.py")
    X.WORK.parent.mkdir()
    X.WORK.write_text("# training stub")
    X.FROZEN.write_text("# test stub")
    K.save(tmp_path / "pose.json", dict(md5=J.H.file_md5(X.FROZEN), sha256=K.digest(X.FROZEN)))
    return tmp_path


def test_inputs_and_seeds(root):
    p = X.recipe()
    assert p == json.loads(json.dumps(p))
    split = X.G.split()
    assert len(split["train"]) == 60 and len(split["test"]) == 39
    assert X.NEW in split["train"] and X.B.EXCLUDED not in X.catalog()
    for name in [*X.INPUTS, "prepare.json", "features.json"]:
        assert set(X.catalog()) - set(K.read(X.OLD / name)) == {X.NEW}
    assert len({*J.DEV, J.COLLECT, *J.SEEDS.values()}) == 5
    assert not set(J.SEEDS.values()) & set(X.A.SEEDS.values())
    assert len(J.pending("data", split["train"], [J.COLLECT], X.FROZEN, 8)) == 60


def test_5090_only(monkeypatch):
    monkeypatch.setattr(X.torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="5090"):
        X.D.P.require_5090()


def test_isolation(root, monkeypatch):
    X.FROZEN.unlink()
    (root / "pose.json").unlink()
    monkeypatch.setattr(J, "parallel", Mock(side_effect=AssertionError))
    for o in [*X.G.split()["test"], X.B.EXCLUDED]:
        with pytest.raises(ValueError, match="训练"):
            X.dev([o], 4)
    with pytest.raises(ValueError, match="反馈"):
        X.freeze(4)
    monkeypatch.setattr(X.D.P, "require_5090", lambda: None)
    monkeypatch.setattr(J, "execute", Mock(side_effect=AssertionError))
    monkeypatch.delenv("FRONTEND_HOLDOUT", raising=False)
    for stage, seed in [("dev", X.DEV[0]), ("data", J.COLLECT), ("eval", J.SEEDS["test"])]:
        with pytest.raises(ValueError):
            J.job(stage, "h_big_cookie", seed, X.WORK, ["L1"] if stage == "data" else [])
    monkeypatch.setenv("FRONTEND_HOLDOUT", "1")
    with pytest.raises(ValueError):
        J.job("eval", X.B.EXCLUDED, J.SEEDS["test"], X.WORK, [])


def test_single_pose_for_all_levels(monkeypatch):
    monkeypatch.setattr(J.H, "MAX_ATTEMPTS", 1)
    n = 3
    lays = [dict(layout=i, yaw_deg=30 * i, mass_factor=0.9, mu=0.31, threshold_N=10 + i) for i in range(n)]
    calls = []

    def mock_run(plans):
        calls.append(plans)
        assert len(plans) == 8 * n
        return {
            i: dict(
                lift_m=0.05,
                hold_contact_frac={"thumb": 1, "index": 1},
                pre_touch=False,
                first_loss=(None, None),
                forces_used=p["forces"],
                threshold_N=10 + i % n,
                broke=False,
                max_finger_N=p["forces"],
            )
            for i, p in plans.items()
        }

    runner = NS(centers=np.zeros((n * 8, 3)), hull=np.eye(3), run=mock_run)
    picker = Mock()
    picker.plan.return_value = dict(finger_set="tripod", offset=[0.1, 0.02, 0.13], quat=[1, 0, 0, 0])
    rows = J.batch_rows("demo", picker, lays, runner, J.COLLECT, list(K.LEVELS))
    assert len(calls) == 1 and picker.plan.call_count == n
    ref = rows["L1"]
    for key, force in K.LEVELS.items():
        X.A.check_match(ref, rows[key])
        for r in rows[key]:
            assert r["attempts"][0]["forces_used"] == dict(thumb=force, index=force / 2, middle=force / 2)
            assert r["n_attempts"] == 1
    assert J.pose_force({"thumb": 2, "index": 2}, "pinch", 0.1, 0.2, 8) == J.pose_force(
        {"thumb": 2, "index": 2}, "pinch", 0.1, 1.0, 8
    )


def test_visual_reuse(root, monkeypatch):
    monkeypatch.setattr(X, "verify", lambda: None)
    (root / "pomegranate.png").write_bytes(b"mock")
    monkeypatch.setattr(X.A.O.Image, "open", lambda p: None)
    monkeypatch.setattr(X.A.O, "check_views", lambda o, i: None)
    monkeypatch.setattr(X.A.O, "codex_flags", lambda _: set())
    attr = K.read(X.OLD / "attributes.json")["ph_apple"]

    def answer(codex, flags, image, prompt, schema, *args, **kw):
        assert "石榴" in prompt and "333.322" in prompt
        return json.dumps({"grade": 2, "confidence": 0.8} if schema == X.A.O.SCHEMA else attr)

    ask = Mock(side_effect=answer)
    monkeypatch.setattr(X.A.O, "ask_json", ask)
    X.vision()
    X.vision()
    assert ask.call_count == 2
    for name in X.INPUTS:
        old = K.read(X.OLD / name)
        new = K.read(root / name)
        assert set(new) == set(X.catalog()) and all(new[o] == old[o] for o in new if o != X.NEW)


def test_resume_chunks(root, monkeypatch):
    oid = X.G.split()["train"][0]
    monkeypatch.setattr(J, "check_part", Mock())
    folder = J.folder("data", X.FROZEN, J.COLLECT, oid)
    for k in ("L1", "L2"):
        J.save(folder / k / "results.json", {})
    jobs = J.pending("data", [oid], [J.COLLECT], X.FROZEN, 4)
    assert len(jobs) == 2
    assert set(sum((t[-1] for t in jobs), [])) == set(K.LEVELS) - {"L1", "L2"}


def test_aggregate_train_and_eval(root, monkeypatch):
    # 走真实分组、八档合并、训练输入及 Full 汇总。仅以模拟记录代替 GPU 输出。
    items = X.catalog()
    ids = X.G.split()
    fake = {
        o: dict(mass_kg=e["mass_kg"], safe_force_N=[10.0, 10.0], sigma_log=0.2) for o, e in items.items()
    }
    K.save(root / "translator.json", fake)
    K.save(root / "prepare.json", {o: dict(extent_m=[0.05, 0.05, 0.05]) for o in items})
    for name in X.INPUTS:
        old = K.read(X.OLD / name)
        K.save(root / name, {o: old.get(o, old["ph_apple"]) for o in items})
    K.save(root / "training.json", dict(samples=100, objects=ids["train"]))
    K.save(root / "need.json", dict(k={"2": 2.0, "3": 3.0}))
    K.save(
        root / "force.json",
        {k: K.digest(root / k) for k in ["pose.json", "need.json", "translator.json", *X.INPUTS]},
    )
    cap = X.A.R.with_margin([10.0, 10.0], 0.2, X.A.FB.Q_CAP)
    for o, e in items.items():
        for stage in ["data", "eval"] if o in ids["train"] else ["eval"]:
            seed = J.COLLECT if stage == "data" else J.SEEDS["train" if o in ids["train"] else "test"]
            for key in K.LEVELS if stage == "data" else [None]:
                path = J.folder(stage, X.FROZEN, seed, o)
                if key:
                    path = path / key
                else:
                    path.mkdir(parents=True, exist_ok=True)
                    (path / "signals.npz").touch()
                att = dict(
                    outcome="held",
                    threshold_N=10.0,
                    forces_used={"thumb": K.LEVELS.get(key, 1.0)},
                    plan={"press": ["thumb", "index"]},
                    max_finger_N={"thumb": 1.0},
                )
                if not key:
                    need = X.A.N.need_N(2.0, e["mass_kg"])
                    att["force_module"] = dict(
                        mode="moduleB_fb_q", slip_tightens=0, need_N=need, q_lo_N=min(need, cap), q_hi_N=cap
                    )
                rows = [
                    dict(
                        object=o,
                        layout=i,
                        mu=round(e["mu"], 3),
                        yaw_deg=0,
                        mass_factor=1.0,
                        n_attempts=1,
                        attempts=[att],
                        first="held",
                        final="held",
                        mean_hold_N=1.0,
                    )
                    for i in range(J.N)
                ]
                J.save(
                    path / "results.json",
                    dict(
                        seed=seed,
                        hold=J.HOLDS[stage],
                        damage=True,
                        records=rows,
                        policy_md5=J.H.file_md5(X.FROZEN),
                        picks=[{"needs": [1, 2, 3, 4]}] * J.N,
                        force=K.digest(root / "force.json"),
                        astra=fake[o],
                    ),
                )
    queue = Mock()
    monkeypatch.setattr(J, "parallel", queue)
    X.collect(4, 8)
    with X.current():
        grades, info, semantics, inst = X.A.training_inputs()
        assert len(inst) == 1440 and {o for o, i in inst} == set(ids["train"])
        assert all(len(t["grasps"]) == 8 for t in inst.values())
        assert len(info) == len(grades) == len(semantics["values"]) == 99
    monkeypatch.setenv("FRONTEND_HOLDOUT", "0")
    X.evaluate(4)
    assert all(not c.args[0] for c in queue.call_args_list)
    m = K.read(root / "eval/groups.json")
    assert [m[k]["n"] for k in ("train", "test", "all", "old_train", "other_test")] == [
        1440,
        936,
        2376,
        264,
        672,
    ]
    assert "2376" in (root / "summary.md").read_text()


def test_signal_units(root):
    traces = {
        i: dict(
            fn=np.array([[100.0, 100.0], [2.0, 4.0]]),
            ft=np.ones((2, 2)),
            has=np.ones((2, 2), bool),
            phase=np.array(["lift", "hold"]),
            fingers=["thumb", "index"],
            rel_pos=np.zeros((2, 3)),
            rel_R=np.zeros((2, 3, 3)),
        )
        for i in range(J.N)
    }
    rows = [dict(object="any", layout=i, final="held") for i in range(J.N)]
    J.save_signals(root, NS(traces=traces), rows)
    assert all(r["mean_hold_N"] == 3 for r in rows)
    with np.load(root / "signals.npz") as z:
        assert len(z["layout"]) == 24


def test_prepare_and_resume(root, monkeypatch):
    from contextlib import nullcontext
    from pathlib import Path

    # 模拟旧缓存和一个缺失资产，确认只构建石榴和两件新支座。
    source = root / "hundred"
    monkeypatch.setattr(X.D, "OUT", source)
    old = K.read(X.OLD / "prepare.json")
    ids = X.catalog()
    for o in ids:
        if o != X.NEW:
            mesh = source / "assets" / o / "fake.obj"
            mesh.parent.mkdir(parents=True)
            mesh.write_text(old[o]["mesh"])
    monkeypatch.setattr(X.D, "mesh_path", lambda d, o: d / "assets" / o / "fake.obj")
    sha = K.digest
    entry = next(
        r for r in K.read(X.D.TABLE.parent / "manifest.json")["objects"] if r["id"] == "sq_pomegranate"
    )

    def digest(path):
        if str(path) == ids[X.NEW]["glb"]:
            return entry["files"]["visual.glb"]
        if Path(path).name == "fake.obj":
            return Path(path).read_text()
        return sha(path)

    def build(target):
        assert list(X.D.catalog()) == [X.NEW]
        mesh = X.D.mesh_path(target, X.NEW)
        mesh.parent.mkdir(parents=True)
        mesh.write_text("new")
        K.save(target / "prepare.json", {X.NEW: dict(mesh="new", extent_m=[0.08] * 3)})

    monkeypatch.setattr(K, "digest", digest)
    builder = Mock(side_effect=build)
    monkeypatch.setattr(X.D, "prepare", builder)
    monkeypatch.setattr(X.G, "scene_assets", lambda *args: nullcontext())
    settle = Mock(side_effect=lambda o: dict(stable=True, _R=[]))
    monkeypatch.setattr(X.D.phone15, "settle", settle)
    X.prepare()
    X.prepare()
    assert builder.call_count == 1
    assert [c.args[0] for c in settle.call_args_list] == ["ds_new_14", "ds_bread_sesame_ring"]
    assert set(K.read(root / "prepare.json")) == set(ids)


def test_resume_freeze(root, monkeypatch):
    (root / "pose.json").unlink()
    X.FROZEN.write_bytes(X.WORK.read_bytes())
    K.save(X.WORK.parent / ("a" * 64 + ".json"), {"first": {}})
    ids = X.G.split()["train"]
    snapshot = root / "dev" / K.digest(X.WORK) / "policy.py"
    for oid in ids:
        for seed in X.DEV:
            J.save(snapshot.parent / str(seed) / oid / "results.json", {})
    monkeypatch.setattr(J, "check_part", lambda *args: [dict(first="held")] * 24)

    def no_more(tasks, jobs):
        assert tasks == []

    monkeypatch.setattr(J, "parallel", no_more)
    X.freeze(4)
    X.freeze(4)
    assert K.read(root / "pose.json")["dev_held"] == [1440, 1440]
    with pytest.raises(ValueError, match="冻结"):
        X.dev(ids, 4)
