"""百件离线测试，只检查资产、划分、首抓记录、接口和调度。"""
from types import SimpleNamespace
from pathlib import Path
import csv

import numpy as np
import pytest

from risk_mvp.frontend import hundred as X, dataset100 as D

K = X.K


def test_split():
    items = D.catalog()
    tr, te = D.split().values()
    assert len(tr) == 70 and len(te) == 30 and set(tr).isdisjoint(te)
    assert sum(items[o]["previous"] for o in tr) == 52
    assert sum(e["model"] == "fem" for e in items.values()) == 31
    assert sum(e["source"] == "phone" for e in items.values()) == 60
    assert all(o in te for o in items if o.startswith(("h_soapbox", "h_clear_water_bottle_")))
    assert D.EGG in te and "ds_056_tennis_ball" in tr and "h_soft_cup" in tr
    assert set(K.read(X.P.GRADES)) == {o for o, e in items.items() if e["previous"]}


def test_catalog_update_rejects_old_mesh_cache():
    assert "h_sq_pomegranate" in D.split()["train"]
    assert "h_ycb_foam_brick" not in D.catalog()
    with pytest.raises(ValueError, match="资产缺失"):
        D.prepared(Path("tmp-hundred-results/hundred_review"))


def test_guard(monkeypatch):
    monkeypatch.setattr(X.torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="5090"):
        X.run_one("pose", "best_8", "train")
    monkeypatch.setattr(D.P, "require_5090", lambda: "fake")
    monkeypatch.delenv("FRONTEND_HOLDOUT", raising=False)
    with pytest.raises(ValueError, match="正式评价"):
        X.run_one("pose", "best_8", "test")
    with pytest.raises(ValueError, match="训练物体"):
        X.run_one("dev", "best_8", "train", dev_seed=100, limit=[D.EGG])


def test_egg_asset_and_layouts(tmp_path):
    items = D.catalog()
    result = D.convert(tmp_path, D.EGG, items[D.EGG])
    assert result["extent_mm"] == pytest.approx([43, 43, 50], abs=0.01)

    def base(*args):
        return [dict(yaw_deg=y, mu=0.5, shift_xy=[0.01, 0.01]) for y in (0.0, 90.0, 180.0)]

    draw = D.layouts(base, items)
    for row in draw(D.EGG, 3, 0):
        assert row["mu"] == items[D.EGG]["mu"]
        _, pose = D.egg_stand.poses(yaw_deg=row["yaw_deg"])
        assert np.allclose(np.array(D.egg_stand.EGG_CENTER[:2]) + row["shift_xy"], pose["pos"][:2])
    assert draw("ph_apple", 1, 0)[0]["shift_xy"] == [0.01, 0.01]


def test_fixture_insert(monkeypatch):
    class Mesh(SimpleNamespace):
        pass

    class Scene:
        counter = 0

        def add_entity(self, morph, **kw):
            self.counter += 1
            return SimpleNamespace(link_start=self.counter - 1, link_end=self.counter, morph=morph)

    class Base:
        def __init__(self, oid):
            scene = Scene()
            self.table = scene.add_entity("table")
            self.robot = scene.add_entity("robot")
            self.obj = scene.add_entity(Mesh())
            self.table_links = (0, 1)

    gs = SimpleNamespace(
        Scene=Scene, morphs=SimpleNamespace(Mesh=Mesh), materials=SimpleNamespace(Rigid=dict)
    )
    a = D.egg_scene_class(Base, gs)(D.EGG)
    assert a.fixture.morph.fixed and not a.fixture.morph.convexify
    assert a.table_links == (0, 2) and a.robot.link_start == 2
    assert np.allclose(a.obj.morph.pos, a.center0)
    assert Base("cup").robot.link_start == 1


def test_batches(monkeypatch, tmp_path):
    monkeypatch.setattr(X, "ROOT", tmp_path)
    for fn in ("check_assets", "verify_pose", "verify_force"):
        monkeypatch.setattr(X, fn, lambda: None)
    monkeypatch.setattr(X, "report", lambda *args: None)
    calls = []

    def fake(cmd, env, **kw):
        g, m, s = cmd[-3:]
        assert (s == "test") == ("FRONTEND_HOLDOUT" in env)
        target = tmp_path / g / (m if g == "data" else m + "_" + s)
        (target / "results.json").write_text("{}")
        calls.append((g, m, s))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(X.subprocess, "run", fake)

    def finished(group):
        (tmp_path / group / "summary.txt").touch()

    monkeypatch.setattr(X, "report", finished)
    with pytest.raises(ValueError, match="full"):
        X.series("pose")
    for _ in range(2):
        X.series("data")
        X.primary()
    assert calls[8:] == [
        ("eval", "full", "test"),
        ("eval", "full", "train"),
        ("pose", "best_8", "test"),
        ("pose", "best_8", "train"),
    ]
    assert len(set(calls)) == len(calls) == 12
    assert all(s == "train" for g, m, s in calls if g == "data")


def test_paired_reports(monkeypatch, tmp_path):
    monkeypatch.setattr(X, "ROOT", tmp_path)
    monkeypatch.setattr(X, "verify_force", lambda: None)
    monkeypatch.setattr(X, "verify_pose", lambda: None)
    monkeypatch.setattr(X, "FROZEN", Path(X.__file__))
    items = D.catalog()
    props = {
        o: dict(mass_kg=v["mass_kg"], safe_force_N=[4.0, 4.0], sigma_log=0.5) for o, v in items.items()
    }
    K.save(tmp_path / "translator.json", props)
    for g, methods in [("eval", ["full"]), ("pose", ["best_8"])]:
        for s, ids in D.split().items():
            for m in methods:
                dest = X.run_path(g, m, s)
                dest.mkdir(parents=True)
                rows = []
                for o in ids:
                    att = dict(plan={"id": o})
                    if g == "eval":
                        fm = dict(
                            slip_tightens=0,
                            q_hi_N=X.R.with_margin([4.0, 4.0], 0.5, 0.2),
                            mode="moduleB_fb_q",
                        )
                        fm["need_N"] = 1
                        att.update(threshold_N=2.0, force_module=fm)
                    for i in range(24):
                        v = "held" if i else "lost_lift"
                        rows.append(
                            dict(
                                object=o,
                                layout=i,
                                yaw_deg=i,
                                mu=0.6,
                                mass_factor=1.0,
                                n_attempts=1,
                                first=v,
                                final=v,
                                attempts=[att],
                            )
                        )
                data = dict(
                    records=rows,
                    seed=X.SEEDS[s],
                    damage=g == "eval",
                    hold_k=8,
                    policy_md5=X.H.file_md5(X.FROZEN),
                    astra_props={o: props[o] for o in ids},
                )
                K.save(dest / "results.json", data)
        X.report(g)
        if g == "eval":
            X.main_report()
        with (tmp_path / g / "metrics.csv").open(encoding="utf-8-sig") as f:
            rates = {r["group"]: r for r in csv.DictReader(f)}
        assert rates["all"]["held"] == "2300" and rates["test"]["n"] == "720"
    rows[0]["yaw_deg"] += 5
    K.save(dest / "results.json", data)
    with pytest.raises(ValueError, match="配对"):
        X.report("pose")


def test_new_judgments_only(monkeypatch, tmp_path):
    import json

    monkeypatch.setattr(X, "ROOT", tmp_path / "run")
    monkeypatch.setattr(X, "check_assets", lambda: None)
    monkeypatch.setattr(X.O, "preflight", lambda *args, **kw: None)
    monkeypatch.setattr(X.O, "codex_flags", lambda *args: set())
    photos = X.ROOT / "photos"
    photos.mkdir(parents=True)
    hashes = {}
    for o, e in D.catalog().items():
        if not e["previous"]:
            p = photos / f"{o}.png"
            p.write_bytes(o.encode())
            hashes[o] = K.digest(p)
    K.save(X.ROOT / "render.json", hashes)
    calls = []

    def reply(codex, flags, path, prompt, schema, *args, **kw):
        calls.append(path.stem)
        assert path.stem in hashes
        if schema == X.O.SCHEMA:
            return '{"grade":3,"confidence":0.8}'
        return json.dumps({"材质": "纸或纸板", **{f: "未知" for f in X.S.FLAGS}})

    monkeypatch.setattr(X.O, "ask_json", reply)
    X.ask()
    X.ask()
    assert len(calls) == 96 and all(calls.count(o) == 2 for o in hashes)
    assert len(K.read(X.ROOT / "grades5.json")) == len(K.read(X.ROOT / "attributes.json")) == 100


def test_train_scope_and_first_attempt(monkeypatch, tmp_path):
    import contextlib

    monkeypatch.setattr(X, "ROOT", tmp_path)
    monkeypatch.setattr(X, "WORK", Path(X.K.agent_O02.__file__))
    monkeypatch.setattr(X.P, "require_5090", lambda: "fake")
    monkeypatch.setattr(D, "scene_assets", lambda *args: contextlib.nullcontext())
    monkeypatch.setattr(X.H, "SPLITS", dict(X.H.SPLITS))
    monkeypatch.setattr(X.H, "hold_forces", X.H.hold_forces)
    oid = D.split()["train"][0]

    def fake_run(a):
        assert a.seed == 100 and a.split == "train" and a.layouts == 2
        assert X.H.MAX_ATTEMPTS == 1 and X.H.hold_forces is X.pose_force
        picker = X.H.load_policy(a.policy)
        assert picker.pick_mode == "best"
        picker.log.extend([{"index": 0, "needs": [1] * 4}] * 2)
        out = Path(a.out)
        out.mkdir(parents=True)
        rows = [
            dict(object=oid, layout=i, first="held", final="held", n_attempts=1, attempts=[{}])
            for i in range(2)
        ]
        K.save(
            out / "results.json",
            dict(seed=a.seed, damage=a.damage, policy_md5=X.H.file_md5(a.policy), records=rows),
        )

    monkeypatch.setattr(X.eval_stages, "cmd_run", fake_run)
    assert len(X.run_one("dev", "best_8", "train", dev_seed=100, limit=[oid], count=2)) == 2


@pytest.mark.parametrize(
    "group,method",
    [
        ("data", "L0.25"),
        ("pose", "best_8"),
        ("eval", "full"),
    ],
)
def test_routes(monkeypatch, tmp_path, group, method):
    import contextlib

    monkeypatch.setattr(X, "ROOT", tmp_path)
    monkeypatch.setattr(X, "FROZEN", Path(X.K.agent_O02.__file__))
    monkeypatch.setattr(X.P, "require_5090", lambda: "fake")
    monkeypatch.setattr(X, "verify_pose", lambda: None)
    monkeypatch.setattr(X, "verify_force", lambda: None)
    monkeypatch.setattr(D, "scene_assets", lambda *args: contextlib.nullcontext())
    monkeypatch.setattr(X.H, "SPLITS", dict(X.H.SPLITS))
    monkeypatch.setattr(X.H, "hold_forces", X.H.hold_forces)
    monkeypatch.setattr(X.H, "HOLD_MODES", (*X.H.HOLD_MODES, "moduleB_fb_q"))
    monkeypatch.setattr(X.FB, "FBLoop", X.FB.FBLoop)
    monkeypatch.setattr(X.C, "install_sustained", lambda: None)
    levels = []
    monkeypatch.setattr(X.C, "install_fixed", levels.append)
    K.save(tmp_path / "need.json", {})
    split = "train" if group == "data" else "test"
    monkeypatch.setenv("FRONTEND_HOLDOUT", "1")

    def fake_run(a):
        assert a.split == split and a.seed == (102 if group == "data" else 8001)
        assert a.damage == (group != "pose") and X.H.MAX_ATTEMPTS == 1
        assert (a.hold == "moduleB_fb_q") == (group == "eval")
        picker = X.H.load_policy(a.policy)
        assert picker.pick_mode == "best"
        out = Path(a.out)
        out.mkdir(parents=True)
        rows = []
        for o in D.split()[split]:
            for i in range(24):
                att = {"threshold_N": 3} if a.damage else {}
                rows.append(
                    dict(object=o, layout=i, first="held", final="held", n_attempts=1, attempts=[att])
                )
                picker.log.append(dict(index=0, needs=[1] * 4))
        K.save(
            out / "results.json",
            dict(seed=a.seed, damage=a.damage, policy_md5=X.H.file_md5(a.policy), records=rows),
        )

    monkeypatch.setattr(X.eval_stages, "cmd_run", fake_run)
    X.run_one(group, method, split)
    assert levels == {"L0.25": [0.25]}.get(method, [])


@pytest.mark.parametrize(
    "group,method",
    [
        ("eval", "fixed2"),
        ("eval", "single_fb"),
        ("eval", "alloc_q10"),
        ("pose", "first_8"),
        ("pose", "random_8"),
        ("pose", "best_2"),
        ("dev", "best_4"),
    ],
)
def test_disabled_comparisons(monkeypatch, group, method):
    monkeypatch.setattr(X.P, "require_5090", lambda: "fake")
    with pytest.raises(ValueError, match="best_8"):
        X.run_one(group, method, "train")


def test_resume_strawberry_only(monkeypatch, tmp_path, archived_hundred):
    from contextlib import nullcontext

    archive = Path("tmp-hundred-results/hundred_review")
    import json, subprocess
    old = json.loads(subprocess.check_output(["git", "show", f"a4a3d1dd:{archive}/assets_input.json"]))
    K.save(tmp_path / "assets_input.json", old)
    rows = json.loads(subprocess.check_output(["git", "show", f"a4a3d1dd:{archive}/prepare.json"]))
    assert [o for o, r in rows.items() if not r["stable"]] == [K.BERRY]
    K.save(tmp_path / "prepare.json", rows)
    monkeypatch.setattr(X.P, "require_5090", lambda: "fake")
    monkeypatch.setattr(D, "scene_assets", lambda *args: nullcontext())
    path = tmp_path / "standin.obj"
    path.touch()
    monkeypatch.setattr(D.objects, "mesh_path", lambda o: path)
    monkeypatch.setattr(D.objects, "load", lambda o: dict(extent_m=[0.04, 0.032, 0.033]))
    real = K.digest

    def digest(p):
        return rows[K.BERRY]["mesh"] if p == path else real(p)

    monkeypatch.setattr(K, "digest", digest)
    for r in rows.values():
        r["mesh"] = rows[K.BERRY]["mesh"]
    K.save(tmp_path / "prepare.json", rows)
    calls = []

    def convert(root, o, e, rot=None):
        assert o == K.BERRY
        calls.append(rot)
        return dict(size_ok=True)

    monkeypatch.setattr(D, "convert", convert)
    monkeypatch.setattr(D.phone15, "settle", lambda o: dict(_R=np.eye(3), stable=len(calls) == 2))
    D.prepare(tmp_path)
    assert len(calls) == 2 and calls[0] is None
    assert K.read(tmp_path / "assets_input_before_berry.json") == old
    assert K.read(tmp_path / "prepare.json")[K.BERRY]["stable"]


def test_resume_real_prepare_protocol(tmp_path, monkeypatch, archived_hundred):
    saved = Path("tmp-hundred-results/hundred_review")
    import subprocess

    for name in ("prepare.json", "protocol.json"):
        blob = subprocess.check_output(["git", "show", f"99dbc83b:{saved/name}"])
        (tmp_path / name).write_bytes(blob)
    monkeypatch.setattr(X, "ROOT", tmp_path)
    monkeypatch.setattr(D, "prepared", lambda root: None)
    X.check_assets()
    X.check_assets()
    assert K.read(tmp_path / "protocol.json")["dev"] == [100, 101]
    assert (tmp_path / "protocol_before_render.json").is_file()
    monkeypatch.setattr(X, "DEV", (100, 102))
    with pytest.raises(ValueError, match="变化"):
        X.check_assets()
