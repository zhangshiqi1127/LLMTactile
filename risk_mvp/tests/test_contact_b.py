"""只用模拟文件、旧记录和接口替身核对复用、分批与评分。"""
import csv
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from risk_mvp.frontend import contact_b as B


@pytest.fixture
def paths(tmp_path, monkeypatch):
    monkeypatch.setattr(B.C, "OUT", tmp_path / "local_A")
    monkeypatch.setattr(B, "ARCHIVE", tmp_path / "archive_A")
    monkeypatch.setattr(B, "OUT", tmp_path / "B")
    return B.C.protocol()


def test_no_baseline_no_simulation(paths, monkeypatch):
    run = Mock()
    monkeypatch.setattr(B.F, "run_full", run)
    with pytest.raises(FileNotFoundError):
        B.protocol()
    run.assert_not_called()
    assert not B.OUT.exists()


def write_off(root, p):
    root.mkdir()
    B.K.save(root / "protocol.json", p)
    for split, ids in B.C.GROUPS.items():
        folder = root / split / "off"
        folder.mkdir(parents=True)
        data = B.K.read(B.F.SOURCE / "eval" / f"full_{split}" / "results.json")
        data["records"] = [r for o in ids for r in data["records"] if r["object"] == o]
        data["astra_props"] = {o: data["astra_props"][o] for o in ids}
        for r in data["records"]:
            r["mu"] = round(p["items"][r["object"]]["mu"], 3)
            r["attempts"][0]["threshold_N"] = p["items"][r["object"]]["damage_N"][0]
        B.K.save(folder / "results.json", data)
        B.K.save(folder / "picks.json", [{}] * 96)
        B.K.save(
            folder / "contact.json",
            dict(engine="mock", objects={o: dict(angular=False, mu=p["items"][o]["mu"]) for o in ids}),
        )


def test_reuse_and_pair(paths, monkeypatch):
    write_off(B.ARCHIVE, paths)
    p, old = B.protocol()
    assert len(old) == 8 and all(len(v) == 24 for v in old.values())
    B.OUT.mkdir()
    monkeypatch.setattr(B, "read_new", lambda o, p: old[o])
    B.report(p, old)
    m = B.K.read(B.OUT / "metrics.json")
    assert m["changed"]["n"] == 168
    assert m["all"]["n"] == 192 and m["all"]["delta_pp"] == 0
    with (B.OUT / "pairs.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert all("on" not in r and r["off"] == r["scheme_a"] for r in rows)
    assert {r["scheme_a_contact_mu"] for r in rows} == {"1.0", "1.43"}
    assert B.protocol()[0] == p


def test_reject_wrong_arm_and_changed_seed(paths):
    write_off(B.C.OUT, paths)
    with pytest.raises(ValueError, match="seeds"):
        B.baseline(dict(paths, seeds={}))
    c = B.C.OUT / "test/off/contact.json"
    meta = B.K.read(c)
    meta["objects"]["h_egg"]["angular"] = True
    B.K.save(c, meta)
    with pytest.raises(ValueError, match="off"):
        B.protocol()


def test_check_scene():
    cfg = NS(enable_torsional_friction=False, enable_rolling_friction=False)
    values = torch.tensor([1.0, 0.28])
    solver = NS(
        rigid_config=cfg,
        get_geoms_friction=lambda: values,
        get_geoms_friction_ratio=lambda: torch.ones(24, 2),
    )
    sc = NS(
        scene=NS(rigid_solver=solver),
        robot=NS(get_link=lambda name: NS(geoms=[NS(idx=0)])),
        obj=NS(geoms=[NS(idx=1)]),
    )
    B.check_scene(sc, 0.28)
    values[0] = 0.28
    with pytest.raises(ValueError, match="滑动摩擦"):
        B.check_scene(sc, 0.28)
    cfg.enable_rolling_friction = True
    with pytest.raises(ValueError, match="未关闭"):
        B.check_scene(sc, 0.28)


def test_parallel_resume(paths, monkeypatch):
    from risk_mvp import scene

    B.OUT.mkdir()
    done = B.OUT / "h_egg"
    done.mkdir()
    (done / "done.txt").touch()
    monkeypatch.setattr(B, "paired", Mock())
    monkeypatch.setattr(B, "report", Mock())
    monkeypatch.setattr(scene, "build", Mock())
    monkeypatch.setattr(scene, "build_platform", Mock())
    monkeypatch.setattr(B.D, "mesh_path", lambda root, o: B.F.POLICY)
    for e in paths["items"].values():
        e["mesh"] = paths["policy"]
    proc = Mock(return_value=NS(wait=lambda: 0))
    monkeypatch.setattr(B.subprocess, "Popen", proc)
    B.run(paths, {}, 4)
    commands = [c.args[0] for c in proc.call_args_list]
    assert len(commands) == 4
    assert sorted(o for cmd in commands for o in cmd[5:]) == sorted(set(B.SPLITS) - {"h_egg"})
    assert all(cmd[3:5] == ["risk_mvp.frontend.contact_b", "worker"] for cmd in commands)


def test_only_new_arm_and_no_rerun(paths, monkeypatch):
    import sys
    from shutil import copyfile

    write_off(B.C.OUT, paths)
    p, old = B.protocol()
    B.OUT.mkdir()
    B.K.save(B.OUT / "protocol.json", p)
    copyfile(B.F.POLICY, B.OUT / "frozen.py")
    monkeypatch.setitem(sys.modules, "genesis", NS(__version__="mock"))
    monkeypatch.setenv("FRONTEND_HOLDOUT", "1")
    real_read = B.K.read
    monkeypatch.setattr(
        B.K, "read", lambda path: [] if path.name == "tactile_layout.json" else real_read(path)
    )
    seen = []

    def simulate(items, split, seed, k, policy, folder, **kwargs):
        assert kwargs == dict(angular=False, trace=True, match_hand_to_object=False)
        o = next(iter(items))
        assert folder == B.OUT / o and split == B.SPLITS[o] and seed == p["seeds"][split]
        seen.append(o)
        (folder / "results.json").touch()

    monkeypatch.setattr(B.F, "run_full", simulate)
    monkeypatch.setattr(B.D.phone15, "cmd_signals", lambda a: (a.run / "signals.npz").touch())
    monkeypatch.setattr(B, "read_new", lambda o, p: old[o])
    B.worker(list(B.SPLITS))
    B.worker(list(B.SPLITS))
    assert seen == list(B.SPLITS)
