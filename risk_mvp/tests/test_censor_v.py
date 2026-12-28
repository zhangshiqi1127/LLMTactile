"""只检查已有记录、公式和控制器初值，不做训练或物理仿真。"""
from types import SimpleNamespace
import csv

import numpy as np
import pytest

from risk_mvp.frontend import censor_v as V

K = V.K


def test_5090_only(monkeypatch, tmp_path):
    monkeypatch.setattr(V.P.torch.cuda, "is_available", lambda: False)
    for fn in (lambda: V.run(tmp_path), lambda: V.worker(tmp_path, "d52_test")):
        with pytest.raises(SystemExit, match="5090"):
            fn()
    assert not list(tmp_path.iterdir())


def test_archived_transitions():
    levels = {v: K.records(V.L.SOURCE / "data" / k, k, "d52_train") for k, v in K.LEVELS.items()}
    count = 0
    for batch in zip(*levels.values(), strict=True):
        assert all(r["attempts"][0]["plan"] == batch[0]["attempts"][0]["plan"] for r in batch)
        count += V.threshold({k: r["first"] for k, r in zip(levels, batch)}) is not None
    assert count == 397
    assert V.threshold({1: "lost_close", 2: "held"}) is None
    assert V.threshold({1: "broke", 2: "held"}) is None
    assert V.threshold({1: "held", 2: "lost_hold", 4: "held"}) is None


def test_per_layout_floor():
    need = K.read(V.SOURCE / "need.json")
    props = dict(safe_force_N=[10.0, 10.0], sigma_log=0.5)
    factors = {"2": {"factor": None}, "3": {"factor": 1.0}}
    fingers = ("thumb", "index", "middle")
    targets = {f: np.full(3, 2.0 if f == "thumb" else 1.0) for f in fingers}
    lp = V.pose_loop(need, factors)(
        SimpleNamespace(E=3),
        fingers,
        targets,
        0.1,
        V.FB.object_hazard([10, 10], sigma=0.5),
        slip=False,
        q="moduleB_fb_q",
        props=props,
        units=[0.1, None, 100.0],
    )
    old = V.N.need_N(need["k"]["3"], 0.1)
    assert np.allclose(lp.needs, [old / 2, old, old * 2])
    assert np.allclose(targets["thumb"], [old / 2, old, lp.q_hi])
    assert np.allclose(targets["index"], targets["thumb"] / 2)
    assert np.allclose(lp.start, lp.base_floor)
    assert lp.summary(1)["pose_fallback"] and lp.summary(2)["over_cap"]
    assert V.requirement(0.25, 0.01, 0.01, 1.0) == 0.25
    assert V.requirement(3.0, 1.0, 0.1, None) == 3.0


def test_validate_and_report(tmp_path):
    factors = {"2": {"factor": 1.0}, "3": {"factor": 1.0}}
    K.save(tmp_path / "scale.json", factors)
    for split in V.L.JOBS:
        src = V.SOURCE / "eval" / f"{V.L.BASE}_{split}"
        dest = tmp_path / "eval" / src.name
        dest.mkdir(parents=True)
        data = K.read(src / "results.json")
        for r in data["records"]:
            fm = r["attempts"][0]["force_module"]
            fm.update(base_need_N=fm["need_N"], unit_need=None, pose_fallback=True)
        K.save(dest / "results.json", data)
    V.report(tmp_path)
    with (tmp_path / "T_vs_V.csv").open(encoding="utf-8-sig") as f:
        rows = {r["group"]: r for r in csv.DictReader(f)}
    assert rows["all"]["fallback"] == "1248" and rows["d52_test"]["T_held"] == "268"
    assert rows["all"]["same_floor"] == "1248"
    data["records"][0]["attempts"][0]["force_module"]["q_hi_N"] += 0.1
    K.save(dest / "results.json", data)
    with pytest.raises(ValueError, match="配对"):
        V.paired(tmp_path, split)
