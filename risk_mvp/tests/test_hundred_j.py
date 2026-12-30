"""只读归档和合成观测。流程检查使用替身，不运行冻结策略、训练或仿真。"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
from risk_mvp.frontend import hundred_j as T


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "ROOT", tmp_path)
    monkeypatch.setenv("FRONTEND_HOLDOUT", "1")
    return tmp_path


def test_only_original_five_batches(root, monkeypatch):
    assert T.BATCHES == (
        ("h_big_cookie", 8002),
        ("h_small_cookie", 61001),
        ("h_small_cookie", 61002),
        ("ph_crisps", 61001),
        ("ph_crisps", 61002),
    )
    with pytest.raises(ValueError):
        T.simulate("h_big_cookie", 61001)
    with pytest.raises(ValueError):
        T.simulate("ph_cookie", 61001)
    monkeypatch.delenv("FRONTEND_HOLDOUT")
    with pytest.raises(ValueError, match="HOLDOUT"):
        T.measurements("h_big_cookie", 8002)


def test_history_and_centered_inputs(root, monkeypatch):
    old = T.history()
    assert set(old) == set(T.BATCHES)
    assert sum(map(len, old.values())) == 120
    monkeypatch.setattr(T.H, "threshold_range", lambda o: (1, 10))
    monkeypatch.setattr(T.I, "inputs", lambda o: ({o: T.split98.catalog()[o]}, None))
    origin = np.array([*T.scene.OBJECT_XY, 0.254])
    monkeypatch.setattr(T.W, "geometry", lambda *args: (np.eye(3), origin))
    for (oid, seed), rows in old.items():
        lays, view = T.measurements(oid, seed)
        assert len(lays) == 24
        np.testing.assert_array_equal(view.centers, np.tile(origin, (24, 1)))
        for layout, row in zip(lays, rows, strict=True):
            assert layout["layout"] == row["layout"]
            assert round(layout["yaw_deg"], 1) == row["yaw_deg"]
            assert round(layout["mass_factor"], 3) == row["mass_factor"]
            assert round(layout["mu"], 3) == row["mu"]
    for oid, count, along in [("h_big_cookie", 0, 3), ("h_small_cookie", 1, 5), ("ph_crisps", 32, 41)]:
        rows = [row for key, rs in old.items() if key[0] == oid for row in rs]
        assert sum(r["first"] == "held" for r in rows) == count
        assert sum(T.long_axis(r) for r in rows) == along


def test_chunk_order_and_only_five_simulations(root, monkeypatch):
    monkeypatch.setattr(T.D.P, "require_5090", lambda: None)
    monkeypatch.setattr(T.scene, "build", Mock())
    monkeypatch.setattr(T.scene, "build_platform", Mock())
    monkeypatch.setattr(
        T, "ProcessPoolExecutor", lambda max_workers, mp_context: ThreadPoolExecutor(max_workers)
    )

    def measure(o, s):
        lays = [dict(layout=i, shift_xy=np.zeros(2), yaw_deg=10 * i) for i in range(24)]
        return lays, NS(centers=np.zeros((24, 3)), hull=np.eye(3))

    def choose(o, s, lays, view):
        return dict(plans=[r["layout"] for r in lays], picks=[{}] * len(lays))

    dispatched = []

    def fake(o, s):
        assert T.K.read(T.folder(o, s) / "plans.json")["plans"] == list(range(24))
        (T.folder(o, s) / "results.json").touch()
        dispatched.append((o, s))

    monkeypatch.setattr(T, "measurements", measure)
    monkeypatch.setattr(T, "choose", Mock(side_effect=choose))
    monkeypatch.setattr(T, "simulate", fake)
    T.run(8, 5)
    T.run(8, 5)
    assert Counter(dispatched) == Counter(T.BATCHES)
    assert T.choose.call_count == 30 and T.scene.build.call_count == 1
    (T.folder(*T.BATCHES[0]) / "results.json").unlink()
    T.run(8, 5)
    assert dispatched[-1] == T.BATCHES[0] and len(dispatched) == 6 and T.choose.call_count == 30


def test_no_unrelated_work(root, monkeypatch):
    defaults = T.I.ROOT, T.I.SEED, T.I.targets

    def fake(oid):
        assert T.I.targets() == [oid]
        assert T.I.ROOT == root / str(T.I.SEED)
        assert oid in T.split98.SUPPORTS and T.split98.SUPPORTS[oid] == 0.05

    monkeypatch.setattr(T.I, "simulate", fake)
    for batch in T.BATCHES:
        T.simulate(*batch)
    assert defaults == (T.I.ROOT, T.I.SEED, T.I.targets)


def test_checked_report_and_pairing(root):
    old = T.history()
    for (oid, seed), rows in old.items():
        d = T.folder(oid, seed)
        for row in rows:
            row["hold_check"] = dict(held=row["held"], hz=60, frames=120, trace=[{}] * 120)
        T.J.save(
            d / "plans.json",
            dict(
                seed=seed,
                policy=T.SHA,
                plans=[{}] * 24,
                picks=[dict(needs=[1] * 4)] * 24,
                shift_xy=[[0.0, 0.0]] * 24,
                key="dummy",
            ),
        )
        T.J.save(
            d / "results.json",
            dict(seed=seed, policy=T.SHA, k=8, damage=False, hold="sufficient", key="dummy", records=rows),
        )
    T.report()
    totals = T.K.read(root / "metrics.json")
    assert set(totals) == set(T.SEEDS)
    assert sum(m["n"] for m in totals.values()) == 120
    path = T.folder(*T.BATCHES[0]) / "results.json"
    data = T.K.read(path)
    data["records"][0]["yaw_deg"] += 1
    T.J.save(path, data)
    with pytest.raises(ValueError, match="不匹配"):
        T.report()
