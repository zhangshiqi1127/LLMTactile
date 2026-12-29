import pytest
from copy import deepcopy
import numpy as np
import pytest

from risk_mvp.frontend import contact_a as C


def old_rows(split):
    return [
        r
        for r in C.K.read(C.F.SOURCE / "eval" / f"full_{split}" / "results.json")["records"]
        if r["object"] in C.GROUPS[split]
    ]


def test_protocol():
    p = C.protocol()
    assert len(p["items"]) == 8
    assert p["items"]["ph_pear"]["mu"] == 1.43
    assert p["items"]["h_egg"]["mu"] == 0.28
    assert p["items"]["h_clear_water_bottle_full"]["damage_N"] == [25, 55]
    for split, ids in C.GROUPS.items():
        rows = old_rows(split)
        assert len(rows) == 96
        assert all(sum(r["first"] == "lost_lift" for r in rows if r["object"] == o) >= 11 for o in ids)


def test_pairing():
    rows = old_rows("train")
    other = deepcopy(rows)
    other[0]["attempts"][0]["force_module"]["q_hi_N"] += 0.1
    with pytest.raises(ValueError, match="施力边界"):
        C.compare(rows, other, "train")
    other = deepcopy(rows)
    other[0]["mu"] += 0.1
    with pytest.raises(ValueError, match="不能配对"):
        C.compare(rows, other, "train")


def test_counts():
    rows = [
        dict(off=x, on=y, off_solve_fail=0, on_solve_fail=0)
        for x, y in [("lost_lift", "held"), ("lost_hold", "held"), ("held", "broke"), ("held", "held")]
    ]
    m = C.stats(rows)
    assert m["delta_pp"] == 25 and m["saved"] == 2
    assert m["regressed"] == m["new_damage"] == 1
    assert m["off"]["lost_lift"] == 1 and m["on"]["held"] == 3


def test_report_with_archived_pairs(tmp_path, monkeypatch):
    p = C.protocol()
    monkeypatch.setattr(C, "OUT", tmp_path)
    for split in C.GROUPS:
        rows = old_rows(split)
        for arm in C.ARMS:
            folder = tmp_path / split / arm
            folder.mkdir(parents=True)
            C.K.save(
                folder / "contact.json",
                dict(
                    engine="test",
                    objects={o: dict(mu=p["items"][o]["mu"], angular=arm == "on") for o in C.GROUPS[split]},
                ),
            )
            np.savez(
                folder / "signals.npz",
                object=[r["object"] for r in rows],
                layout=[r["layout"] for r in rows],
                final=[r["first"] for r in rows],
            )

    def sample(folder, ids, seed, k):
        rows = old_rows(folder.parent.name)
        for r in rows:
            r["attempts"][0]["threshold_N"] = p["items"][r["object"]]["damage_N"][0]
        return rows

    monkeypatch.setattr(C.F, "read_full", sample)
    C.report(p)
    groups = C.K.read(tmp_path / "metrics.json")
    assert groups["all"]["n"] == 192 and groups["all"]["delta_pp"] == 0
    assert len((tmp_path / "pairs.csv").read_text().splitlines()) == 193


@pytest.mark.parametrize("arm", ["off", "on"])
def test_worker_routes(monkeypatch, tmp_path, arm):
    import sys
    from types import SimpleNamespace
    from contextlib import contextmanager
    import shutil

    p = C.protocol()
    monkeypatch.setattr(C, "OUT", tmp_path)
    monkeypatch.setenv("FRONTEND_HOLDOUT", "1")
    monkeypatch.setitem(sys.modules, "genesis", SimpleNamespace(__version__="mock"))
    shutil.copyfile(C.F.POLICY, tmp_path / "frozen.py")
    C.K.save(tmp_path / "protocol.json", p)
    folder = tmp_path / "test" / arm
    folder.mkdir(parents=True)
    enabled = arm == "on"

    @contextmanager
    def assets(root, items, *, angular, match_hand_to_object):
        assert match_hand_to_object is True
        assert angular is enabled
        assert list(items) == C.GROUPS["test"]
        yield

    def fake_eval():
        assert "--trace" in sys.argv and "--damage" in sys.argv
        assert C.A.H.MAX_ATTEMPTS == 1
        cfg = SimpleNamespace(enable_torsional_friction=enabled, enable_rolling_friction=enabled)
        sc = SimpleNamespace(scene=SimpleNamespace(rigid_solver=SimpleNamespace(rigid_config=cfg)))
        for o in C.GROUPS["test"]:
            C.A.H.evaluate_object(o, None, [dict(mu=p["items"][o]["mu"])], SimpleNamespace(sc=sc), 8001)

    monkeypatch.setattr(C.D, "scene_assets", assets)
    monkeypatch.setattr(C.A.C, "install_sustained", lambda: None)
    monkeypatch.setattr(C.A.H, "SPLITS", {})
    monkeypatch.setattr(C.A.H, "evaluate_object", lambda *a, **kw: None)
    monkeypatch.setattr(C.A.eval_stages, "main", fake_eval)
    monkeypatch.setattr(C.D.phone15, "cmd_signals", lambda args: None)
    C.worker("test", arm, p)
    assert len(C.K.read(folder / "contact.json")["objects"]) == 4
