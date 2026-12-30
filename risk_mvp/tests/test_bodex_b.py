"""仅用临时记录验证配对、拒绝错配和续跑入口，不加载 Genesis。"""
from unittest.mock import Mock
import sys

import numpy as np
import pytest

from risk_mvp.frontend import bodex_b as B


@pytest.fixture
def paired(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "OUT", tmp_path / "bodex_B")
    monkeypatch.setattr(B.X, "OUT", tmp_path / "bodex_xhand")
    monkeypatch.setattr(B, "CANDIDATES", {})
    # 只构造汇总器测试数据，顺序不代表实测摆放。
    results = iter(["table", "table", "broke", "broke", "table", "broke", "held", "lost_close", "table"])
    for oid, mode in B.A.CASES.items():
        folder = B.A.folder(oid)
        folder.mkdir(parents=True)
        root = folder.parent
        file = root / "candidates.npz"
        np.savez(file, poses=np.zeros((3, 50, 2, 19)), revision=B.X.backend.REV)
        B.CANDIDATES[oid] = B.K.digest(file)
        B.K.save(root / "inputs.json", dict(mode=mode, seed=7001))
        old = [next(results) for _ in range(3)]
        for dst, outcomes in [(root, old), (folder, ["held", "no_plan", "table"])]:
            B.K.save(dst / "protocol.json", dict(mode=mode, script=dst.name, hand_mu=1))
            lays = [dict(layout=i, yaw_deg=90 * i, mu=0.6, mass_factor=1) for i in range(3)]
            plans = [None if o == "no_plan" else dict(index=0 if dst == root else 3) for o in outcomes]
            rows = {
                i: dict(outcome=o, threshold_N=5.0, table_N_before_close=0.8)
                for i, o in enumerate(outcomes)
            }
            records = B.X.records(oid, lays, plans, rows)
            B.K.save(dst / "results.json", dict(records=records, seed=7001, split="train"))
    return B.A.folder("ph_apple")


def test_paired_report(paired, monkeypatch):
    run = Mock()
    monkeypatch.setattr(B.A, "run_workers", run)
    monkeypatch.setattr(sys, "argv", ["bodex_b", "report"])
    B.main()
    run.assert_not_called()
    output = (B.OUT / "summary.md").read_text()
    assert "1/9（11.1%）→ 3/9（33.3%）" in output
    assert "| 合计 | 1 → 3 | 4 → 3 | 3 → 0 | 0 → 3 |" in output
    assert "苹果 1 | 0 | 碰桌 | 0.80 | 3 | 拿稳" in output
    assert "原先碰桌失败的 4 次" in output
    assert output.count("— | 无解 | —") == 3


def test_run_only_new_and_stop_on_bad_cache(paired, monkeypatch):
    run = Mock()
    monkeypatch.setattr(B.A, "run_workers", run)
    monkeypatch.setattr(B.X.D.P, "require_5090", lambda: "5090")
    monkeypatch.setattr(sys, "argv", ["bodex_b", "run"])
    B.main()
    run.assert_called_once_with(B.OUT, 3)
    (paired.parent / "candidates.npz").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="候选"):
        B.main()
    assert run.call_count == 1


@pytest.mark.parametrize("field", ["yaw_deg", "mu", "mass_factor", "threshold_N"])
def test_reject_unmatched(paired, field):
    path = paired / "results.json"
    data = B.K.read(path)
    row = data["records"][0]
    if field == "threshold_N":
        row = row["attempts"][0]
    row[field] += 0.1
    B.K.save(path, data)
    with pytest.raises(ValueError, match="不一致"):
        B.report(B.baseline())
    assert not (B.OUT / "summary.md").exists()
