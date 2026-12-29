"""百件实验归档只与采集当时的参数和分组配对。"""
import subprocess

import pytest


@pytest.fixture
def archived_hundred(tmp_path, monkeypatch):
    """只给显式请求旧实验的测试提供快照，保留加载器的版本检查。"""
    from risk_mvp.frontend import dataset100 as dataset

    snapshot = tmp_path / "catalog_1228"
    snapshot.mkdir()
    for key in ("TABLE", "SPLIT"):
        source = getattr(dataset, key)
        target = snapshot / source.name
        data = subprocess.check_output(["git", "show", f"a4a3d1dd:{source}"])
        target.write_bytes(data)
        monkeypatch.setattr(dataset, key, target)
