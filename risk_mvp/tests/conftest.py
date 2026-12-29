"""百件实验归档只与采集当时的参数和分组配对。"""
import subprocess
from pathlib import Path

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
        data = subprocess.check_output(["git", "show", f"b128248a:{source}"])
        target.write_bytes(data)
        monkeypatch.setattr(dataset, key, target)

    # 旧结果的协议记录的是当时的刚体接触设置。仅对这一份文件使用历史快照。
    relative = Path("risk_mvp/frontend/dataset100.py")
    archived = snapshot / relative.name
    archived.write_bytes(subprocess.check_output(["git", "show", f"b128248a:{relative}"]))
    digest = dataset.K.digest

    def archived_digest(path):
        if Path(path).resolve() == Path(dataset.__file__).resolve():
            return digest(archived)
        return digest(path)

    monkeypatch.setattr(dataset.K, "digest", archived_digest)
