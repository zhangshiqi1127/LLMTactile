"""验证 G 的任务分派和已有缓存。执行器只记录调用，绝不载入策略或启动仿真。"""
from collections import Counter
from concurrent.futures import Future
from unittest.mock import Mock

import numpy as np
import pytest

from risk_mvp.frontend import hundred_g_jobs as G


def test_two_objects_only(tmp_path):
    assert set(G.IDS) == {"ds_ext_008_plastic_bowl", "g_porcelain_coupe"}
    assert len(G.IDS) == 2 and G.N == 24 and tuple(G.DEV) == (61001, 61002)
    for oid in ("ds_new_12", "h_small_cookie", "h_big_cookie", "h_ss_webcam"):
        with pytest.raises(ValueError):
            G.batch_folder(tmp_path, oid, G.DEV[0])
        with pytest.raises(ValueError):
            G.A.inputs(oid)
    with pytest.raises(ValueError):
        G.batch_folder(tmp_path, G.PLASTIC, 8002)


def test_f_cache_only_reused_for_identical_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "ROOT", tmp_path)
    original_root = G.W.ROOT
    for seed in G.DEV:
        old = G.ARCHIVE / "v2" / str(seed) / G.PLASTIC
        key = G.K.read(old / "plans.json")["key"]
        assert not G.reuse(G.PLASTIC, seed, "different")
        assert not G.reuse(G.A.CHINA, seed, key)
        assert G.reuse(G.PLASTIC, seed, key)
        cached = G.K.read(tmp_path / "cache" / G.PLASTIC / str(seed) / (key + ".json"))
        assert cached["source"] == "F-v2"
        assert cached["records"] == G.K.read(old / "results.json")["records"]
        assert len(cached["records"]) == 24
        assert G.reuse(G.PLASTIC, seed, key)
    assert G.W.ROOT == original_root


def test_cpu_layouts_gpu_batches_and_resume(tmp_path, monkeypatch):
    cpu, gpu = 8, 4
    planned, dispatched = [], []
    directory = tmp_path / "v1"

    def observations(oid):
        for seed in G.DEV:
            layouts = [dict(layout=i) for i in range(G.N)]
            obs = [
                dict(
                    points=np.zeros((1, 3)),
                    center=np.array([seed, i, G.IDS.index(oid)]),
                    env_points=np.zeros((1, 3)),
                    height=0.1,
                    attempt=0,
                )
                for i in range(G.N)
            ]
            yield seed, layouts, obs

    class Recorder:
        def __init__(self, max_workers, **kwargs):
            self.count = max_workers

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, fn, folder, *args):
            assert folder == directory
            future = Future()
            if fn is G.plan_one:
                assert self.count == cpu
                (obs,) = args
                planned.append(tuple(obs["center"]))
                future.set_result(
                    dict(observed=G.surface_cloud.digest_observations([obs]), plan={}, pick={}, audit={})
                )
            else:
                assert fn is G.simulate and self.count == gpu
                oid, seed = args
                file = G.batch_folder(folder, oid, seed) / "plans.json"
                assert len(G.K.read(file)["plans"]) == G.N
                dispatched.append((oid, seed))
                future.set_result(None)
            return future

    monkeypatch.setattr(G.D.P, "require_5090", Mock())
    monkeypatch.setattr(G.scene, "build", Mock())
    monkeypatch.setattr(G.scene, "build_platform", Mock())
    monkeypatch.setattr(G, "ProcessPoolExecutor", Recorder)
    monkeypatch.setattr(G, "observations", observations)
    monkeypatch.setattr(G, "reuse", Mock(return_value=False))
    G.evaluate(directory, cpu, gpu)
    assert len(planned) == len(set(planned)) == 96
    assert Counter(dispatched) == Counter((oid, s) for oid in G.IDS for s in G.DEV)
    assert G.scene.build.call_count == G.scene.build_platform.call_count == 1

    # 已有全部选姿，物理结果仅缺白瓷碗的一个种子。
    planned.clear()
    dispatched.clear()
    remaining = (G.A.CHINA, G.DEV[1])
    monkeypatch.setattr(G, "reuse", lambda o, s, key: (o, s) != remaining)
    G.evaluate(directory, cpu, gpu)
    assert not planned and dispatched == [remaining]
    monkeypatch.setattr(G, "reuse", Mock(return_value=True))
    dispatched.clear()
    G.evaluate(directory, cpu, gpu)
    assert not planned and not dispatched
    assert G.scene.build.call_count == G.scene.build_platform.call_count == 2
