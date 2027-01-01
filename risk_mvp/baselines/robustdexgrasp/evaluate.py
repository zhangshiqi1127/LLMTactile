"""冻结学生仅评测一次，策略不读取真值、触觉、历史计划或教师。"""

import argparse
import time
from unittest.mock import patch
import numpy as np
import torch
from .env import batch
from .protocol import L, N, ROOT, SEED, verify_assets
from risk_mvp.baselines import lift_trace
from . import rollout as steps
from .train import policy


def recorded_rollout(env, model, dest):
    # 仅挂接冻结评测，不改变训练入口和检查点校验的源码。
    original = steps.lift

    def lift(batch, action):
        trace = lift_trace.LiftTrace(batch.rec)

        def sample(check):
            if len(trace.gap) < lift_trace.LIFT:
                trace.tick(check)
            else:
                trace.sample(check)

        with patch.object(batch.rec, "sample", sample):
            rows = original(batch, action)
        lift_trace.save(dest, trace.rows(np.flatnonzero(batch.valid)))
        return rows

    with patch.object(steps, "lift", lift):
        return steps.rollout(env, model, SEED, evaluate=True)


def evaluate(method):
    verify_assets()
    root = ROOT / method
    stage = root / "student"
    frozen = L.K.read(stage / "frozen.json")
    if frozen["sha"] != L.K.digest(stage / "best.pt"):
        raise ValueError("学生检查点校验失败")
    model = policy(stage / "best.pt", True)
    for oid in L.data.split()["test"]:
        dest = root / "test" / oid
        dest.mkdir(exist_ok=True, parents=True)
        score = dest / "score.json"
        if score.exists():
            if L.K.read(score)["sha"] != frozen["sha"]:
                raise ValueError("禁止混合不同学生版本")
            continue
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        with batch([oid], N, test=True) as env:
            tic = time.monotonic()
            rows = recorded_rollout(env, model, dest)
            elapsed = time.monotonic() - tic
            np.savez_compressed(
                dest / "five.npz", forces=env.rec.forces, gap=env.rec.gap, support=env.rec.support
            )
            L.J.save(
                score,
                dict(oid=oid, seed=SEED, sha=frozen["sha"], key=env.key, rows=rows, seconds=elapsed),
            )
            print(oid, elapsed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=("rdg", "rdg_d"))
    evaluate(parser.parse_args().method)
