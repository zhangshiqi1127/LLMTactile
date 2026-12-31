"""在隔离的 CPU 进程内把无标签观测交给冻结的程序。只返回 JSON。"""
from contextlib import redirect_stdout
import json
import sys

import numpy as np


def predict(policy, inputs):
    from risk_mvp.frontend import api

    rows = []
    for obs in inputs:
        try:
            x = {k: np.asarray(v) if isinstance(v, list) else v for k, v in obs.items()}
            raw = policy(x)
            if isinstance(raw, dict):
                raw = raw.copy()
                raw.pop("forces", None)  # 生成程序可能返回了接口补全的默认值。
            p, error = api.validate(raw)
            if p is None:
                raise ValueError(error)
            p.pop("forces")  # 去掉接口默认力。外层只接受视觉模型输出的逐指力。
            rows.append(dict(plan=p))
        except Exception as exc:
            rows.append(dict(plan=None, error=f"{type(exc).__name__}: {exc}"[:240]))
    return rows


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        from policy import plan

        results = predict(plan, json.load(sys.stdin))
    json.dump(results, sys.stdout, allow_nan=False, default=lambda x: np.asarray(x).tolist())
