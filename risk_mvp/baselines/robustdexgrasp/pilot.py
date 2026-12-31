"""只在训练组检查完整的采样、两次梯度更新及提起接口，权重不用于正式训练。"""

import time
import numpy as np
import torch
from .env import batch, groups
from .policy import Learning
from .rollout import rollout, statistics

if __name__ == "__main__":
    torch.manual_seed(120)
    np.random.seed(120)
    with batch(groups()[0], 2) as env:
        teacher = Learning()
        for who in ["teacher", "student"]:
            learner = teacher if who == "teacher" else Learning(teacher.model)
            start = time.monotonic()
            samples, last = rollout(env, learner.model, 35401)
            print(who, statistics(samples), learner.update(samples, last, 1), time.monotonic() - start)
        start = time.monotonic()
        rows = rollout(env, learner.model, 35402, True)
        print("validation", len(rows), sum(r["valid"] for r in rows), time.monotonic() - start)
