"""首批训练环境开发检查，不读取测试摆放。"""

import time
import numpy as np
from .env import batch, groups, scene

if __name__ == "__main__":
    for ids in groups():
        start = time.monotonic()
        with batch(ids, 2) as env:
            print("build", len(ids), time.monotonic() - start)
            valid = env.reset(35101)
            sc = env.sc
            print("reset", valid.sum(), sc.E, time.monotonic() - start)
            if not valid.all():
                print("IK", np.asarray(ids).repeat(2)[~valid])
            tic = time.monotonic()
            sc.step(sc.target, 60)
            pos = scene.cpu(sc.obj.get_pos())
            print("sec/300", time.monotonic() - tic, "z", np.round(pos[:, 2], 3))
            print("contacts", sc.robot.get_contacts(is_padded=True)["link_a"].shape)
            from .features import Features

            for student in [False, True]:
                env.reset(35101, student)
                p, t, r = Features(env).read()
                print("obs", p.shape, t.shape, float(r.min()), float(r.max()))
