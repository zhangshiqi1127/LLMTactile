"""E 的独立 BODex_api 进程。沿用 D 的规划接口，测试摆放首次生成候选。"""
from collections import Counter
from unittest.mock import patch

if __package__:
    from . import bodex_d_planner as D
else:
    import bodex_d_planner as D

Base = D.C.Planner


class Planner(D.Planner):
    def __init__(self, folder):
        # D 的九个训练摆放只读 C 缓存。E 的测试组使用同一版本的官方生成器。
        with patch.object(D, "cached_only", D.C.generator):
            super().__init__(folder)

    @property
    def environment(self):
        return self._environment

    @environment.setter
    def environment(self, world):
        # 原任务中的固定场景几何，只用于上游已有的世界碰撞检查。
        for kind, obstacles in self.meta["fixtures"].get(self.folder.name, {}).items():
            world[kind].update(obstacles)
        self._environment = world

    def select(self, layout, object_pose, ee, q):
        self.mount.set_object(self.mesh, object_pose)
        self.excluded = Counter()
        # C 已有按摆放保存、核对姿态、读取缓存的流程。inverse、robot、motion 仍由 D 提供。
        result = Base.select(self, layout, object_pose, ee, q)
        result["stats"]["mount_rejections"] = dict(self.excluded)
        if self.keys is not None:
            result["mount_gap_m"] = [self.mount.gap(D.M.P.matrix(key)) for key in self.keys]
        return result


if __name__ == "__main__":
    with patch.object(D.C, "Planner", Planner):
        D.C.main()
