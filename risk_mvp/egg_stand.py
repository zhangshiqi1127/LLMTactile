"""百件数据集中的鸡蛋。支座固定，鸡蛋可以独立提起。长度单位为米。"""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'dataset_release/fixtures/egg/base.glb'
EGG = ROOT / 'dataset_release/phone_1225/egg/egg.glb'
# Z 向上。用原始表面求托口与蛋壳的首次接触高度，微调平面偏移使鸡蛋落座。
BASE_CENTER = (0., 0., .018)
EGG_CENTER = (.000100404, .000051206, .05318784)


def poses(origin=(0., 0., 0.), yaw_deg=0.):
    """origin 是桌面上的托座底面中心。绕托座中心旋转整组，四元数顺序 wxyz。"""
    a = math.radians(yaw_deg)
    c, s = math.cos(a/2), math.sin(a/2)
    x, y, z = EGG_CENTER
    shift = (math.cos(a)*x-math.sin(a)*y, math.sin(a)*x+math.cos(a)*y, z)
    # 原模型的长轴为 X。先绕 Y 旋转 -90°，再绕 Z 调整方位。
    return (dict(pos=tuple(np.add(origin, BASE_CENTER)), quat=(c, 0., 0., s)),
            dict(pos=tuple(np.add(origin, shift)), quat=tuple(np.array([c, s, -c, s])/math.sqrt(2))))


def add_egg_on_stand(scene, origin, yaw_deg=0., *, stand_material=None):
    """在 scene.build 之前调用，返回固定支座、可抓取鸡蛋。origin 的 z 为桌面高度。"""
    import genesis as gs

    base, egg = poses(origin, yaw_deg)
    # 单个凸包会填死托口。保留原支座的凹面与薄边。
    fixture = scene.add_entity(
        gs.morphs.Mesh(file=str(BASE), fixed=True, convexify=False, decimate=False,
                       watertighten=0, file_meshes_are_zup=False, **base),
        material=stand_material if stand_material is not None else gs.materials.Rigid())
    params = json.loads(EGG.with_name('genesis.json').read_text())['rigid_material']
    target = scene.add_entity(
        gs.morphs.Mesh(file=str(EGG), fixed=False, convexify=True, decimate=False,
                       file_meshes_are_zup=False, **egg),
        material=gs.materials.Rigid(**params))
    return fixture, target


def assembly():
    """生成 Y 向上的展示场景，保留两个独立节点和各自贴图。"""
    import trimesh as tm

    scene = tm.Scene()
    to_z = tm.transformations.rotation_matrix(math.pi/2, [1., 0., 0.])
    for name, path, pose in zip(('stand', 'egg'), (BASE, EGG), poses()):
        transform = tm.transformations.quaternion_matrix(pose['quat'])
        transform[:3, 3] = pose['pos']
        mesh = tm.load(path, force='mesh', process=False)
        scene.add_geometry(mesh, geom_name=name, node_name=name,
                           transform=to_z.T @ transform @ to_z)
    return scene


if __name__ == '__main__':
    output = ROOT / 'outputs/egg_on_stand.glb'
    output.parent.mkdir(exist_ok=True)
    assembly().export(output)
    print(output)
