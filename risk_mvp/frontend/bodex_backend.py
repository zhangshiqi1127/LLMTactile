"""在独立的 BODex_api 环境运行。输入只有手的关节定义、带噪局部点云和求解设置。

参考 https://github.com/Sage-PhysicalAI/UltraDexGrasp/blob/main/util/bodex_util.py
使用原始 BODex 求解器顺序，无 SAPIEN 关节重排。单位 m、rad，四元数 wxyz。
"""
import argparse
import json
from pathlib import Path
import random
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
import yaml

REV = "6072a07202f0306254284a87ebfb42b0efc82599"
# 两份右手 URDF 的局部坐标关系。所有转动关节在此变换下同轴、同向。
AXES = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
MODES = {"pinch": "two", "tripod": "three"}


def vec(node, attr):
    return np.fromstring(node.attrib[attr], sep=" ")


def rotation(origin):
    return Rotation.from_euler("xyz", vec(origin, "rpy")).as_matrix()


def configure(content, local_urdf, joints, mode, folder):
    """只在临时目录生成匹配本机拇指限位的配置，不修改外部依赖。"""
    conf = content / "configs"
    preset = conf / "manip/sim_xhand_sim2real" / f"fc_right_{MODES[mode]}_finger.yml"
    cfg = yaml.safe_load(preset.read_text())
    robot = yaml.safe_load((conf / "robot" / cfg["robot_file"]).read_text())
    kin = robot["robot_cfg"]["kinematics"]
    if kin["cspace"]["joint_names"] != list(joints) or kin["base_link"] != "base":
        raise ValueError("BODex 关节顺序或基座与预期不符")
    model = ET.parse(content / "assets" / kin["urdf_path"])
    target = ET.parse(local_urdf)
    for name in joints:
        query = f"joint[@name='{name}']"
        a, b = model.find(query), target.find(query)
        if a is None or b is None:
            raise ValueError(f"右手缺少关节 {name}")
        ra, rb = a.find("origin"), b.find("origin")
        if not (
            np.allclose(AXES @ vec(ra, "xyz"), vec(rb, "xyz"), atol=1e-6)
            and np.allclose(AXES @ rotation(ra) @ AXES.T, rotation(rb), atol=1e-5)
            and np.allclose(AXES @ vec(a.find("axis"), "xyz"), vec(b.find("axis"), "xyz"), atol=1e-5)
        ):
            raise ValueError(f"两份 URDF 在 {name} 坐标不匹配")
        for k in ("lower", "upper"):
            a.find("limit").set(k, b.find("limit").get(k))
    base = model.find("joint[@name='base_joint']")
    if base.find("child").get("link") != "right_hand_link":
        raise ValueError("BODex 手腕定义发生变化")
    origin = base.find("origin")
    urdf = folder / "xhand.urdf"
    model.write(urdf)
    kin["urdf_path"] = str(urdf.resolve())
    kin["asset_root_path"] = str((content / "assets" / kin["asset_root_path"]).resolve())
    path = folder / "xhand.yml"
    path.write_text(yaml.safe_dump(robot))
    cfg["robot_file"] = str(path.resolve())
    return cfg, vec(origin, "xyz"), rotation(origin) @ AXES.T


def make_world(points, folder, index):
    # 点云已包含本次摆放的朝向，原点是观测中心。与现有规划器相同，用最低点估支撑平面。
    hull = trimesh.convex.convex_hull(points)
    name = f"obs_{index}"
    obj = folder / f"{name}.obj"
    hull.export(str(obj))
    urdf = folder / f"{name}.urdf"
    urdf.write_text(
        f'<robot name="{name}"><link name="body"><visual><geometry>'
        f'<mesh filename="{obj.name}" scale="1 1 1"/></geometry></visual></link></robot>'
    )
    table = dict(dims=[2.0, 2.0, 0.2], pose=[0.0, 0.0, float(points[:, 2].min()) - 0.1, 1.0, 0.0, 0.0, 0.0])
    mesh = dict(
        scale=1.0,
        pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        file_path=str(obj.resolve()),
        urdf_path=str(urdf.resolve()),
    )
    half_diagonal = np.linalg.norm(hull.bounding_box_oriented.primitive.extents) / 2
    return dict(cuboid={"table": table}, mesh={name: mesh}), name, hull.center_mass, half_diagonal


def wrist_poses(solution, translation, basis):
    """BODex 虚拟 base 位姿转 XHand 的 right_hand_link 位姿，保留本机关节顺序。"""
    q = np.array(solution, dtype=float, copy=True)
    if q.shape[-2:] != (2, 19):
        raise ValueError(f"预抓/抓取维度不符 {q.shape}")
    flat = q.reshape(-1, 19)
    good = np.isfinite(flat).all(1) & (np.linalg.norm(flat[:, 3:7], axis=1) > 1e-8)
    flat[~good] = np.nan
    if good.any():
        r = Rotation.from_quat(flat[good][:, [4, 5, 6, 3]])
        flat[good, :3] += r.apply(translation)
        flat[good, 3:7] = Rotation.from_matrix(r.as_matrix() @ basis).as_quat()[:, [3, 0, 1, 2]]
    return q


def solve(request, output):
    import torch

    if (
        not torch.cuda.is_available()
        or "RTX 5090" not in torch.cuda.get_device_name(0)
        or "Laptop" in torch.cuda.get_device_name(0)
    ):
        raise SystemExit("仅在 RTX 5090 上生成抓姿")
    from bodex.util_file import get_content_path
    from bodex.wrap.reacher.grasp_solver import GraspSolver, GraspSolverConfig

    content = Path(get_content_path()).resolve()
    rev = subprocess.check_output(["git", "-C", str(content), "rev-parse", "HEAD"], text=True).strip()
    if rev != REV:
        raise RuntimeError(f"请使用 BODex_api {REV}，当前 {rev}")
    with np.load(request, allow_pickle=False) as z:
        points = z["points"]
        settings = json.loads(z["settings"].item())
    seed = settings["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        cfg, t, basis = configure(content, settings["urdf"], settings["joints"], settings["mode"], folder)
        worlds, names, centers, lengths = zip(*(make_world(p, folder, i) for i, p in enumerate(points)))
        config = GraspSolverConfig.load_from_robot_config(
            world_model=list(worlds),
            manip_name_list=list(names),
            obj_gravity_center=torch.as_tensor(np.stack(centers), dtype=torch.float64),
            obj_obb_length=torch.as_tensor(lengths, dtype=torch.float64),
            manip_config_data=cfg,
            use_cuda_graph=False,
            store_debug=False,
        )
        solver = GraspSolver(config)
        result = solver.solve_batch_env(return_seeds=solver.num_seeds)

        def array(v):
            return v.detach().cpu().numpy()

        raw = array(result.solution)
        poses = wrist_poses(raw, t, basis)
        tmp = output.with_suffix(".partial.npz")
        np.savez_compressed(
            tmp,
            poses=poses,
            solution=raw,
            success=array(result.success),
            grasp_error=array(result.grasp_error),
            dist_error=array(result.dist_error),
            revision=rev,
        )
        tmp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    solve(args.request, args.output)
