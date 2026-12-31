"""在既有 BODex_api 环境单独运行。生成器直接调用上游，机械臂用该环境的 cuRobo 接口。"""
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch
import random
import socket
import subprocess
import sys

import numpy as np
import yaml

if __package__:
    from . import bodex_c_protocol as P
else:
    import bodex_c_protocol as P


def config(root, name, height, fingers=None):
    robot = yaml.safe_load((root / "upstream" / f"ur5e_with_{name}.yaml").read_text())["robot_cfg"]
    kin = robot["kinematics"]
    kin["urdf_path"] = str(root / "arm" / Path(kin["urdf_path"]).name)
    kin["asset_root_path"] = str(root / "arm")
    kin["lock_joints"]["pos_z_joint"] = height
    if fingers:
        kin["lock_joints"].update(fingers)
    return robot


def generator(root):
    from bodex.util_file import get_content_path

    rev = subprocess.check_output(["git", "-C", get_content_path(), "rev-parse", "HEAD"], text=True).strip()
    if rev != json.loads((root / "protocol.json").read_text())["solver"]:
        raise ValueError("BODex_api 版本不匹配")
    path = root / "upstream/bodex_util.py"
    if P.sha256(path.read_bytes()).hexdigest() != P.FILES[path.name]:
        raise ValueError("官方生成器校验失败")
    spec = importlib.util.spec_from_file_location("ultradex_bodex", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.GraspSynthesizer(hand=P.HAND, hand_type="xhand", dof=12, num_grasp=P.COUNT)


def choose(candidates, ee, ik, clear):
    """rollout.py 单手顺序。碰撞检查用预抓腕位和原抓取指姿，保留原筛选语义。"""
    poses = P.pregrasp(candidates)
    stats = dict(valid=len(poses), pre_ik=0, clear=0, grasp_ik=0)
    ids = np.arange(len(poses))
    if len(ids):
        mask, arms = ik(poses[:, 0, :7])
        ids = ids[mask]
        stats["pre_ik"] = len(ids)
    if len(ids):
        ids = ids[clear(arms, poses[ids, 1, 7:])]
        stats["clear"] = len(ids)
    if len(ids):
        mask, _ = ik(poses[ids, 1, :7])
        ids = ids[mask]
        stats["grasp_ik"] = len(ids)
    if not len(ids):
        return None, stats
    i = int(ids[np.argsort(P.distance(ee, poses[ids, 1, :7]))[0]])
    return P.keyframes(poses[i]), dict(stats, index=i)


def arm_line_search(original):
    """6072a072 的固定基座分支假定有双手缩放。纯机械臂直接使用原配置的步长。"""
    def create(opt, line_search_scale, base_scale):
        if base_scale is None and not opt.use_root_pose:
            # 乘法单位元，不改 IK / 轨迹优化的 line_search_scale。
            base_scale = (1.0, 1.0, 1.0)
        return original(opt, line_search_scale, base_scale)

    return create


class Planner:
    def __init__(self, folder):
        from bodex.wrap.reacher.ik_solver import IKSolver, IKSolverConfig

        self.folder = folder
        self.root = folder.parent
        self.meta = json.loads((self.root / "protocol.json").read_text())
        self.synth = generator(self.root)
        from bodex.opt.newton.newton_base import NewtonOptBase

        NewtonOptBase._create_box_line_search = arm_line_search(NewtonOptBase._create_box_line_search)
        self.ik = IKSolver(
            IKSolverConfig.load_from_robot_config(
                self.robot("base_right"),
                None,
                position_threshold=0.001,
                rotation_threshold=0.01,
                use_cuda_graph=False,
            )
        )
        if list(self.ik.joint_names) != self.meta["arm"]:
            raise ValueError("机械臂关节顺序不符")
        self.world = self.common = self.lift = None

    def robot(self, name, fingers=None):
        from bodex.types.robot import RobotConfig
        from bodex.cuda_robot_model.cuda_robot_generator import CudaRobotGenerator as Gen

        # 此分支省略了将碰撞连杆加入运动链的步骤。仅构造机械臂时恢复，
        # 不改变抓姿生成器、球体、碰撞屏蔽规则或输出的末端坐标系。
        chain = Gen._build_chain
        collision = Gen._build_collision_model

        def include_links(model, base_link, ee_link, other_links):
            links = list(dict.fromkeys([*other_links, *model.collision_link_names]))
            return chain(model, base_link, ee_link, links)

        def build_collision(model, *args, **kwargs):
            # 锁定手指时临时展开的连杆也要有对应的掩码空间。
            n = len(model.link_names)
            if model.self_collision_link_mask.shape[0] < n:
                model.self_collision_link_mask = model.self_collision_link_mask.new_zeros((n, n))
            return collision(model, *args, **kwargs)

        with patch.multiple(Gen, _build_chain=include_links, _build_collision_model=build_collision):
            return RobotConfig.from_dict(config(self.root, name, self.meta["height"], fingers))

    def inverse(self, poses):
        from bodex.types.math import Pose

        result = self.ik.solve_batch(Pose.from_batch_list(poses.tolist(), self.ik.tensor_args))
        mask = result.success
        return mask.cpu().numpy().reshape(-1), result.solution[mask].reshape(-1, 6)

    def clear(self, arm, hand):
        import torch

        names = list(self.world.kinematics.joint_names)
        if names[:6] != self.meta["arm"] or sorted(names[6:]) != sorted(self.meta["hand"]):
            raise ValueError("碰撞检查的关节列表不符")
        q = hand[:, [self.meta["hand"].index(n) for n in names[6:]]]
        w, _ = self.world.get_world_self_collision_distance_from_joints(
            torch.cat((arm, torch.as_tensor(q, device=arm.device, dtype=arm.dtype)), dim=1)
        )
        return (w <= 0).cpu().numpy().reshape(-1)

    def select(self, layout, object_pose, ee, q):
        from bodex.wrap.model.robot_world import RobotWorldConfig, RobotWorld
        from bodex.geom.types import WorldConfig
        import torch

        # 对照实际测得的机械臂基座到手腕变换，防止把 SAPIEN 虚拟 base 当成 Genesis 手腕。
        state = self.ik.kinematics.get_state(torch.tensor([q[:6]], device="cuda", dtype=torch.float32))
        fk = np.r_[state.ee_position.cpu().numpy().reshape(3), state.ee_quaternion.cpu().numpy().reshape(4)]
        if not np.allclose(P.matrix(fk), P.matrix(ee), atol=0.001):
            raise ValueError(f"规划与仿真腕部坐标不符 {fk} {ee}")
        cache = self.folder / str(layout) / "candidates.npz"
        cache.parent.mkdir(exist_ok=True)
        if cache.exists():
            with np.load(cache) as data:
                np.testing.assert_allclose(data["pose"], object_pose, atol=1e-6, rtol=0)
                poses = data["poses"]
        else:
            # 官方输出为 SAPIEN 关节顺序；只在这里还原为硬件顺序。
            raw = self.synth.synthesize_grasp(str(self.folder), object_pose, 1.0)
            poses = raw[:, 0].copy()
            poses[:, :, 7:] = poses[:, :, 7:][:, :, np.argsort(self.synth.bodex_2_sim_q_idx)]
            tmp = cache.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, poses=poses, pose=object_pose)
            tmp.replace(cache)
        self.environment = dict(
            mesh=dict(
                object=dict(
                    pose=object_pose, file_path=str(self.folder / "mesh/simplified.obj"), scale=[1.0] * 3
                )
            ),
            cuboid=dict(
                table=dict(
                    dims=[3.0, 3.0, 0.2], pose=[0.0, 0.0, self.meta["height"] - 0.1, 1.0, 0.0, 0.0, 0.0]
                )
            ),
        )
        if self.world is None:
            self.world = RobotWorld(
                RobotWorldConfig.load_from_config(
                    self.robot("xhand_right_without_lock"),
                    self.environment,
                    collision_activation_distance=0.005,
                )
            )
        else:
            self.world.clear_world_cache()
            self.world.update_world(WorldConfig.from_dict(self.environment))
        self.keys, stats = choose(poses, np.asarray(ee), self.inverse, self.clear)
        return dict(keys=None if self.keys is None else self.keys.tolist(), stats=stats)

    def setup_motion(self):
        from bodex.wrap.reacher.motion_gen import MotionGen, MotionGenConfig
        from bodex.geom.types import WorldConfig

        locked = dict(zip(self.meta["hand"], self.keys[0, 7:].tolist()))
        cfg = self.robot("xhand_right", locked)
        if self.common is None:
            settings = dict(
                interpolation_dt=0.05,
                collision_activation_distance=0.01,
                trajopt_tsteps=32,
                self_collision_check=True,
                project_pose_to_goal_frame=False,
                use_cuda_graph=False,
            )
            self.common = MotionGen(
                MotionGenConfig.load_from_robot_config(
                    cfg,
                    self.environment,
                    position_threshold=0.001,
                    rotation_threshold=0.01,
                    collision_cache={"obb": 10, "mesh": 10},
                    **settings,
                )
            )
            self.lift = MotionGen(
                MotionGenConfig.load_from_robot_config(
                    self.robot("xhand_right", locked),
                    position_threshold=0.03,
                    rotation_threshold=0.03,
                    **settings,
                )
            )
        else:
            self.common.reset(reset_seed=False)
            self.common.clear_world_cache()
            self.common.world_coll_checker.load_collision_model(WorldConfig.from_dict(self.environment))
            for motion in (self.common, self.lift):
                motion.kinematics.update_kinematics_config(cfg.kinematics.kinematics_config)
        if list(self.common.joint_names) != self.meta["arm"]:
            raise ValueError("运动规划的关节顺序不符")

    def motion(self, stage, q, ee):
        import torch
        from bodex.wrap.reacher.motion_gen import MotionGenPlanConfig, PoseCostMetric
        from bodex.types.math import Pose
        from bodex.types.state import JointState
        from bodex.util.trajectory import get_interpolated_trajectory, InterpolateType

        if stage == 0:
            self.setup_motion()
        if stage == 1:
            self.common.clear_world_cache()
        planner = self.lift if stage == 3 else self.common
        metric = None
        if stage == 3:
            goal = np.asarray(ee).copy()
            goal[2] += self.meta["lift_m"]
            metric = PoseCostMetric(
                hold_partial_pose=True, hold_vec_weight=planner.tensor_args.to_device([1, 1, 1, 1, 1, 0])
            )
        else:
            goal = self.keys[stage, :7]
        start = JointState.from_position(torch.tensor([q[:6]], device="cuda", dtype=torch.float32))
        result = planner.plan_single(
            start,
            Pose.from_list(goal.tolist()),
            MotionGenPlanConfig(
                pose_cost_metric=metric,
                max_attempts=300,
                timeout=30.0,
                enable_graph_attempt=10,
                ik_fail_return=5,
            ),
        )
        if not bool(result.success.item()):
            return dict(failure=str(result.status))
        path = result.get_interpolated_plan().position
        n = [int(np.ceil(250 * np.linalg.norm(goal[:3] - ee[:3]))), 32, 12, 32][stage]
        if n < 2:
            return dict(failure="short_path")
        out = JointState.zeros(
            [1, n, 6], planner.tensor_args, joint_names=result.optimized_plan.joint_names
        )
        traj = get_interpolated_trajectory(path.unsqueeze(0), out, kind=InterpolateType.LINEAR)[0][
            0
        ].position
        if stage != 2:
            state = self.ik.kinematics.get_state(traj)
            arm = P.trim(
                traj.cpu().numpy(), state.ee_position.cpu().numpy(), state.ee_quaternion.cpu().numpy()
            )
        else:
            arm = traj[1:].cpu().numpy()
        return dict(targets=P.targets(stage, arm, q[6:], self.keys).tolist())


def main():
    import torch

    folder = Path(sys.argv[1]).resolve()
    if not torch.cuda.is_available() or "RTX 5090" not in torch.cuda.get_device_name(0):
        raise SystemExit("仅限 5090")
    seed = json.loads((folder.parent / "protocol.json").read_text())["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    with socket.socket(fileno=int(sys.argv[2])) as sock, sock.makefile("rwb") as channel:
        planner = Planner(folder)
        for line in channel:
            msg = json.loads(line)
            method = planner.select if "layout" in msg else planner.motion
            result = method(**msg)
            channel.write((json.dumps(result, allow_nan=False) + "\n").encode())
            channel.flush()


if __name__ == "__main__":
    main()
