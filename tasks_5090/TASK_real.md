# 4060 任务：真机抓取（UR7e + XHand）

> 历史任务记录。下文的仿真轨迹回放入口已移除，不要按旧步骤执行。当前真机抓取和回位请看[操作说明](../scripts/grasp_ac.md)。

## 先做：给 4060 上的 Claude 装仿真环境（发给它的原话）

4060 上没有 Genesis 环境，也没有仿真用的机器人模型文件（`ur7e_xhand_sim/sources/` 下的 URDF 和网格只在 5090 上，不在 GitHub 上）。把下面这段发给 4060 上的 Claude（`<仓库路径>`、`<5090用户>@<5090地址>` 换成实际的）：

```text
请在这台机器（RTX 4060，连着 UR7e + XHand 真机）上为仓库 <仓库路径> 装一个仿真用的 Python 环境，不要动现有的 LeRobot 部署环境。

1. 在仓库根目录用 uv 建 .venv（Python 3.12），装 CUDA 版 PyTorch（这张卡是 sm_89，用 cu128 或 cu126 的 wheel），然后：
   uv pip install --python .venv/bin/python -e ./Genesis
   uv pip install --python .venv/bin/python trimesh scipy matplotlib pillow pyyaml pytest
2. 从 5090 把整个 ur7e_xhand_sim/sources/ 目录拷到本机仓库同一位置（只补本机缺的文件，不覆盖 git 跟踪的文件）：
   rsync -av --ignore-existing <5090用户>@<5090地址>:~/Documents/ChatGPT/Shiqi/tactile-genesis/ur7e_xhand_sim/sources/ ur7e_xhand_sim/sources/
   如果你没有 5090 的 ssh 权限，停下来告诉我，我来拷。
3. 检查，每一步的输出都给我：
   .venv/bin/python -c "import genesis as gs; gs.init(backend=gs.gpu); print('genesis ok')"
   .venv/bin/python -c "import sys; sys.path.insert(0,'ur7e_xhand_sim'); from build_assets import build; print(build()[0])"
   ls ur7e_xhand_sim/sources/xhand/meshes | head -3
   .venv/bin/python -m pytest -q risk_mvp/tests/test_frontend.py 2>&1 | tail -3
4. 不要修改仓库里的任何代码，不要 git commit / push。遇到报错先停下来把完整报错给我。
```

装好后有两个环境：新建的 `.venv`（下文的 `$GP`）跑 `depth_obs.py real` 和 `real_traj.py`；原来的 LeRobot 环境（下文的 `$LR`）跑 `real_exec.py`（读状态、采深度、执行），两者分开，免得把控制机器人的环境搞坏。

---

> 本文件只放在**连着机器人的 4060** 上执行的任务；仿真任务在 `TASK_grasp.md`（5090），两边互不执行对方的任务。编号带 `real`。文件开头是**当前任务**，执行这一节即可。
> 真机每一步都要人在旁边，手放在急停上。机器人动作的每个阶段前都要按 ENTER（`--step`），任何时候 Ctrl+C 停止。
> 仓库不再跟踪 `configs/v1/objaverse_assets/`；真机任务用不到它。

---

## 当前任务：2026-12-19-real-A（第一次真机：网球，先不动机器人，再慢速抓一次）

- 发布者：云端 Claude 会话（抓取线）
- 执行者：4060 前的你（或 4060 上的 agent，但机器人动作的每一步都要人确认）

### 目的

用当前 PoseCoder（`risk_mvp/frontend/policies/agent_AC.py`）在真机上抓网球。整条链路：

1. **深度**：前、左两路 RealSense 的深度，对齐到彩色图。
2. **计划**：`depth_obs.py real` 把深度反投影到仿真世界坐标，相机位姿和仿真一致；切桌面，在方框里裁剪，取凸包，交给 PoseCoder 出计划。
3. **轨迹**：`real_traj.py` 在仿真里用观测凸包重建物体，回放这个计划，检查拿住、IK、合拢前碰撞、压桌面、速度，记录每个关节目标。
4. **执行**：`real_exec.py run` 发给 UR（RTDE servoj）和 XHand（EtherCAT）。
   - 时间放慢 3 倍；
   - 合拢时三根施力手指按指尖力"到力就停"（拇指 2 N，食指 / 中指 1 N）；
   - 抬起、举 2 s，再放回去，张手，退回。

### 需要两个 Python 环境

- `$LR`：LeRobot 部署环境，就是跑 `ur7e_xhand_deploy_pi0_client` 的那个。需要 `lerobot.robots.ur7e_xhand`、`pyrealsense2`、Pillow、numpy。
- `$GP`：仓库的仿真环境，需要 Genesis、trimesh、scipy、Pillow、matplotlib。

两个环境可以是同一个。

### 第 0 步：准备（只做一次）

```bash
R=<4060 上本仓库的路径>; LR=<LeRobot 环境的 python>; GP=$R/.venv/bin/python   # .venv 见文件开头
cd $R && git pull
# 手的碰撞网格已随 ur7e_xhand_sim/sources/ 从 5090 拷来（文件开头第 2 步）
ls ur7e_xhand_sim/sources/xhand/meshes | head -3
$GP -c "import genesis, trimesh, scipy; print('sim env ok')"
$LR -c "import lerobot.robots.ur7e_xhand.ur7e_xhand, pyrealsense2; print('robot env ok')"
$GP -m pytest -q risk_mvp/tests/test_frontend.py -k "depth_obs or real_traj or real_exec" 2>&1 | tail -2
```

### 第 1 步：读状态（机器人不动）

```bash
sudo -E $LR risk_mvp/frontend/real_exec.py probe
```

把输出发给我。我要核对三件事：

- **机械臂关节**：单位是不是弧度。仿真起始姿态是 `[0, -90, 90, -90, -90, -45]` 度，执行时会从当前位置慢速移到这里，相差超过 30° 会拒绝执行。
- **手关节**：张开时的读数，跟仿真里张手时的姿态对不对得上。
- **指尖力传感器编号**：轻按拇指指尖再跑一次 `probe`，看哪个 `hand_tactile_sensor_k` 变了。食指、中指同样。默认拇指 0、食指 1、中指 2。

### 第 2 步：放网球、采深度

- 把机械臂停在仿真起始姿态附近，不要挡住前、左相机看桌面。
- 网球放在仿真演示物体的位置（PoseCoder 训练时物体的标称位置），桌上只放这一个物体。

```bash
D=runs/real_A/tennis_01
$LR risk_mvp/frontend/real_exec.py capture --out $D/capture
$GP risk_mvp/frontend/depth_obs.py real --capture $D/capture --out $D/plan
```

看 `$D/plan/points.png`：
- 俯视图里黑点围成的外壳应该就是网球；
- 侧视图里高度约 65 mm；
- `plan.json` 的 `info` 里 `points_object` 应该有几百个。

如果网球不在框里，或者框里混进了别的东西，先调整，再重新采集。

### 第 3 步：仿真里检查轨迹

```bash
$GP risk_mvp/frontend/real_traj.py --plan $D/plan/plan.json --mass-g 58 --out $D/traj
$LR risk_mvp/frontend/real_exec.py run --traj $D/traj --offline
```

`report.json` 的 `status` 必须是 `ok`。如果是 `rejected`，看 `checks` 里哪一项没过，停下来把结果发给我，不要加 `--force-unchecked`。

### 第 4 步：连上机器人，只读不发（dry run）

```bash
sudo -E $LR risk_mvp/frontend/real_exec.py run --traj $D/traj --dry-run
```

机器人不会动。dry run 里力不会变，所以合拢阶段会打印 `no lift`，这是正常的。

### 第 5 步：慢速真抓一次

```bash
sudo -E $LR risk_mvp/frontend/real_exec.py run --traj $D/traj --slow 3 --step
```

每个阶段前按 ENTER：移到起始姿态 → 接近和下降 → 合拢 → 抬起和举住 → 放回、张手、退回。

如果看到手要撞桌子、撞物体，或者动作和仿真不一样，立刻 Ctrl+C。

### 上传

```bash
NPZ=1 DEST=tmp-grasp-results bash risk_mvp/share.sh runs/real_A
```

上传后告诉用户"任务 2026-12-19-real-A 已完成"，并说明：
- 网球有没有被抓起来；
- 哪一步停了，为什么；
- 第 1 步 `probe` 的输出。

### 我会看什么

1. `probe`：关节单位、手的零位、传感器编号对不对。
2. 观测外壳和计划：真机深度出来的网球形状和位置。
3. `exec_log.npz`：每根手指到力时的位置、力的曲线、抬起时有没有滑。
