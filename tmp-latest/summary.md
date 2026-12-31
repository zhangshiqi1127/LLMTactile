# bodex-C · 规划器初始化失败

运行版本 `22977222`，19 项测试通过。RTX 5090 三进程并行启动，苹果、咖啡纸盒、固体胶均在首个摆放的逆运动学求解器初始化时退出。每件完成 0/3，合计完成 0/9。没有首抓结果，无法计算成功率。

三个进程均由 `bodex_c_planner.py:77` 调用 `IKSolverConfig.load_from_robot_config`，在 BODex_api 的 `src/bodex/opt/newton/newton_base.py:606` 执行 `dof_vec[:] = base_scale[2]` 时，`base_scale` 为 None，抛出 `TypeError: 'NoneType' object is not subscriptable`。随后出现的 BrokenPipeError 发生在规划子进程退出后。

未发现显存不足。按任务要求未重跑、未调参、未修改官方库。三份日志保留在 5090 的 `outputs/risk_mvp/bodex_C/<物体编号>/run.log`。
