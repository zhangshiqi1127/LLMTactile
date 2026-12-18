# 遥操作记录

1. 把每套 LeRobot v2.1 数据放在这里的独立子目录，保留 `meta/`、`data/` 和可选的 `videos/`。
2. 在项目根目录运行 `./identify_physics scan`，然后编辑 [episodes.json](episodes.json)。重扫只补新编号，已有标注和备注保留。
3. 每条的 `episode` 从 1 开始，等于原始 `episode_index + 1`。填写 `name` 为物体目录名或唯一的 `object.json` 名称。空名和 `skip` 跳过。每个数据集可以包含不同数量的记录。
4. `fit` 用于开发，`validation` 用于单独验证。当前 `1217_apple` 的第 1 条为 apple，第 2 条为 orange。数据集目录名不决定物体。

动作由脚本自动搜索。无需手填动作，另有滑移标定时可选填 `friction_windows`。

称重后在物体目录的 `object.json` 填 `mass_g` 和 `body_type`（`rigid` 或 `soft`）。空缺时先生成诊断报告。

在根目录执行开发，再用开发输出目录冻结方法做验证。

```bash
./identify_physics apple --native
./identify_physics orange --validate outputs/phone_physics/apple_v5 --native
```

`apple_v5` 是本次开发结果。新一轮验证请使用对应的新版本。详见[使用说明和参数依据](../../scripts/phone_physics/README.md)。
