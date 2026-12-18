# 手机采集目录

在项目根目录给每个物体建一个文件夹，例如

```bash
./reconstruct --init item_001
```

1. 把多角度照片和一段绕拍视频放到 `phone_captures/item_001/`。文件名随意，每个文件夹只放一个物体。
2. 按需填写生成的 [object.json 模板](object.template.json)。新建时 `name` 自动取文件夹名，`notes` 默认为「宽和高均为估计值。」。重复初始化保留已有文件。尺寸用毫米，质量用克。未知填 `null`，备注 `notes` 可以写文字、数组或对象。也可加自己的字段。
3. 执行 `./reconstruct item_001`，或在本项目里告诉助手「重建 phone_captures/item_001，检查并给我模型和逐视角对比」。

结果在 `outputs/phone_mesh/item_001_v1/`，重复运行自动递增版本号。打开 `viewer.html` 查看，整套结果在同名物体的 ZIP 里。未测尺寸时，宽 100 mm 仅作占位。质量只保存，不从照片估算。

多件并行可用 `./reconstruct --batch --jobs 4 Coffee_Box Cookie Sponge`。打开 `outputs/phone_mesh/batch_vN/index.html` 查看结果。有 `reconstruction.json` 的目录会复用该组素材的人工辅助提示，其他物体仍按自动路径处理。

**拍摄要点**　用柔光和对比明显的素色背景，固定镜头。先从上方开始，慢慢降至侧面，绕满一圈，留出边缘。需要底面时，在同一段视频里翻面，再从底面向侧面绕，拍到和第一圈重合的区域。手离开后再移动镜头。只拍一圈时径向模式可加 `--single-pass`。长条物体需拍到完整两端和弯曲最大的一面。带孔物体请拍到孔内背景，尽量让表面纹理清晰、角度连续。程序根据轮廓自动选择几何模式。

**薄片和带折纹的薄壁容器**　请在 `object.json` 填宽、高，尽量补深度。薄片要有正面、反面和低角度侧视，总高含弯曲。容器要有杯口、底面和侧面照片。默认配准失败时会自动尝试独立轮廓拟合。壁厚、片厚不属于实测几何。

[详细说明与局限](../scripts/phone_mesh/README.md)　·　[本次测试](../docs/phone_mesh_pipeline.md)

**仿真参数**　`object.json` 里只填实测质量 `mass_g`（克）。按抓取时是否要模拟形变，将 `body_type` 填为 `"rigid"`（近似刚体）或 `"soft"`（软体）。可先留 `null`，此时只生成分析报告。更新称重和类型不需要重新重建几何。

`record/` 专门存放真机遥操作数据。在根目录执行 `./identify_physics scan`，填写 [episode 标注](record/episodes.json)，再执行 `./identify_physics 物体名 --native`。详见[估计与验证说明](../scripts/phone_physics/README.md)。
